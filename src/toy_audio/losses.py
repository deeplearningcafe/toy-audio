import torch
import torch.nn as nn
import math
from toy_audio.paths.scheduler import Schedule

WEIGHT_SUM = 2.0
EXPONENTIAL_RATIO = 0.5


def deep_supervision_weights(
    num_loops: int, weighting: str = "final_plus_mean"
) -> list[float]:
    """
    Computes loop-exit loss weights (w_1, ..., w_N) rescaled to WEIGHT_SUM.
    At N = 4 before rescaling:
        uniform:         [1, 1, 1, 1]
        final_plus_mean: [1/3, 1/3, 1/3, 1]
        exponential:     [1/8, 1/4, 1/2, 1]
    """
    if num_loops < 2:
        raise ValueError("deep supervision needs at least two loops")
    if weighting == "uniform":
        raw = [1.0] * num_loops
    elif weighting == "final_plus_mean":
        raw = [1.0 / (num_loops - 1)] * (num_loops - 1) + [1.0]
    elif weighting == "exponential":
        raw = [EXPONENTIAL_RATIO ** (num_loops - r) for r in range(1, num_loops + 1)]
    else:
        raise ValueError(f"unknown deep supervision weighting: {weighting!r}")
    scale = WEIGHT_SUM / sum(raw)
    return [w * scale for w in raw]


def logit_normal_sample(n, device, mean=0.0, std=1.0, shift=1.0):
    """
    Samples t from a Logit-Normal distribution.
    Applies timeshift mathematically by adding log(shift) to the mean.
    """
    # For t=0 (Noise), FLUX shifts logit by log(s). Because our t is inverted,
    # logit(1-t) = -logit(t), so we shift the mean by -log(s).
    mean = -math.log(shift) if shift != 1.0 else 0.0
    s = torch.randn(n, device=device) * std + mean
    return torch.sigmoid(s)


def log_normal_sigma(n, device, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    rnd_normal = torch.randn(n, device=device)
    sigma = (rnd_normal * P_std + P_mean).exp()
    return sigma


def uniform_timesteps(n, device):
    """Standard Uniform sampling t ~ U[0, 1]"""
    timesteps = torch.rand((n,), device=device)
    return timesteps


def get_timestep_sampling_fn(timestep_sampling):
    if timestep_sampling == "logit-normal":

        def sample_fn(n, device, shift=1.0):
            return logit_normal_sample(n, device, mean=0.0, std=1.0, shift=shift)

        return sample_fn
    elif timestep_sampling == "uniform":

        def sample_fn(n, device, shift=1.0):
            return uniform_timesteps(n, device)

        return sample_fn


def min_snr_gamma(t, snr, gamma=5.0):
    """
    It gives weight of 1 to the noise steps: snr < gamma
    and gamma/snr < 1 weight to cleaner steps: snr > gamma
    """
    min_snr = torch.minimum(snr, torch.full_like(snr, gamma))

    # min(SNR, gamma) / SNR
    snr_safe = snr.clamp(min=1e-5)
    snr_weight = torch.div(min_snr, snr_safe).float().to(t.device)
    return snr_weight


# logic from https://github.com/bluvoll/sd-scripts-f2vae/blob/main/library/train_util.py
def euclidean_optimal_transport(
    X: torch.Tensor, Y: torch.Tensor, backend: str = "auto"
):
    """Compute an optimal assignment under Euclidean (L2) distance."""
    # X and Y are shape (B, D)
    # torch.cdist computes the pairwise L2 distance matrix of shape (B, B)
    cost = torch.cdist(X, Y, p=2.0)

    if backend == "cuda":
        return _cuda_assignment(cost)
    if backend == "scipy":
        return _scipy_assignment(cost)

    try:
        return _cuda_assignment(cost)
    except (ImportError, RuntimeError) as exc:
        return _scipy_assignment(cost)


def _cuda_assignment(cost: torch.Tensor):
    from torch_linear_assignment import assignment_to_indices, batch_linear_assignment  # type: ignore

    assignment = batch_linear_assignment(cost.unsqueeze(0))
    row_idx, col_idx = assignment_to_indices(assignment)
    # Squeeze the batch dimension added by unsqueeze(0)
    return cost, (row_idx.squeeze(0), col_idx.squeeze(0))


def _scipy_assignment(cost: torch.Tensor):
    from scipy.optimize import linear_sum_assignment  # type: ignore

    cost_np = cost.to(torch.float32).detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost_np)
    row = torch.from_numpy(row_ind).to(cost.device, torch.long)
    col = torch.from_numpy(col_ind).to(cost.device, torch.long)
    return cost, (row, col)


class GeneralDiffusionLoss(nn.Module):
    """Computes Flow Matching / Diffusion loss with masked utterance mean."""

    def __init__(
        self,
        schedule: Schedule,
        prediction_target="v",
        loss_target="v",
        timestep_sampling: str = "logit-normal",
        weight_fn_name: str = None,
        input_perturbation: float = 0.0,
        use_ot: bool = False,
        train_shift: float = 1.0,
        is_conditional: bool = False,
        use_cfm: bool = False,
        noise_scale: float = 1.0,
        exit_weights: list[float] | None = None,
        use_infilling: bool = False,
        infilling_mask_range: tuple[float, float] = (0.7, 1.0),
        infilling_uncond_prob: float = 0.2,
    ):
        super().__init__()
        self.schedule = schedule
        self.prediction_target = prediction_target
        self.loss_target = loss_target
        self.timestep_sampling_fn = get_timestep_sampling_fn(timestep_sampling)
        self.weight_fn_name = weight_fn_name
        self.input_perturbation = input_perturbation
        self.use_ot = use_ot
        self.train_shift = train_shift
        self.use_cfm = use_cfm if is_conditional else False
        self.noise_scale = noise_scale
        self.use_infilling = use_infilling
        self.infilling_mask_range = tuple(infilling_mask_range)
        self.infilling_uncond_prob = infilling_uncond_prob
        if exit_weights is not None and len(exit_weights) < 2:
            raise ValueError("exit_weights needs at least two loop weights")
        self.exit_weights = list(exit_weights) if exit_weights is not None else None

        self.set_conditional(is_conditional)

    def set_conditional(self, conditional):
        self.conditional = conditional
        self.model_forward = self._forward_cond if conditional else self._forward_uncond

    def _forward_cond(self, model, z_t, t, prompt, audio_mask=None, exit_loops=()):
        text_cond, attention_mask = model["text_enc"](prompt)
        kwargs = {
            "encoder_hidden_states": text_cond,
            "attention_mask": attention_mask,
            "audio_mask": audio_mask,
        }
        if exit_loops:
            kwargs["exit_loops"] = exit_loops
        return model["unet"](z_t, t, **kwargs)

    def _forward_uncond(self, model, z_t, t, prompt, audio_mask=None, exit_loops=()):
        target_model = (
            model["unet"] if isinstance(model, (dict, nn.ModuleDict)) else model
        )
        kwargs = {"audio_mask": audio_mask}
        if exit_loops:
            kwargs["exit_loops"] = exit_loops
        return target_model(z_t, t, **kwargs)

    def _compute_ot_eps(self, data: torch.Tensor, eps: torch.Tensor):
        """Runs non-compilable Optimal Transport in eager mode."""
        bsz = data.shape[0]
        data_flat = data.view(bsz, -1)
        eps_flat = eps.view(bsz, -1)
        _, (row_idx, col_idx) = euclidean_optimal_transport(data_flat, eps_flat)
        eps_sorted = torch.empty_like(eps)
        eps_sorted[row_idx] = eps[col_idx]
        return eps_sorted

    def _solve_linear_system(self, pred, z_t, alpha, sigma, d_alpha, d_sigma):
        alpha = alpha.clamp(min=1e-5)
        sigma = sigma.clamp(min=1e-5)
        det = alpha * d_sigma - sigma * d_alpha
        det_safe = torch.where(det.abs() < 1e-5, 1e-5 * torch.sign(det + 1e-35), det)

        if self.prediction_target == "x":
            x_pred = pred
            eps_pred = (z_t - alpha * x_pred) / sigma
            v_pred = d_alpha * x_pred + d_sigma * eps_pred
        elif self.prediction_target == "eps":
            eps_pred = pred
            x_pred = (z_t - sigma * eps_pred) / alpha
            v_pred = d_alpha * x_pred + d_sigma * eps_pred
        elif self.prediction_target == "v":
            v_pred = pred
            x_pred = (d_sigma * z_t - sigma * v_pred) / det_safe
            eps_pred = (alpha * v_pred - d_alpha * z_t) / det_safe
        else:
            raise ValueError(f"Unknown prediction target: {self.prediction_target}")
        return x_pred, eps_pred, v_pred

    def _compute_prediction_loss(
        self,
        raw_pred,
        z_t,
        data,
        eps,
        t,
        alpha,
        sigma,
        d_alpha,
        d_sigma,
        audio_mask=None,
    ):
        x_pred, eps_pred, v_pred = self._solve_linear_system(
            raw_pred, z_t, alpha, sigma, d_alpha, d_sigma
        )

        if self.loss_target == "x":
            pred, target = x_pred, data
        elif self.loss_target == "eps":
            pred, target = eps_pred, eps
        elif self.loss_target == "v":
            pred = v_pred
            target = d_alpha * data + d_sigma * eps
        else:
            raise ValueError(f"Unknown loss target: {self.loss_target}")

        loss = torch.nn.functional.mse_loss(
            pred.to(torch.float32), target.to(torch.float32), reduction="none"
        )

        if self.weight_fn_name == "min-snr-gamma":
            snr = (alpha / sigma) ** 2
            weights = min_snr_gamma(t, snr)
            weights = weights.view(-1, *([1] * (loss.ndim - 1)))
            loss = loss * weights

        if self.use_cfm:
            cfm_target = torch.roll(target, shifts=1, dims=0)
            contrast_loss = torch.nn.functional.mse_loss(
                pred.to(torch.float32),
                cfm_target.to(torch.float32),
                reduction="none",
            )
            loss = loss - 0.05 * contrast_loss

        if audio_mask is None:
            return loss.mean()

        # Utterance-mean normalization: equal weight per clip, 0 on padding
        mask = audio_mask[:, None, :].to(torch.float32)
        masked_sum = (loss * mask).sum(dim=(1, 2))
        denom = (mask.sum(dim=(1, 2)) * data.shape[1]).clamp(min=1.0)
        return (masked_sum / denom).mean()

    def _sample_infilling_mask(
        self,
        audio_mask: torch.Tensor | None,
        bsz: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample contiguous [True=predict, False=clean context] span."""
        valid_lens = (
            audio_mask.sum(dim=1)
            if audio_mask is not None
            else torch.full((bsz,), seq_len, device=device, dtype=torch.long)
        )
        lo, hi = self.infilling_mask_range
        frac = lo + (hi - lo) * torch.rand((bsz,), device=device)
        if self.infilling_uncond_prob > 0.0:
            full = torch.rand((bsz,), device=device) < self.infilling_uncond_prob
            frac = torch.where(full, torch.ones_like(frac), frac)

        mask_len = torch.round(frac * valid_lens.float()).long().clamp(min=1)
        max_start = (valid_lens - mask_len).clamp(min=0)
        start = (
            (torch.rand((bsz,), device=device) * (max_start + 1).float()).floor().long()
        )

        pos = torch.arange(seq_len, device=device)[None, :]
        infill_mask = (pos >= start[:, None]) & (pos < (start + mask_len)[:, None])
        if audio_mask is not None:
            infill_mask = infill_mask & audio_mask.bool()
        return infill_mask

    def _compiled_loss_step(self, model, data, eps, prompt, audio_mask=None):
        """Full compilable loss execution pass without graph breaks."""
        bsz, _, seq_len = data.shape
        device = data.device

        t = self.timestep_sampling_fn(bsz, device, shift=self.train_shift)
        t_view = t.view(-1, *([1] * (data.ndim - 1)))

        alpha, sigma, d_alpha, d_sigma = self.schedule.get_coefficients(t_view)
        if self.noise_scale != 1.0:
            sigma = sigma * self.noise_scale
            d_sigma = d_sigma * self.noise_scale

        if self.input_perturbation > 0.0:
            eps = eps + torch.randn_like(data) * self.input_perturbation

        z_t = alpha * data + sigma * eps

        loss_mask = audio_mask
        model_in = z_t
        if self.use_infilling:
            infill_mask = self._sample_infilling_mask(audio_mask, bsz, seq_len, device)
            # Clean x_1 on unmasked frames, zeros on target frames to predict
            speech_cond = torch.where(infill_mask[:, None, :], 0.0, data)
            if audio_mask is not None:
                speech_cond = speech_cond * audio_mask[:, None, :].to(speech_cond.dtype)
            model_in = torch.cat([z_t, speech_cond], dim=1)
            loss_mask = infill_mask

        if self.exit_weights is None:
            raw_pred = self.model_forward(
                model, model_in, t, prompt, audio_mask=audio_mask
            )
            return self._compute_prediction_loss(
                raw_pred,
                z_t,
                data,
                eps,
                t,
                alpha,
                sigma,
                d_alpha,
                d_sigma,
                audio_mask=loss_mask,
            )

        num_loops = len(self.exit_weights)
        exit_loops = tuple(range(1, num_loops))
        final_pred, exit_preds = self.model_forward(
            model,
            model_in,
            t,
            prompt,
            audio_mask=audio_mask,
            exit_loops=exit_loops,
        )
        total_loss = self.exit_weights[-1] * self._compute_prediction_loss(
            final_pred,
            z_t,
            data,
            eps,
            t,
            alpha,
            sigma,
            d_alpha,
            d_sigma,
            audio_mask=loss_mask,
        )
        for r, w in zip(exit_loops, self.exit_weights[:-1]):
            exit_loss = self._compute_prediction_loss(
                exit_preds[r],
                z_t,
                data,
                eps,
                t,
                alpha,
                sigma,
                d_alpha,
                d_sigma,
                audio_mask=loss_mask,
            )
            total_loss = total_loss + w * exit_loss
        return total_loss

    def forward(self, model, x, prompt=None, audio_mask=None):
        if isinstance(x, (list, tuple)):
            eps, data = x
        else:
            data = x
            eps = torch.randn_like(data)
            if audio_mask is not None:
                eps = eps * audio_mask[:, None, :].to(eps.dtype)
            if self.use_ot:
                eps = self._compute_ot_eps(data, eps)

        return self._compiled_loss_step(model, data, eps, prompt, audio_mask=audio_mask)


class DurationLoss(nn.Module):
    """Log-space Huber loss for TokenSumDurationPredictor."""

    def __init__(self, delta: float = 0.1) -> None:
        super().__init__()
        self.delta = delta

    def forward(
        self,
        model: nn.ModuleDict,
        x: torch.Tensor,
        prompt: tuple[torch.Tensor, torch.Tensor] | None = None,
        audio_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if prompt is None or audio_mask is None:
            raise ValueError("DurationLoss requires both prompt and audio_mask.")

        prompt_tokens, prompt_mask = prompt
        with torch.no_grad():
            text_embeds, _ = model["text_enc"](prompt)

        pad_id = model["text_enc"].pad_id
        valid = prompt_tokens[:, 0] != pad_id
        assert valid.any(), "All prompts in batch were empty/dropped."

        pred_frames = model["duration_predictor"](text_embeds, prompt_mask)
        gt_frames = audio_mask.sum(dim=1)

        pred_log = torch.log1p(pred_frames[valid].float().clamp(min=0.0))
        gt_log = torch.log1p(gt_frames[valid].float().clamp(min=0.0))
        return torch.nn.functional.huber_loss(pred_log, gt_log, delta=self.delta)
