import torch


class CFGModelWrapper:
    """Wraps a 1D audio model to apply Classifier-Free Guidance (CFG)."""

    def __init__(
        self,
        model,
        embeddings: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        is_conditional: bool = False,
        attention_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        cfg_interval: tuple[float, float] = (0.0, 1.0),
        num_loops: int | None = None,
        use_infilling: bool = False,
        speech_cond: torch.Tensor | None = None,
    ):
        self.model = model
        self.embeddings = embeddings
        self.cfg_scale = cfg_scale
        self.is_conditional = is_conditional
        self.attention_mask = attention_mask
        self.audio_mask = audio_mask
        self.cfg_interval = tuple(cfg_interval)
        self.num_loops = num_loops
        self.use_infilling = use_infilling
        self.speech_cond = speech_cond

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_val = t[0].item()
        in_interval = self.cfg_interval[0] <= t_val <= self.cfg_interval[1]
        active_cfg = self.cfg_scale if in_interval else 1.0
        loop_kw = {"num_loops": self.num_loops} if self.num_loops is not None else {}

        if self.use_infilling:
            cond = (
                self.speech_cond
                if self.speech_cond is not None
                else torch.zeros_like(x)
            )
            x = torch.cat([x, cond], dim=1)
        if self.is_conditional and active_cfg > 1.0 and self.embeddings is not None:
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t, t], dim=0)
            mask_in = (
                torch.cat([self.audio_mask, self.audio_mask], dim=0)
                if self.audio_mask is not None
                else None
            )
            out = self.model["unet"](
                x_in,
                t_in,
                encoder_hidden_states=self.embeddings,
                attention_mask=self.attention_mask,
                audio_mask=mask_in,
                **loop_kw,
            )
            out_uncond, out_cond = out.chunk(2, dim=0)
            return out_uncond + active_cfg * (out_cond - out_uncond)

        if self.is_conditional and self.embeddings is not None:
            bs = x.shape[0]
            # [-bs:] handles both [cond] (bs) and [uncond, cond] (2 * bs)
            return self.model["unet"](
                x,
                t,
                encoder_hidden_states=self.embeddings[-bs:],
                attention_mask=self.attention_mask[-bs:],
                audio_mask=self.audio_mask,
                **loop_kw,
            )

        target = (
            self.model["unet"]
            if isinstance(self.model, (dict, torch.nn.ModuleDict))
            else self.model
        )
        return target(x, t, audio_mask=self.audio_mask, **loop_kw)


@torch.no_grad()
def sample_euler(
    model_wrapper: CFGModelWrapper,
    schedule,
    x: torch.Tensor,
    prediction_target: str = "v",
    num_steps: int = 30,
    audio_mask: torch.Tensor | None = None,
    shift: float = 1.0,
    return_traj: bool = False,
    noise_scale: float = 1.0,
):
    """Euler ODE solver for 1D Rectified Flow / Flow Matching latents."""
    batch_size = x.shape[0]
    device = x.device
    z = x.clone()
    mask_3d = audio_mask[:, None, :].to(z.dtype) if audio_mask is not None else None
    if mask_3d is not None:
        z = z * mask_3d

    t_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    if shift != 1.0:
        t_grid = t_grid / (shift - (shift - 1.0) * t_grid)
    dt_steps = t_grid[1:] - t_grid[:-1]

    traj = [z.detach().clone()] if return_traj else None
    view_shape = (-1,) + (1,) * (z.ndim - 1)

    for i in range(num_steps):
        t_curr = t_grid[i]
        dt = dt_steps[i]
        t_input = torch.full((batch_size,), t_curr, device=device)

        pred = model_wrapper(z, t_input)
        alpha, sigma, d_alpha, d_sigma = [
            c.view(view_shape) for c in schedule.get_coefficients(t_input)
        ]
        if noise_scale != 1.0:
            sigma = sigma * noise_scale
            d_sigma = d_sigma * noise_scale

        if prediction_target == "v":
            v = pred
        elif prediction_target == "x":
            sigma_safe = sigma.clamp(min=1e-5)
            eps_recon = (z - alpha * pred) / sigma_safe
            v = d_alpha * pred + d_sigma * eps_recon
        elif prediction_target == "eps":
            alpha_safe = alpha.clamp(min=1e-5)
            x_recon = (z - sigma * pred) / alpha_safe
            v = d_alpha * x_recon + d_sigma * pred
        else:
            raise ValueError(f"Unknown prediction_target: {prediction_target}")

        z = z + v * dt
        if mask_3d is not None:
            z = z * mask_3d
        if return_traj:
            traj.append(z.detach().clone())

    if return_traj:
        return z, torch.stack(traj, dim=1)
    return z


def generate_samples(
    model,
    schedule,
    batch_size: int = 8,
    data_shape: tuple[int, ...] = (32, 125),
    x: torch.Tensor | None = None,
    prediction_target: str = "v",
    num_steps: int = 30,
    cfg_scale: float = 1.0,
    embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    is_conditional: bool = False,
    return_traj: bool = False,
    vae: torch.nn.Module | None = None,
    device: str = "cuda",
    vae_scale: float = 1.0,
    vae_shift: float = 0.0,
    vae_batch_size: int = 8,
    noise_scale: float = 1.0,
    **kwargs,
):
    """Sample 1D audio latents via Flow Matching and optionally decode WAVs."""
    if x is None:
        x = torch.randn((batch_size, *data_shape), device=device) * noise_scale
        if audio_mask is not None:
            x = x * audio_mask[:, None, :].to(x.dtype)

    model_wrapper = CFGModelWrapper(
        model,
        embeddings=embeddings,
        cfg_scale=cfg_scale,
        is_conditional=is_conditional,
        attention_mask=attention_mask,
        audio_mask=audio_mask,
        cfg_interval=kwargs.get("cfg_interval", (0.0, 1.0)),
        num_loops=kwargs.get("num_loops", None),
        use_infilling=kwargs.get("use_infilling", False),
        speech_cond=kwargs.get("speech_cond", None),
    )

    samples = sample_euler(
        model_wrapper=model_wrapper,
        schedule=schedule,
        x=x,
        prediction_target=prediction_target,
        num_steps=num_steps,
        audio_mask=audio_mask,
        shift=kwargs.get("shift", 1.0),
        return_traj=return_traj,
        noise_scale=noise_scale,
    )

    if vae is None:
        return samples

    final_z, traj = samples if return_traj else (samples, None)
    final_z = final_z.float() / vae_scale + vae_shift
    vae_dtype = next(vae.parameters()).dtype

    wavs = []
    lat_len = final_z.shape[-1]
    valid_frames = (
        audio_mask.sum(dim=1).tolist()
        if audio_mask is not None
        else [lat_len] * final_z.shape[0]
    )

    with torch.no_grad():
        for i in range(0, final_z.shape[0], vae_batch_size):
            batch_z = final_z[i : i + vae_batch_size].to(dtype=vae_dtype)
            # DACVAE.decode returns [B_sub, 1, T_wav] directly
            decoded = vae.decode(batch_z).float().cpu()
            samples_per_frame = decoded.shape[-1] / lat_len
            for j in range(decoded.shape[0]):
                n_wav = max(1, round(valid_frames[i + j] * samples_per_frame))
                wavs.append(decoded[j, 0, :n_wav].numpy())

    if return_traj:
        return wavs, traj
    return wavs
