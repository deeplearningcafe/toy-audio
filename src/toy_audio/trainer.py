import logging
import os
import time
from datetime import datetime

import numpy as np
import pyopenjtalk
import soundfile as sf
import toml
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from toy_audio.models.aux_models import EMAModel
from toy_audio.paths.sampling import generate_samples
from toy_audio.utils.checkpointing import (
    checkpoint_has_duration_predictor,
    load_checkpoint_config,
    load_checkpoint_vocab,
    load_from_checkpoint,
    save_checkpoint,
)
from toy_audio.utils.flops import (
    FlopTracker,
    get_flop_estimator,
    unwrap_model,
)
from toy_audio.utils.trainer_utils import (
    create_optim_scheduler,
    get_model,
    get_schedule_loss,
    get_vae,
    gpu_setup,
)
from toy_audio.utils.visualization import save_audio_samples

try:
    from toy_audio.utils.act_grad_checkpointing import (
        patch_compiled_autograd,
        patch_torch_compile,
    )
except Exception as e:
    logging.info(f"Can't use unsloth gradient checkpoint {e}")


class Trainer:
    def __init__(
        self,
        config,
        dataset,
        prediction_target="v",
        autocast_enabled=True,
    ):
        self.config = config
        self.dataset = dataset
        self.conditional = config.get("is_conditional", False)
        self.device = config["device"]
        self.prediction_target = prediction_target
        self.autocast_enabled = autocast_enabled
        self.autocast_dtype = (
            gpu_setup(self.device) if self.autocast_enabled else torch.float32
        )
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if self.autocast_dtype == torch.float16
            else None
        )
        self.grad_clip = self.config.get("grad_clip", 1.0)
        self.is_latents = self.config.get("is_latents", True)
        self.gradient_accumulation_steps = self.config.get(
            "gradient_accumulation_steps", 1
        )
        self.train_duration_only = bool(config.get("train_duration_only", False))
        self.use_infilling = bool(config.get("use_infilling", False))

        self.vae = None
        if self.is_latents:
            self.vae = get_vae(self.config, self.device, self.autocast_dtype)

        resume_dir = config.get("resume_from_checkpoint", None)
        ckpt_cfg = {}
        ckpt_vocab = {}
        if resume_dir is not None:
            ckpt_cfg = load_checkpoint_config(resume_dir)
            ckpt_vocab = load_checkpoint_vocab(resume_dir)

        if self.conditional:
            if ckpt_vocab:
                self.config["vocab"] = ckpt_vocab
            elif hasattr(self.dataset, "vocab"):
                self.config["vocab"] = self.dataset.vocab

            # Keep text max_seq_len separate from audio frame tiers_len
            if "max_seq_len" in ckpt_cfg:
                self.config["max_seq_len"] = ckpt_cfg["max_seq_len"]
            elif hasattr(self.dataset, "max_seq_len"):
                self.config["max_seq_len"] = self.dataset.max_seq_len

            if "tiers_len" in ckpt_cfg:
                self.config["tiers_len"] = ckpt_cfg["tiers_len"]
            elif hasattr(self.dataset, "tiers_len"):
                self.config["tiers_len"] = self.dataset.tiers_len

            if self.config.get("cross_attention_dim") is None:
                self.config["cross_attention_dim"] = 256

        self.model = get_model(config, self.device)
        self.schedule, self.loss_fn, self.model = get_schedule_loss(
            config, self.model, prediction_target, self.device
        )

        batch_size = config.get("batch_size", 64)
        if self.conditional and hasattr(dataset, "tiers"):
            num_batches = sum(
                int(np.ceil(len(idxs) / batch_size)) for idxs in dataset.tiers.values()
            )
        else:
            num_batches = int(np.ceil(len(dataset) / batch_size))
        len_train_loader = max(
            1, int(np.ceil(num_batches / self.gradient_accumulation_steps))
        )

        self.optimizer, self.scheduler = create_optim_scheduler(
            self.model,
            len_train_loader=len_train_loader,
            conf=config,
            start_epoch=0,
        )

        self.use_ema_config = config.get("use_ema", True)
        self.ema_start_epoch = config.get("ema_start_epoch", 0)
        ema_decay = config.get("ema_decay", 0.9999)

        has_ema_ckpt = resume_dir is not None and os.path.exists(
            os.path.join(resume_dir, "ema_model.safetensors")
        )
        # Ensure EMA weights load when resuming past ema_start_epoch
        init_ema_now = self.use_ema_config and (
            self.ema_start_epoch == 0 or has_ema_ckpt
        )
        self.ema = EMAModel(
            model=self.model if init_ema_now else None,
            decay=ema_decay,
            use_ema=init_ema_now,
        )

        self.sample_configs = self._load_sample_configs()

        self.start_epoch = 0
        if resume_dir is not None:
            has_dur = checkpoint_has_duration_predictor(resume_dir)
            fresh_dur = self.train_duration_only and not has_dur

            ignore_opt = fresh_dur or self.config.get(
                "ignore_checkpoint_optimizer", False
            )
            ignore_sched = (
                fresh_dur
                or self.config.get("ignore_checkpoint_scheduler", False)
                or not self.config.get("use_scheduler", True)
            )
            start_epoch, ckpt_cfg, ckpt_vocab = load_from_checkpoint(
                checkpoint_dir=resume_dir,
                model=self.model,
                optimizer=None if ignore_opt else self.optimizer,
                scheduler=None if ignore_sched else self.scheduler,
                ema=self.ema,
                allow_missing_duration=fresh_dur,
            )
            self.start_epoch = 0 if fresh_dur else start_epoch

            if ignore_sched or ignore_opt:
                skip_warmup = self.config.get("skip_warmup", False)
                self.optimizer, self.scheduler = create_optim_scheduler(
                    self.model,
                    len_train_loader=len_train_loader,
                    conf=self.config,
                    skip_warmup=skip_warmup,
                    start_epoch=self.start_epoch,
                )
                if not ignore_opt:
                    _ = load_from_checkpoint(
                        checkpoint_dir=resume_dir,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=None,
                        ema=self.ema,
                        allow_missing_duration=fresh_dur,
                    )
                torch.cuda.empty_cache()

            if ckpt_vocab and "vocab" not in self.config:
                self.config["vocab"] = ckpt_vocab

            if self.use_ema_config and self.start_epoch >= self.ema_start_epoch:
                if self.ema.ema_model is None:
                    self.ema.initialize(self.model)

        base_model = unwrap_model(self.model)
        self.patch_size = getattr(base_model, "patch_size", 1)

        if hasattr(base_model, "get_params"):
            self.num_params = base_model.get_params()
        elif isinstance(base_model, nn.Module):
            self.num_params = sum(
                p.numel() for p in base_model.parameters() if p.requires_grad
            )
        else:
            self.num_params = 0
        self.peak_tflops = self.config.get("gpu_peak_tflops", 165.2)
        self.factor = (
            6 if not self.config.get("use_gradient_checkpointing", False) else 7
        )

        if (
            hasattr(torch, "compile")
            and config.get("compile_model", True)
            and not self.train_duration_only
        ):
            logging.info("Compiling model with torch.compile...")
            patch_torch_compile()
            patch_compiled_autograd()
            if hasattr(self.loss_fn, "_compiled_loss_step"):
                self.loss_fn._compiled_loss_step = torch.compile(
                    self.loss_fn._compiled_loss_step
                )

            if isinstance(self.model, torch.nn.ModuleDict) and "unet" in self.model:
                self.model["unet"] = torch.compile(self.model["unet"])
            else:
                self.model = torch.compile(self.model)

            if self.vae is not None:
                self.vae = torch.compile(self.vae)

        self.flop_estimator = get_flop_estimator(
            self.model,
            factor=self.factor,
            num_params=self.num_params,
        )

    def _load_sample_configs(self):
        configs = []
        config_file = self.config.get("sample_file", None)
        if config_file and os.path.exists(config_file):
            with open(config_file, "r", encoding="utf-8") as f:
                toml_conf = toml.load(f)
                defaults = toml_conf.get("prompt", {})
                subsets = defaults.pop("subset", [])
                for sub in subsets:
                    c = defaults.copy()
                    c.update(sub)
                    configs.append(c)
        print(f"Loaded {len(configs)} prompts.")
        return configs

    def _prepare_batch(self, batch):
        if self.conditional:
            x, audio_mask, prompt_tokens, prompt_mask = batch
            prompt_tokens = prompt_tokens.to(self.device, non_blocking=True)
            prompt_mask = prompt_mask.to(self.device, non_blocking=True)
            prompt = (prompt_tokens, prompt_mask)
        else:
            x, audio_mask = batch
            prompt = None
        x = x.to(self.device, non_blocking=True).float()
        audio_mask = audio_mask.to(self.device, non_blocking=True)
        return x, prompt, audio_mask

    def train_step(self, batch):
        x, prompt, audio_mask = self._prepare_batch(batch)

        with torch.autocast(
            device_type=self.device,
            dtype=self.autocast_dtype,
            enabled=self.autocast_enabled,
        ):
            loss = self.loss_fn(self.model, x, prompt, audio_mask=audio_mask)

        scaled_loss = loss / self.gradient_accumulation_steps
        if self.scaler:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        return loss

    @torch.no_grad()
    def validate_epoch(self, val_dataloader):
        """Compute deterministic validation loss over val_dataloader."""
        self.model.eval()
        total_loss = torch.tensor([0.0], device=self.device)
        devices = [torch.cuda.current_device()] if "cuda" in str(self.device) else []

        # Fixed seed removes timestep/noise variance across epochs
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(self.config.get("seed", 42)))
            with self.ema.average_parameters(self.model):
                for batch in val_dataloader:
                    x, prompt, audio_mask = self._prepare_batch(batch)
                    with torch.autocast(
                        device_type=self.device,
                        dtype=self.autocast_dtype,
                        enabled=self.autocast_enabled,
                    ):
                        loss = self.loss_fn(
                            self.model, x, prompt, audio_mask=audio_mask
                        )
                    total_loss += loss.detach()

        return total_loss.item() / len(val_dataloader)

    def train_epoch(self, dataloader):
        """Returns the epoch mean loss and throughput metrics."""
        if self.train_duration_only:
            self.model.eval()
            self.model["duration_predictor"].train()
        else:
            self.model.train()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        total_loss = torch.tensor([0.0], device=self.device)
        self.optimizer.zero_grad(set_to_none=True)

        exit_weights = getattr(self.loss_fn, "exit_weights", None)
        n_exits = len(exit_weights) if exit_weights is not None else 1
        tracker = FlopTracker(
            self.flop_estimator,
            peak_tflops=self.peak_tflops,
            patch_size=self.patch_size,
            n_exits=n_exits,
        )
        use_cuda = self.device == "cuda" or (
            isinstance(self.device, str) and "cuda" in self.device
        )

        if use_cuda:
            t_start = torch.cuda.Event(enable_timing=True)
            t_end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t_start.record()
        else:
            start_time = time.perf_counter()

        for step, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            if self.conditional:
                x, _, prompt_tokens, prompt_mask = batch
            else:
                x, _ = batch
                prompt_tokens, prompt_mask = None, None

            tracker.update(
                x,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
            )

            loss = self.train_step(batch)
            total_loss += loss.detach()

            is_update_step = (step + 1) % self.gradient_accumulation_steps == 0 or (
                step + 1
            ) == len(dataloader)
            if is_update_step:
                if self.scaler:
                    if self.grad_clip > 0.0:
                        self.scaler.unscale_(self.optimizer)
                        norm_unet = torch.nn.utils.clip_grad_norm_(
                            trainable_params, self.grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.grad_clip)
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()

                self.ema.update(self.model)

        if use_cuda:
            t_end.record()
            torch.cuda.synchronize()
            elapsed = max(t_start.elapsed_time(t_end) / 1000.0, 1e-6)
        else:
            elapsed = max(time.perf_counter() - start_time, 1e-6)

        metrics = tracker.summarize(elapsed)

        return total_loss.item() / len(dataloader), metrics

    def train(
        self,
        epochs,
        dataloader,
        log_interval=1,
        sample_interval=0,
        save_interval=0,
        timestamp=None,
        num_steps=30,
        val_dataloader=None,
        val_interval=1,
    ):
        """
        Trains for the given epochs and prints the loss in the interval
        """

        if sample_interval == 0:
            sample_interval = epochs + 1

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        logging.info(
            f"Starting training: {self.config['schedule_type']} | Pred: {self.prediction_target}"
        )

        output_dir = self.config.get("output_dir", f"results/checkpoints/{timestamp}")

        for epoch in range(self.start_epoch, epochs):
            if (
                self.use_ema_config
                and epoch >= self.ema_start_epoch
                and self.ema.ema_model is None
            ):
                logging.info(f"Initializing EMA model at epoch {epoch}")
                self.ema.initialize(self.model)

            loss, metrics = self.train_epoch(dataloader)

            val_loss = None
            if val_dataloader is not None and (
                (epoch + 1) % val_interval == 0 or (epoch + 1) == epochs
            ):
                val_loss = self.validate_epoch(val_dataloader)

            if (epoch + 1) % log_interval == 0 or (epoch + 1) == epochs:
                lr_val = self.optimizer.param_groups[0]["lr"]
                val_str = f"Val: {val_loss:.6f} | " if val_loss is not None else ""
                logging.info(
                    f"[Epoch {epoch + 1}/{epochs}] Loss: {loss:.6f} | "
                    f"{val_str}"
                    f"Clips/s: {metrics['clips_per_sec']:.2f} | "
                    f"Tokens/s: {metrics['tokens_per_sec']:.2f} | "
                    f"TFLOPS: {metrics['tflops']:.2f} | "
                    f"MFU: {metrics['mfu']:.2f}% | "
                    f"HFU: {metrics['hfu']:.2f}% | "
                    f"LR: {lr_val:.3e}"
                )

            if (epoch + 1) % sample_interval == 0 or (epoch + 1) == epochs:
                self.run_sampling(timestamp, epoch, num_steps)

            if (save_interval > 0 and (epoch + 1) % save_interval == 0) or (
                epoch + 1
            ) == epochs:
                vocab = getattr(self.dataset, "vocab", None)
                if vocab is None:
                    vocab = self.config.get("vocab", None)
                save_checkpoint(
                    output_dir=output_dir,
                    epoch=epoch + 1,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    ema=self.ema,
                    config=self.config,
                    vocab=vocab,
                )

        return self.model

    def run_sampling(self, timestamp, epoch, num_steps=30):
        """Generate validation audio clips, WAV files, and mel grid."""

        default_cfg = self.config.get("cfg_scale", 1.0)

        groups: dict[tuple[int, float], list[int]] = {}
        for idx, c in enumerate(self.sample_configs):
            key = (
                int(c.get("sample_steps", num_steps)),
                float(c.get("cfg_scale", default_cfg)),
            )
            groups.setdefault(key, []).append(idx)

        wavs = [None] * len(self.sample_configs)
        prompts = (
            [c.get("prompt", "") for c in self.sample_configs]
            if self.conditional
            else None
        )
        for (steps, cfg_val), idxs in groups.items():
            grp_cfgs = [self.sample_configs[i] for i in idxs]
            grp_prompts = (
                [c.get("prompt", "") for c in grp_cfgs] if self.conditional else None
            )
            grp_negs = (
                [c.get("negative_prompt", "") for c in grp_cfgs]
                if self.conditional
                else None
            )
            grp_seeds = [c.get("seed") for c in grp_cfgs]
            grp_out = self.sample(
                self.prediction_target,
                len(idxs),
                num_steps=steps,
                prompts=grp_prompts,
                negative_prompt=grp_negs,
                cfg_scale=cfg_val,
                seeds=grp_seeds,
                sample_cfgs=grp_cfgs,
                return_traj=False,
            )
            for pos, orig_idx in enumerate(idxs):
                wavs[orig_idx] = grp_out[pos]

        torch.cuda.empty_cache()

        out_dir = f"results/audio/{timestamp}/ep{epoch + 1}"
        if self.vae is None:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(wavs, os.path.join(out_dir, "latents.pt"))
            return

        save_audio_samples(
            wavs=wavs,
            sample_rate=self.vae.sample_rate,
            out_dir=out_dir,
            prompts=prompts,
            save_mel=True,
        )

    def sample(
        self,
        pred_target,
        num_sampling: int,
        num_frames: int | list[int] | None = None,
        num_steps: int = 30,
        return_traj: bool = False,
        vae_batch_size: int = 8,
        prompts: list[str] | None = None,
        negative_prompt: str | list[str] | None = None,
        cfg_scale: float | None = None,
        num_loops: int | None = None,
        seeds: int | list[int | None] | None = None,
        sample_cfgs: list[dict] | None = None,
    ):
        self.model.eval()
        torch.cuda.empty_cache()

        base_model = unwrap_model(self.model)
        in_channels = getattr(
            base_model, "in_channels", self.config.get("in_channels", 32)
        )
        latent_fps = self.config.get("latent_fps", 25)
        default_frames = self.config.get("sample_frames", 5 * latent_fps)

        if cfg_scale is None:
            cfg_scale = self.config.get("cfg_scale", 1.0)

        embeddings = None
        attention_mask = None
        audio_mask = None

        if self.conditional:
            if prompts is None:
                if self.sample_configs and num_sampling <= len(self.sample_configs):
                    sample_cfgs = self.sample_configs[:num_sampling]
                    prompts = [c.get("prompt", "") for c in sample_cfgs]
                else:
                    prompts = ["キョウハイイテンキデスネ"] * num_sampling
            assert len(prompts) == num_sampling

            if self.config.get("use_kana", True):
                cond_prompts = [
                    pyopenjtalk.g2p(p, kana=True) if p else "" for p in prompts
                ]
            else:
                cond_prompts = list(prompts)

            if negative_prompt is None:
                neg_prompts = [""] * num_sampling
            elif isinstance(negative_prompt, str):
                neg_prompts = [negative_prompt] * num_sampling
            else:
                neg_prompts = list(negative_prompt)
                assert len(neg_prompts) == num_sampling

            full_prompts = (
                neg_prompts + cond_prompts if cfg_scale > 1.0 else cond_prompts
            )
            with torch.no_grad():
                embeddings, attention_mask = self.model["text_enc"](full_prompts)

            frame_lens = self._resolve_frame_lengths(
                cond_prompts, num_frames, latent_fps, sample_cfgs=sample_cfgs
            )
            max_t = self._snap_to_patch(max(frame_lens))
            audio_mask = torch.zeros(
                (num_sampling, max_t), dtype=torch.bool, device=self.device
            )
            for i, flen in enumerate(frame_lens):
                audio_mask[i, :flen] = True
        else:
            if isinstance(num_frames, int):
                max_t = self._snap_to_patch(num_frames)
            elif sample_cfgs is not None:
                frame_lens = self._resolve_frame_lengths(
                    [""] * num_sampling,
                    num_frames,
                    latent_fps,
                    sample_cfgs=sample_cfgs,
                )
                max_t = self._snap_to_patch(max(frame_lens))
                audio_mask = torch.zeros(
                    (num_sampling, max_t), dtype=torch.bool, device=self.device
                )
                for i, flen in enumerate(frame_lens):
                    audio_mask[i, :flen] = True
            else:
                max_t = self._snap_to_patch(default_frames)

        data_shape = (in_channels, max_t)
        noise_scale = self.config.get("noise_scale", 1.0)
        x = self._build_seeded_noise(
            num_sampling, data_shape, seeds, noise_scale, audio_mask
        )

        with self.ema.average_parameters(self.model):
            with torch.autocast(
                device_type=self.device,
                dtype=self.autocast_dtype,
                enabled=self.autocast_enabled,
            ):
                samples = generate_samples(
                    model=self.model,
                    schedule=self.schedule,
                    batch_size=num_sampling,
                    data_shape=data_shape,
                    x=x,
                    prediction_target=pred_target,
                    num_steps=num_steps,
                    cfg_scale=cfg_scale,
                    embeddings=embeddings,
                    attention_mask=attention_mask,
                    audio_mask=audio_mask,
                    is_conditional=self.conditional,
                    return_traj=return_traj,
                    device=self.device,
                    vae=self.vae,
                    vae_scale=self.config.get("vae_scale", 1.0),
                    vae_shift=self.config.get("vae_shift", 0.0),
                    vae_batch_size=vae_batch_size,
                    shift=self.config.get("sample_shift", 1.0),
                    noise_scale=noise_scale,
                    cfg_interval=self.config.get("cfg_interval", [0.5, 1.0]),
                    use_infilling=self.use_infilling,
                    num_loops=(
                        num_loops
                        if num_loops is not None
                        else self.config.get("inference_num_loops", None)
                    ),
                )

        return samples

    def _build_seeded_noise(
        self,
        num_sampling: int,
        data_shape: tuple[int, int],
        seeds: int | list[int | None] | None,
        noise_scale: float,
        audio_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if seeds is None:
            return None
        seed_list = [seeds] * num_sampling if isinstance(seeds, int) else list(seeds)
        if not any(s is not None for s in seed_list):
            return None

        parts = []
        for s in seed_list:
            if s is None:
                z = torch.randn((1, *data_shape), device=self.device)
            else:
                gen = torch.Generator(device=self.device).manual_seed(int(s))
                z = torch.randn((1, *data_shape), generator=gen, device=self.device)
            parts.append(z)
        x = torch.cat(parts, dim=0) * noise_scale
        if audio_mask is not None:
            x = x * audio_mask[:, None, :].to(x.dtype)
        return x

    def _snap_to_patch(self, t_len: int) -> int:
        rem = t_len % self.patch_size
        if self.patch_size > 1 and rem != 0:
            return t_len + self.patch_size - rem
        return t_len

    def _resolve_frame_lengths(
        self,
        kana_prompts: list[str],
        num_frames: int | list[int] | None,
        latent_fps: int,
        sample_cfgs: list[dict] | None = None,
    ) -> list[int]:
        if isinstance(num_frames, int):
            return [num_frames] * len(kana_prompts)
        if isinstance(num_frames, (list, tuple)):
            return [int(f) for f in num_frames]

        max_frames = self.config.get("max_sample_frames", 15 * latent_fps)
        default_frames = self.config.get("sample_frames", 5 * latent_fps)
        has_dur = (
            isinstance(self.model, nn.ModuleDict) and "duration_predictor" in self.model
        )
        frames = []
        for i, p in enumerate(kana_prompts):
            if sample_cfgs is not None and i < len(sample_cfgs):
                cfg_i = sample_cfgs[i]
                if "num_frames" in cfg_i:
                    frames.append(int(cfg_i["num_frames"]))
                    continue
                if "duration_sec" in cfg_i:
                    frames.append(int(cfg_i["duration_sec"] * latent_fps))
                    continue
            if not p:
                frames.append(default_frames)
            elif has_dur:
                dur_pred = self.model["duration_predictor"]
                dur_pred.eval()
                with torch.no_grad():
                    embeds, mask = self.model["text_enc"]([p])
                    pred = dur_pred(embeds, mask)
                n_frames = int(pred.round().item())
                frames.append(max(10, min(max_frames, n_frames)))
            else:
                est = int(len(p) * 4.0) + 15
                frames.append(max(latent_fps, min(max_frames, est)))
        return frames
