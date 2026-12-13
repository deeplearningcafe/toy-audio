import os
import argparse
from datetime import datetime
import logging
import random

import numpy as np
from omegaconf import OmegaConf
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from toy_audio.utils.logging_utils import Logger
from toy_audio.data.audio import AudioDataset, make_audio_collate_fn
from toy_audio.trainer import Trainer
from toy_audio.utils.visualization import save_audio_samples

MAX_OVERFIT_SAMPLES = 8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_one_batch_indices(
    dataset: AudioDataset, batch_size: int, is_conditional: bool
) -> list[int]:
    if is_conditional and hasattr(dataset, "tiers"):
        valid_tiers = [
            idxs for idxs in dataset.tiers.values() if len(idxs) >= batch_size
        ]
        if valid_tiers:
            return random.sample(random.choice(valid_tiers), batch_size)
        largest_tier = max(dataset.tiers.values(), key=len)
        return random.sample(largest_tier, min(batch_size, len(largest_tier)))
    return random.sample(range(len(dataset)), min(batch_size, len(dataset)))


def _save_ground_truth_audio(
    dataset: AudioDataset,
    trainer: Trainer,
    cfg,
    timestamp: str,
    n_vis: int,
) -> list[int]:
    """Decode and save up to 8 ground-truth references for listening."""
    gt_dir = f"results/audio/{timestamp}/ground_truth"
    prompts = dataset.transcripts[:n_vis] if cfg.is_conditional else None

    if cfg.is_latents:
        gt_lats = [
            dataset[i][0] if cfg.is_conditional else dataset[i] for i in range(n_vis)
        ]
        frame_lens = [lat.shape[-1] for lat in gt_lats]
        if trainer.vae is None:
            return frame_lens

        max_t = max(frame_lens)
        padded = gt_lats[0].new_zeros((n_vis, gt_lats[0].shape[0], max_t))
        for i, lat in enumerate(gt_lats):
            padded[i, :, : lat.shape[-1]] = lat
        raw_gt = padded.float() / cfg.vae_scale + cfg.vae_shift
        vae_dtype = next(trainer.vae.parameters()).dtype
        with torch.no_grad():
            decoded = trainer.vae.decode(raw_gt.to(device=cfg.device, dtype=vae_dtype))
        decoded = decoded.float().cpu()
        samples_per_frame = decoded.shape[-1] / max_t
        gt_wavs = []
        for i in range(n_vis):
            n_wav = max(1, round(frame_lens[i] * samples_per_frame))
            gt_wavs.append(decoded[i, 0, :n_wav].numpy())

        save_audio_samples(
            wavs=gt_wavs,
            sample_rate=trainer.vae.sample_rate,
            out_dir=gt_dir,
            prompts=prompts,
            save_mel=True,
        )
        return frame_lens

    gt_wavs = []
    sr = None
    for p in dataset.audio_paths[:n_vis]:
        wav_np, wav_sr = sf.read(p, dtype="float32")
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=-1)
        sr = wav_sr
        gt_wavs.append(wav_np)
    if gt_wavs and sr is not None:
        save_audio_samples(
            wavs=gt_wavs,
            sample_rate=sr,
            out_dir=gt_dir,
            prompts=prompts,
            save_mel=True,
        )
    return [cfg.get("sample_frames", 125)] * n_vis


def run_overfit_batch_experiment(args) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    cfg = OmegaConf.load(args.config)
    cfg.epochs = cfg.get("overfit_epochs", 2000)
    cfg.sample_interval = cfg.get("overfit_sample_interval", 250)
    cfg.save_interval = 0
    cfg.resume_from_checkpoint = None
    if args.opts:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(args.opts))

    if cfg.device == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to CPU.")
        cfg.device = "cpu"

    set_seed(cfg.seed)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    cfg.output_dir = f"results/checkpoints/overfit_{timestamp}"
    os.makedirs(cfg.output_dir, exist_ok=True)
    Logger.setup_logging(save_dir=cfg.output_dir, logging_name="overfit")

    dataset = AudioDataset(
        root_dir=cfg.data_dir,
        num_workers=cfg.num_workers,
        load_into_ram=cfg.load_into_ram,
        conditional=cfg.is_conditional,
        is_latents=cfg.is_latents,
        vae_scale=cfg.vae_scale,
        vae_shift=cfg.vae_shift,
        compute_normalization=cfg.compute_normalization,
        cfg_dropout_prob=cfg.cfg_dropout_prob,
        use_kana=cfg.use_kana,
        tiers_len=cfg.get("tiers_len", None),
    )

    cfg.vae_scale = float(dataset.vae_scale)
    cfg.vae_shift = float(dataset.vae_shift)

    indices = _select_one_batch_indices(dataset, cfg.batch_size, cfg.is_conditional)
    dataset.audio_paths = [dataset.audio_paths[i] for i in indices]
    dataset.transcripts = [dataset.transcripts[i] for i in indices]
    if cfg.load_into_ram:
        dataset.data_list = [dataset.data_list[i] for i in indices]
    if cfg.is_conditional:
        dataset._build_vocab_and_tiers()

    tiers = dataset.tiers_len if cfg.is_conditional else None
    collate_fn = make_audio_collate_fn(tier_boundaries=tiers, patch_size=cfg.patch_size)
    dataloader = DataLoader(
        dataset,
        batch_size=len(indices),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0 if cfg.load_into_ram else cfg.num_workers,
        pin_memory=True,
    )

    trainer = Trainer(
        config=cfg,
        dataset=dataset,
        prediction_target=cfg.prediction_target,
    )

    n_vis = min(MAX_OVERFIT_SAMPLES, len(indices))
    frame_lens = _save_ground_truth_audio(dataset, trainer, cfg, timestamp, n_vis)
    trainer.sample_configs = [
        {
            "prompt": dataset.transcripts[i] if cfg.is_conditional else "",
            "num_frames": int(frame_lens[i]),
            "cfg_scale": float(cfg.get("cfg_scale", 1.0)),
            "sample_steps": int(cfg.num_steps),
            "seed": int(cfg.seed) + i,
        }
        for i in range(n_vis)
    ]

    trainer.train(
        epochs=cfg.epochs,
        dataloader=dataloader,
        log_interval=cfg.log_interval,
        sample_interval=cfg.sample_interval,
        save_interval=cfg.save_interval,
        timestamp=timestamp,
        num_steps=cfg.num_steps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Overfit a single JSUT batch for pipeline verification."
    )
    parser.add_argument("--config", type=str, default="configs/toy_example.yaml")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    run_overfit_batch_experiment(parser.parse_args())
