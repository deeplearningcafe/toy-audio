import argparse
from datetime import datetime
import logging
import os
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pyopenjtalk
import torch
import torch.multiprocessing as mp

from toy_audio.data.audio import AudioDataset
from toy_audio.trainer import Trainer
from toy_audio.utils.evaluation_utils import evaluate_model
from toy_audio.utils.logging_utils import Logger


def _load_jsut_transcripts(data_dir: str) -> dict[str, str]:
    """Load utt_id -> raw transcript from JSUT transcript_utf8.txt files."""
    transcripts: dict[str, str] = {}
    for txt_path in Path(data_dir).rglob("transcript_utf8.txt"):
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if ":" in line:
                    utt_id, text = line.split(":", 1)
                    transcripts[utt_id] = text
    if not transcripts:
        raise RuntimeError(f"No transcript_utf8.txt found in {data_dir}")
    return transcripts


def _build_eval_items(
    dataset: AudioDataset,
    num_samples: int,
    seed: int,
    is_conditional: bool,
    is_latents: bool,
) -> list[dict]:
    """Select deterministic subset sorted by length for batched eval."""
    n_eval = min(num_samples, len(dataset))
    if n_eval < num_samples:
        logging.warning(
            f"Requested {num_samples} eval samples, "
            f"but dataset only has {len(dataset)}. Clamping to {n_eval}."
        )

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=n_eval, replace=False)
    transcripts = _load_jsut_transcripts(dataset.root_dirs[0]) if is_conditional else {}

    items = []
    for idx in indices:
        audio_path = dataset.audio_paths[int(idx)]
        utt_id = audio_path.stem
        item = dataset[int(idx)]
        lat = item[0] if is_conditional else item
        entry = {
            "utt_id": utt_id,
            "num_frames": int(lat.shape[-1]),
        }
        if is_latents:
            entry["latent"] = lat.detach().cpu()
        if is_conditional:
            prompt = transcripts[utt_id]
            entry["prompt"] = prompt
            entry["ref_kana"] = pyopenjtalk.g2p(prompt, kana=True)
        items.append(entry)

    # Sort by frame length so batches share minimal padding
    items.sort(key=lambda x: x["num_frames"])
    return items


def run_evaluation(args):
    base_conf = OmegaConf.load(args.config)
    cli_conf = OmegaConf.from_cli(args.opts)
    cfg = OmegaConf.merge(base_conf, cli_conf)
    config = OmegaConf.to_container(cfg, resolve=True)

    device = config.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        logging.info("CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"

    config["device"] = device
    config["resume_from_checkpoint"] = args.checkpoint_dir
    config["use_scheduler"] = False
    config["cfg_dropout_prob"] = 0.0
    config["train_duration_only"] = False
    config["compile_model"] = args.compile

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_ckpt = os.path.normpath(args.checkpoint_dir)
    epoch_name = os.path.basename(base_ckpt)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_dir = (
        f"results/eval/{config['prediction_target']}_"
        f"{config['schedule_type']}_{epoch_name}_{timestamp}"
    )
    os.makedirs(save_dir, exist_ok=True)
    Logger.setup_logging(save_dir=save_dir, logging_name="evaluation")

    is_cond = config.get("is_conditional", False)
    is_latents = config.get("is_latents", True)
    val_ratio = float(config.get("val_ratio", 0.0) or 0.0)
    val_size = config.get("val_size", None)
    split_seed = int(config.get("split_seed", seed))
    has_val = val_ratio > 0.0 or (val_size is not None and val_size > 0)
    split = args.split or ("val" if has_val else "all")

    dataset = AudioDataset(
        root_dir=config["data_dir"],
        num_workers=config.get("num_workers", 4),
        load_into_ram=False,
        conditional=is_cond,
        is_latents=is_latents,
        vae_scale=config.get("vae_scale", 1.0),
        vae_shift=config.get("vae_shift", 0.0),
        compute_normalization=config.get("compute_normalization", False),
        cfg_dropout_prob=0.0,
        use_kana=config.get("use_kana", True),
        tiers_len=config.get("tiers_len", None),
        split=split,
        val_ratio=val_ratio,
        val_size=val_size,
        split_seed=split_seed,
    )

    config["vae_scale"] = float(dataset.vae_scale)
    config["vae_shift"] = float(dataset.vae_shift)
    if is_latents:
        sample0 = dataset[0][0] if is_cond else dataset[0]
        config["in_channels"] = int(sample0.shape[0])

    eval_items = _build_eval_items(
        dataset=dataset,
        num_samples=args.num_samples,
        seed=seed,
        is_conditional=is_cond,
        is_latents=is_latents,
    )

    ref_cache = args.ref_cache_path
    if ref_cache is None:
        ds_name = Path(config["data_dir"]).name
        ref_cache = (
            f"results/eval_cache/{ds_name}_{split}_n{len(eval_items)}"
            f"_s{seed}_{args.acoustic_metric}.json"
        )

    trainer = Trainer(
        config=config,
        dataset=dataset,
        prediction_target=config.get("prediction_target", "v"),
    )

    evaluate_model(
        trainer=trainer,
        pred_target=trainer.prediction_target,
        save_dir=save_dir,
        prefix=epoch_name,
        eval_items=eval_items,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        vae_batch_size=args.vae_batch_size,
        asr_batch_size=args.asr_batch_size,
        mos_batch_size=args.mos_batch_size,
        asr_model_id=args.asr_model_id,
        acoustic_metric=args.acoustic_metric,
        ref_cache_path=ref_cache,
        use_pred_duration=args.use_pred_duration,
    )


if __name__ == "__main__":
    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(
        description="Evaluate TTS checkpoint with Kana-CER and UTMOSv2."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=30)
    parser.add_argument("--vae_batch_size", type=int, default=8)
    parser.add_argument("--asr_batch_size", type=int, default=16)
    parser.add_argument("--mos_batch_size", type=int, default=16)
    parser.add_argument(
        "--asr_model_id",
        type=str,
        default="sbintuitions/kana-whisper",
    )
    parser.add_argument(
        "--acoustic_metric",
        type=str,
        choices=["utmosv2", "dnsmos", "both"],
        default="utmosv2",
    )
    parser.add_argument("--ref_cache_path", type=str, default=None)
    parser.add_argument(
        "--split",
        type=str,
        choices=["all", "train", "val"],
        default=None,
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--use_pred_duration",
        action="store_true",
        help="Use DurationPredictor instead of oracle lengths.",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER)

    run_evaluation(parser.parse_args())
