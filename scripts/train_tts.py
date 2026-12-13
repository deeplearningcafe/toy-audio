import os
import argparse
import logging
import random
from datetime import datetime

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from toy_audio.utils.logging_utils import Logger
from toy_audio.data.audio import (
    AudioDataset,
    TieredBatchSampler,
    make_audio_collate_fn,
)
from toy_audio.data.tokenizer import KanaTokenizer
from toy_audio.trainer import Trainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D Flow-Matching TTS on JSUT.")
    parser.add_argument("--config", type=str, default=None)
    args, unknown = parser.parse_known_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    base_cfg = OmegaConf.load(args.config)
    cli_cfg = OmegaConf.from_cli(unknown)
    cfg = OmegaConf.merge(base_cfg, cli_cfg)

    set_seed(cfg.seed)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    cfg.output_dir = cfg.get("output_dir", f"results/checkpoints/{timestamp}")
    os.makedirs(cfg.output_dir, exist_ok=True)
    Logger.setup_logging(save_dir=cfg.output_dir, logging_name="train")

    cfg_dropout = 0.0 if cfg.get("train_duration_only", False) else cfg.cfg_dropout_prob

    val_ratio = float(cfg.get("val_ratio", 0.0) or 0.0)
    val_size = cfg.get("val_size", None)
    split_seed = int(cfg.get("split_seed", cfg.seed))
    has_val = val_ratio > 0.0 or (val_size is not None and val_size > 0)

    dataset = AudioDataset(
        root_dir=cfg.data_dir,
        num_workers=cfg.num_workers,
        load_into_ram=cfg.load_into_ram,
        conditional=cfg.is_conditional,
        is_latents=cfg.is_latents,
        vae_scale=cfg.vae_scale,
        vae_shift=cfg.vae_shift,
        compute_normalization=cfg.compute_normalization,
        cfg_dropout_prob=cfg_dropout,
        use_kana=cfg.use_kana,
        tiers_len=cfg.get("tiers_len", None),
        split="train" if has_val else "all",
        val_ratio=val_ratio,
        val_size=val_size,
        split_seed=split_seed,
    )

    # Persist empirical normalization stats for decoding during sampling
    cfg.vae_scale = float(dataset.vae_scale)
    cfg.vae_shift = float(dataset.vae_shift)

    tiers = dataset.tiers_len if cfg.is_conditional else None
    collate_fn = make_audio_collate_fn(
        tier_boundaries=tiers,
        patch_size=cfg.patch_size,
    )

    if cfg.is_conditional:
        sampler = TieredBatchSampler(
            dataset.tiers,
            batch_size=cfg.batch_size,
            drop_last=False,
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=0 if cfg.load_into_ram else cfg.num_workers,
            pin_memory=True,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0 if cfg.load_into_ram else cfg.num_workers,
            pin_memory=True,
        )

    val_dataloader = None
    if has_val:
        val_tok = KanaTokenizer(vocab=dataset.vocab) if cfg.is_conditional else None
        val_dataset = AudioDataset(
            root_dir=cfg.data_dir,
            num_workers=cfg.num_workers,
            load_into_ram=cfg.load_into_ram,
            conditional=cfg.is_conditional,
            is_latents=cfg.is_latents,
            vae_scale=dataset.vae_scale,
            vae_shift=dataset.vae_shift,
            compute_normalization=False,
            cfg_dropout_prob=0.0,
            use_kana=cfg.use_kana,
            tiers_len=dataset.tiers_len,
            tokenizer=val_tok,
            split="val",
            val_ratio=val_ratio,
            val_size=val_size,
            split_seed=split_seed,
            max_seq_len=getattr(dataset, "max_seq_len", None),
        )
        num_workers = 0 if cfg.load_into_ram else cfg.num_workers
        if cfg.is_conditional:
            val_sampler = TieredBatchSampler(
                val_dataset.tiers,
                batch_size=cfg.batch_size,
                drop_last=False,
            )
            val_dataloader = DataLoader(
                val_dataset,
                batch_sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
            )
        else:
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=cfg.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
            )

    trainer = Trainer(
        config=cfg,
        dataset=dataset,
        prediction_target=cfg.prediction_target,
    )
    trainer.train(
        epochs=cfg.epochs,
        dataloader=dataloader,
        log_interval=cfg.log_interval,
        sample_interval=cfg.sample_interval,
        save_interval=cfg.save_interval,
        timestamp=timestamp,
        num_steps=cfg.num_steps,
        val_dataloader=val_dataloader,
        val_interval=cfg.get("val_interval", cfg.log_interval),
    )


if __name__ == "__main__":
    main()
