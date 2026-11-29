import argparse
import logging
import random
from datetime import datetime

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from toy_audio.data.audio import (
    AudioDataset,
    TieredBatchSampler,
    make_audio_collate_fn,
)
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

    cfg = OmegaConf.load(args.config)

    set_seed(cfg.seed)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    cfg.output_dir = cfg.get("output_dir", f"results/checkpoints/{timestamp}")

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
    )


if __name__ == "__main__":
    main()
