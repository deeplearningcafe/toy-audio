import json
import logging
import os

from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn


def _load_sanitized_state_dict(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    skip_text_enc: bool = False,
    allow_missing_duration: bool = False,
) -> None:
    """Load state_dict into module with strict shape and key checks."""
    target_state = module.state_dict()
    target_map = {_normalize_param_key(k): k for k in target_state.keys()}
    sanitized = {}
    unexpected = []
    mismatches = []

    for k, v in state_dict.items():
        norm_k = _normalize_param_key(k)
        if skip_text_enc and norm_k.startswith("text_enc."):
            continue
        if norm_k not in target_map:
            unexpected.append(k)
            continue

        real_k = target_map[norm_k]
        target_p = target_state[real_k]
        if target_p.shape == v.shape:
            sanitized[real_k] = v
        else:
            mismatches.append(
                f"{real_k}: ckpt {tuple(v.shape)} vs model {tuple(target_p.shape)}"
            )

    if mismatches:
        raise RuntimeError(
            "Shape mismatch(es) loading checkpoint:\n  " + "\n  ".join(mismatches)
        )

    missing = [
        k
        for k in target_state.keys()
        if k not in sanitized
        and not (skip_text_enc and _normalize_param_key(k).startswith("text_enc."))
        and not (
            allow_missing_duration
            and _normalize_param_key(k).startswith("duration_predictor.")
        )
    ]
    if missing or unexpected:
        raise RuntimeError(
            "Error(s) in loading state_dict:\n"
            f"  Missing key(s): {missing}\n"
            f"  Unexpected key(s): {unexpected}"
        )

    strict = not (skip_text_enc or allow_missing_duration)
    module.load_state_dict(sanitized, strict=strict)


def _normalize_param_key(k: str) -> str:
    """Removes torch.compile wrappers and module prefixes for matching."""
    k = k.replace("_orig_mod.", "")
    if k.startswith("unet."):
        k = k[5:]
    return k


def checkpoint_has_duration_predictor(checkpoint_dir: str) -> bool:
    """Return True if model.safetensors contains duration_predictor keys."""
    model_path = os.path.join(checkpoint_dir, "model.safetensors")
    if not os.path.exists(model_path):
        return False
    with safe_open(model_path, framework="pt", device="cpu") as f:
        return any(
            _normalize_param_key(k).startswith("duration_predictor.") for k in f.keys()
        )


def save_checkpoint(
    output_dir: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler=None,
    ema=None,
    config: dict = None,
    vocab: dict = None,
    skip_text_enc: bool = False,
):
    """Save model, optimizer, scheduler, EMA, config.json, and vocab.json."""
    save_dir = os.path.join(output_dir, f"epoch_{epoch}")
    os.makedirs(save_dir, exist_ok=True)

    state_dict = model.state_dict()
    clean_state = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    if skip_text_enc:
        clean_state = {
            k: v for k, v in clean_state.items() if not k.startswith("text_enc.")
        }

    # Cast floating-point tensors to bfloat16 to halve checkpoint size
    clean_state = {
        k: v.to(torch.bfloat16) if v.is_floating_point() else v
        for k, v in clean_state.items()
    }
    save_file(clean_state, os.path.join(save_dir, "model.safetensors"))

    if ema is not None and ema.use_ema and ema.ema_model is not None:
        ema_state = ema.ema_model.state_dict()
        clean_ema = {k.replace("_orig_mod.", ""): v for k, v in ema_state.items()}
        if skip_text_enc:
            clean_ema = {
                k: v for k, v in clean_ema.items() if not k.startswith("text_enc.")
            }
        clean_ema = {
            k: v.to(torch.bfloat16) if v.is_floating_point() else v
            for k, v in clean_ema.items()
        }
        save_file(clean_ema, os.path.join(save_dir, "ema_model.safetensors"))

    opt_path = os.path.join(save_dir, "optimizer.pt")
    if isinstance(optimizer, dict):
        opt_state = {k: opt.state_dict() for k, opt in optimizer.items()}
        torch.save(opt_state, opt_path)
    else:
        torch.save(optimizer.state_dict(), opt_path)

    if scheduler is not None:
        sched_path = os.path.join(save_dir, "scheduler.pt")
        torch.save(scheduler.state_dict(), sched_path)

    if config is not None:
        cfg_dict = (
            OmegaConf.to_container(config, resolve=True)
            if OmegaConf.is_config(config)
            else dict(config)
        )
        hf_config = {
            "_class_name": cfg_dict.get("model_type", "dual_stream"),
            "model_type": cfg_dict.get("model_type", "dual_stream"),
            "in_channels": cfg_dict.get("in_channels", 32),
            "out_channels": cfg_dict.get("out_channels", 32),
            "patch_size": cfg_dict.get("patch_size", 1),
            "hidden_dim": cfg_dict.get("hidden_dim", 768),
            "depth": cfg_dict.get("depth", 16),
            "num_heads": cfg_dict.get("num_heads", 12),
            "cross_attention_dim": cfg_dict.get("cross_attention_dim", 256),
            "is_conditional": cfg_dict.get("is_conditional", False),
            "use_duration_predictor": cfg_dict.get("use_duration_predictor", False),
            "is_latents": cfg_dict.get("is_latents", True),
            "vae_pretrained": cfg_dict.get(
                "vae_pretrained", "Aratako/Semantic-DACVAE-Japanese-32dim"
            ),
            "vae_scale": cfg_dict.get("vae_scale", 1.0),
            "vae_shift": cfg_dict.get("vae_shift", 0.0),
            "latent_fps": cfg_dict.get("latent_fps", 25),
            "use_kana": cfg_dict.get("use_kana", True),
            "schedule_type": cfg_dict.get("schedule_type", "linear"),
            "prediction_target": cfg_dict.get("prediction_target", "v"),
            "loss_target": cfg_dict.get("loss_target", "v"),
            "tiers_len": cfg_dict.get("tiers_len", None),
            "max_seq_len": cfg_dict.get("max_seq_len", 128),
        }
        for k, v in cfg_dict.items():
            if k not in hf_config:
                if isinstance(v, tuple):
                    hf_config[k] = list(v)
                elif isinstance(v, (int, float, str, bool, list, dict)):
                    hf_config[k] = v

        config_path = os.path.join(save_dir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(hf_config, f, indent=2)

    if vocab is None and config is not None:
        vocab = config.get("vocab", None)
    if vocab is not None:
        vocab_dict = (
            OmegaConf.to_container(vocab, resolve=True)
            if OmegaConf.is_config(vocab)
            else vocab
        )
        vocab_path = os.path.join(save_dir, "vocab.json")
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab_dict, f, indent=2, ensure_ascii=False)
    logging.info(f"Checkpoint saved successfully at {save_dir}")


def load_checkpoint_config(checkpoint_dir: str) -> dict:
    """Loads config.json from checkpoint directory if present."""
    config_path = os.path.join(checkpoint_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_checkpoint_vocab(checkpoint_dir: str) -> dict:
    """Loads vocab.json from checkpoint directory if present."""
    vocab_path = os.path.join(checkpoint_dir, "vocab.json")
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_from_checkpoint(
    checkpoint_dir: str,
    model: nn.Module = None,
    optimizer=None,
    scheduler=None,
    ema=None,
    skip_text_enc: bool = False,
    allow_missing_duration: bool = False,
) -> tuple[int, dict, dict]:
    """Load model, optimizer, scheduler, EMA, and metadata from checkpoint."""
    logging.info(f"Loading checkpoint from {checkpoint_dir}")
    if model is not None:
        model_path = os.path.join(checkpoint_dir, "model.safetensors")
        if os.path.exists(model_path):
            state_dict = load_file(model_path)
            _load_sanitized_state_dict(
                model,
                state_dict,
                skip_text_enc=skip_text_enc,
                allow_missing_duration=allow_missing_duration,
            )

    if ema is not None and getattr(ema, "use_ema", False):
        ema_path = os.path.join(checkpoint_dir, "ema_model.safetensors")
        if os.path.exists(ema_path):
            if ema.ema_model is None and model is not None:
                ema.initialize(model)
            if ema.ema_model is not None:
                ema_dict = load_file(ema_path)
                _load_sanitized_state_dict(
                    ema.ema_model,
                    ema_dict,
                    skip_text_enc=skip_text_enc,
                    allow_missing_duration=allow_missing_duration,
                )

    if optimizer is not None:
        opt_path = os.path.join(checkpoint_dir, "optimizer.pt")
        if os.path.exists(opt_path):
            opt_state = torch.load(opt_path, map_location="cpu")
            if isinstance(optimizer, dict) and isinstance(opt_state, dict):
                for k, opt in optimizer.items():
                    if k in opt_state:
                        opt.load_state_dict(opt_state[k])
            else:
                optimizer.load_state_dict(opt_state)

    if scheduler is not None:
        sched_path = os.path.join(checkpoint_dir, "scheduler.pt")
        if os.path.exists(sched_path):
            sched_state = torch.load(sched_path, map_location="cpu")
            scheduler.load_state_dict(sched_state)

    start_epoch = 0
    base_name = os.path.basename(os.path.normpath(checkpoint_dir))
    if base_name.startswith("epoch_"):
        try:
            start_epoch = int(base_name.split("_")[1])
        except ValueError:
            pass

    ckpt_config = load_checkpoint_config(checkpoint_dir)
    ckpt_vocab = load_checkpoint_vocab(checkpoint_dir)

    logging.info(f"Resumed training from epoch {start_epoch}")
    return start_epoch, ckpt_config, ckpt_vocab
