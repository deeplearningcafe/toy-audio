from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path

from dacvae import DACVAE
from huggingface_hub import hf_hub_download
import omegaconf
import torch
import torch.nn as nn

from toy_audio.data.tokenizer import KanaTokenizer
from toy_audio.losses import (
    GeneralDiffusionLoss,
    deep_supervision_weights,
    DurationLoss,
)
from toy_audio.models.aux_models import KanaTextEncoder
from toy_audio.models.dual_stream import DualStreamDiT
from toy_audio.models.layers import TokenSumDurationPredictor
from toy_audio.models.zipformer import ZipformerTTS
from toy_audio.paths.scheduler import LinearSchedule
from toy_audio.utils.checkpointing import load_checkpoint_vocab


def get_duration_predictor(config, device):
    """Build optional TokenSumDurationPredictor for variable-length TTS."""
    if not config.get("use_duration_predictor", False):
        return None
    if not config.get("is_conditional", False):
        raise ValueError("Duration predictor requires is_conditional=True")

    text_dim = config.get("cross_attention_dim") or 256
    predictor = TokenSumDurationPredictor(
        text_dim=text_dim,
        hidden_dim=config.get("duration_hidden_dim", 256),
        num_layers=config.get("duration_layers", 3),
        kernel_size=config.get("duration_kernel_size", 5),
    ).to(device)
    n_params = sum(p.numel() for p in predictor.parameters() if p.requires_grad)
    logging.info(f"DurationPredictor params: {n_params / 1e6:.2f} M")
    return predictor


def get_model(config, device):
    text_enc = None
    cross_attention_dim = config.get("cross_attention_dim", None)
    patch_size = config.get("patch_size", 1)

    if config.get("is_conditional", False):
        vocab = config.get("vocab", {"<pad>": 0, "<unk>": 1, "<eos>": 2})
        if isinstance(vocab, (str, Path)) and os.path.exists(vocab):
            with open(vocab, "r", encoding="utf-8") as f:
                vocab = json.load(f)
        elif isinstance(vocab, Mapping):
            # Handles both dict and OmegaConf DictConfig
            vocab = dict(vocab)
        elif config.get("resume_from_checkpoint"):
            ckpt_vocab = load_checkpoint_vocab(config["resume_from_checkpoint"])
            if ckpt_vocab:
                vocab = ckpt_vocab

        max_seq_len = config.get("max_seq_len", 128)
        if cross_attention_dim is None:
            cross_attention_dim = 256
        tokenizer = KanaTokenizer(vocab=vocab)
        text_enc = KanaTextEncoder(
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            embed_dim=cross_attention_dim,
            use_pos=config.get("use_pos", True),
        ).to(device)

    model_type = config.get("model_type", "dual_stream")
    data_channels = config.get("in_channels", 32)
    use_infilling = config.get("use_infilling", False)
    in_channels = data_channels * 2 if use_infilling else data_channels
    text_dim = cross_attention_dim or 256

    if model_type == "dual_stream":
        dit = DualStreamDiT(
            in_channels=in_channels,
            out_channels=data_channels,
            patch_size=patch_size,
            hidden_size=config["hidden_dim"],
            depth=config["depth"],
            num_heads=config.get("num_heads", 12),
            mlp_ratio=config.get("mlp_ratio", 4.0),
            text_embed_dim=cross_attention_dim or 256,
            use_checkpointing=config.get("use_gradient_checkpointing", False),
            eps=config.get("eps", 1e-5),
            norm_type=config.get("norm_type", "layer_norm"),
            activation_func=config.get("activation_func", "geglu"),
            skip_checkpointing_layers=config.get("skip_checkpointing_layers", 0),
            num_loops=config.get("num_loops", 1),
            loop_split=config.get("loop_split", None),
            use_xsa=config.get("use_xsa", None),
            checkpoint_attn=config.get("checkpoint_attn", None),
            half_rope=config.get("half_rope", True),
        ).to(device)
    elif model_type == "zipformer":
        fm_dim = config.get("hidden_dim", 512)
        ffn_dim = config.get(
            "fm_decoder_ffn_dim",
            int(fm_dim * config.get("mlp_ratio", 3.0)),
        )
        dit = ZipformerTTS(
            in_channels=in_channels,
            out_channels=data_channels,
            text_embed_dim=text_dim,
            text_encoder_dim=config.get("text_encoder_dim", 192),
            text_encoder_layers=config.get("text_encoder_layers", 4),
            text_encoder_ffn_dim=config.get("text_encoder_ffn_dim", 512),
            text_encoder_heads=config.get("text_encoder_heads", 4),
            text_encoder_kernel=config.get("text_encoder_kernel", 9),
            text_cond_dim=config.get("text_cond_dim", 128),
            fm_decoder_dim=fm_dim,
            fm_decoder_downsampling=tuple(config.get("fm_decoder_downsampling", (1,))),
            fm_decoder_layers=tuple(config.get("fm_decoder_layers", (12,))),
            fm_decoder_kernels=tuple(config.get("fm_decoder_kernels", (15,))),
            fm_decoder_ffn_dim=ffn_dim,
            fm_decoder_heads=config.get("num_heads", 8),
            query_head_dim=config.get("query_head_dim", 32),
            value_head_dim=config.get("value_head_dim", 32),
            pos_head_dim=config.get("pos_head_dim", 4),
            pos_dim=config.get("pos_dim", 48),
            time_embed_dim=config.get("time_embed_dim", 192),
            dropout=config.get("dropout", 0.0),
            is_conditional=config.get("is_conditional", False),
        ).to(device)
    else:
        raise ValueError(f"Unsupported audio model_type: {model_type}")

    duration_predictor = get_duration_predictor(config, device)
    model = (
        nn.ModuleDict({"unet": dit, "text_enc": text_enc})
        if text_enc is not None
        else dit
    )
    if duration_predictor is not None:
        model["duration_predictor"] = duration_predictor

    if config.get("train_duration_only", False):
        if duration_predictor is None:
            raise ValueError("train_duration_only requires use_duration_predictor=True")
        dit.requires_grad_(False)
        text_enc.requires_grad_(False)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Trainable parameters in model: {num_params / 1e6:.2f} M")
    return model


def get_schedule_loss(config, model, prediction_target, device):
    schedule_type = config.get("schedule_type", "linear")
    if schedule_type != "linear":
        raise ValueError(f"Unsupported schedule_type: {schedule_type}")
    schedule = LinearSchedule(device=device)

    if config.get("train_duration_only", False):
        loss_fn = DurationLoss(delta=config.get("duration_huber_delta", 0.1))
        return schedule, loss_fn, model

    base_model = (
        model["unet"]
        if isinstance(model, (dict, nn.ModuleDict)) and "unet" in model
        else model
    )
    num_loops = getattr(base_model, "num_loops", 1)
    use_deep_sup = config.get("deep_supervision", num_loops > 1)
    exit_weights = None
    if num_loops > 1 and use_deep_sup:
        weighting = config.get("deep_supervision_weighting", "final_plus_mean")
        exit_weights = deep_supervision_weights(num_loops, weighting)

    loss_fn = GeneralDiffusionLoss(
        schedule=schedule,
        prediction_target=prediction_target,
        loss_target=config.get("loss_target", prediction_target),
        timestep_sampling=config.get("timestep_fn", "logit-normal"),
        weight_fn_name=config.get("weight_fn_name", None),
        input_perturbation=config.get("input_perturbation", 0.0),
        use_ot=config.get("use_ot", False),
        train_shift=config.get("train_shift", 1.0),
        is_conditional=config.get("is_conditional", False),
        use_cfm=config.get("use_cfm", False),
        noise_scale=config.get("noise_scale", 1.0),
        exit_weights=exit_weights,
        use_infilling=config.get("use_infilling", False),
        infilling_mask_range=tuple(config.get("infilling_mask_range", (0.7, 1.0))),
        infilling_uncond_prob=config.get("infilling_uncond_prob", 0.2),
    )
    return schedule, loss_fn, model


def create_optimizer_param_groups(
    model,
    lr,
    weight_decay,
):
    param_groups = []
    no_decay_keywords = ["bias", "norm"]
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("_orig_mod."):
            name = name[len("_orig_mod.") :]

        if any(k in name for k in no_decay_keywords):
            no_decay.append(param)
        else:
            decay.append(param)
    param_groups.append(
        {
            "params": decay,
            "lr": lr,
            "weight_decay": weight_decay,
            "name": "decay",
        }
    )
    param_groups.append(
        {
            "params": no_decay,
            "lr": lr,
            "weight_decay": 0.0,
            "name": "no_decay",
        }
    )
    return param_groups


def create_optim_scheduler(
    model,
    len_train_loader: int,
    conf: omegaconf.DictConfig,
    start_epoch: int = 0,
    skip_warmup: bool = False,
):
    param_groups = create_optimizer_param_groups(
        model, conf["lr"], conf.get("wd", 0.01)
    )
    if conf.get("use_bitsandbytes", False):
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            param_groups,
            lr=conf["lr"],
            betas=(0.9, 0.98),
        )
    else:
        use_fused = torch.cuda.is_available() and "cuda" in str(
            conf.get("device", "cuda")
        )
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=conf["lr"],
            betas=(0.9, 0.98),
            fused=use_fused,
        )

    total_steps = (conf["epochs"] - start_epoch) * len_train_loader
    warmup_steps = int(conf.get("warmup", 0.02) * total_steps)
    warmup_steps = 0 if skip_warmup else warmup_steps
    warmup_steps = min(warmup_steps, total_steps - 1) if total_steps > 0 else 0

    if warmup_steps > 0:
        scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.001,
            end_factor=1.0,
            total_iters=max(1, warmup_steps),
        )

    if conf.get("use_cos_scheduler", False):
        cosine_steps = max(1, total_steps - warmup_steps)
        eta_min = conf["lr"] * conf.get("final_lr_frac", 0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_steps, eta_min=eta_min
        )
    else:
        constant_steps = max(1, total_steps - warmup_steps)
        scheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=constant_steps
        )

    if warmup_steps > 0:
        seq = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [scheduler_warmup, scheduler], milestones=[warmup_steps]
        )
        return optimizer, seq

    return optimizer, scheduler


def get_vae(config, device, dtype=torch.bfloat16):
    """Load pretrained DACVAE for decoding generated audio latents."""
    if not config.get("is_latents", False):
        return None

    repo_id = config.get("vae_pretrained", "Aratako/Semantic-DACVAE-Japanese-32dim")
    logging.info(f"Loading DACVAE: {repo_id} for latent decoding...")
    weights_path = hf_hub_download(repo_id=repo_id, filename="weights.pth")
    vae = DACVAE.load(weights_path).eval().to(device=device, dtype=dtype)
    vae.decoder.alpha = 0.0
    vae.decoder.watermark = lambda x, message=None, d=vae.decoder: (
        d.wm_model.encoder_block.forward_no_conv(x)
    )
    vae.requires_grad_(False)
    return vae


def gpu_setup(device: str = "cuda"):
    autocast_dtype = torch.float32
    if device == "cuda":
        print(f"CUDA version: {torch.version.cuda}")
        capability = torch.cuda.get_device_capability()
        autocast_dtype = torch.bfloat16
        if capability[0] < 8:
            print(
                f"Warning: bfloat16 specified but GPU capability "
                f"({capability[0]}.{capability[1]}) may not fully support it. "
                f"Consider float16 or float32."
            )
            autocast_dtype = torch.float32

        if capability[0] >= 7 and capability[0] < 8:
            autocast_dtype = torch.float16
            torch.set_float32_matmul_precision("high")
            print("Using high precision for float32 matmul (tensor cores).")
        elif capability[0] >= 8:
            torch.set_float32_matmul_precision("medium")
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            print("Using half precision for float32 matmul (tensor cores).")
        else:
            print(
                "Tensor cores for float32 matmul not optimally supported or GPU is older."
            )
    elif device == "xpu":
        print(f"Using xpu device with torch version {torch.__version__}")
        autocast_dtype = torch.bfloat16
    return autocast_dtype
