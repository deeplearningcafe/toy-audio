import argparse
import gc
import logging
import os
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from toy_audio.data.audio import (
    AudioDataset,
    TieredBatchSampler,
    make_audio_collate_fn,
)
from toy_audio.paths.sampling import generate_samples
from toy_audio.utils.flops import (
    FlopTracker,
    get_flop_estimator,
    unwrap_model,
)
from toy_audio.utils.profiling_utils import (
    annotate,
    annotate_model,
    flush,
    trace_handler,
)
from toy_audio.utils.trainer_utils import (
    create_optim_scheduler,
    get_model,
    get_schedule_loss,
    gpu_setup,
)

try:
    from toy_audio.utils.act_grad_checkpointing import (
        patch_compiled_autograd,
        patch_torch_compile,
    )
except Exception as e:
    print(f"Can't use unsloth gradient checkpoint {e}")


def _unwrap_unet(model):
    base = (
        model["unet"]
        if isinstance(model, (dict, torch.nn.ModuleDict)) and "unet" in model
        else model
    )
    return getattr(base, "_orig_mod", base)


def _unwrap_eager(model, loss_fn=None):
    """Returns uncompiled module view plus a restore callback."""
    saved = []
    if isinstance(model, torch.nn.ModuleDict):
        eager = torch.nn.ModuleDict(
            {k: getattr(v, "_orig_mod", v) for k, v in model.items()}
        )
        if "text_enc" in eager and hasattr(eager["text_enc"], "model"):
            enc_m = eager["text_enc"].model
            if hasattr(enc_m, "_orig_mod"):
                saved.append((eager["text_enc"], "model", enc_m))
                eager["text_enc"].model = enc_m._orig_mod
    else:
        eager = getattr(model, "_orig_mod", model)

    if loss_fn is not None and hasattr(loss_fn, "_compiled_loss_step"):
        step_fn = loss_fn._compiled_loss_step
        if hasattr(step_fn, "_orig_mod"):
            saved.append((loss_fn, "_compiled_loss_step", step_fn))
            loss_fn._compiled_loss_step = step_fn._orig_mod

    def restore():
        for obj, attr, val in saved:
            setattr(obj, attr, val)

    return eager, restore


def _prepare_batch(batch, device, mark_dynamic=False):
    if len(batch) == 4:
        x, audio_mask, prompt_tokens, prompt_mask = batch
        prompt_tokens = prompt_tokens.to(device, non_blocking=True)
        prompt_mask = prompt_mask.to(device, non_blocking=True)
        if mark_dynamic:
            torch._dynamo.maybe_mark_dynamic(prompt_tokens, 1)
            torch._dynamo.maybe_mark_dynamic(prompt_mask, 1)
        prompt = (prompt_tokens, prompt_mask)
    else:
        x, audio_mask = batch
        prompt = None

    x = x.to(device, non_blocking=True).float()
    audio_mask = audio_mask.to(device, non_blocking=True)
    if mark_dynamic:
        torch._dynamo.maybe_mark_dynamic(x, 2)
        torch._dynamo.maybe_mark_dynamic(audio_mask, 1)
    return x, audio_mask, prompt


def _build_sample_inputs(model, config, data_shape, device, autocast_dtype):
    bsz = config.get("batch_size", 1)
    is_cond = config.get("is_conditional", False)
    cfg_scale = config.get("cfg_scale", 1.0)
    embeddings, attention_mask = None, None
    if is_cond:
        prompts = [""] * bsz
        if cfg_scale > 1.0:
            prompts = prompts + prompts
        with torch.no_grad():
            with torch.autocast(device_type=device, dtype=autocast_dtype):
                embeddings, attention_mask = model["text_enc"](prompts)

    audio_mask = torch.ones((bsz, data_shape[1]), dtype=torch.bool, device=device)
    sample_kw = {
        "cfg_scale": cfg_scale,
        "shift": config.get("sample_shift", 1.0),
        "noise_scale": config.get("noise_scale", 1.0),
        "cfg_interval": config.get("cfg_interval", [0.5, 1.0]),
        "num_loops": config.get("inference_num_loops", None),
        "audio_mask": audio_mask,
    }
    return is_cond, embeddings, attention_mask, sample_kw


def run_profiling(args):
    base_conf = OmegaConf.load(args.config)
    cli_conf = OmegaConf.from_cli(args.opts)
    cfg = OmegaConf.merge(base_conf, cli_conf)
    config = OmegaConf.to_container(cfg, resolve=True)

    device = config.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    config["device"] = device

    torch.manual_seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))
    autocast_dtype = gpu_setup(device)

    is_cond = config.get("is_conditional", False)
    dataset = AudioDataset(
        root_dir=config["data_dir"],
        load_into_ram=args.load_into_ram,
        num_workers=config.get("num_workers", 4),
        conditional=is_cond,
        is_latents=config.get("is_latents", True),
        vae_scale=config.get("vae_scale", 1.0),
        vae_shift=config.get("vae_shift", 0.0),
        compute_normalization=config.get("compute_normalization", False),
        cfg_dropout_prob=config.get("cfg_dropout_prob", 0.0),
        use_kana=config.get("use_kana", True),
        tiers_len=config.get("tiers_len", None),
    )

    if config.get("is_latents", True):
        sample0 = dataset[0][0] if is_cond else dataset[0]
        config["in_channels"] = int(sample0.shape[0])

    tiers = dataset.tiers_len if is_cond else None
    collate_fn = make_audio_collate_fn(
        tier_boundaries=tiers,
        patch_size=config.get("patch_size", 1),
    )
    num_workers = 0 if args.load_into_ram else config.get("num_workers", 4)
    if is_cond and hasattr(dataset, "tiers"):
        sampler = TieredBatchSampler(
            dataset.tiers, config["batch_size"], drop_last=True
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=True,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            collate_fn=collate_fn,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            shuffle=True,
            pin_memory=True,
        )

    if is_cond and hasattr(dataset, "vocab"):
        config["vocab"] = dataset.vocab
        if hasattr(dataset, "tiers_len"):
            config["tiers_len"] = dataset.tiers_len
        if hasattr(dataset, "max_seq_len"):
            config["max_seq_len"] = dataset.max_seq_len
        if config.get("cross_attention_dim") is None:
            config["cross_attention_dim"] = 256

    model = get_model(config, device)
    prediction_target = config.get("prediction_target", "v")
    schedule, loss_fn, model = get_schedule_loss(
        config, model, prediction_target, device
    )
    optimizer, _ = create_optim_scheduler(model, len(dataloader), config)

    if args.profile_type == "trace" and not args.compile:
        annotate_model(model)
        func = getattr(loss_fn.forward, "__func__", loss_fn.forward)
        loss_fn.forward = annotate(func, "loss_forward").__get__(loss_fn, type(loss_fn))

    if args.compile:
        print("Compiling model with torch.compile for profiling...")
        patch_torch_compile()
        patch_compiled_autograd()
        if hasattr(loss_fn, "_compiled_loss_step"):
            loss_fn._compiled_loss_step = torch.compile(loss_fn._compiled_loss_step)
        if isinstance(model, torch.nn.ModuleDict) and "unet" in model:
            model["unet"] = torch.compile(model["unet"])
        else:
            model = torch.compile(model)

    peak_tflops = (
        args.gpu_peak_tflops
        if args.gpu_peak_tflops is not None
        else config.get("gpu_peak_tflops", 165.2)
    )
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "train":
        if args.profile_type == "trace":
            profile_train_trace(
                model,
                loss_fn,
                optimizer,
                dataloader,
                device,
                args.output_dir,
                autocast_dtype,
                args,
            )
        else:
            profile_train_memory_flops(
                model,
                loss_fn,
                optimizer,
                dataloader,
                config,
                device,
                autocast_dtype,
                args,
                peak_tflops=peak_tflops,
            )
    else:
        base_m = unwrap_model(model)
        in_ch = getattr(base_m, "in_channels", config.get("in_channels", 32))
        patch = getattr(base_m, "patch_size", config.get("patch_size", 1))
        fps = config.get("latent_fps", 25)
        frames = config.get("sample_frames", 5 * fps)
        frames = ((frames + patch - 1) // patch) * patch
        data_shape = (in_ch, frames)

        if args.profile_type == "trace":
            profile_sample_trace(
                model,
                schedule,
                config,
                data_shape,
                device,
                args.output_dir,
                autocast_dtype,
                args,
            )
        else:
            profile_sample_memory_flops(
                model,
                schedule,
                config,
                data_shape,
                device,
                autocast_dtype,
                args,
                peak_tflops=peak_tflops,
            )


def profile_train_trace(
    model,
    loss_fn,
    optimizer,
    dataloader,
    device,
    output_dir,
    autocast_dtype,
    args,
):
    flush()
    model.train()
    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_name = "train_trace_compile" if args.compile else "train_trace"
    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=0, warmup=warmup_iters, active=profile_iters, repeat=1
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=not args.compile,
        on_trace_ready=lambda p: trace_handler(p, output_dir, trace_name),
    ) as prof:
        for i, batch in enumerate(dataloader):
            if i >= warmup_iters + profile_iters:
                break

            x, audio_mask, prompt = _prepare_batch(
                batch, device, mark_dynamic=args.compile
            )
            optimizer.zero_grad(set_to_none=True)

            if not args.compile:
                with torch.profiler.record_function("## forward ##"):
                    with torch.autocast(device_type=device, dtype=autocast_dtype):
                        loss = loss_fn(model, x, prompt, audio_mask=audio_mask)
                with torch.profiler.record_function("## backward ##"):
                    loss.backward()
            else:
                with torch.autocast(device_type=device, dtype=autocast_dtype):
                    loss = loss_fn(model, x, prompt, audio_mask=audio_mask)
                loss.backward()

            with torch.profiler.record_function("## optimizer ##"):
                optimizer.step()
            prof.step()

    print(f"Trace profiling completed. Results saved to {output_dir}")
    print(
        prof.key_averages().table(
            sort_by=("cuda_time_total" if device == "cuda" else "cpu_time_total"),
            row_limit=20,
        )
    )


def profile_train_memory_flops(
    model,
    loss_fn,
    optimizer,
    dataloader,
    config,
    device,
    autocast_dtype,
    args,
    peak_tflops: float = 165.2,
):
    flush()
    model.train()
    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    raw_unet = _unwrap_unet(model)
    patch_size = getattr(raw_unet, "patch_size", 1)
    num_params = (
        raw_unet.get_params()
        if hasattr(raw_unet, "get_params")
        else sum(p.numel() for p in raw_unet.parameters() if p.requires_grad)
    )
    factor = 7 if config.get("use_gradient_checkpointing", False) else 6
    flop_est = get_flop_estimator(model, factor=factor, num_params=num_params)
    exit_weights = getattr(loss_fn, "exit_weights", None)
    n_exits = len(exit_weights) if exit_weights is not None else 1
    tracker = FlopTracker(
        flop_est,
        peak_tflops=peak_tflops,
        patch_size=patch_size,
        n_exits=n_exits,
    )

    peak_memory_list = []
    time_list = []
    last_sample = None

    print("Benchmarking time and memory...")
    for i, batch in enumerate(dataloader):
        if i >= warmup_iters + profile_iters:
            break

        x, audio_mask, prompt = _prepare_batch(batch, device, mark_dynamic=args.compile)
        last_sample = (x, audio_mask, prompt)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=autocast_dtype):
            loss = loss_fn(model, x, prompt, audio_mask=audio_mask)
        loss.backward()
        optimizer.step()

        if device == "cuda":
            end_ev.record()
            torch.cuda.synchronize()

        if i >= warmup_iters:
            if prompt is not None:
                p_tok, p_mask = prompt
            else:
                p_tok, p_mask = None, None
            tracker.update(x, prompt_tokens=p_tok, prompt_mask=p_mask)

            if device == "cuda":
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                iter_ms = start_ev.elapsed_time(end_ev)
            else:
                peak_mb, iter_ms = 0.0, 0.0

            peak_memory_list.append(peak_mb)
            time_list.append(iter_ms / 1000.0)
            print(
                f"Step {i - warmup_iters + 1}/{profile_iters} - "
                f"Time: {iter_ms:.2f}ms, Peak Mem: {peak_mb:.2f}MB"
            )

    del loss
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Counting FLOPs (eager FlopCounterMode)...")
    eager_model, restore_fn = _unwrap_eager(model, loss_fn)
    x_f, mask_f, prompt_f = last_sample
    flop_counter = FlopCounterMode(eager_model, display=False)
    optimizer.zero_grad(set_to_none=True)
    try:
        with flop_counter:
            with torch.autocast(device_type=device, dtype=autocast_dtype):
                loss = loss_fn(eager_model, x_f, prompt_f, audio_mask=mask_f)
            loss.backward()
        fc_flops = flop_counter.get_total_flops()
    finally:
        restore_fn()
    del loss
    optimizer.zero_grad(set_to_none=True)

    if time_list:
        total_time = sum(time_list)
        avg_time = float(np.mean(time_list))
        avg_mem = float(np.mean(peak_memory_list))
        metrics = tracker.summarize(total_time)
        fc_tflops = (fc_flops / avg_time) / 1e12 if avg_time > 0 else 0.0
        fc_hfu = (fc_tflops / peak_tflops) * 100.0

        print("\n--- Train Profiling Summary ---")
        print(f"Average Iter Time:   {avg_time * 1000:.2f} ms")
        print(f"Average Peak Memory: {avg_mem:.2f} MB")
        print(f"Throughput:          {metrics['clips_per_sec']:.2f} clips/s")
        print(f"Token Throughput:    {metrics['tokens_per_sec']:.2f} tok/s")
        print(
            f"Analytical FLOPs:    {metrics['tflops']:.2f} TFLOPS | "
            f"MFU: {metrics['mfu']:.2f}% | HFU: {metrics['hfu']:.2f}%"
        )
        print(
            f"FlopCounterMode:     {fc_flops / 1e9:.2f} GFLOPs | "
            f"{fc_tflops:.2f} TFLOPS | HFU: {fc_hfu:.2f}%"
        )
        print("-----------------------------\n")


def profile_sample_trace(
    model,
    schedule,
    config,
    data_shape,
    device,
    output_dir,
    autocast_dtype,
    args,
):
    flush()
    model.eval()
    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    is_cond, embeddings, attention_mask, sample_kw = _build_sample_inputs(
        model, config, data_shape, device, autocast_dtype
    )
    trace_name = "sample_trace_compile" if args.compile else "sample_trace"

    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=0, warmup=warmup_iters, active=profile_iters, repeat=1
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=not args.compile,
        on_trace_ready=lambda p: trace_handler(p, output_dir, trace_name),
    ) as prof:
        for _ in range(warmup_iters + profile_iters):
            with torch.profiler.record_function("## generate_samples ##"):
                with torch.autocast(device_type=device, dtype=autocast_dtype):
                    generate_samples(
                        model=model,
                        schedule=schedule,
                        batch_size=config.get("batch_size", 1),
                        data_shape=data_shape,
                        prediction_target=config.get("prediction_target", "v"),
                        num_steps=args.sample_steps,
                        is_conditional=is_cond,
                        embeddings=embeddings,
                        attention_mask=attention_mask,
                        return_traj=False,
                        device=device,
                        **sample_kw,
                    )
            prof.step()

    print(f"Sample Trace completed. Results saved to {output_dir}")
    print(
        prof.key_averages().table(
            sort_by=("cuda_time_total" if device == "cuda" else "cpu_time_total"),
            row_limit=20,
        )
    )


def profile_sample_memory_flops(
    model,
    schedule,
    config,
    data_shape,
    device,
    autocast_dtype,
    args,
    peak_tflops: float = 165.2,
):
    flush()
    model.eval()
    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    is_cond, embeddings, attention_mask, sample_kw = _build_sample_inputs(
        model, config, data_shape, device, autocast_dtype
    )

    print("Counting FLOPs...")
    eager_model, restore_fn = _unwrap_eager(model)
    flop_counter = FlopCounterMode(eager_model, display=False)
    try:
        with flop_counter:
            with torch.autocast(device_type=device, dtype=autocast_dtype):
                generate_samples(
                    model=eager_model,
                    schedule=schedule,
                    batch_size=config.get("batch_size", 1),
                    data_shape=data_shape,
                    prediction_target=config.get("prediction_target", "v"),
                    num_steps=args.sample_steps,
                    is_conditional=is_cond,
                    embeddings=embeddings,
                    attention_mask=attention_mask,
                    return_traj=False,
                    device=device,
                    **sample_kw,
                )
        total_flops = flop_counter.get_total_flops()
    finally:
        restore_fn()

    peak_memory_list = []
    time_list = []

    print("Benchmarking time and memory...")
    for i in range(warmup_iters + profile_iters):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()

        with torch.autocast(device_type=device, dtype=autocast_dtype):
            generate_samples(
                model=model,
                schedule=schedule,
                batch_size=config.get("batch_size", 1),
                data_shape=data_shape,
                prediction_target=config.get("prediction_target", "v"),
                num_steps=args.sample_steps,
                is_conditional=is_cond,
                embeddings=embeddings,
                attention_mask=attention_mask,
                return_traj=False,
                device=device,
                **sample_kw,
            )

        if device == "cuda":
            end_ev.record()
            torch.cuda.synchronize()

        if i >= warmup_iters:
            if device == "cuda":
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                iter_ms = start_ev.elapsed_time(end_ev)
            else:
                peak_mb, iter_ms = 0.0, 0.0

            peak_memory_list.append(peak_mb)
            time_list.append(iter_ms / 1000.0)
            print(
                f"Sample Step {i - warmup_iters + 1}/{profile_iters} - "
                f"Time: {iter_ms:.2f}ms, Peak Mem: {peak_mb:.2f}MB"
            )

    if time_list:
        avg_time = float(np.mean(time_list))
        avg_mem = float(np.mean(peak_memory_list))
        tflops = (total_flops / avg_time) / 1e12 if avg_time > 0 else 0.0
        mfu = (tflops / peak_tflops) * 100.0

        print("\n--- Sample Profiling Summary ---")
        print(f"Average Iter Time:   {avg_time * 1000:.2f} ms")
        print(f"Average Peak Memory: {avg_mem:.2f} MB")
        print(
            f"FlopCounterMode:     {total_flops / 1e9:.2f} GFLOPs | "
            f"{tflops:.2f} TFLOPS | MFU: {mfu:.2f}%"
        )
        print("------------------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/toy_example.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "sample"],
        default="train",
        help="Whether to profile the training loop or the generation sampling.",
    )
    parser.add_argument(
        "--profile_type",
        type=str,
        choices=["trace", "memory_flops"],
        default="trace",
        help="Profile traces via PyTorch Profiler or measure Memory & FLOPs.",
    )
    parser.add_argument("--output_dir", type=str, default="results/profiling_results")
    parser.add_argument("--warmup_iters", type=int, default=4)
    parser.add_argument("--profile_iters", type=int, default=8)
    parser.add_argument(
        "--sample_steps",
        type=int,
        default=20,
        help="Number of steps when profiling sampling.",
    )
    parser.add_argument(
        "--compile", action="store_true", help="Compile the model before profiling."
    )
    parser.add_argument(
        "--load_into_ram",
        action="store_true",
        help="Store dataset in RAM",
    )
    parser.add_argument(
        "--gpu_peak_tflops",
        type=float,
        default=None,
        help="GPU peak BF16/FP16 TFLOPS for MFU/HFU (A40=149.7).",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    # Force 'fork' on Linux to prevent Python 3.14 forkserver crash
    # with DataLoader workers (PyTorch reduction rebuild_storage_fd EINVAL)
    if sys.platform.startswith("linux"):
        try:
            mp.set_start_method("fork", force=True)
        except RuntimeError:
            pass

    # Raise POSIX file descriptor limit to prevent ancdata / EINVAL crashes
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(65536, hard if hard > 0 else 65536)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception as err:
        logging.warning(f"Could not adjust RLIMIT_NOFILE: {err}")

    # Use default 'file_descriptor' to prevent tmpfs /dev/shm memory leaks
    try:
        mp.set_sharing_strategy("file_descriptor")
    except RuntimeError:
        pass

    run_profiling(args)
