import json
import logging
import os
import shutil

import numpy as np
import soundfile as sf
import torch
import torchaudio

from toy_audio.evaluation import (
    compute_curvature,
    compute_dnsmos,
    compute_kana_cer,
    compute_utmosv2,
    transcribe_kana,
)
from toy_audio.utils.visualization import save_audio_samples


def _to_16k_mono(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample 1D waveform to 16 kHz float32 for ASR/MOS models."""
    if orig_sr == 16000:
        return wav.astype(np.float32, copy=False)
    tensor = torch.from_numpy(wav).float().unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, orig_sr, 16000)
    return resampled.squeeze(0).numpy()


def _score_acoustic(
    wav_dir: str,
    wav_paths: list[str],
    metric: str,
    batch_size: int,
    device: str,
) -> dict[str, float]:
    """Evaluate acoustic fidelity via UTMOSv2, DNSMOS, or both."""
    summary: dict[str, float] = {}
    if metric in ("utmosv2", "both"):
        mean_utmos, _ = compute_utmosv2(wav_dir, batch_size=batch_size, device=device)
        summary["utmosv2"] = mean_utmos
    if metric in ("dnsmos", "both"):
        mean_dns, _ = compute_dnsmos(wav_paths)
        summary["dnsmos"] = mean_dns
    if not summary:
        raise ValueError(f"Unknown acoustic_metric: {metric!r}")
    return summary


def _get_or_compute_ref_scores(
    trainer,
    eval_items: list[dict],
    vae_batch_size: int,
    mos_batch_size: int,
    acoustic_metric: str,
    ref_cache_path: str,
    save_dir: str,
) -> dict[str, float]:
    """Load or compute cached VAE-reconstructed acoustic baseline."""
    utt_ids = [item["utt_id"] for item in eval_items]
    if os.path.exists(ref_cache_path):
        with open(ref_cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        assert cached["utt_ids"] == utt_ids, (
            f"Ref cache {ref_cache_path} utt_ids mismatch current subset."
        )
        return cached["scores"]

    logging.info(
        f"Computing VAE-recon {acoustic_metric} baseline ({len(eval_items)} samples)..."
    )
    vae = trainer.vae
    vae_scale = float(trainer.config.get("vae_scale", 1.0))
    vae_shift = float(trainer.config.get("vae_shift", 0.0))
    vae_dtype = next(vae.parameters()).dtype

    temp_ref_dir = os.path.join(save_dir, "temp_vae_ref_16k")
    os.makedirs(temp_ref_dir, exist_ok=True)
    ref_paths: list[str] = []

    try:
        with torch.no_grad():
            for start in range(0, len(eval_items), vae_batch_size):
                batch = eval_items[start : start + vae_batch_size]
                max_t = max(item["num_frames"] for item in batch)
                lat_dim = batch[0]["latent"].shape[0]
                z_pad = torch.zeros(
                    (len(batch), lat_dim, max_t),
                    device=trainer.device,
                    dtype=torch.float32,
                )
                for j, item in enumerate(batch):
                    flen = item["num_frames"]
                    z_pad[j, :, :flen] = item["latent"].to(trainer.device)

                z_pad = (z_pad / vae_scale + vae_shift).to(dtype=vae_dtype)
                decoded = vae.decode(z_pad).float().cpu()
                spf = decoded.shape[-1] / max_t

                for j, item in enumerate(batch):
                    n_wav = max(1, round(item["num_frames"] * spf))
                    wav_48k = decoded[j, 0, :n_wav].numpy()
                    wav_16k = _to_16k_mono(wav_48k, vae.sample_rate)
                    idx = start + j
                    out_wav = os.path.join(
                        temp_ref_dir, f"{idx:05d}_{item['utt_id']}.wav"
                    )
                    sf.write(out_wav, wav_16k, 16000)
                    ref_paths.append(out_wav)

        scores = _score_acoustic(
            temp_ref_dir,
            ref_paths,
            metric=acoustic_metric,
            batch_size=mos_batch_size,
            device=trainer.device,
        )
        os.makedirs(os.path.dirname(ref_cache_path), exist_ok=True)
        with open(ref_cache_path, "w", encoding="utf-8") as f:
            json.dump({"utt_ids": utt_ids, "scores": scores}, f, indent=2)
        return scores
    finally:
        shutil.rmtree(temp_ref_dir, ignore_errors=True)


def evaluate_model(
    trainer,
    pred_target: str,
    save_dir: str,
    prefix: str,
    eval_items: list[dict],
    batch_size: int = 32,
    num_steps: int = 30,
    vae_batch_size: int = 8,
    asr_batch_size: int = 16,
    mos_batch_size: int = 16,
    asr_model_id: str = "sbintuitions/kana-whisper",
    acoustic_metric: str = "utmosv2",
    ref_cache_path: str | None = None,
    num_vis: int = 8,
    use_pred_duration: bool = False,
) -> dict[str, float]:
    """Evaluate TTS checkpoint via Curvature, Kana-CER, and UTMOSv2."""
    logging.info(f"\n--- Evaluating {prefix} ({len(eval_items)} samples) ---")
    is_cond = trainer.conditional
    vae_sr = trainer.vae.sample_rate
    if use_pred_duration and not (
        isinstance(trainer.model, torch.nn.ModuleDict)
        and "duration_predictor" in trainer.model
    ):
        raise ValueError("use_pred_duration requires duration_predictor.")

    # 1. Qualitative samples + ODE trajectory curvature
    n_vis = min(num_vis, len(eval_items))
    vis_items = eval_items[:n_vis]
    vis_prompts = [x["prompt"] for x in vis_items] if is_cond else None
    vis_frames = None if use_pred_duration else [x["num_frames"] for x in vis_items]
    vis_wavs, traj = trainer.sample(
        pred_target,
        n_vis,
        num_frames=vis_frames,
        num_steps=num_steps,
        return_traj=True,
        vae_batch_size=vae_batch_size,
        prompts=vis_prompts,
    )
    curvature = compute_curvature(traj)
    logging.info(f"Path Curvature: {curvature:.4f} (1.0 = Straight)")

    vis_dir = os.path.join(save_dir, f"{prefix}_samples")
    save_audio_samples(
        wavs=vis_wavs,
        sample_rate=vae_sr,
        out_dir=vis_dir,
        prompts=vis_prompts,
        save_mel=True,
    )

    # 2. Precompute or load paired VAE-reconstructed baseline
    ref_scores: dict[str, float] = {}
    if ref_cache_path is not None and "latent" in eval_items[0]:
        ref_scores = _get_or_compute_ref_scores(
            trainer=trainer,
            eval_items=eval_items,
            vae_batch_size=vae_batch_size,
            mos_batch_size=mos_batch_size,
            acoustic_metric=acoustic_metric,
            ref_cache_path=ref_cache_path,
            save_dir=save_dir,
        )

    # 3. Batched generation (1 sample per prompt) -> 16 kHz WAVs
    temp_gen_dir = os.path.join(save_dir, f"temp_{prefix}_16k")
    os.makedirs(temp_gen_dir, exist_ok=True)
    gen_paths: list[str] = []

    try:
        for start in range(0, len(eval_items), batch_size):
            batch = eval_items[start : start + batch_size]
            b_prompts = [x["prompt"] for x in batch] if is_cond else None
            b_frames = None if use_pred_duration else [x["num_frames"] for x in batch]
            batch_wavs = trainer.sample(
                pred_target,
                len(batch),
                num_frames=b_frames,
                num_steps=num_steps,
                return_traj=False,
                vae_batch_size=vae_batch_size,
                prompts=b_prompts,
            )
            for j, wav_48k in enumerate(batch_wavs):
                idx = start + j
                wav_16k = _to_16k_mono(wav_48k, vae_sr)
                out_path = os.path.join(
                    temp_gen_dir, f"{idx:05d}_{batch[j]['utt_id']}.wav"
                )
                sf.write(out_path, wav_16k, 16000)
                gen_paths.append(out_path)

        results: dict[str, float] = {"curvature": curvature}
        if (
            is_cond
            and isinstance(trainer.model, torch.nn.ModuleDict)
            and ("duration_predictor" in trainer.model)
        ):
            fps = float(trainer.config.get("latent_fps", 25))
            with trainer.ema.average_parameters(trainer.model):
                pred_f = trainer._resolve_frame_lengths(
                    [x["ref_kana"] for x in eval_items], None, int(fps)
                )
            gt_f = [x["num_frames"] for x in eval_items]
            mae_f = float(np.mean(np.abs(np.array(pred_f) - np.array(gt_f))))
            results["dur_mae_frames"] = mae_f
            results["dur_mae_sec"] = mae_f / fps
            logging.info(f"Duration MAE: {mae_f:.2f} frames ({mae_f / fps:.3f}s)")

        # 4. Pronunciation & Alignment: Kana-CER
        worst_cases = []
        if is_cond:
            hyps = transcribe_kana(
                gen_paths,
                model_id=asr_model_id,
                batch_size=asr_batch_size,
                device=trainer.device,
            )
            refs = [x["ref_kana"] for x in eval_items]
            kana_cer, per_sample_cer = compute_kana_cer(refs, hyps)
            results["kana_cer"] = kana_cer
            logging.info(f"Kana-CER ({prefix}): {kana_cer * 100:.2f}%")

            order = np.argsort(per_sample_cer)[::-1][:10]
            for idx in order:
                worst_cases.append(
                    {
                        "utt_id": eval_items[idx]["utt_id"],
                        "ref_kana": refs[idx],
                        "hyp_kana": hyps[idx],
                        "cer": per_sample_cer[idx],
                    }
                )

        # 5. Acoustic Fidelity: UTMOSv2 / DNSMOS
        gen_scores = _score_acoustic(
            temp_gen_dir,
            gen_paths,
            metric=acoustic_metric,
            batch_size=mos_batch_size,
            device=trainer.device,
        )
        for k, v in gen_scores.items():
            results[k] = v
            if k in ref_scores:
                results[f"{k}_vae_recon"] = ref_scores[k]
                results[f"{k}_gap"] = ref_scores[k] - v
                logging.info(
                    f"{k} ({prefix}): {v:.4f} | "
                    f"VAE-Recon: {ref_scores[k]:.4f} | "
                    f"Gap: {ref_scores[k] - v:+.4f}"
                )
            else:
                logging.info(f"{k} ({prefix}): {v:.4f}")

        report_path = os.path.join(save_dir, f"metrics_{prefix}.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {"metrics": results, "worst_kana_cer": worst_cases},
                f,
                ensure_ascii=False,
                indent=2,
            )
        return results
    finally:
        shutil.rmtree(temp_gen_dir, ignore_errors=True)
