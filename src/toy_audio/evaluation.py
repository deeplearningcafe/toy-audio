import gc
from pathlib import Path
import re
import unicodedata

import jiwer
import numpy as np
import torch
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)

_PUNCT_RE = re.compile(r"[、。，．！？「」『』（）()\s・.,!?]+")


def normalize_kana(text: str) -> str:
    """Normalize text to stripped Katakana for Kana-CER."""
    text = unicodedata.normalize("NFKC", text)
    chars = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            chars.append(chr(code + 0x60))
        else:
            chars.append(ch)
    return _PUNCT_RE.sub("", "".join(chars))


def transcribe_kana(
    wav_paths: list[str],
    model_id: str = "sbintuitions/kana-whisper",
    batch_size: int = 16,
    device: str | None = None,
) -> list[str]:
    """Run batched Katakana ASR with sbintuitions/kana-whisper."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if "cuda" in device else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=device,
        batch_size=batch_size,
        generate_kwargs={"language": "ja", "task": "transcribe"},
    )

    try:
        outputs = pipe(wav_paths)
        return [out["text"] for out in outputs]
    finally:
        del pipe, model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def compute_kana_cer(
    references: list[str],
    hypotheses: list[str],
) -> tuple[float, list[float]]:
    """Compute corpus-level and per-utterance Kana-CER."""
    norm_refs = [normalize_kana(r) for r in references]
    norm_hyps = [normalize_kana(h) for h in hypotheses]
    corpus_cer = float(jiwer.cer(norm_refs, norm_hyps))
    per_sample = [float(jiwer.cer(r, h)) for r, h in zip(norm_refs, norm_hyps)]
    return corpus_cer, per_sample


def compute_utmosv2(
    wav_dir: str,
    batch_size: int = 16,
    device: str | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute UTMOSv2 scores on a directory of 16 kHz WAVs."""
    import utmosv2

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = utmosv2.create_model(pretrained=True)
    if hasattr(model, "to"):
        model = model.to(device)

    try:
        # num_workers=0 avoids OpenMP/MKL CPU thread contention
        preds = model.predict(
            input_dir=wav_dir,
            num_workers=0,
            batch_size=batch_size,
            verbose=False,
        )
        scores = {Path(p["file_path"]).stem: float(p["predicted_mos"]) for p in preds}
        mean_mos = float(np.mean(list(scores.values())))
        return mean_mos, scores
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def compute_dnsmos(
    wav_paths: list[str],
) -> tuple[float, dict[str, float]]:
    """Compute DNSMOS OVRL scores on 16 kHz mono WAV files."""
    from speechmos import dnsmos

    results = dnsmos.run(wav_paths, sr=16000)
    if isinstance(results, dict):
        results = [results]
    scores = {Path(p).stem: float(r["ovrl_mos"]) for p, r in zip(wav_paths, results)}
    mean_mos = float(np.mean(list(scores.values())))
    return mean_mos, scores


def compute_curvature(trajectories):
    """
    Measures the "Straightness" of the diffusion paths.
    Flow Matching (ODE) aims for straight paths (curvature ~ 1.0).
    DDPM (SDE) often has chaotic/curved paths (curvature >> 1.0).

    Supports flattened data (B, Steps, D) and 1D audio latents (B, Steps, C, T).

    Args:
        trajectories (np.ndarray or torch.Tensor): Shape (B, Steps, D) or (B, Steps, C, H, W)

    Returns:
        mean_curvature (float): Average ratio of Path Length / Displacement.
                                1.0 = Perfectly Straight.
    """
    if isinstance(trajectories, np.ndarray):
        trajectories = torch.from_numpy(trajectories)

    if trajectories.ndim > 3:
        B, T = trajectories.shape[:2]
        trajectories = trajectories.view(B, T, -1)

    # trajectories: (B, T, D)
    # 1. Calculate Displacement (Start to End)
    start = trajectories[:, 0, :]
    end = trajectories[:, -1, :]
    displacement = torch.norm(end - start, dim=-1)

    # 2. Calculate Path Length (Sum of steps)
    # diffs[t] = traj[t+1] - traj[t]
    diffs = trajectories[:, 1:, :] - trajectories[:, :-1, :]
    step_lengths = torch.norm(diffs, dim=-1)
    path_length = step_lengths.sum(dim=-1)

    # 3. Curvature Ratio
    curvature = path_length / (displacement + 1e-8)

    return curvature.mean().item()
