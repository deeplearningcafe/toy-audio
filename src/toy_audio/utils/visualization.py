import logging
import os

import matplotlib
import numpy as np
import soundfile as sf
import torch
import torchaudio

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_log_mel(
    wav: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> np.ndarray:
    """Compute a log10 mel-spectrogram [n_mels, T_frames] from a 1D waveform."""
    wav_t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0.0,
        f_max=sample_rate / 2.0,
    )
    mel = mel_fn(wav_t).squeeze(0).clamp(min=1e-5)
    return torch.log10(mel).numpy()


def visualize_mel_grid(
    wavs: list[np.ndarray],
    sample_rate: int,
    save_path: str,
    ncols: int = 2,
) -> None:
    """Save a grid of log-mel spectrograms for quick visual inspection."""
    n_samples = len(wavs)
    if n_samples == 0:
        return

    ncols = min(ncols, n_samples)
    nrows = int(np.ceil(n_samples / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 2.8 * nrows), squeeze=False
    )

    for idx in range(nrows * ncols):
        ax = axes[idx // ncols, idx % ncols]
        if idx < n_samples:
            wav = wavs[idx]
            log_mel = compute_log_mel(wav, sample_rate)
            dur_sec = len(wav) / float(sample_rate)
            ax.imshow(
                log_mel,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap="magma",
            )
            ax.set_title(f"sample_{idx:02d} ({dur_sec:.2f}s)", fontsize=10)
            ax.set_xlabel("Frame")
            ax.set_ylabel("Mel Bin")
        else:
            ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logging.info(f"Saved mel-spectrogram grid to {save_path}")


def save_audio_samples(
    wavs: list[np.ndarray],
    sample_rate: int,
    out_dir: str,
    prompts: list[str] | None = None,
    save_mel: bool = True,
) -> None:
    """Write generated WAV clips, prompt manifest, and mel-spectrogram grid."""
    os.makedirs(out_dir, exist_ok=True)
    for i, wav in enumerate(wavs):
        wav_path = os.path.join(out_dir, f"sample_{i:02d}.wav")
        sf.write(wav_path, wav, sample_rate)

    if prompts is not None:
        manifest_path = os.path.join(out_dir, "prompts.txt")
        with open(manifest_path, "w", encoding="utf-8") as f:
            for i, prompt in enumerate(prompts):
                f.write(f"sample_{i:02d}.wav: {prompt}\n")

    if save_mel and wavs:
        mel_path = os.path.join(out_dir, "mel_grid.png")
        visualize_mel_grid(wavs, sample_rate, mel_path)
