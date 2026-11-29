# Toy-Audio

**Toy-Audio** is a compact research sandbox for experimenting with 1D
Flow-Matching Text-to-Speech (TTS) models in continuous audio latent space,
adapted from `toy-diffusion`.

It focuses on fast iteration over Japanese speech datasets (starting with
JSUT), evaluating DiT variants, loss parametrizations ($x_0$, $\epsilon$, $v$),
and sampling schedules.

## Key Functionalities

1. **Continuous Audio VAE Latents**: Pre-encodes 48 kHz waveforms into
   32-dim continuous latents at 25 Hz via
   `Aratako/Semantic-DACVAE-Japanese-32dim`, with empirical
   mean/std normalization.
2. **1D Dual-Stream DiT**: Joint audio-text attention with 1D Half-RoPE,
   SwiGLU MLPs, RMSNorm, and padded attention masking.
3. **Static Duration Tiering**: `TieredBatchSampler` and
   `make_audio_collate_fn` bucket variable-length utterances into 4 static
   frame ceilings to minimize padding and `torch.compile` graph recompilations.
4. **Utterance-Mean Flow Matching Loss**: `GeneralDiffusionLoss` supports
   logit-normal timestep sampling, mini-batch OT, contrastive flow matching,
   and masked per-utterance loss normalization.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Ensure `dacvae`, `pyopenjtalk`, `soundfile`, `torchaudio`, and `audiotools`
are installed in your environment.

## Usage (JSUT Quickstart)

1. **Pre-encode JSUT audio into `.npz` latents:**
   ```bash
   python scripts/encode_latents.py \
       --data_dir ./data/jsut_ver1.1 \
       --show_sample
   ```
   Check `results/vae_orig.wav` and `results/vae_recon.wav` to verify codec
   reconstruction before training.

2. **Train the 1D Dual-Stream DiT on JSUT:**
   ```bash
   python scripts/train_tts.py \
       data_dir=./data/jsut_ver1.1 \
       batch_size=32 \
       epochs=50
   ```
   Validation `.wav` samples are saved periodically to
   `results/audio/<timestamp>/ep<N>/`.

## Repository Structure

* `src/toy_audio/data/`: `AudioDataset`, `TieredBatchSampler`,
  `make_audio_collate_fn`, and `KanaTokenizer`.
* `src/toy_audio/models/`: 1D `DualStreamDiT`, `KanaTextEncoder`, `EMAModel`,
  and placeholder `dit.py` / `sprint.py` for upcoming 1D single-stream and
  sparse DiT ablations.
* `src/toy_audio/paths/`: `LinearSchedule` and `sample_euler` ODE sampling
  with CFG interval support and `DACVAE` decoding.
* `src/toy_audio/losses.py`: Masked `GeneralDiffusionLoss` with algebraic
  target conversion.
* `src/toy_audio/trainer.py`: Training loop, EMA, gradient accumulation,
  checkpointing, and WAV sampling.
* `scripts/`: `encode_latents.py`, `train_tts.py`, and utility scripts.

## References
*   **JSUT Dataset**: [official site](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)
*   **Echo-TTS**: [paper](https://jordandarefsky.com/blog/2025/echo/).
*   **VAE**: [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim).
*   **i1**: [paper](https://arxiv.org/abs/2606.11289). The `DualStream` and part of the `Lumina` model implementation is based on this paper.

## Author
[aipracticecafe](https://github.com/deeplearningcafe)
[aipracticecafe-codeberg](https://codeberg.org/aipracticecafe)

## License
This project is licensed under the `MIT`. Details are in the [LICENSE](LICENSE.txt) file. I don't own the data.
