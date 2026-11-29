import argparse
import os
import random
from audiotools import AudioSignal
from dacvae import DACVAE
from huggingface_hub import hf_hub_download
import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from toy_audio.data.audio import AudioDataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def load_dacvae(repo_id: str, device: str, dtype: torch.dtype) -> DACVAE:
    weights_path = hf_hub_download(repo_id=repo_id, filename="weights.pth")
    vae = DACVAE.load(weights_path).eval().to(device=device, dtype=dtype)
    # Bypass unused watermark branch for Semantic-DACVAE-Japanese-32dim
    vae.decoder.alpha = 0.0
    vae.decoder.watermark = lambda x, message=None, d=vae.decoder: (
        d.wm_model.encoder_block.forward_no_conv(x)
    )
    return vae


def preprocess_waveform(
    wav: torch.Tensor,
    sr: int,
    target_sr: int,
    normalize_db: float | None,
) -> torch.Tensor:
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    if normalize_db is not None:
        sig = AudioSignal(wav.unsqueeze(0), target_sr)
        sig.normalize(normalize_db)
        sig.ensure_max_of_audio()
        return sig.audio_data.float()  # [1, 1, T_wav]
    return wav.unsqueeze(0).float()


@torch.no_grad()
def encode_deterministic(vae: DACVAE, x: torch.Tensor) -> torch.Tensor:
    """Extract deterministic posterior mean [1, 32, T_lat]."""
    z = vae.encoder(vae._pad(x))
    mean, _ = vae.quantizer.in_proj(z).chunk(2, dim=1)
    return mean


def main():
    parser = argparse.ArgumentParser(
        description="Encode JSUT audio into Semantic-DACVAE latents."
    )
    parser.add_argument(
        "--data_dir", type=str, required=True, help="Path to JSUT directory."
    )
    parser.add_argument(
        "--vae_pretrained",
        type=str,
        default="Aratako/Semantic-DACVAE-Japanese-32dim",
        help="HuggingFace DACVAE repository ID.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        help="VAE dtype (float32 or bfloat16).",
    )
    parser.add_argument(
        "--normalize_db",
        type=float,
        default=-16.0,
        help="Target loudness in dB before encoding.",
    )
    parser.add_argument("--show_sample", action="store_true")
    parser.add_argument("--show_encoded", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--load_into_ram", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    device = args.device
    dtype = getattr(torch, args.dtype)
    print(f"Loading DACVAE from {args.vae_pretrained}...")
    vae = load_dacvae(args.vae_pretrained, device=device, dtype=dtype)

    dataset = AudioDataset(
        root_dir=args.data_dir,
        load_into_ram=args.load_into_ram,
        num_workers=args.num_workers,
        conditional=False,
        is_latents=False,
    )

    if args.show_sample:
        os.makedirs("results", exist_ok=True)
        idx = random.randint(0, len(dataset) - 1)
        wav, sr = dataset[idx]
        x = preprocess_waveform(wav, sr, vae.sample_rate, args.normalize_db).to(
            device=device, dtype=dtype
        )
        with torch.no_grad():
            z = encode_deterministic(vae, x)
            recon = vae.decode(z)[0].float().cpu().squeeze(0).numpy()
        sf.write("results/vae_orig.wav", x[0, 0].cpu().numpy(), vae.sample_rate)
        sf.write("results/vae_recon.wav", recon, vae.sample_rate)
        print("Saved results/vae_orig.wav and results/vae_recon.wav")

    if args.show_encoded:
        os.makedirs("results", exist_ok=True)
        lat_ds = AudioDataset(
            root_dir=args.data_dir,
            load_into_ram=False,
            num_workers=args.num_workers,
            conditional=False,
            is_latents=True,
        )
        idx = random.randint(0, len(lat_ds) - 1)
        lat = lat_ds[idx].unsqueeze(0).to(device=device, dtype=dtype)
        with torch.no_grad():
            recon = vae.decode(lat)[0].float().cpu().squeeze(0).numpy()
        sf.write("results/vae_encoded_recon.wav", recon, vae.sample_rate)
        print("Saved results/vae_encoded_recon.wav")

    for idx in tqdm(range(len(dataset)), desc="Encoding audio latents"):
        wav, sr = dataset[idx]
        x = preprocess_waveform(wav, sr, vae.sample_rate, args.normalize_db).to(
            device=device, dtype=dtype
        )
        lat = encode_deterministic(vae, x).squeeze(0).cpu().float()
        if args.half:
            lat = lat.to(torch.float16)

        npz_path = dataset.audio_paths[idx].with_suffix(".npz")
        np.savez(npz_path, latent=lat.numpy())


if __name__ == "__main__":
    main()
