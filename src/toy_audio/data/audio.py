import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import random
import pyopenjtalk
import soundfile as sf

from toy_audio.data.tokenizer import BaseTokenizer, KanaTokenizer


class TieredBatchSampler(Sampler):
    def __init__(self, tiers, batch_size, drop_last=False, generator=None):
        self.tiers = tiers
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.generator = generator

    def __iter__(self):
        batches = []
        for tier_max_len, indices in self.tiers.items():
            indices_copy = list(indices)

            if self.generator is not None:
                rand_idx = torch.randperm(
                    len(indices_copy), generator=self.generator
                ).tolist()
                indices_copy = [indices_copy[i] for i in rand_idx]
            else:
                random.shuffle(indices_copy)

            for i in range(0, len(indices_copy), self.batch_size):
                batch = indices_copy[i : i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        if self.generator is not None:
            rand_idx = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[i] for i in rand_idx]
        else:
            random.shuffle(batches)

        for batch in batches:
            yield batch

    def __len__(self):
        length = 0
        for indices in self.tiers.values():
            if self.drop_last:
                length += len(indices) // self.batch_size
            else:
                length += (len(indices) + self.batch_size - 1) // self.batch_size
        return length


def make_audio_collate_fn(
    tier_boundaries: list[int] | None = None,
    patch_size: int = 1,
):
    """Build a collate_fn that pads latents to static tier ceilings."""

    def collate_fn(batch):
        is_cond = isinstance(batch[0], tuple)
        latents = [item[0] for item in batch] if is_cond else batch

        batch_max_t = max(lat.shape[-1] for lat in latents)
        if tier_boundaries:
            # Snap to smallest static tier boundary >= batch_max_t
            target_t = next(
                (b for b in tier_boundaries if b >= batch_max_t),
                batch_max_t,
            )
        else:
            target_t = batch_max_t

        rem = target_t % patch_size
        if patch_size > 1 and rem != 0:
            target_t += patch_size - rem

        bsz = len(latents)
        channels = latents[0].shape[0]
        padded = latents[0].new_zeros((bsz, channels, target_t))
        lat_mask = torch.zeros((bsz, target_t), dtype=torch.bool)
        for i, lat in enumerate(latents):
            t_len = lat.shape[-1]
            padded[i, :, :t_len] = lat
            lat_mask[i, :t_len] = True

        if not is_cond:
            return padded, lat_mask

        tokens = torch.stack([item[1] for item in batch])
        text_mask = torch.stack([item[2] for item in batch])
        return padded, lat_mask, tokens, text_mask

    return collate_fn


class AudioDataset(Dataset):
    """PyTorch Dataset for JSUT audio waveforms or pre-encoded latents."""

    def __init__(
        self,
        root_dir: str | Path | list[str | Path],
        num_workers: int = 4,
        load_into_ram: bool = True,
        conditional: bool = False,
        is_latents: bool = False,
        vae_scale: float = 1.0,
        vae_shift: float = 0.0,
        compute_normalization: bool = False,
        cfg_dropout_prob: float = 0.0,
        use_kana: bool = True,
        tiers_len: list[int] | None = None,
        tokenizer: BaseTokenizer | None = None,
        split: str = "all",
        val_ratio: float = 0.0,
        val_size: int | None = None,
        split_seed: int = 42,
        max_seq_len: int | None = None,
    ) -> None:
        if isinstance(root_dir, (list, tuple)):
            self.root_dirs = [Path(r) for r in root_dir]
        else:
            self.root_dirs = [Path(root_dir)]
        for r in self.root_dirs:
            if not r.is_dir():
                raise NotADirectoryError(f"Root dir not found: {r}")

        self.num_workers = num_workers
        self.load_into_ram = load_into_ram
        self.conditional = conditional
        self.is_latents = is_latents
        self.vae_scale = vae_scale
        self.vae_shift = vae_shift
        self.compute_normalization = compute_normalization
        self.cfg_dropout_prob = cfg_dropout_prob
        self.use_kana = use_kana
        self.tiers_len = tiers_len
        self.tokenizer = tokenizer if tokenizer is not None else KanaTokenizer()
        self._fixed_max_seq_len = max_seq_len

        if self.compute_normalization and self.is_latents:
            self.vae_scale = 1.0
            self.vae_shift = 0.0

        self.audio_paths, self.transcripts = self._scan_jsut()
        if len(self.audio_paths) == 0:
            raise FileNotFoundError("No JSUT entries found in root_dir.")

        self._apply_split(split, val_ratio, val_size, split_seed)

        if self.load_into_ram:
            self.data_list, self.audio_paths, self.transcripts = self._load_to_ram()

        if self.conditional:
            self._build_vocab_and_tiers()

        if self.compute_normalization and self.is_latents:
            self._compute_latents_factors()

    @property
    def vocab(self) -> dict[str, int]:
        return self.tokenizer.vocab

    def _apply_split(
        self,
        split: str,
        val_ratio: float,
        val_size: int | None,
        split_seed: int,
    ) -> None:
        """Deterministically partition scanned entries into train or val."""
        if split == "all":
            return
        if split not in ("train", "val"):
            raise ValueError(f"Unknown split: {split!r}")

        n_total = len(self.audio_paths)
        n_val = (
            int(val_size) if val_size is not None else int(round(n_total * val_ratio))
        )
        if not 0 < n_val < n_total:
            raise ValueError(f"Invalid n_val={n_val} for dataset size {n_total}")

        rng = np.random.default_rng(split_seed)
        val_idx = set(rng.permutation(n_total)[:n_val].tolist())
        keep = [i for i in range(n_total) if (i in val_idx) == (split == "val")]
        self.audio_paths = [self.audio_paths[i] for i in keep]
        self.transcripts = [self.transcripts[i] for i in keep]

    def _scan_jsut(self) -> tuple[list[Path], list[str]]:
        """Scan JSUT subset folders via transcript_utf8.txt manifests."""
        audio_paths: list[Path] = []
        transcripts: list[str] = []

        for root in self.root_dirs:
            for manifest in sorted(root.rglob("transcript_utf8.txt")):
                wav_dir = manifest.parent / "wav"
                with open(manifest, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or ":" not in line:
                            continue
                        utt_id, text = line.split(":", 1)
                        wav_path = wav_dir / f"{utt_id}.wav"
                        if self.is_latents:
                            if not wav_path.with_suffix(".npz").exists():
                                continue
                        elif not wav_path.exists():
                            continue
                        if self.use_kana:
                            text = pyopenjtalk.g2p(text, kana=True)
                        audio_paths.append(wav_path)
                        transcripts.append(text.strip())
        return audio_paths, transcripts

    def _load_latent_tensor(self, p: Path) -> torch.Tensor:
        npz_path = p.with_suffix(".npz")
        with np.load(npz_path) as data:
            key = "latent" if "latent" in data else data.files[0]
            return torch.from_numpy(data[key]).float()

    def _load_waveform(self, p: Path) -> tuple[torch.Tensor, int]:
        wav_np, sr = sf.read(p, dtype="float32")
        wav = torch.from_numpy(wav_np)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        else:
            wav = wav.T
        return wav, sr

    def load_entry(self, idx: int):
        p = self.audio_paths[idx]
        prompt = self.transcripts[idx] if self.conditional else ""
        if self.is_latents:
            latent = self._load_latent_tensor(p)
            latent = self.vae_scale * (latent - self.vae_shift)
            return ((latent, prompt) if self.conditional else latent), p

        wav, sr = self._load_waveform(p)
        data = (wav, sr)
        return ((data, prompt) if self.conditional else data), p

    def _load_to_ram(self):
        data_list, paths_list, texts_list = [], [], []
        indices = range(len(self.audio_paths))
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(self.load_entry, i) for i in indices]
            for i, fut in enumerate(
                tqdm(futures, desc="Loading audio", leave=False, ascii=True)
            ):
                data, path = fut.result()
                data_list.append(data)
                paths_list.append(path)
                texts_list.append(self.transcripts[i])

        sample = data_list[0][0] if self.conditional else data_list[0]
        if self.is_latents:
            print(f"Loaded {len(data_list)} latents. Sample: {sample.shape}")
        return data_list, paths_list, texts_list

    def _get_latent_length(self, idx: int) -> int:
        if self.load_into_ram:
            lat = self.data_list[idx][0]
            return lat.shape[-1]
        return self._load_latent_tensor(self.audio_paths[idx]).shape[-1]

    def _build_vocab_and_tiers(self) -> None:
        """Build kana vocab and bucket samples into 4 static duration tiers."""
        # only recompute if fresh instance
        if isinstance(self.tokenizer, KanaTokenizer) and len(self.tokenizer.vocab) <= 3:
            self.tokenizer.build_vocab(self.transcripts)

        prompt_lens = [self.tokenizer.get_length(p) for p in self.transcripts]
        self.max_seq_len = (
            self._fixed_max_seq_len
            if self._fixed_max_seq_len is not None
            else max(16, max(prompt_lens))
        )

        if self.is_latents:
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                lengths = list(
                    ex.map(self._get_latent_length, range(len(self.audio_paths)))
                )
        else:
            lengths = prompt_lens

        arr = np.array(lengths)
        if self.tiers_len:
            boundaries = sorted(set(self.tiers_len))
        else:
            qs = np.quantile(arr, [0.25, 0.5, 0.75])
            boundaries = sorted({int(q) for q in qs} | {int(arr.max())})
        self.tiers_len = boundaries

        self.tiers = {b: [] for b in boundaries}
        for idx, length in enumerate(lengths):
            tier_key = next((b for b in boundaries if length <= b), boundaries[-1])
            self.tiers[tier_key].append(idx)

        for b in boundaries:
            print(f"Tier <= {b}: {len(self.tiers[b])} samples")

    def _compute_latents_factors(self, chunk_size: int = 2000) -> None:
        """Compute empirical mean and std across variable-length latents."""
        print("Calculating empirical statistics for audio latents...")
        total_items = len(self.audio_paths)
        if total_items == 0:
            return

        count = 0
        mean = 0.0
        m2 = 0.0

        for i in range(0, total_items, chunk_size):
            end_idx = min(i + chunk_size, total_items)
            if self.load_into_ram:
                chunk_lats = [
                    self.data_list[j][0] if self.conditional else self.data_list[j]
                    for j in range(i, end_idx)
                ]
            else:
                chunk_paths = self.audio_paths[i:end_idx]
                with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                    chunk_lats = list(ex.map(self._load_latent_tensor, chunk_paths))

            # Concatenate along time dim since utterances have different T
            chunk_tensor = torch.cat(chunk_lats, dim=-1).to(torch.float64)
            n_b = chunk_tensor.numel()
            mean_b = chunk_tensor.mean().item()
            m2_b = ((chunk_tensor - mean_b) ** 2).sum().item()

            if count == 0:
                count, mean, m2 = n_b, mean_b, m2_b
            else:
                delta = mean_b - mean
                count_next = count + n_b
                mean = mean + delta * (n_b / count_next)
                m2 = m2 + m2_b + (delta**2) * (count * n_b / count_next)
                count = count_next

        empirical_std = (m2 / (count - 1)) ** 0.5 if count > 1 else 1.0
        self.vae_shift = mean
        self.vae_scale = 1.0 / empirical_std if empirical_std > 0 else 1.0

        print(f"Calculated Empirical Shift (Mean): {self.vae_shift:.4f}")
        print(f"Calculated Empirical Scale (1/Std): {self.vae_scale:.4f}")

        if self.load_into_ram:
            for idx in range(len(self.data_list)):
                if self.conditional:
                    lat, prompt = self.data_list[idx]
                    norm_lat = self.vae_scale * (lat - self.vae_shift)
                    self.data_list[idx] = (norm_lat, prompt)
                else:
                    lat = self.data_list[idx]
                    self.data_list[idx] = self.vae_scale * (lat - self.vae_shift)

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int):
        if self.load_into_ram:
            entry = self.data_list[idx]
        else:
            entry, _ = self.load_entry(idx)

        if self.conditional:
            data, prompt = entry
            tokens, mask = self.tokenizer.encode(
                prompt,
                max_len=self.max_seq_len,
                cfg_dropout_prob=self.cfg_dropout_prob,
            )
            return data, tokens, mask
        return entry
