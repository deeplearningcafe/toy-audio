from abc import ABC, abstractmethod
import torch
import torch.nn as nn


def unwrap_model(model: nn.Module | dict) -> nn.Module:
    """Unwrap dict/ModuleDict, DDP (.module), and torch.compile (_orig_mod)."""
    if isinstance(model, (dict, nn.ModuleDict)) and "unet" in model:
        model = model["unet"]
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
        else:
            break
    return model


class BaseFlopEstimator(ABC):
    """Base strategy for estimating model and hardware FLOPs (2 FLOPs/MAC)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @staticmethod
    def _finalize(
        f_fwd: float,
        f_rec: float,
        training: bool = True,
    ) -> tuple[float, float]:
        if not training:
            return f_fwd, f_fwd
        model_flops = 3.0 * f_fwd
        hw_flops = model_flops + f_rec
        return model_flops, hw_flops

    @abstractmethod
    def estimate(
        self,
        audio_tokens: int,
        text_len: int = 0,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        """Return (model_flops, hw_flops) per sample."""

    def estimate_batch(
        self,
        batch_size: int,
        audio_tokens: int,
        exec_text_len: int = 0,
        active_tokens: int | None = None,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        m_flops, h_flops = self.estimate(
            audio_tokens=audio_tokens,
            text_len=exec_text_len,
            num_loops=num_loops,
            n_exits=n_exits,
            training=training,
        )
        return batch_size * m_flops, batch_size * h_flops


class ParamFlopEstimator(BaseFlopEstimator):
    """Fallback estimator using 6*N*tokens (or factor*N*tokens) heuristic."""

    def __init__(
        self,
        model: nn.Module,
        factor: float = 6.0,
        num_params: int | None = None,
    ) -> None:
        super().__init__(model)
        self.factor = float(factor)
        if num_params is None:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.num_params = int(num_params)

    def _from_tokens(
        self,
        tokens: int,
        training: bool = True,
    ) -> tuple[float, float]:
        if not training:
            fwd = 2.0 * self.num_params * tokens
            return fwd, fwd
        model_flops = 6.0 * self.num_params * tokens
        hw_flops = self.factor * self.num_params * tokens
        return model_flops, hw_flops

    def estimate(
        self,
        audio_tokens: int,
        text_len: int = 0,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        tokens = int(audio_tokens) + int(text_len)
        return self._from_tokens(tokens, training=training)

    def estimate_batch(
        self,
        batch_size: int,
        audio_tokens: int,
        exec_text_len: int = 0,
        active_tokens: int | None = None,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        if active_tokens is not None:
            return self._from_tokens(active_tokens, training=training)
        tokens = batch_size * (int(audio_tokens) + int(exec_text_len))
        return self._from_tokens(tokens, training=training)


class DualStreamFlopEstimator(BaseFlopEstimator):
    """Analytical FLOP estimator for DualStreamDiT and looped variants."""

    def _text_adapter_flops(self, text_len: int) -> tuple[float, float]:
        if text_len <= 0:
            return 0.0, 0.0
        m = self.model
        d = m.hidden_size
        ta = m.text_adapter
        fwd = 2.0 * text_len * ta.proj_in.in_features * d
        rec = 0.0
        for block in ta.blocks:
            ff_dim = block.ff.proj_out.in_features
            f_attn = 8.0 * text_len * d * d + 4.0 * text_len * text_len * d
            f_ff = 6.0 * text_len * d * ff_dim
            fwd += f_attn + f_ff
            if block.use_checkpointing:
                rec += f_ff
        return fwd, rec

    def _sum_blocks(self, blocks, seq_len: int) -> tuple[float, float]:
        fwd, rec = 0.0, 0.0
        for blk in blocks:
            bf, br = self._block_flops(blk, seq_len)
            fwd += bf
            rec += br
        return fwd, rec

    def _block_flops(self, block, seq_total: int) -> tuple[float, float]:
        d = self.model.hidden_size
        ff_dim = block.mlp_audio.w3.in_features
        f_skip = 4.0 * seq_total * d * d if block.use_skip else 0.0
        f_attn = 8.0 * seq_total * d * d + 4.0 * seq_total * seq_total * d
        f_mlp = 6.0 * seq_total * d * ff_dim
        f_fwd = f_skip + f_attn + f_mlp
        if not block.use_checkpointing:
            return f_fwd, 0.0
        f_rec = f_fwd if block.checkpoint_attn else f_skip + f_mlp
        return f_fwd, f_rec

    def _head_flops(self, audio_tokens: int) -> float:
        m = self.model
        p = m.patch_size
        return 2.0 * audio_tokens * m.hidden_size * (p * m.out_channels)

    def estimate(
        self,
        audio_tokens: int,
        text_len: int = 0,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        m = self.model
        n_loops = m.num_loops if num_loops is None else int(num_loops)
        seq_total = int(audio_tokens) + int(text_len) + 1
        d = m.hidden_size
        p = m.patch_size

        f_patch = 2.0 * audio_tokens * (m.in_channels * p) * d
        f_time = 2.0 * (256 * d + 2 * d * d)
        f_ta_fwd, f_ta_rec = self._text_adapter_flops(text_len)

        core_blocks = [m.mid_block] if m.mid_block is not None else m.mid_blocks
        f_in_fwd, f_in_rec = self._sum_blocks(m.in_blocks, seq_total)
        f_core_fwd, f_core_rec = self._sum_blocks(core_blocks, seq_total)
        f_out_fwd, f_out_rec = self._sum_blocks(m.out_blocks, seq_total)
        f_head = self._head_flops(audio_tokens)

        f_fwd = (
            f_patch
            + f_time
            + f_ta_fwd
            + f_in_fwd
            + n_loops * f_core_fwd
            + n_exits * (f_out_fwd + f_head)
        )
        f_rec = f_ta_rec + f_in_rec + n_loops * f_core_rec + n_exits * f_out_rec
        return self._finalize(f_fwd, f_rec, training=training)


class SprintDualStreamFlopEstimator(DualStreamFlopEstimator):
    """Analytical FLOP estimator for SPRINT token-dropping DualStreamDiT."""

    @staticmethod
    def _kept_tokens(n_tokens: int, drop_ratio: float) -> int:
        if n_tokens <= 1 or drop_ratio <= 0.0:
            return n_tokens
        kept = int(round(n_tokens * (1.0 - drop_ratio)))
        return max(1, min(kept, n_tokens - 1))

    def estimate(
        self,
        audio_tokens: int,
        text_len: int = 0,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        m = self.model
        n_loops = m.num_loops if num_loops is None else int(num_loops)
        seq_txt = int(text_len) + 1
        audio_tokens = int(audio_tokens)
        seq_dense = audio_tokens + seq_txt
        d = m.hidden_size
        p = m.patch_size

        active_drop = m.drop_ratio if training else 0.0
        if active_drop > 0.0:
            k_aud = (
                self._kept_tokens(audio_tokens, active_drop)
                if m.drop_target in ("audio", "both")
                else audio_tokens
            )
            k_txt = (
                self._kept_tokens(seq_txt, active_drop)
                if m.drop_target in ("text", "both")
                else seq_txt
            )
            seq_sparse = k_aud + k_txt
        else:
            seq_sparse = seq_dense

        f_patch = 2.0 * audio_tokens * (m.in_channels * p) * d
        f_time = 2.0 * (256 * d + 2 * d * d)
        f_ta_fwd, f_ta_rec = self._text_adapter_flops(text_len)

        core_end = m.mid_pre + m.core
        f_in_fwd, f_in_rec = self._sum_blocks(m.in_blocks, seq_dense)
        f_pre_fwd, f_pre_rec = self._sum_blocks(m.mid_blocks[: m.mid_pre], seq_sparse)
        f_core_fwd, f_core_rec = self._sum_blocks(
            m.mid_blocks[m.mid_pre : core_end], seq_sparse
        )
        f_post_fwd, f_post_rec = self._sum_blocks(m.mid_blocks[core_end:], seq_sparse)
        f_out_fwd, f_out_rec = self._sum_blocks(m.out_blocks, seq_dense)

        f_fuse = 0.0
        if m.residual_type == "concat_linear":
            if m.drop_target in ("audio", "both"):
                f_fuse += 4.0 * audio_tokens * d * d
            if m.drop_target in ("text", "both"):
                f_fuse += 4.0 * seq_txt * d * d

        f_head = self._head_flops(audio_tokens)

        f_fwd = (
            f_patch
            + f_time
            + f_ta_fwd
            + f_in_fwd
            + f_pre_fwd
            + n_loops * f_core_fwd
            + n_exits * (f_post_fwd + f_fuse + f_out_fwd + f_head)
        )
        f_rec = (
            f_ta_rec
            + f_in_rec
            + f_pre_rec
            + n_loops * f_core_rec
            + n_exits * (f_post_rec + f_out_rec)
        )
        return self._finalize(f_fwd, f_rec, training=training)


def get_flop_estimator(
    model: nn.Module | dict,
    factor: float = 6.0,
    num_params: int | None = None,
) -> BaseFlopEstimator:
    """Resolve and construct the FLOP estimator matching the raw model."""
    from toy_audio.models.dual_stream import DualStreamDiT
    from toy_audio.models.sprint import SprintDualStreamDiT

    raw_model = unwrap_model(model)
    registry = {
        SprintDualStreamDiT: SprintDualStreamFlopEstimator,
        DualStreamDiT: DualStreamFlopEstimator,
    }
    for cls in type(raw_model).__mro__:
        if cls in registry:
            return registry[cls](raw_model)
    return ParamFlopEstimator(raw_model, factor=factor, num_params=num_params)


class FlopTracker:
    """Tracks per-epoch throughput, FLOPs, MFU, and HFU for 1D audio."""

    def __init__(
        self,
        estimator: BaseFlopEstimator,
        peak_tflops: float,
        patch_size: int = 1,
        n_exits: int = 1,
    ) -> None:
        self.estimator = estimator
        self.peak_tflops = float(peak_tflops)
        self.patch_size = int(patch_size)
        self.n_exits = int(n_exits)
        self.total_model_flops = 0.0
        self.total_hw_flops = 0.0
        self.total_clips = 0
        self.total_tokens = 0

    def update(
        self,
        x: torch.Tensor | list | tuple,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
    ) -> None:
        audio_tensor = x[0] if isinstance(x, (list, tuple)) else x
        batch_size = audio_tensor.shape[0]
        audio_tokens = audio_tensor.shape[-1] // self.patch_size

        text_tokens = 0
        exec_text_len = 0
        if prompt_mask is not None:
            text_tokens = prompt_mask.bool().sum().item()
            exec_text_len = prompt_mask.shape[1]
        elif isinstance(prompt_tokens, torch.Tensor):
            text_tokens = prompt_tokens.numel()
            exec_text_len = prompt_tokens.shape[1]

        batch_tokens = batch_size * audio_tokens + text_tokens
        self.total_clips += batch_size
        self.total_tokens += batch_tokens

        m_flops, h_flops = self.estimator.estimate_batch(
            batch_size=batch_size,
            audio_tokens=audio_tokens,
            exec_text_len=exec_text_len,
            active_tokens=batch_tokens,
            n_exits=self.n_exits,
            training=True,
        )
        self.total_model_flops += m_flops
        self.total_hw_flops += h_flops

    def summarize(self, elapsed: float) -> dict[str, float]:
        elapsed = max(elapsed, 1e-6)
        tflops = (self.total_model_flops / elapsed) / 1e12
        hw_tflops = (self.total_hw_flops / elapsed) / 1e12
        peak = self.peak_tflops
        return {
            "clips_per_sec": self.total_clips / elapsed,
            "tokens_per_sec": self.total_tokens / elapsed,
            "tflops": tflops,
            "mfu": (tflops / peak) * 100.0 if peak > 0 else 0.0,
            "hfu": (hw_tflops / peak) * 100.0 if peak > 0 else 0.0,
        }
