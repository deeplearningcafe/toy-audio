import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_audio.models.layers import (
    MixedPrecisionRMSNorm,
    TimeEmbeddings,
    TransformerTextAdapter,
)


class RotaryEmbedder1D(nn.Module):
    """1D Rotary Position Embedding with optional Half-RoPE."""

    def __init__(
        self,
        head_dim: int,
        half_rope: bool = True,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.rope_dim = head_dim // 2 if half_rope else head_dim
        if self.rope_dim % 2 != 0:
            raise ValueError(f"rope_dim must be even, got {self.rope_dim}")

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, self.rope_dim, 2).float() / self.rope_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: [B, SeqLen] -> cos/sin: [B, SeqLen, rope_dim // 2]
        freqs = pos_ids.float().unsqueeze(-1) * self.inv_freq
        return freqs.cos(), freqs.sin()


def _apply_1d_rope(
    x: torch.Tensor,
    freqs: tuple[torch.Tensor, torch.Tensor] | None,
    rope_dim: int,
) -> torch.Tensor:
    if freqs is None:
        return x
    cos, sin = freqs
    if cos.ndim == 3:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    if cos.dtype != x.dtype:
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)

    x_rot = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]

    x_pair = x_rot.view(*x_rot.shape[:-1], -1, 2)
    x0, x1 = x_pair[..., 0], x_pair[..., 1]
    out_rot = torch.stack(
        [x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1
    ).reshape_as(x_rot)

    if x_pass.shape[-1] > 0:
        return torch.cat([out_rot, x_pass], dim=-1)
    return out_rot


def exclusive_self_attention(out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    XSA (Zhai, 2026): projects each token's attention output orthogonal to
    its own value vector so attention only writes cross-token information.
    """
    v_hat = F.normalize(v.float(), dim=-1)
    out_f = out.float()
    dot = (out_f * v_hat).sum(dim=-1, keepdim=True)
    return (out_f - dot * v_hat).to(out.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size: int, hidden_features: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(hidden_size, 2 * hidden_features)
        self.w3 = nn.Linear(hidden_features, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class MMDiTAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        eps: float = 1e-5,
        use_xsa: bool = False,
        update_text: bool = True,
        half_rope: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.rope_dim = self.head_dim // 2 if half_rope else self.head_dim
        self.use_xsa = use_xsa
        self.update_text = update_text

        self.qkv_audio = nn.Linear(hidden_size, 3 * hidden_size)
        self.qkv_text = nn.Linear(hidden_size, 3 * hidden_size)

        self.q_norm = MixedPrecisionRMSNorm(self.head_dim, eps=eps)
        self.k_norm = MixedPrecisionRMSNorm(self.head_dim, eps=eps)

        self.proj_audio = nn.Linear(hidden_size, hidden_size)
        self.proj_text = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        audio_freqs: tuple[torch.Tensor, torch.Tensor],
        text_freqs: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None = None,
        text_mask_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, audio_len, _ = audio_tokens.shape
        text_len = text_tokens.shape[1]

        def project(linear: nn.Linear, x: torch.Tensor):
            qkv = linear(x).reshape(bsz, x.shape[1], 3, self.num_heads, self.head_dim)
            return qkv.unbind(dim=2)

        q_aud, k_aud, v_aud = project(self.qkv_audio, audio_tokens)
        q_txt, k_txt, v_txt = project(self.qkv_text, text_tokens)

        q_aud, k_aud = self.q_norm(q_aud), self.k_norm(k_aud)
        q_txt, k_txt = self.q_norm(q_txt), self.k_norm(k_txt)

        q_aud = _apply_1d_rope(q_aud, audio_freqs, self.rope_dim)
        k_aud = _apply_1d_rope(k_aud, audio_freqs, self.rope_dim)
        q_txt = _apply_1d_rope(q_txt, text_freqs, self.rope_dim)
        k_txt = _apply_1d_rope(k_txt, text_freqs, self.rope_dim)

        q = torch.cat([q_aud, q_txt], dim=1).transpose(1, 2)
        k = torch.cat([k_aud, k_txt], dim=1).transpose(1, 2)
        v = torch.cat([v_aud, v_txt], dim=1).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        if self.use_xsa:
            out = exclusive_self_attention(out, v)
        out = out.transpose(1, 2).reshape(bsz, audio_len + text_len, self.hidden_size)

        out_aud = self.proj_audio(out[:, :audio_len])
        if not self.update_text:
            return out_aud, None

        out_txt = out[:, audio_len:]
        if text_mask_scale is not None:
            out_txt = out_txt * text_mask_scale
        return out_aud, self.proj_text(out_txt)


class DualStreamDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        eps: float = 1e-5,
        use_skip: bool = False,
        use_checkpointing: bool = True,
        use_xsa: bool = False,
        checkpoint_attn: bool = False,
        update_text: bool = True,
        half_rope: bool = True,
    ) -> None:
        super().__init__()
        self.use_skip = use_skip
        self.use_checkpointing = use_checkpointing
        self.checkpoint_attn = checkpoint_attn
        self.update_text = update_text
        if use_skip:
            self.skip_linear_audio = nn.Linear(2 * hidden_size, hidden_size)
            self.skip_linear_text = nn.Linear(2 * hidden_size, hidden_size)

        self.norm1 = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.norm2 = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.norm3 = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.norm4 = MixedPrecisionRMSNorm(hidden_size, eps=eps)

        self.attn = MMDiTAttention(
            hidden_size,
            num_heads,
            eps=eps,
            use_xsa=use_xsa,
            update_text=update_text,
            half_rope=half_rope,
        )

        hidden_features = int(2 / 3 * int(hidden_size * mlp_ratio))
        if hidden_features % 128 != 0:
            hidden_features = ((hidden_features + 127) // 128) * 128

        self.mlp_audio = SwiGLUFFN(hidden_size, hidden_features)
        self.mlp_text = SwiGLUFFN(hidden_size, hidden_features)

    def _checkpoint(self, module, *args, **kwargs):
        if self.use_checkpointing:
            return torch.utils.checkpoint.checkpoint(
                module, *args, **kwargs, use_reentrant=False
            )
        return module(*args, **kwargs)

    def _run_skip(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        skip_audio: torch.Tensor,
        skip_text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aud_out = self.skip_linear_audio(torch.cat([audio_tokens, skip_audio], dim=-1))
        if not self.update_text:
            return aud_out, text_tokens
        txt_out = self.skip_linear_text(torch.cat([text_tokens, skip_text], dim=-1))
        return aud_out, txt_out

    def _run_post_attn(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        audio_attn: torch.Tensor,
        text_attn: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio_tokens = audio_tokens + self.norm3(audio_attn)
        aud_mlp = self.norm4(self.mlp_audio(self.norm2(audio_tokens)))
        audio_tokens = audio_tokens + aud_mlp

        if self.update_text and text_attn is not None:
            text_tokens = text_tokens + self.norm3(text_attn)
            txt_mlp = self.norm4(self.mlp_text(self.norm2(text_tokens)))
            text_tokens = text_tokens + txt_mlp

        return audio_tokens, text_tokens

    def _forward_block(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        audio_freqs: tuple[torch.Tensor, torch.Tensor],
        text_freqs: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None,
        text_mask_scale: torch.Tensor | None,
        skip_audio: torch.Tensor | None = None,
        skip_text: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_skip and skip_audio is not None:
            audio_tokens, text_tokens = self._run_skip(
                audio_tokens, text_tokens, skip_audio, skip_text
            )
        audio_attn, text_attn = self.attn(
            self.norm1(audio_tokens),
            self.norm1(text_tokens),
            audio_freqs,
            text_freqs,
            attn_mask=attn_mask,
            text_mask_scale=text_mask_scale,
        )
        return self._run_post_attn(audio_tokens, text_tokens, audio_attn, text_attn)

    def forward(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        audio_freqs: tuple[torch.Tensor, torch.Tensor],
        text_freqs: tuple[torch.Tensor, torch.Tensor],
        skip: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
        audio_mask_scale: torch.Tensor | None = None,
        text_mask_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_checkpointing and self.checkpoint_attn:
            args = (
                audio_tokens,
                text_tokens,
                audio_freqs,
                text_freqs,
                attn_mask,
                text_mask_scale,
            )
            if self.use_skip and skip is not None:
                args = args + (skip[0], skip[1])
            audio_tokens, text_tokens = self._checkpoint(self._forward_block, *args)
        else:
            if self.use_skip and skip is not None:
                audio_tokens, text_tokens = self._checkpoint(
                    self._run_skip,
                    audio_tokens,
                    text_tokens,
                    skip[0],
                    skip[1],
                )

            audio_attn, text_attn = self.attn(
                self.norm1(audio_tokens),
                self.norm1(text_tokens),
                audio_freqs,
                text_freqs,
                attn_mask=attn_mask,
                text_mask_scale=text_mask_scale,
            )
            audio_tokens, text_tokens = self._checkpoint(
                self._run_post_attn,
                audio_tokens,
                text_tokens,
                audio_attn,
                text_attn,
            )

        if audio_mask_scale is not None:
            audio_tokens = audio_tokens * audio_mask_scale
        if self.update_text and text_mask_scale is not None:
            text_tokens = text_tokens * text_mask_scale
        return audio_tokens, text_tokens


class DualStreamDiT(nn.Module):
    """1D Dual-Stream DiT for continuous audio latents and text."""

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 32,
        patch_size: int = 1,
        hidden_size: int = 768,
        depth: int = 16,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        text_embed_dim: int = 256,
        use_checkpointing: bool = True,
        eps: float = 1e-5,
        norm_type: str = "layer_norm",
        activation_func: str = "geglu",
        skip_checkpointing_layers: int = 0,
        num_loops: int = 1,
        loop_split: tuple[int, int, int] | list[int] | None = None,
        use_xsa: bool | None = None,
        checkpoint_attn: bool | None = None,
        half_rope: bool = True,
    ) -> None:
        super().__init__()
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if loop_split is None:
            pre, core, post = depth // 2, 1, depth // 2
        else:
            if len(loop_split) != 3:
                raise ValueError(f"loop_split must have 3 ints, got {loop_split}")
            pre, core, post = (int(n) for n in loop_split)
            if pre < 0 or core < 1 or post < 0:
                raise ValueError(f"Invalid loop_split: {loop_split}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_checkpointing = use_checkpointing
        self.skip_checkpointing_layers = skip_checkpointing_layers
        self.num_loops = int(num_loops)
        self.loop_split = (pre, core, post)
        self.use_xsa = bool(self.num_loops > 1 if use_xsa is None else use_xsa)
        self.checkpoint_attn = bool(
            self.num_loops > 1 if checkpoint_attn is None else checkpoint_attn
        )

        def should_ckpt(layer_idx: int) -> bool:
            return self.use_checkpointing and (
                layer_idx >= self.skip_checkpointing_layers
            )

        idx = 0
        self.x_embedder = nn.Conv1d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self._initialize_patch_embed()

        self.time_embedding = TimeEmbeddings(sinusoidal_dim=256, output_dim=hidden_size)
        self.time_token_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

        adapter_layers = 2
        self.text_adapter = TransformerTextAdapter(
            in_channels=text_embed_dim,
            hidden_size=hidden_size,
            num_layers=adapter_layers,
            num_attention_heads=num_heads,
            ffn_expansion_ratio=mlp_ratio,
            use_checkpointing=should_ckpt(idx),
            norm_type=norm_type,
            activation_func=activation_func,
        )
        idx += adapter_layers

        head_dim = hidden_size // num_heads
        self.rope_embedder = RotaryEmbedder1D(head_dim, half_rope=half_rope)

        self.in_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_checkpointing=should_ckpt(idx + i),
                    checkpoint_attn=False,
                    half_rope=half_rope,
                )
                for i in range(pre)
            ]
        )
        idx += pre

        if core == 1:
            self.mid_block = DualStreamDiTBlock(
                hidden_size,
                num_heads,
                mlp_ratio,
                eps=eps,
                use_checkpointing=should_ckpt(idx),
                use_xsa=self.use_xsa,
                checkpoint_attn=self.checkpoint_attn,
                half_rope=half_rope,
            )
            self.mid_blocks = None
        else:
            self.mid_block = None
            self.mid_blocks = nn.ModuleList(
                [
                    DualStreamDiTBlock(
                        hidden_size,
                        num_heads,
                        mlp_ratio,
                        eps=eps,
                        use_checkpointing=should_ckpt(idx + i),
                        use_xsa=self.use_xsa,
                        checkpoint_attn=self.checkpoint_attn,
                        half_rope=half_rope,
                    )
                    for i in range(core)
                ]
            )
        idx += core

        self.out_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_skip=(i <= pre),
                    use_checkpointing=(
                        should_ckpt(idx + i) and (i < post or self.num_loops > 1)
                    ),
                    checkpoint_attn=False,
                    update_text=(i < post),
                    half_rope=half_rope,
                )
                for i in range(1, post + 1)
            ]
        )

        self.norm_final = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.proj_out = nn.Linear(hidden_size, patch_size * out_channels)
        self._zero_initialize_output()

    def _initialize_patch_embed(self) -> None:
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.x_embedder.bias is not None:
            nn.init.zeros_(self.x_embedder.bias)

    def _zero_initialize_output(self) -> None:
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def _build_position_ids(
        self,
        text_mask: torch.Tensor,
        audio_patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, text_len = text_mask.shape
        audio_len = audio_patch_mask.shape[1]
        device = text_mask.device

        txt_pos = torch.arange(text_len, dtype=torch.long, device=device)
        txt_pos = txt_pos[None].expand(bsz, text_len)
        txt_pos = torch.where(text_mask, txt_pos, torch.zeros_like(txt_pos))

        # Independent 1D timeline starting at 0 aids duration extrapolation
        aud_pos = torch.arange(audio_len, dtype=torch.long, device=device)
        aud_pos = aud_pos[None].expand(bsz, audio_len)
        aud_pos = torch.where(audio_patch_mask, aud_pos, torch.zeros_like(aud_pos))
        return txt_pos, aud_pos

    def get_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_flops(
        self,
        audio_tokens: int,
        text_len: int = 0,
        num_loops: int | None = None,
        n_exits: int = 1,
        training: bool = True,
    ) -> tuple[float, float]:
        from toy_audio.utils.flops import get_flop_estimator

        return get_flop_estimator(self).estimate(
            audio_tokens=audio_tokens,
            text_len=text_len,
            num_loops=num_loops,
            n_exits=n_exits,
            training=training,
        )

    def _decode_state(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        audio_freqs: tuple[torch.Tensor, torch.Tensor],
        text_freqs: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor,
        audio_mask_scale: torch.Tensor,
        text_mask_scale: torch.Tensor,
        skips: list[tuple[torch.Tensor, torch.Tensor]],
        audio_mask: torch.Tensor | None,
        bsz: int,
        t_patches: int,
        seq_len: int,
    ) -> torch.Tensor:
        for idx, block in enumerate(self.out_blocks):
            skip_tensors = skips[-1 - idx] if block.use_skip else None
            audio_tokens, text_tokens = block(
                audio_tokens,
                text_tokens,
                audio_freqs,
                text_freqs,
                skip=skip_tensors,
                attn_mask=attn_mask,
                audio_mask_scale=audio_mask_scale,
                text_mask_scale=text_mask_scale,
            )

        s = self.norm_final(audio_tokens)
        tokens = self.proj_out(s)  # [B, T_p, p * C_out]
        tokens = tokens.view(bsz, t_patches, self.patch_size, self.out_channels)
        out = tokens.permute(0, 3, 1, 2).reshape(bsz, self.out_channels, seq_len)
        if audio_mask is not None:
            out = out * audio_mask[:, None, :].to(out.dtype)
        return out

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        exit_loops: tuple[int, ...] = (),
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        n_loops = self.num_loops if num_loops is None else int(num_loops)
        if n_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {n_loops}")
        exits = sorted({int(r) for r in exit_loops})
        if any(not 1 <= r < n_loops for r in exits):
            raise ValueError(f"exit_loops must lie in [1, {n_loops})")

        bsz, _, seq_len = x.shape
        p = self.patch_size
        t_patches = seq_len // p

        audio_tokens = self.x_embedder(x).transpose(1, 2)  # [B, T_p, H]
        act_dtype = audio_tokens.dtype

        if audio_mask is None:
            audio_patch_mask = torch.ones(
                (bsz, t_patches), dtype=torch.bool, device=x.device
            )
        elif p == 1:
            audio_patch_mask = audio_mask.bool()
        else:
            audio_patch_mask = audio_mask.bool().view(bsz, t_patches, p).any(dim=-1)

        t_emb = self.time_embedding(t, x)
        time_token = self.time_token_proj(t_emb).unsqueeze(1)  # [B, 1, H]
        time_mask = torch.ones((bsz, 1), dtype=torch.bool, device=x.device)

        if encoder_hidden_states is not None:
            text_tokens = self.text_adapter(
                encoder_hidden_states, attention_mask=attention_mask
            )
            text_tokens = torch.cat([time_token, text_tokens], dim=1)
            text_mask = torch.cat([time_mask, attention_mask.bool()], dim=1)
        else:
            text_tokens = time_token
            text_mask = time_mask

        txt_pos, aud_pos = self._build_position_ids(text_mask, audio_patch_mask)
        t_cos, t_sin = self.rope_embedder(txt_pos)
        a_cos, a_sin = self.rope_embedder(aud_pos)
        text_freqs = (
            t_cos.to(act_dtype).unsqueeze(2),
            t_sin.to(act_dtype).unsqueeze(2),
        )
        audio_freqs = (
            a_cos.to(act_dtype).unsqueeze(2),
            a_sin.to(act_dtype).unsqueeze(2),
        )

        # At least time_token is True in keys, preventing softmax NaN
        attn_mask = torch.cat([audio_patch_mask, text_mask], dim=1)[:, None, None, :]
        audio_mask_scale = audio_patch_mask[:, :, None].to(act_dtype)
        text_mask_scale = text_mask[:, :, None].to(act_dtype)
        audio_tokens = audio_tokens * audio_mask_scale

        skips = []
        collect_skips = len(self.out_blocks) > 0
        for block in self.in_blocks:
            audio_tokens, text_tokens = block(
                audio_tokens,
                text_tokens,
                audio_freqs,
                text_freqs,
                attn_mask=attn_mask,
                audio_mask_scale=audio_mask_scale,
                text_mask_scale=text_mask_scale,
            )
            if collect_skips:
                skips.append((audio_tokens, text_tokens))

        core_blocks = (
            [self.mid_block] if self.mid_block is not None else self.mid_blocks
        )
        states = {}
        for r in range(1, n_loops + 1):
            for block in core_blocks:
                audio_tokens, text_tokens = block(
                    audio_tokens,
                    text_tokens,
                    audio_freqs,
                    text_freqs,
                    attn_mask=attn_mask,
                    audio_mask_scale=audio_mask_scale,
                    text_mask_scale=text_mask_scale,
                )
            if r in exits:
                states[r] = (audio_tokens, text_tokens)

        out = self._decode_state(
            audio_tokens,
            text_tokens,
            audio_freqs,
            text_freqs,
            attn_mask,
            audio_mask_scale,
            text_mask_scale,
            skips,
            audio_mask,
            bsz,
            t_patches,
            seq_len,
        )
        if not exits:
            return out
        decoded_exits = {
            r: self._decode_state(
                states[r][0],
                states[r][1],
                audio_freqs,
                text_freqs,
                attn_mask,
                audio_mask_scale,
                text_mask_scale,
                skips,
                audio_mask,
                bsz,
                t_patches,
                seq_len,
            )
            for r in exits
        }
        return out, decoded_exits
