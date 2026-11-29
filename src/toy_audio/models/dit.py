import torch
import torch.nn as nn

from toy_audio.models.dual_stream import RotaryEmbedder1D
from toy_audio.models.layers import (
    Attention,
    Feedforward,
    MixedPrecisionRMSNorm,
    TimeEmbeddings,
    TransformerTextAdapter,
)


class LuminaRMSNormZero(nn.Module):
    """Adaptive RMSNorm returning modulated states and gates."""

    def __init__(self, embedding_dim: int, eps: float = 1e-5):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 4 * embedding_dim, bias=True)
        self.norm = MixedPrecisionRMSNorm(embedding_dim, eps=eps)

    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        emb = self.linear(self.silu(emb))
        scale_msa, gate_msa, scale_mlp, gate_mlp = emb.chunk(4, dim=1)
        x = self.norm(x) * (1 + scale_msa[:, None, :])
        return x, gate_msa, scale_mlp, gate_mlp


class LuminaNextDiTBlock(nn.Module):
    """Single-stream DiT block with Sandwich Normalization."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        num_kv_heads: int,
        mlp_ratio: float = 4.0,
        activation_func: str = "swiglu",
        eps: float = 1e-5,
        base_sequence_length: int | None = None,
        use_i1: bool = False,
        use_skip: bool = False,
        use_checkpointing: bool = True,
    ):
        super().__init__()
        self.use_i1 = use_i1
        self.use_skip = use_skip
        self.use_checkpointing = use_checkpointing

        if use_skip:
            self.skip_linear = nn.Linear(2 * dim, dim)

        if not use_i1:
            self.norm1 = LuminaRMSNormZero(embedding_dim=dim, eps=eps)
        else:
            self.norm1 = MixedPrecisionRMSNorm(dim, eps=eps)

        self.attn1 = Attention(
            in_channels=dim,
            num_attention_heads=num_attention_heads,
            kv_num_heads=num_kv_heads,
            qk_norm="rms_norm",
            eps=eps,
            base_sequence_length=base_sequence_length,
        )

        self.norm2 = MixedPrecisionRMSNorm(dim, eps=eps)
        self.ffn_norm1 = MixedPrecisionRMSNorm(dim, eps=eps)
        self.feed_forward = Feedforward(
            in_channels=dim,
            expansion_ratio=mlp_ratio,
            activation_func=activation_func,
        )
        self.ffn_norm2 = MixedPrecisionRMSNorm(dim, eps=eps)

    def _checkpoint(self, module, *args, **kwargs):
        if self.use_checkpointing:
            return torch.utils.checkpoint.checkpoint(
                module, *args, **kwargs, use_reentrant=False
            )
        return module(*args, **kwargs)

    def _run_skip(
        self,
        hidden_states: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        return self.skip_linear(torch.cat([hidden_states, skip], dim=-1))

    def _run_post_attn_i1(
        self,
        residual: torch.Tensor,
        attn_output: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = residual + self.norm2(attn_output)
        mlp_input = self.ffn_norm1(hidden_states)
        mlp_output = self.feed_forward(mlp_input)
        return hidden_states + self.ffn_norm2(mlp_output)

    def _run_post_attn_adaln(
        self,
        residual: torch.Tensor,
        attn_output: torch.Tensor,
        gate_msa: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = residual + gate_msa.unsqueeze(1).tanh() * self.norm2(
            attn_output
        )
        mlp_input = self.ffn_norm1(hidden_states) * (1 + scale_mlp.unsqueeze(1))
        mlp_output = self.feed_forward(mlp_input)
        return hidden_states + gate_mlp.unsqueeze(1).tanh() * self.ffn_norm2(mlp_output)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        skip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_skip and skip is not None:
            hidden_states = self._checkpoint(self._run_skip, hidden_states, skip)

        residual = hidden_states
        if not self.use_i1:
            norm_states, gate_msa, scale_mlp, gate_mlp = self.norm1(hidden_states, temb)
            attn_output = self.attn1(
                norm_states,
                attention_mask=attention_mask,
                image_rotary_emb=rotary_emb,
            )
            return self._checkpoint(
                self._run_post_attn_adaln,
                residual,
                attn_output,
                gate_msa,
                scale_mlp,
                gate_mlp,
            )

        norm_states = self.norm1(hidden_states)
        attn_output = self.attn1(
            norm_states,
            attention_mask=attention_mask,
            image_rotary_emb=rotary_emb,
        )
        return self._checkpoint(
            self._run_post_attn_i1,
            residual,
            attn_output,
        )


class LuminaNextDit(nn.Module):
    """1D Single-Stream DiT for continuous audio latents and text."""

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 32,
        out_channels: int = 32,
        hidden_size: int = 768,
        depth: int = 16,
        num_attention_heads: int = 12,
        num_kv_heads: int = 4,
        mlp_ratio: float = 4.0,
        cross_attention_dim: int = 256,
        base_sequence_length: int | None = None,
        eps: float = 1e-5,
        use_i1: bool = True,
        use_skip: bool = False,
        use_checkpointing: bool = True,
        use_rope_text_adapter: bool = False,
        norm_type: str = "rms_norm",
        activation_func: str = "swiglu",
        skip_checkpointing_layers: int = 0,
        half_rope: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.use_i1 = use_i1
        self.use_skip = use_skip
        self.use_checkpointing = use_checkpointing
        self.skip_checkpointing_layers = skip_checkpointing_layers
        self.use_rope_text_adapter = use_rope_text_adapter
        self.half_rope = half_rope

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

        head_dim = hidden_size // num_attention_heads
        self.head_dim = head_dim
        self.rope_embedder = RotaryEmbedder1D(head_dim, half_rope=half_rope)

        if self.use_i1:
            self.time_token_proj = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden_size, hidden_size)
            )
            ta_layers = 2
            self.text_adapter = TransformerTextAdapter(
                in_channels=cross_attention_dim,
                hidden_size=hidden_size,
                num_layers=ta_layers,
                num_attention_heads=num_attention_heads,
                ffn_expansion_ratio=mlp_ratio,
                use_checkpointing=should_ckpt(idx),
                norm_type=norm_type,
                activation_func=activation_func,
            )
            idx += ta_layers

            refiner_layers = 2
            self.audio_refiner = nn.ModuleList(
                [
                    LuminaNextDiTBlock(
                        dim=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        mlp_ratio=mlp_ratio,
                        activation_func=activation_func,
                        eps=eps,
                        base_sequence_length=None,
                        use_i1=True,
                        use_checkpointing=should_ckpt(idx + i),
                    )
                    for i in range(refiner_layers)
                ]
            )
            idx += refiner_layers
        else:
            self.cap_embedder = nn.Linear(cross_attention_dim, hidden_size)

        if self.use_skip:
            num_in = depth // 2
            in_start = idx
            self.in_blocks = nn.ModuleList(
                [
                    LuminaNextDiTBlock(
                        dim=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        mlp_ratio=mlp_ratio,
                        activation_func=activation_func,
                        eps=eps,
                        base_sequence_length=base_sequence_length,
                        use_i1=use_i1,
                        use_checkpointing=should_ckpt(in_start + i),
                    )
                    for i in range(num_in)
                ]
            )
            idx += num_in

            self.mid_block = LuminaNextDiTBlock(
                dim=hidden_size,
                num_attention_heads=num_attention_heads,
                num_kv_heads=num_kv_heads,
                mlp_ratio=mlp_ratio,
                activation_func=activation_func,
                eps=eps,
                base_sequence_length=base_sequence_length,
                use_i1=use_i1,
                use_checkpointing=should_ckpt(idx),
            )
            idx += 1

            out_start = idx
            self.out_blocks = nn.ModuleList(
                [
                    LuminaNextDiTBlock(
                        dim=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        mlp_ratio=mlp_ratio,
                        activation_func=activation_func,
                        eps=eps,
                        base_sequence_length=base_sequence_length,
                        use_i1=use_i1,
                        use_skip=True,
                        use_checkpointing=should_ckpt(out_start + i),
                    )
                    for i in range(num_in)
                ]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    LuminaNextDiTBlock(
                        dim=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        mlp_ratio=mlp_ratio,
                        activation_func=activation_func,
                        eps=eps,
                        base_sequence_length=base_sequence_length,
                        use_i1=use_i1,
                        use_checkpointing=should_ckpt(idx + i),
                    )
                    for i in range(depth)
                ]
            )

        self.norm_out = MixedPrecisionRMSNorm(hidden_size, eps=eps)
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

    def get_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build_1d_rotary(
        self,
        pos_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pack 1D (or Half-RoPE) freqs into [B, SeqLen, 2 * head_dim]."""
        cos_r, sin_r = self.rope_embedder(pos_ids)
        if self.half_rope:
            # Pad unrotated half-dims with cos=1, sin=0 in chunk(2) layout
            pass_dim = (self.head_dim // 2) - cos_r.shape[-1]
            ones = torch.ones(
                (*cos_r.shape[:-1], pass_dim),
                device=cos_r.device,
                dtype=cos_r.dtype,
            )
            zeros = torch.zeros_like(ones)
            cos_r = torch.cat([cos_r, ones], dim=-1)
            sin_r = torch.cat([sin_r, zeros], dim=-1)

        cos_full = torch.cat([cos_r, cos_r], dim=-1)
        sin_full = torch.cat([sin_r, sin_r], dim=-1)
        return torch.cat([cos_full, sin_full], dim=-1).to(dtype)

    def _build_position_ids(
        self,
        text_mask: torch.Tensor | None,
        audio_patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, audio_len = audio_patch_mask.shape
        device = audio_patch_mask.device
        aud_pos = torch.arange(audio_len, dtype=torch.long, device=device)[None].expand(
            bsz, audio_len
        )

        if text_mask is None:
            return torch.where(audio_patch_mask, aud_pos, torch.zeros_like(aud_pos))

        text_len = text_mask.shape[1]
        txt_pos = torch.arange(text_len, dtype=torch.long, device=device)[None].expand(
            bsz, text_len
        )
        txt_pos = torch.where(text_mask.bool(), txt_pos, torch.zeros_like(txt_pos))

        # Offset audio timeline after valid text tokens in shared QKV space
        text_offsets = text_mask.sum(dim=1, dtype=torch.long)[:, None]
        aud_pos = torch.where(
            audio_patch_mask, aud_pos + text_offsets, torch.zeros_like(aud_pos)
        )
        return torch.cat([txt_pos, aud_pos], dim=1)

    def _get_audio_patch_mask(
        self,
        audio_mask: torch.Tensor | None,
        bsz: int,
        t_patches: int,
        device: torch.device,
    ) -> torch.Tensor:
        if audio_mask is None:
            return torch.ones((bsz, t_patches), dtype=torch.bool, device=device)
        if self.patch_size == 1:
            return audio_mask.bool()
        return audio_mask.bool().view(bsz, t_patches, self.patch_size).any(dim=-1)

    def _unpatchify_1d(
        self,
        tokens: torch.Tensor,
        bsz: int,
        t_patches: int,
        seq_len: int,
        audio_mask: torch.Tensor | None,
    ) -> torch.Tensor:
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
    ) -> torch.Tensor:
        bsz, _, seq_len = x.shape
        t_patches = seq_len // self.patch_size

        audio_tokens = self.x_embedder(x).transpose(1, 2)
        act_dtype = audio_tokens.dtype
        audio_patch_mask = self._get_audio_patch_mask(
            audio_mask, bsz, t_patches, x.device
        )
        t_emb = self.time_embedding(t, x)

        if self.use_i1:
            time_token = self.time_token_proj(t_emb).unsqueeze(1)
            time_mask = torch.ones((bsz, 1), dtype=torch.bool, device=x.device)

            if encoder_hidden_states is not None:
                if attention_mask is None:
                    attention_mask = torch.ones(
                        (bsz, encoder_hidden_states.shape[1]),
                        dtype=torch.bool,
                        device=x.device,
                    )
                full_text_mask = torch.cat([time_mask, attention_mask.bool()], dim=1)
            else:
                full_text_mask = time_mask

            pos_ids = self._build_position_ids(full_text_mask, audio_patch_mask)
            rotary_emb = self._build_1d_rotary(pos_ids, act_dtype)
            txt_len = full_text_mask.shape[1]

            if encoder_hidden_states is not None:
                text_rot = (
                    rotary_emb[:, 1:txt_len] if self.use_rope_text_adapter else None
                )
                text_tokens = self.text_adapter(
                    encoder_hidden_states,
                    attention_mask=attention_mask,
                    text_rotary_emb=text_rot,
                )
                text_tokens = torch.cat([time_token, text_tokens], dim=1)
            else:
                text_tokens = time_token

            audio_rot = rotary_emb[:, txt_len:]
            for block in self.audio_refiner:
                audio_tokens = block(
                    audio_tokens,
                    attention_mask=audio_patch_mask,
                    rotary_emb=audio_rot,
                )

            hidden_states = torch.cat([text_tokens, audio_tokens], dim=1)
            full_mask = torch.cat([full_text_mask, audio_patch_mask], dim=1)
            temb_arg = None
        else:
            if encoder_hidden_states is not None:
                if attention_mask is None:
                    attention_mask = torch.ones(
                        (bsz, encoder_hidden_states.shape[1]),
                        dtype=torch.bool,
                        device=x.device,
                    )
                text_tokens = self.cap_embedder(encoder_hidden_states)
                hidden_states = torch.cat([text_tokens, audio_tokens], dim=1)
                text_mask = attention_mask.bool()
                full_mask = torch.cat([text_mask, audio_patch_mask], dim=1)
            else:
                hidden_states = audio_tokens
                text_mask = None
                full_mask = audio_patch_mask

            pos_ids = self._build_position_ids(text_mask, audio_patch_mask)
            rotary_emb = self._build_1d_rotary(pos_ids, act_dtype)
            temb_arg = t_emb

        if self.use_skip:
            skips = []
            for block in self.in_blocks:
                hidden_states = block(
                    hidden_states,
                    temb=temb_arg,
                    attention_mask=full_mask,
                    rotary_emb=rotary_emb,
                )
                skips.append(hidden_states)

            hidden_states = self.mid_block(
                hidden_states,
                temb=temb_arg,
                attention_mask=full_mask,
                rotary_emb=rotary_emb,
            )

            for block in self.out_blocks:
                hidden_states = block(
                    hidden_states,
                    temb=temb_arg,
                    attention_mask=full_mask,
                    rotary_emb=rotary_emb,
                    skip=skips.pop(),
                )
        else:
            for block in self.blocks:
                hidden_states = block(
                    hidden_states,
                    temb=temb_arg,
                    attention_mask=full_mask,
                    rotary_emb=rotary_emb,
                )

        hidden_states = hidden_states[:, -t_patches:]
        hidden_states = self.norm_out(hidden_states)
        hidden_states = self.proj_out(hidden_states)
        return self._unpatchify_1d(hidden_states, bsz, t_patches, seq_len, audio_mask)
