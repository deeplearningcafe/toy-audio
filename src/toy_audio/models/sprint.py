import torch
import torch.nn as nn

from toy_audio.models.dit import LuminaNextDiTBlock, LuminaNextDit
from toy_audio.models.dual_stream import (
    DualStreamDiT,
    DualStreamDiTBlock,
    RotaryEmbedder1D,
)
from toy_audio.models.layers import (
    MixedPrecisionRMSNorm,
    TimeEmbeddings,
    TransformerTextAdapter,
)


def random_token_drop(
    x: torch.Tensor, drop_ratio: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly drop tokens from a 1D sequence [B, N, D]."""
    bsz, n_tok, dim = x.shape
    keep_k = max(1, min(int(round(n_tok * (1.0 - drop_ratio))), n_tok - 1))

    noise = torch.rand(bsz, n_tok, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :keep_k]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, dim))
    return x_masked, ids_keep, ids_restore


def structured_token_drop_1d(
    x: torch.Tensor, group_size: int = 4, keep_per_group: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1D local window subsampling to preserve uniform temporal coverage."""
    bsz, n_tok, dim = x.shape
    if n_tok % group_size != 0 or n_tok <= group_size:
        return random_token_drop(x, 1.0 - (keep_per_group / group_size))

    n_groups = n_tok // group_size
    noise = torch.rand(bsz, n_groups, group_size, device=x.device)
    local_keep = torch.argsort(noise, dim=-1)[:, :, :keep_per_group]

    offsets = torch.arange(n_groups, device=x.device).view(1, n_groups, 1) * group_size
    ids_keep = (offsets + local_keep).view(bsz, -1)
    keep_k = ids_keep.shape[1]

    mask_keep = torch.zeros(bsz, n_tok, dtype=torch.bool, device=x.device)
    mask_keep.scatter_(
        dim=1,
        index=ids_keep,
        src=torch.ones_like(ids_keep, dtype=torch.bool),
    )
    orig_idx = torch.arange(n_tok, device=x.device).unsqueeze(0)
    drop_prio = (~mask_keep).float() * n_tok + orig_idx.float() / (n_tok + 1)
    ids_drop = torch.argsort(drop_prio, dim=1, descending=True)[:, : n_tok - keep_k]

    ids_shuffle = torch.cat([ids_keep, ids_drop], dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, dim))
    return x_masked, ids_keep, ids_restore


def get_token_drop_indices_1d(
    x: torch.Tensor, drop_ratio: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select 1D structured dropping for standard ratios or random drop."""
    if drop_ratio == 0.75:
        return structured_token_drop_1d(x, group_size=4, keep_per_group=1)
    if drop_ratio == 0.50:
        return structured_token_drop_1d(x, group_size=2, keep_per_group=1)
    return random_token_drop(x, drop_ratio)


def restore_full_sequence(
    x_masked: torch.Tensor,
    ids_restore: torch.Tensor,
    mask_token: torch.Tensor,
) -> torch.Tensor:
    """Restore full sequence length by inserting learned mask tokens."""
    bsz, keep_k, dim = x_masked.shape
    n_tok = ids_restore.shape[1]
    mask_tokens = mask_token.to(x_masked.dtype).expand(bsz, n_tok - keep_k, dim)
    x_concat = torch.cat([x_masked, mask_tokens], dim=1)
    return torch.gather(
        x_concat, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, dim)
    )


class SprintLuminaNextDit(LuminaNextDit):
    """1D Single-Stream Lumina Next-DiT with SPRINT sparse middle stage."""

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
        encoder_depth: int = 2,
        decoder_depth: int = 2,
        drop_ratio: float = 0.75,
        residual_type: str = "concat_linear",
        cfg_mask_prob: float = 0.1,
        use_i1: bool = True,
        use_checkpointing: bool = True,
        use_rope_text_adapter: bool = False,
        norm_type: str = "rms_norm",
        activation_func: str = "swiglu",
        half_rope: bool = True,
        use_random_drop: bool = False,
    ):
        nn.Module.__init__(self)

        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.middle_depth = depth - encoder_depth - decoder_depth
        self.drop_ratio = drop_ratio
        self.residual_type = residual_type
        self.cfg_mask_prob = cfg_mask_prob
        self.use_i1 = use_i1
        self.use_checkpointing = use_checkpointing
        self.use_rope_text_adapter = use_rope_text_adapter
        self.half_rope = half_rope
        self.use_random_drop = use_random_drop

        self.x_embedder = nn.Conv1d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self._initialize_patch_embed()

        self.time_embedding = TimeEmbeddings(sinusoidal_dim=256, output_dim=hidden_size)
        self.head_dim = hidden_size // num_attention_heads
        self.rope_embedder = RotaryEmbedder1D(self.head_dim, half_rope=half_rope)

        if self.use_i1:
            self.time_token_proj = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden_size, hidden_size)
            )
            self.text_adapter = TransformerTextAdapter(
                in_channels=cross_attention_dim,
                hidden_size=hidden_size,
                num_layers=2,
                num_attention_heads=num_attention_heads,
                ffn_expansion_ratio=mlp_ratio,
                use_checkpointing=use_checkpointing,
                norm_type=norm_type,
                activation_func=activation_func,
            )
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
                        use_checkpointing=use_checkpointing,
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.cap_embedder = nn.Linear(cross_attention_dim, hidden_size)

        def make_blocks(n_layers: int) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    LuminaNextDiTBlock(
                        dim=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        mlp_ratio=mlp_ratio,
                        activation_func=activation_func,
                        eps=eps,
                        base_sequence_length=base_sequence_length,
                        use_i1=self.use_i1,
                        use_checkpointing=use_checkpointing,
                    )
                    for _ in range(n_layers)
                ]
            )

        self.encoder_blocks = make_blocks(self.encoder_depth)
        self.middle_blocks = make_blocks(self.middle_depth)
        self.decoder_blocks = make_blocks(self.decoder_depth)

        self.norm_out = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.proj_out = nn.Linear(hidden_size, patch_size * out_channels)
        self._zero_initialize_output()

        self.mask_token = nn.Parameter(torch.zeros(self.hidden_size))
        nn.init.normal_(self.mask_token, std=0.02)

        if self.residual_type == "concat_linear":
            self.renoise_linear = nn.Linear(self.hidden_size * 2, self.hidden_size)
            nn.init.xavier_uniform_(self.renoise_linear.weight)
            nn.init.zeros_(self.renoise_linear.bias)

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

        for block in self.encoder_blocks:
            hidden_states = block(
                hidden_states,
                temb=temb_arg,
                attention_mask=full_mask,
                rotary_emb=rotary_emb,
            )

        text_len = hidden_states.shape[1] - t_patches
        text_part = hidden_states[:, :text_len]
        aud_part = hidden_states[:, text_len:]
        aud_clone = aud_part.clone()

        text_mask = full_mask[:, :text_len]
        aud_mask = full_mask[:, text_len:]
        text_rot = rotary_emb[:, :text_len]
        aud_rot = rotary_emb[:, text_len:]

        should_drop = self.training and (self.drop_ratio > 0.0)
        if should_drop:
            if self.use_random_drop:
                aud_sparse, ids_keep, ids_restore = random_token_drop(
                    aud_part, self.drop_ratio
                )
            else:
                aud_sparse, ids_keep, ids_restore = get_token_drop_indices_1d(
                    aud_part, self.drop_ratio
                )
            aud_mask_sparse = torch.gather(aud_mask, dim=1, index=ids_keep)
            d_rot = aud_rot.shape[-1]
            aud_rot_sparse = torch.gather(
                aud_rot,
                dim=1,
                index=ids_keep.unsqueeze(-1).expand(-1, -1, d_rot),
            )
        else:
            aud_sparse = aud_part
            aud_mask_sparse = aud_mask
            aud_rot_sparse = aud_rot
            ids_restore = None

        hidden_sparse = torch.cat([text_part, aud_sparse], dim=1)
        mask_sparse = torch.cat([text_mask, aud_mask_sparse], dim=1)
        rot_sparse = torch.cat([text_rot, aud_rot_sparse], dim=1)

        for block in self.middle_blocks:
            hidden_sparse = block(
                hidden_sparse,
                temb=temb_arg,
                attention_mask=mask_sparse,
                rotary_emb=rot_sparse,
            )

        text_part_sparse = hidden_sparse[:, :text_len]
        aud_part_sparse = hidden_sparse[:, text_len:]

        mask_tok_3d = self.mask_token.to(act_dtype).view(1, 1, -1)
        if should_drop:
            aud_restored = restore_full_sequence(
                aud_part_sparse, ids_restore, mask_tok_3d
            )
        else:
            aud_restored = aud_part_sparse

        if self.training and self.cfg_mask_prob > 0:
            sample_mask = torch.rand(bsz, device=x.device) < self.cfg_mask_prob
            aud_restored = torch.where(
                sample_mask[:, None, None],
                mask_tok_3d.expand(bsz, t_patches, self.hidden_size),
                aud_restored,
            )

        if self.residual_type == "concat_linear":
            aud_restored = self.renoise_linear(
                torch.cat([aud_restored, aud_clone], dim=-1)
            )

        hidden_states = torch.cat([text_part_sparse, aud_restored], dim=1)
        for block in self.decoder_blocks:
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


class SprintDualStreamDiT(DualStreamDiT):
    """1D Dual-Stream DiT with SPRINT sparse middle stage and loops."""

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
        encoder_depth: int = 2,
        decoder_depth: int = 2,
        drop_ratio: float = 0.75,
        drop_target: str = "audio",
        residual_type: str = "concat_linear",
        cfg_mask_prob: float = 0.1,
        norm_type: str = "rms_norm",
        activation_func: str = "swiglu",
        skip_checkpointing_layers: int = 0,
        use_random_drop: bool = False,
        num_loops: int = 1,
        loop_split: tuple[int, int, int] | list[int] | None = None,
        use_xsa: bool | None = None,
        checkpoint_attn: bool | None = None,
        half_rope: bool = True,
    ):
        nn.Module.__init__(self)

        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if loop_split is None:
            pre = encoder_depth
            core = depth - encoder_depth - decoder_depth
            post = decoder_depth
        else:
            if len(loop_split) != 3:
                raise ValueError(f"loop_split must have 3 ints, got {loop_split}")
            pre, core, post = (int(n) for n in loop_split)

        mid_pre = pre - encoder_depth
        mid_post = post - decoder_depth
        if mid_pre < 0 or core < 1 or mid_post < 0:
            raise ValueError(
                f"Invalid loop_split: mid_pre={mid_pre}, "
                f"core={core}, mid_post={mid_post}"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_checkpointing = use_checkpointing
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.num_loops = int(num_loops)
        self.loop_split = (pre, core, post)
        self.mid_pre = mid_pre
        self.core = core
        self.mid_post = mid_post
        self.middle_depth = mid_pre + core + mid_post
        self.use_xsa = bool(self.num_loops > 1 if use_xsa is None else use_xsa)
        self.checkpoint_attn = bool(
            self.num_loops > 1 if checkpoint_attn is None else checkpoint_attn
        )
        self.drop_ratio = drop_ratio
        self.drop_target = drop_target
        self.residual_type = residual_type
        self.cfg_mask_prob = cfg_mask_prob
        self.skip_checkpointing_layers = skip_checkpointing_layers
        self.use_random_drop = use_random_drop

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

        ta_layers = 2
        self.text_adapter = TransformerTextAdapter(
            in_channels=text_embed_dim,
            hidden_size=hidden_size,
            num_layers=ta_layers,
            num_attention_heads=num_heads,
            ffn_expansion_ratio=mlp_ratio,
            use_checkpointing=should_ckpt(idx),
            norm_type=norm_type,
            activation_func=activation_func,
        )
        idx += ta_layers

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
                    half_rope=half_rope,
                )
                for i in range(self.encoder_depth)
            ]
        )
        idx += self.encoder_depth

        core_end = self.mid_pre + self.core
        self.mid_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_checkpointing=should_ckpt(idx + i),
                    use_xsa=self.use_xsa and (self.mid_pre <= i < core_end),
                    checkpoint_attn=(
                        self.checkpoint_attn and (self.mid_pre <= i < core_end)
                    ),
                    half_rope=half_rope,
                )
                for i in range(self.middle_depth)
            ]
        )
        idx += self.middle_depth

        self.out_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_skip=(i < self.encoder_depth),
                    use_checkpointing=should_ckpt(idx + i),
                    update_text=(i < self.decoder_depth - 1),
                    half_rope=half_rope,
                )
                for i in range(self.decoder_depth)
            ]
        )

        self.norm_final = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.proj_out = nn.Linear(hidden_size, patch_size * out_channels)
        self._zero_initialize_output()

        self.mask_token_audio = nn.Parameter(torch.zeros(self.hidden_size))
        self.mask_token_text = nn.Parameter(torch.zeros(self.hidden_size))
        nn.init.normal_(self.mask_token_audio, std=0.02)
        nn.init.normal_(self.mask_token_text, std=0.02)

        if self.residual_type == "concat_linear":
            self.renoise_linear_audio = nn.Linear(
                self.hidden_size * 2, self.hidden_size
            )
            self.renoise_linear_text = nn.Linear(self.hidden_size * 2, self.hidden_size)
            nn.init.xavier_uniform_(self.renoise_linear_audio.weight)
            nn.init.xavier_uniform_(self.renoise_linear_text.weight)
            nn.init.zeros_(self.renoise_linear_audio.bias)
            nn.init.zeros_(self.renoise_linear_text.bias)

        if len(self.out_blocks) > 0:
            last_blk = self.out_blocks[-1]
            for p in last_blk.attn.proj_text.parameters():
                p.requires_grad = False
            for p in last_blk.mlp_text.parameters():
                p.requires_grad = False

        if self.drop_target not in ("text", "both"):
            self.mask_token_text.requires_grad = False
            if hasattr(self, "renoise_linear_text"):
                for p in self.renoise_linear_text.parameters():
                    p.requires_grad = False

        if self.drop_target not in ("audio", "both"):
            self.mask_token_audio.requires_grad = False
            if hasattr(self, "renoise_linear_audio"):
                for p in self.renoise_linear_audio.parameters():
                    p.requires_grad = False

    def _drop_tokens(
        self,
        tokens: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
        is_audio: bool = False,
    ):
        if is_audio and not self.use_random_drop:
            tok_sparse, ids_keep, ids_restore = get_token_drop_indices_1d(
                tokens, self.drop_ratio
            )
        else:
            tok_sparse, ids_keep, ids_restore = random_token_drop(
                tokens, self.drop_ratio
            )

        cos, sin = freqs
        d_half = cos.shape[-1]
        idx = ids_keep.unsqueeze(-1).expand(-1, -1, d_half)
        freqs_sparse = (
            torch.gather(cos, dim=1, index=idx),
            torch.gather(sin, dim=1, index=idx),
        )
        return tok_sparse, freqs_sparse, ids_keep, ids_restore

    def _decode_state(
        self,
        aud_sparse: torch.Tensor,
        txt_sparse: torch.Tensor,
        aud_freqs_sparse: tuple[torch.Tensor, torch.Tensor],
        txt_freqs_sparse: tuple[torch.Tensor, torch.Tensor],
        attn_mask_sparse: torch.Tensor,
        aud_mask_sparse_scale: torch.Tensor,
        txt_mask_sparse_scale: torch.Tensor,
        aud_clone: torch.Tensor,
        txt_clone: torch.Tensor,
        aud_freqs: tuple[torch.Tensor, torch.Tensor],
        txt_freqs: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor,
        aud_mask_scale: torch.Tensor,
        txt_mask_scale: torch.Tensor,
        skips: list[tuple[torch.Tensor, torch.Tensor]],
        aud_ids_restore: torch.Tensor | None,
        txt_ids_restore: torch.Tensor | None,
        mask_aud_3d: torch.Tensor,
        mask_txt_3d: torch.Tensor,
        sample_mask: torch.Tensor | None,
        audio_mask: torch.Tensor | None,
        bsz: int,
        t_patches: int,
        seq_len: int,
    ) -> torch.Tensor:
        core_end = self.mid_pre + self.core
        for idx in range(core_end, self.middle_depth):
            aud_sparse, txt_sparse = self.mid_blocks[idx](
                aud_sparse,
                txt_sparse,
                aud_freqs_sparse,
                txt_freqs_sparse,
                attn_mask=attn_mask_sparse,
                audio_mask_scale=aud_mask_sparse_scale,
                text_mask_scale=txt_mask_sparse_scale,
            )

        if aud_ids_restore is not None:
            audio_tokens = restore_full_sequence(
                aud_sparse, aud_ids_restore, mask_aud_3d
            )
        else:
            audio_tokens = aud_sparse

        if txt_ids_restore is not None:
            text_tokens = restore_full_sequence(
                txt_sparse, txt_ids_restore, mask_txt_3d
            )
        else:
            text_tokens = txt_sparse

        if sample_mask is not None:
            drop_b = sample_mask[:, None, None]
            if self.drop_target in ("audio", "both"):
                audio_tokens = torch.where(
                    drop_b,
                    mask_aud_3d.expand(bsz, audio_tokens.shape[1], self.hidden_size),
                    audio_tokens,
                )
            if self.drop_target in ("text", "both"):
                text_tokens = torch.where(
                    drop_b,
                    mask_txt_3d.expand(bsz, text_tokens.shape[1], self.hidden_size),
                    text_tokens,
                )

        if self.residual_type == "concat_linear":
            if self.drop_target in ("audio", "both"):
                audio_tokens = self.renoise_linear_audio(
                    torch.cat([audio_tokens, aud_clone], dim=-1)
                )
            if self.drop_target in ("text", "both"):
                text_tokens = self.renoise_linear_text(
                    torch.cat([text_tokens, txt_clone], dim=-1)
                )

        for idx, block in enumerate(self.out_blocks):
            skip_tensors = (
                skips[-1 - idx] if (block.use_skip and idx < len(skips)) else None
            )
            audio_tokens, text_tokens = block(
                audio_tokens,
                text_tokens,
                aud_freqs,
                txt_freqs,
                skip=skip_tensors,
                attn_mask=attn_mask,
                audio_mask_scale=aud_mask_scale,
                text_mask_scale=txt_mask_scale,
            )

        tokens = self.proj_out(self.norm_final(audio_tokens))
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

        audio_tokens = self.x_embedder(x).transpose(1, 2)
        act_dtype = audio_tokens.dtype

        if audio_mask is None:
            aud_patch_mask = torch.ones(
                (bsz, t_patches), dtype=torch.bool, device=x.device
            )
        elif p == 1:
            aud_patch_mask = audio_mask.bool()
        else:
            aud_patch_mask = audio_mask.bool().view(bsz, t_patches, p).any(dim=-1)

        t_emb = self.time_embedding(t, x)
        time_token = self.time_token_proj(t_emb).unsqueeze(1)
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

        txt_pos, aud_pos = self._build_position_ids(text_mask, aud_patch_mask)
        t_cos, t_sin = self.rope_embedder(txt_pos)
        a_cos, a_sin = self.rope_embedder(aud_pos)
        txt_freqs = (t_cos.to(act_dtype), t_sin.to(act_dtype))
        aud_freqs = (a_cos.to(act_dtype), a_sin.to(act_dtype))

        attn_mask = torch.cat([aud_patch_mask, text_mask], dim=1)[:, None, None, :]
        aud_mask_scale = aud_patch_mask[:, :, None].to(act_dtype)
        txt_mask_scale = text_mask[:, :, None].to(act_dtype)
        audio_tokens = audio_tokens * aud_mask_scale

        skips = []
        collect_skips = len(self.out_blocks) > 0
        aud_freqs_4d = (aud_freqs[0].unsqueeze(2), aud_freqs[1].unsqueeze(2))
        txt_freqs_4d = (txt_freqs[0].unsqueeze(2), txt_freqs[1].unsqueeze(2))

        for block in self.in_blocks:
            audio_tokens, text_tokens = block(
                audio_tokens,
                text_tokens,
                aud_freqs_4d,
                txt_freqs_4d,
                attn_mask=attn_mask,
                audio_mask_scale=aud_mask_scale,
                text_mask_scale=txt_mask_scale,
            )
            if collect_skips:
                skips.append((audio_tokens, text_tokens))

        mask_aud_3d = self.mask_token_audio.to(act_dtype).view(1, 1, -1)
        mask_txt_3d = self.mask_token_text.to(act_dtype).view(1, 1, -1)
        aud_clone = audio_tokens.clone()
        txt_clone = text_tokens.clone()

        should_drop = self.training and (self.drop_ratio > 0.0)
        aud_ids_restore = None
        txt_ids_restore = None

        if should_drop:
            if self.drop_target in ("audio", "both"):
                (
                    aud_sparse,
                    aud_freqs_sp,
                    aud_ids_keep,
                    aud_ids_restore,
                ) = self._drop_tokens(audio_tokens, aud_freqs, is_audio=True)
                aud_mask_sp = torch.gather(aud_patch_mask, dim=1, index=aud_ids_keep)
                aud_mask_sp_scale = aud_mask_sp[:, :, None].to(act_dtype)
            else:
                aud_sparse = audio_tokens
                aud_freqs_sp = aud_freqs
                aud_mask_sp = aud_patch_mask
                aud_mask_sp_scale = aud_mask_scale

            if self.drop_target in ("text", "both"):
                (
                    txt_sparse,
                    txt_freqs_sp,
                    txt_ids_keep,
                    txt_ids_restore,
                ) = self._drop_tokens(text_tokens, txt_freqs, is_audio=False)
                txt_mask_sp = torch.gather(text_mask, dim=1, index=txt_ids_keep)
                txt_mask_sp_scale = txt_mask_sp[:, :, None].to(act_dtype)
            else:
                txt_sparse = text_tokens
                txt_freqs_sp = txt_freqs
                txt_mask_sp = text_mask
                txt_mask_sp_scale = txt_mask_scale

            attn_mask_sp = torch.cat([aud_mask_sp, txt_mask_sp], dim=1)[
                :, None, None, :
            ]
        else:
            aud_sparse = audio_tokens
            aud_freqs_sp = aud_freqs
            aud_mask_sp_scale = aud_mask_scale
            txt_sparse = text_tokens
            txt_freqs_sp = txt_freqs
            txt_mask_sp_scale = txt_mask_scale
            attn_mask_sp = attn_mask

        aud_freqs_sp_4d = (
            aud_freqs_sp[0].unsqueeze(2),
            aud_freqs_sp[1].unsqueeze(2),
        )
        txt_freqs_sp_4d = (
            txt_freqs_sp[0].unsqueeze(2),
            txt_freqs_sp[1].unsqueeze(2),
        )

        core_end = self.mid_pre + self.core
        for idx in range(self.mid_pre):
            aud_sparse, txt_sparse = self.mid_blocks[idx](
                aud_sparse,
                txt_sparse,
                aud_freqs_sp_4d,
                txt_freqs_sp_4d,
                attn_mask=attn_mask_sp,
                audio_mask_scale=aud_mask_sp_scale,
                text_mask_scale=txt_mask_sp_scale,
            )

        states = {}
        for r in range(1, n_loops + 1):
            for idx in range(self.mid_pre, core_end):
                aud_sparse, txt_sparse = self.mid_blocks[idx](
                    aud_sparse,
                    txt_sparse,
                    aud_freqs_sp_4d,
                    txt_freqs_sp_4d,
                    attn_mask=attn_mask_sp,
                    audio_mask_scale=aud_mask_sp_scale,
                    text_mask_scale=txt_mask_sp_scale,
                )
            if r in exits:
                states[r] = (aud_sparse, txt_sparse)

        sample_mask = None
        if self.training and self.cfg_mask_prob > 0:
            sample_mask = torch.rand(bsz, device=x.device) < self.cfg_mask_prob

        decode_args = (
            aud_freqs_sp_4d,
            txt_freqs_sp_4d,
            attn_mask_sp,
            aud_mask_sp_scale,
            txt_mask_sp_scale,
            aud_clone,
            txt_clone,
            aud_freqs_4d,
            txt_freqs_4d,
            attn_mask,
            aud_mask_scale,
            txt_mask_scale,
            skips,
            aud_ids_restore,
            txt_ids_restore,
            mask_aud_3d,
            mask_txt_3d,
            sample_mask,
            audio_mask,
            bsz,
            t_patches,
            seq_len,
        )
        out = self._decode_state(aud_sparse, txt_sparse, *decode_args)
        if not exits:
            return out
        decoded_exits = {
            r: self._decode_state(states[r][0], states[r][1], *decode_args)
            for r in exits
        }
        return out, decoded_exits
