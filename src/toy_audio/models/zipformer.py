import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_audio.models.layers import MixedPrecisionRMSNorm, TimeEmbeddings


def _swoosh_l(x: torch.Tensor) -> torch.Tensor:
    return F.softplus(x - 4.0) - 0.08 * x - 0.035


def _swoosh_r(x: torch.Tensor) -> torch.Tensor:
    return F.softplus(x - 1.0) - 0.08 * x - 0.31326168751822286


class SwooshL(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _swoosh_l(x)


class SwooshR(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _swoosh_r(x)


class BiasNorm(nn.Module):
    """Zipformer BiasNorm: preserves signal magnitude via bias anchor."""

    def __init__(self, num_channels: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.empty(num_channels).uniform_(-0.2, 0.2))
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        diff = x_f - self.bias.float()
        var = diff.pow(2).mean(dim=-1, keepdim=True) + self.eps
        scale = var.rsqrt() * self.log_scale.float().exp()
        return (x_f * scale).to(x.dtype)


class CompactRelPositionalEncoding(nn.Module):
    """Log-compressed atan relative positional encoding (compile-safe)."""

    def __init__(
        self,
        embed_dim: int,
        dropout_rate: float = 0.0,
        max_len: int = 2048,
        length_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be even, got {embed_dim}")
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(dropout_rate)
        self.length_factor = length_factor
        self.register_buffer("pe", self._build_pe(max_len), persistent=False)

    def _build_pe(
        self,
        seq_len: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        x = torch.arange(-(seq_len - 1), seq_len, device=device).float()
        x = x.unsqueeze(1)
        freqs = 1.0 + torch.arange(self.embed_dim // 2, device=device).float()

        comp = self.embed_dim**0.5
        x_comp = comp * x.sign() * ((x.abs() + comp).log() - math.log(comp))
        len_scale = self.length_factor * self.embed_dim / (2.0 * math.pi)
        x_atan = (x_comp / len_scale).atan()

        pe = torch.zeros(x.shape[0], self.embed_dim, device=device)
        pe[:, 0::2] = (x_atan * freqs).cos()
        pe[:, 1::2] = (x_atan * freqs).sin()
        pe[:, -1] = 1.0
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        needed = 2 * seq_len - 1
        if needed > self.pe.shape[0]:
            pe = self._build_pe(seq_len, device=x.device)
        else:
            center = self.pe.shape[0] // 2
            pe = self.pe[center - (seq_len - 1) : center + seq_len]
        return self.dropout(pe.to(dtype=x.dtype).unsqueeze(0))


class RelPositionMultiheadAttentionWeights(nn.Module):
    """Computes shared attention weights with relative position bias."""

    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.pos_head_dim = pos_head_dim
        self.dropout = dropout
        self.scale = query_head_dim**-0.5

        in_proj_dim = (2 * query_head_dim + pos_head_dim) * num_heads
        self.in_proj = nn.Linear(embed_dim, in_proj_dim)
        self.q_norm = MixedPrecisionRMSNorm(query_head_dim)
        self.k_norm = MixedPrecisionRMSNorm(query_head_dim)
        self.linear_pos = nn.Linear(pos_dim, num_heads * pos_head_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len, bsz, _ = x.shape
        h = self.num_heads
        q_dim = self.query_head_dim
        p_dim = self.pos_head_dim

        qkvp = self.in_proj(x)
        q_total = h * q_dim
        q = qkvp[..., :q_total]
        k = qkvp[..., q_total : 2 * q_total]
        p = qkvp[..., 2 * q_total :]

        q = self.q_norm(q.reshape(seq_len, bsz, h, q_dim))
        k = self.k_norm(k.reshape(seq_len, bsz, h, q_dim))
        # do we need to permute here?
        q = q.permute(2, 1, 0, 3)
        k = k.permute(2, 1, 3, 0)
        p = p.reshape(seq_len, bsz, h, p_dim).permute(2, 1, 0, 3)

        attn_scores = torch.matmul(q, k) * self.scale

        pos = self.linear_pos(pos_emb)
        pos = pos.reshape(-1, 2 * seq_len - 1, h, p_dim).permute(2, 0, 3, 1)
        pos_scores = torch.matmul(p, pos)

        # Convert relative offsets [-(T-1)..T-1] to [T, T] indices
        rows = torch.arange(seq_len - 1, -1, -1, device=x.device).unsqueeze(1)
        cols = torch.arange(seq_len, device=x.device).unsqueeze(0)
        idx = (
            (rows + cols).view(1, 1, seq_len, seq_len).expand(h, bsz, seq_len, seq_len)
        )
        pos_scores = torch.gather(pos_scores, dim=-1, index=idx)
        attn_scores = attn_scores + pos_scores

        if key_padding_mask is not None:
            mask = key_padding_mask.view(1, bsz, 1, seq_len)
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(attn_scores.float(), dim=-1).to(x.dtype)
        return F.dropout(weights, p=self.dropout, training=self.training)


class SelfAttention(nn.Module):
    """Value projection + aggregation using precomputed attn weights."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        value_head_dim: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.value_head_dim = value_head_dim
        self.in_proj = nn.Linear(embed_dim, num_heads * value_head_dim)
        self.out_proj = nn.Linear(num_heads * value_head_dim, embed_dim)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_weights: torch.Tensor,
    ) -> torch.Tensor:
        seq_len, bsz, _ = x.shape
        v = self.in_proj(x).reshape(seq_len, bsz, self.num_heads, self.value_head_dim)
        v = v.permute(2, 1, 0, 3)
        out = torch.matmul(attn_weights, v)
        out = out.permute(2, 1, 0, 3).reshape(
            seq_len, bsz, self.num_heads * self.value_head_dim
        )
        return self.out_proj(out)


class NonlinAttention(nn.Module):
    """Tanh-gated value aggregation reusing a single attention map."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.in_proj = nn.Linear(channels, hidden_channels * 3)
        self.out_norm = MixedPrecisionRMSNorm(hidden_channels)
        self.out_proj = nn.Linear(hidden_channels, channels)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_weights: torch.Tensor,
    ) -> torch.Tensor:
        seq_len, bsz, _ = x.shape
        s, v, y = self.in_proj(x).chunk(3, dim=-1)
        v = v * torch.tanh(s)

        num_heads = attn_weights.shape[0]
        v = v.reshape(seq_len, bsz, num_heads, -1).permute(2, 1, 0, 3)
        out = torch.matmul(attn_weights, v)
        out = out.permute(2, 1, 0, 3).reshape(seq_len, bsz, -1)
        return self.out_proj(self.out_norm(out) * y)


class FeedforwardModule(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        feedforward_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        # SiLU avoids SwooshL's -0.08 dead slope when Balancer is absent
        self.net = nn.Sequential(
            nn.Linear(embed_dim, feedforward_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, embed_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvolutionModule(nn.Module):
    """GLU-gated depthwise 1D convolution with padding zero-masking."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.in_proj = nn.Linear(channels, 2 * channels)
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.act = SwooshR()
        self.out_proj = nn.Linear(channels, channels)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x, gate = self.in_proj(x).chunk(2, dim=-1)
        x = (x * torch.sigmoid(gate)).permute(1, 2, 0)
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask[:, None, :], 0.0)
        x = self.depthwise_conv(x).permute(2, 0, 1)
        return self.out_proj(self.act(x))


class BypassModule(nn.Module):
    """Learnable per-channel interpolation between residual and out."""

    def __init__(self, embed_dim: int, init_scale: float = 0.9) -> None:
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), init_scale))

    def forward(
        self,
        src_orig: torch.Tensor,
        src: torch.Tensor,
    ) -> torch.Tensor:
        return src_orig + (src - src_orig) * self.bypass_scale


class Zipformer2EncoderLayer(nn.Module):
    """True Pre-RMSNorm Macaron Zipformer block reusing attn weights."""

    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        value_head_dim: int,
        feedforward_dim: int,
        cnn_module_kernel: int = 15,
        dropout: float = 0.0,
        use_conv: bool = True,
    ) -> None:
        super().__init__()
        self.norm_time = MixedPrecisionRMSNorm(embed_dim)
        self.norm_attn = MixedPrecisionRMSNorm(embed_dim)
        self.norm_ff1 = MixedPrecisionRMSNorm(embed_dim)
        self.norm_na = MixedPrecisionRMSNorm(embed_dim)
        self.norm_a1 = MixedPrecisionRMSNorm(embed_dim)
        self.norm_ff2 = MixedPrecisionRMSNorm(embed_dim)
        self.norm_a2 = MixedPrecisionRMSNorm(embed_dim)
        self.norm_ff3 = MixedPrecisionRMSNorm(embed_dim)

        self.self_attn_weights = RelPositionMultiheadAttentionWeights(
            embed_dim=embed_dim,
            pos_dim=pos_dim,
            num_heads=num_heads,
            query_head_dim=query_head_dim,
            pos_head_dim=pos_head_dim,
            dropout=0.0,
        )
        self.self_attn1 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.self_attn2 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.nonlin_attention = NonlinAttention(
            embed_dim, hidden_channels=(3 * embed_dim) // 4
        )

        self.feed_forward1 = FeedforwardModule(
            embed_dim, (feedforward_dim * 3) // 4, dropout
        )
        self.feed_forward2 = FeedforwardModule(embed_dim, feedforward_dim, dropout)
        self.feed_forward3 = FeedforwardModule(
            embed_dim, (feedforward_dim * 5) // 4, dropout
        )

        self.use_conv = use_conv
        if use_conv:
            self.norm_c1 = MixedPrecisionRMSNorm(embed_dim)
            self.norm_c2 = MixedPrecisionRMSNorm(embed_dim)
            self.conv_module1 = ConvolutionModule(embed_dim, cnn_module_kernel)
            self.conv_module2 = ConvolutionModule(embed_dim, cnn_module_kernel)

    def forward(
        self,
        src: torch.Tensor,
        pos_emb: torch.Tensor,
        time_emb: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if time_emb is not None:
            scale, shift = time_emb.chunk(2, dim=-1)
            src = src + self.norm_time(src) * scale + shift

        attn_weights = self.self_attn_weights(
            self.norm_attn(src),
            pos_emb=pos_emb,
            key_padding_mask=key_padding_mask,
        )

        src = src + self.feed_forward1(self.norm_ff1(src))
        src = src + self.nonlin_attention(self.norm_na(src), attn_weights[0:1])
        src = src + self.self_attn1(self.norm_a1(src), attn_weights)

        if self.use_conv:
            src = src + self.conv_module1(self.norm_c1(src), key_padding_mask)

        src = src + self.feed_forward2(self.norm_ff2(src))
        src = src + self.self_attn2(self.norm_a2(src), attn_weights)

        if self.use_conv:
            src = src + self.conv_module2(self.norm_c2(src), key_padding_mask)

        src = src + self.feed_forward3(self.norm_ff3(src))
        if key_padding_mask is not None:
            src = src.masked_fill(key_padding_mask.T.unsqueeze(-1), 0.0)
        return src


class Zipformer2Encoder(nn.Module):
    """Stack of Zipformer2EncoderLayer modules at one temporal rate."""

    def __init__(
        self,
        encoder_layer: nn.Module,
        num_layers: int,
        embed_dim: int,
        pos_dim: int,
        time_embed_dim: int = -1,
        pos_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder_pos = CompactRelPositionalEncoding(
            pos_dim, dropout_rate=pos_dropout
        )
        if time_embed_dim != -1:
            proj = nn.Linear(time_embed_dim, 2 * embed_dim)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.time_emb = nn.Sequential(nn.SiLU(), proj)
        else:
            self.time_emb = None
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        )

    def forward(
        self,
        src: torch.Tensor,
        time_emb: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pos_emb = self.encoder_pos(src)
        if self.time_emb is not None:
            time_emb = self.time_emb(time_emb)
        out = src
        for layer in self.layers:
            out = layer(
                out,
                pos_emb=pos_emb,
                time_emb=time_emb,
                key_padding_mask=key_padding_mask,
            )
        return out


class SimpleDownsample(nn.Module):
    """Learned softmax-weighted temporal downsampling."""

    def __init__(self, downsample: int) -> None:
        super().__init__()
        self.downsample = downsample
        self.bias = nn.Parameter(torch.zeros(downsample))

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        seq_len, bsz, channels = src.shape
        ds = self.downsample
        d_seq_len = (seq_len + ds - 1) // ds
        pad = d_seq_len * ds - seq_len

        extra = src[-1:].expand(pad, bsz, channels)
        src = torch.cat([src, extra], dim=0)
        src = src.reshape(d_seq_len, ds, bsz, channels)
        weights = self.bias.softmax(dim=0).view(1, ds, 1, 1)
        return (src * weights).sum(dim=1)


class SimpleUpsample(nn.Module):
    def __init__(self, upsample: int) -> None:
        super().__init__()
        self.upsample = upsample

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        seq_len, bsz, channels = src.shape
        src = src.unsqueeze(1).expand(seq_len, self.upsample, bsz, channels)
        return src.reshape(seq_len * self.upsample, bsz, channels)


class DownsampledZipformer2Encoder(nn.Module):
    """Wraps a Zipformer2Encoder with temporal downsampling & residual."""

    def __init__(self, encoder: nn.Module, dim: int, downsample: int) -> None:
        super().__init__()
        self.downsample_factor = downsample
        self.downsample = SimpleDownsample(downsample)
        self.encoder = encoder
        self.upsample = SimpleUpsample(downsample)
        # Start at 0 so coarse 2x features do not erase 1x fine details
        self.out_combiner = BypassModule(dim, init_scale=0.0)

    def forward(
        self,
        src: torch.Tensor,
        time_emb: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        src_orig = src
        seq_len, bsz, _ = src.shape
        ds = self.downsample_factor
        d_seq_len = (seq_len + ds - 1) // ds
        pad = d_seq_len * ds - seq_len

        ds_mask = None
        if key_padding_mask is not None:
            padded_mask = F.pad(key_padding_mask, (0, pad), value=True)
            ds_mask = padded_mask.view(bsz, d_seq_len, ds).all(dim=-1)

        src = self.downsample(src)
        src = self.encoder(src, time_emb=time_emb, key_padding_mask=ds_mask)
        src = self.upsample(src)[:seq_len]
        return self.out_combiner(src_orig, src)


class TTSZipformer(nn.Module):
    """Multi-rate U-Net Zipformer backbone operating on [B, T, C]."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        downsampling_factor: tuple[int, ...] = (1, 2, 4, 2, 1),
        num_encoder_layers: tuple[int, ...] = (2, 2, 4, 4, 4),
        cnn_module_kernel: tuple[int, ...] = (31, 15, 7, 15, 31),
        encoder_dim: int = 512,
        feedforward_dim: int = 1536,
        num_heads: int = 4,
        query_head_dim: int = 32,
        pos_head_dim: int = 4,
        value_head_dim: int = 12,
        pos_dim: int = 48,
        dropout: float = 0.0,
        use_time_embed: bool = True,
        time_embed_dim: int = 192,
        use_conv: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(downsampling_factor, int):
            downsampling_factor = (downsampling_factor,)
        n_stacks = len(downsampling_factor)

        def _to_tuple(val):
            if isinstance(val, int):
                return (val,) * n_stacks
            assert len(val) == n_stacks
            return tuple(val)

        num_encoder_layers = _to_tuple(num_encoder_layers)
        cnn_module_kernel = _to_tuple(cnn_module_kernel)

        self.use_time_embed = use_time_embed
        t_dim = time_embed_dim if use_time_embed else -1

        self.in_proj = nn.Linear(in_dim, encoder_dim)
        self.norm_final = MixedPrecisionRMSNorm(encoder_dim)
        self.out_proj = nn.Linear(encoder_dim, out_dim)
        if use_time_embed:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            self.time_embed = TimeEmbeddings(
                sinusoidal_dim=256, output_dim=time_embed_dim
            )
        else:
            self.time_embed = None

        encoders = []
        for i in range(n_stacks):
            layer = Zipformer2EncoderLayer(
                embed_dim=encoder_dim,
                pos_dim=pos_dim,
                num_heads=num_heads,
                query_head_dim=query_head_dim,
                pos_head_dim=pos_head_dim,
                value_head_dim=value_head_dim,
                feedforward_dim=feedforward_dim,
                cnn_module_kernel=cnn_module_kernel[i],
                dropout=dropout,
                use_conv=use_conv,
            )
            stack = Zipformer2Encoder(
                encoder_layer=layer,
                num_layers=num_encoder_layers[i],
                embed_dim=encoder_dim,
                pos_dim=pos_dim,
                time_embed_dim=t_dim,
                pos_dropout=dropout,
            )
            if downsampling_factor[i] != 1:
                stack = DownsampledZipformer2Encoder(
                    stack, dim=encoder_dim, downsample=downsampling_factor[i]
                )
            encoders.append(stack)

        self.encoders = nn.ModuleList(encoders)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        time_emb = None
        if self.time_embed is not None and t is not None:
            time_emb = self.time_embed(t, x).unsqueeze(0)

        h = self.in_proj(x.permute(1, 0, 2))
        if key_padding_mask is not None:
            h = h.masked_fill(key_padding_mask.T.unsqueeze(-1), 0.0)
        for enc in self.encoders:
            h = enc(h, time_emb=time_emb, key_padding_mask=key_padding_mask)
        out = self.out_proj(self.norm_final(h)).permute(1, 0, 2)
        if key_padding_mask is not None:
            out = out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return out


def average_upsample(
    text_embeds: torch.Tensor,
    text_mask: torch.Tensor,
    target_lens: torch.Tensor,
    max_t: int,
) -> torch.Tensor:
    """Uniformly stretch valid text tokens [B, L, D] to [B, max_t, D]."""
    bsz, _, dim = text_embeds.shape
    valid_n = text_mask.sum(dim=1).clamp(min=1)
    t_lens = target_lens.clamp(min=1)

    pos = torch.arange(max_t, device=text_embeds.device, dtype=torch.float32)
    ratio = valid_n.float() / t_lens.float()
    idx = torch.floor(pos[None, :] * ratio[:, None]).long()
    idx = torch.minimum(idx, (valid_n - 1)[:, None])
    idx = idx.unsqueeze(-1).expand(bsz, max_t, dim)
    return torch.gather(text_embeds, dim=1, index=idx)


class ZipformerTTS(nn.Module):
    """ZipVoice-style Flow Matching model over 1D audio latents [B, C, T]."""

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 32,
        text_embed_dim: int = 256,
        text_encoder_dim: int = 192,
        text_encoder_layers: int = 4,
        text_encoder_ffn_dim: int = 512,
        text_encoder_heads: int = 4,
        text_encoder_kernel: int = 9,
        text_cond_dim: int = 128,
        fm_decoder_dim: int = 512,
        fm_decoder_downsampling: tuple[int, ...] = (1,),
        fm_decoder_layers: tuple[int, ...] = (12,),
        fm_decoder_kernels: tuple[int, ...] = (15,),
        fm_decoder_ffn_dim: int = 1536,
        fm_decoder_heads: int = 8,
        query_head_dim: int = 32,
        value_head_dim: int = 32,
        pos_head_dim: int = 4,
        pos_dim: int = 48,
        time_embed_dim: int = 192,
        dropout: float = 0.0,
        is_conditional: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = 1
        self.is_conditional = is_conditional

        if is_conditional:
            self.text_encoder = TTSZipformer(
                in_dim=text_embed_dim,
                out_dim=text_cond_dim,
                downsampling_factor=(1,),
                num_encoder_layers=(text_encoder_layers,),
                cnn_module_kernel=(text_encoder_kernel,),
                encoder_dim=text_encoder_dim,
                feedforward_dim=text_encoder_ffn_dim,
                num_heads=text_encoder_heads,
                query_head_dim=query_head_dim,
                pos_head_dim=pos_head_dim,
                value_head_dim=value_head_dim,
                pos_dim=pos_dim,
                dropout=dropout,
                use_time_embed=False,
            )
            dec_in_dim = in_channels + text_cond_dim
        else:
            self.text_encoder = None
            dec_in_dim = in_channels

        self.fm_decoder = TTSZipformer(
            in_dim=dec_in_dim,
            out_dim=out_channels,
            downsampling_factor=fm_decoder_downsampling,
            num_encoder_layers=fm_decoder_layers,
            cnn_module_kernel=fm_decoder_kernels,
            encoder_dim=fm_decoder_dim,
            feedforward_dim=fm_decoder_ffn_dim,
            num_heads=fm_decoder_heads,
            query_head_dim=query_head_dim,
            pos_head_dim=pos_head_dim,
            value_head_dim=value_head_dim,
            pos_dim=pos_dim,
            dropout=dropout,
            use_time_embed=True,
            time_embed_dim=time_embed_dim,
        )

    def get_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, _, max_t = x.shape
        x_seq = x.transpose(1, 2)

        if audio_mask is not None:
            aud_pad_mask = ~audio_mask.bool()
            target_lens = audio_mask.sum(dim=1)
        else:
            aud_pad_mask = None
            target_lens = torch.full((bsz,), max_t, device=x.device, dtype=torch.long)

        if self.text_encoder is not None and encoder_hidden_states is not None:
            txt_pad_mask = (
                ~attention_mask.bool() if attention_mask is not None else None
            )
            txt_mask = (
                attention_mask.bool()
                if attention_mask is not None
                else torch.ones(
                    encoder_hidden_states.shape[:2],
                    dtype=torch.bool,
                    device=x.device,
                )
            )
            txt_feats = self.text_encoder(
                encoder_hidden_states,
                t=None,
                key_padding_mask=txt_pad_mask,
            )
            txt_aligned = average_upsample(
                txt_feats, txt_mask, target_lens, max_t=max_t
            )
            if audio_mask is not None:
                txt_aligned = txt_aligned * audio_mask[:, :, None].to(txt_aligned.dtype)
            dec_in = torch.cat([x_seq, txt_aligned], dim=-1)
        else:
            dec_in = x_seq

        out = self.fm_decoder(dec_in, t=t, key_padding_mask=aud_pad_mask).transpose(
            1, 2
        )
        if audio_mask is not None:
            out = out * audio_mask[:, None, :].to(out.dtype)
        return out
