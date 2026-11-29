import torch
import torch.nn as nn
import copy
import contextlib

from toy_audio.data.tokenizer import KanaTokenizer


class EMAModel:
    """
    Maintains an Exponential Moving Average of the model's parameters.
    Includes a context manager to seamlessly swap weights for evaluation.
    """

    def __init__(
        self, model: nn.Module = None, decay: float = 0.9999, use_ema: bool = True
    ):
        self.decay = decay
        self.use_ema = use_ema
        self.ema_model = None

        if self.use_ema and model is not None:
            self.initialize(model)

    def initialize(self, model: nn.Module):
        """Lazily initializes the EMA model weights to save memory."""
        if self.ema_model is None:
            self.ema_model = copy.deepcopy(model)
            self.ema_model.requires_grad_(False)
            self.ema_model.eval()
            self.use_ema = True

    @torch.no_grad()
    def update(self, model: nn.Module):
        if not self.use_ema or self.ema_model is None:
            return

        # Extract uncompiled model to ensure parameter structures match perfectly
        uncompiled_model = getattr(model, "_orig_mod", model)

        for ema_param, param in zip(
            self.ema_model.parameters(), uncompiled_model.parameters()
        ):
            if param.requires_grad:
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    @contextlib.contextmanager
    def average_parameters(self, model: nn.Module):
        """
        Context manager to temporarily replace the model's parameters with the EMA
        parameters for sampling/evaluation. Restores original parameters on exit.
        """
        if not self.use_ema or self.ema_model is None:
            yield
            return

        uncompiled_model = getattr(model, "_orig_mod", model)

        original_params = [p.clone().detach() for p in uncompiled_model.parameters()]

        for ema_param, param in zip(
            self.ema_model.parameters(), uncompiled_model.parameters()
        ):
            param.data.copy_(ema_param.data)

        try:
            yield
        finally:
            for orig_param, param in zip(
                original_params, uncompiled_model.parameters()
            ):
                param.data.copy_(orig_param.data)


class KanaTextEncoder(nn.Module):
    """Trainable kana character embedding layer with positional encodings."""

    def __init__(
        self,
        tokenizer: KanaTokenizer,
        max_seq_len: int,
        embed_dim: int,
        use_pos: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = tokenizer.pad_id

        self.embedding = nn.Embedding(
            len(tokenizer.vocab), embed_dim, padding_idx=self.pad_id
        )
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim) if use_pos else None

        nn.init.normal_(self.embedding.weight, std=0.02)
        if self.pos_embedding is not None:
            nn.init.normal_(self.pos_embedding.weight, std=0.02)

    def forward(
        self,
        inputs: list[str] | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.embedding.weight.device

        if isinstance(inputs, (list, tuple)) and isinstance(inputs[0], str):
            batch_tensor, attention_mask = self.tokenizer.encode_batch(
                list(inputs), max_len=self.max_seq_len
            )
        else:
            batch_tensor, attention_mask = inputs

        batch_tensor = batch_tensor.to(device)
        attention_mask = attention_mask.to(device)

        embeds = self.embedding(batch_tensor)
        if self.pos_embedding is not None:
            seq_len = batch_tensor.size(1)
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=device)
            embeds = embeds + self.pos_embedding(pos_ids.unsqueeze(0))

        return embeds, attention_mask
