import abc
import random
import torch


class BaseTokenizer(abc.ABC):
    """Abstract base class defining the interchangeable tokenizer interface."""

    @abc.abstractmethod
    def get_length(self, prompt: str) -> int:
        """Calculate token length of a single prompt for stats and tiers."""

    @abc.abstractmethod
    def encode(
        self,
        prompt: str,
        max_len: int,
        cfg_dropout_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a prompt string into token IDs and an attention mask."""

    @property
    @abc.abstractmethod
    def vocab(self) -> dict[str, int]:
        """Return the vocabulary mapping."""


class KanaTokenizer(BaseTokenizer):
    """Character-level tokenizer for Japanese kana transcripts."""

    def __init__(self, vocab: dict[str, int] | None = None):
        if vocab is None:
            self._vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2}
        else:
            self._vocab = dict(vocab)
        self.pad_id = self._vocab["<pad>"]
        self.unk_id = self._vocab["<unk>"]
        self.eos_id = self._vocab["<eos>"]

    def build_vocab(self, prompts: list[str]) -> None:
        """Build deterministic character vocabulary from kana strings."""
        chars = sorted({ch for p in prompts for ch in p})
        self._vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2}
        for ch in chars:
            if ch not in self._vocab:
                self._vocab[ch] = len(self._vocab)
        self.pad_id = self._vocab["<pad>"]
        self.unk_id = self._vocab["<unk>"]
        self.eos_id = self._vocab["<eos>"]

    @property
    def vocab(self) -> dict[str, int]:
        return self._vocab

    def get_length(self, prompt: str) -> int:
        return len(prompt) + 1  # +1 for <eos>

    def encode(
        self,
        prompt: str,
        max_len: int,
        cfg_dropout_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        drop = cfg_dropout_prob > 0.0 and random.random() < cfg_dropout_prob
        if not prompt or drop:
            ids = []
        else:
            ids = [self._vocab.get(ch, self.unk_id) for ch in prompt]
            ids = ids[: max_len - 1] + [self.eos_id]

        padded = ids + [self.pad_id] * (max_len - len(ids))
        tokens = torch.tensor(padded, dtype=torch.long)

        # Keep index 0 unmasked when empty (CFG) so attention never gets all-0
        mask = tokens != self.pad_id
        mask[0] = True
        return tokens, mask

    def encode_batch(
        self,
        prompts: list[str],
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize and pad a batch of kana strings to batch max length."""
        batch_len = max((self.get_length(p) for p in prompts), default=1)
        if max_len is not None:
            batch_len = min(batch_len, max_len)
        batch_len = max(1, batch_len)

        toks, masks = zip(*(self.encode(p, max_len=batch_len) for p in prompts))
        return torch.stack(toks), torch.stack(masks)
