"""The text tokens ``<act_0>`` ... ``<act_{bins-1}>`` that stand for discrete action bins."""

from __future__ import annotations

import numpy as np

from Navik_VLA.core.config.tokens import get_vocab_size
from Navik_VLA.core.exceptions import NavikVLAConfigError

#: Default first id when using the built-in cosmo2 tokenizer layout.
FIRST_ACTION_TOKEN_ID = get_vocab_size()


class ActionTokenVocab:
    """Maps action bins to vocabulary ids and back across any tokenizer.

    Args:
        bins: number of action tokens.
        first_id: vocabulary id of ``<act_0>`` (resolved dynamically by :meth:`for_tokenizer`).
    """

    def __init__(self, bins: int, first_id: int = FIRST_ACTION_TOKEN_ID) -> None:
        self.bins, self.first_id = bins, first_id
        self.strings = [f"<act_{k}>" for k in range(bins)]

    @property
    def end_id(self) -> int:
        """One past the last action token id."""
        return self.first_id + self.bins

    @classmethod
    def for_tokenizer(cls, tokenizer, bins: int, register: bool = True) -> ActionTokenVocab:
        """Build an :class:`ActionTokenVocab` aligned with any HF tokenizer (Qwen, SmolLM, Cosmo2...)."""
        strings = [f"<act_{k}>" for k in range(bins)]
        vocab = tokenizer.get_vocab()
        missing = [s for s in strings if s not in vocab]
        if missing:
            if not register:
                raise NavikVLAConfigError(
                    f"action tokens missing from tokenizer ({len(missing)} of {bins}); pass register=True"
                )
            tokenizer.add_special_tokens({"additional_special_tokens": missing})
        ids = tokenizer.convert_tokens_to_ids(strings)
        first_id = int(ids[0])
        if ids != list(range(first_id, first_id + bins)):
            raise NavikVLAConfigError(
                f"action tokens got non-contiguous ids {ids[:3]}..{ids[-1]}; expected contiguous block"
            )
        return cls(bins=bins, first_id=first_id)

    def add_to(self, tokenizer) -> None:
        """Add the tokens to a Hugging Face tokenizer and check they got ``self.first_id``..``end_id``."""
        missing = [s for s in self.strings if s not in tokenizer.get_vocab()]
        if missing:
            tokenizer.add_special_tokens({"additional_special_tokens": missing})
        ids = tokenizer.convert_tokens_to_ids(self.strings)
        if ids != list(range(self.first_id, self.end_id)):
            raise NavikVLAConfigError(
                f"action tokens got ids {ids[0]}..{ids[-1]}, expected {self.first_id}.."
                f"{self.end_id - 1}; use ActionTokenVocab.for_tokenizer() for non-cosmo2 vocabularies"
            )

    def text(self, tokens: np.ndarray) -> str:
        """Bins ``[steps, D]`` as one string, step by step, value by value."""
        return "".join(self.strings[int(k)] for k in np.asarray(tokens).reshape(-1))

    def to_bins(self, ids: np.ndarray) -> np.ndarray:
        """Vocabulary ids -> bins; raises for an id that is not an action token."""
        ids = np.asarray(ids)
        if ids.size and (ids.min() < self.first_id or ids.max() >= self.end_id):
            raise ValueError(f"ids outside the action tokens [{self.first_id}, {self.end_id})")
        return ids - self.first_id
