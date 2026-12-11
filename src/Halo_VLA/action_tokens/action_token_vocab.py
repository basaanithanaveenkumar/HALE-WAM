"""The text tokens ``<act_0>`` ... ``<act_{bins-1}>`` that stand for action bins."""

from __future__ import annotations

import numpy as np

from Halo_VLA.config.tokens import get_vocab_size
from Halo_VLA.exceptions import HaloVLAConfigError

#: the first action token comes right after the tokenizer's base vocabulary and our 4 custom tokens
FIRST_ACTION_TOKEN_ID = get_vocab_size()


class ActionTokenVocab:
    """Maps action bins to vocabulary ids and back.

    Args:
        bins: number of action tokens.
        first_id: vocabulary id of ``<act_0>``.
    """

    def __init__(self, bins: int, first_id: int = FIRST_ACTION_TOKEN_ID) -> None:
        self.bins, self.first_id = bins, first_id
        self.strings = [f"<act_{k}>" for k in range(bins)]

    @property
    def end_id(self) -> int:
        """One past the last action token id."""
        return self.first_id + self.bins

    def add_to(self, tokenizer) -> None:
        """Add the tokens to a Hugging Face tokenizer and check they got the expected ids.

        Raises:
            HaloVLAConfigError: the tokenizer's vocabulary is not the size the model assumes.
        """
        missing = [s for s in self.strings if s not in tokenizer.get_vocab()]
        if missing:
            tokenizer.add_special_tokens({"additional_special_tokens": missing})
        ids = tokenizer.convert_tokens_to_ids(self.strings)
        if ids != list(range(self.first_id, self.end_id)):
            raise HaloVLAConfigError(
                f"action tokens got ids {ids[0]}..{ids[-1]}, expected {self.first_id}.."
                f"{self.end_id - 1}; the tokenizer's vocabulary differs from special_tokens.json"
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
