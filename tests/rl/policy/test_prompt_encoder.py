"""Unit tests for ``Navik_VLA.rl.policy.prompt_encoder.PromptEncoder``."""

from __future__ import annotations

import inspect
import re
from typing import Any

import pytest
import torch

from Navik_VLA.rl.policy.prompt_encoder import PromptEncoder

# Match angle-bracket tags individually so contiguous special tokens never merge.
_TOKEN_RE = re.compile(r"<[^>\s]+>|[^<\s]+|<\S*")


class _FakeTokenizer:
    """Deterministic offline tokenizer stub supporting regex special-token splitting."""

    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.bos_token = "<bos>"
        self.bos_token_id = 2
        self.unk_token = "<unk>"
        self.unk_token_id = 3
        self.padding_side = "right"
        self.chat_template = None
        self.additional_special_tokens: list[str] = []
        self._vocab: dict[str, int] = {
            self.pad_token: self.pad_token_id,
            self.eos_token: self.eos_token_id,
            self.bos_token: self.bos_token_id,
            self.unk_token: self.unk_token_id,
        }

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        """Return a copy of the token-to-id mapping."""
        return dict(self._vocab)

    def add_special_tokens(self, special_tokens_dict: dict[str, Any]) -> int:
        """Register additional special tokens in the fake vocabulary."""
        added = 0
        for key, value in special_tokens_dict.items():
            tokens = value if isinstance(value, (list, tuple)) else [value]
            for token in tokens:
                tok_str = str(token)
                if tok_str not in self._vocab:
                    self._vocab[tok_str] = len(self._vocab)
                    added += 1
                if (
                    key == "additional_special_tokens"
                    and tok_str not in self.additional_special_tokens
                ):
                    self.additional_special_tokens.append(tok_str)
            if key == "pad_token":
                self.pad_token = str(tokens[0])
                self.pad_token_id = self._vocab[self.pad_token]
            elif key == "eos_token":
                self.eos_token = str(tokens[0])
                self.eos_token_id = self._vocab[self.eos_token]
            elif key == "bos_token":
                self.bos_token = str(tokens[0])
                self.bos_token_id = self._vocab[self.bos_token]
        return added

    def add_tokens(self, tokens: str | list[str]) -> int:
        """Register regular tokens in the fake vocabulary."""
        items = [tokens] if isinstance(tokens, str) else list(tokens)
        added = 0
        for tok in items:
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
                added += 1
        return added

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        """Map one token or a list of tokens to vocabulary ids."""
        if isinstance(tokens, str):
            return self._vocab.get(tokens, self.unk_token_id)
        return [self._vocab.get(tok, self.unk_token_id) for tok in tokens]

    def _tokenize_to_ids(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        pieces = _TOKEN_RE.findall(text)
        ids = [self._vocab.get(tok, self.unk_token_id) for tok in pieces]
        if add_special_tokens:
            ids = [self.bos_token_id, *ids, self.eos_token_id]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return ids

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> list[int]:
        """Encode ``text`` into vocabulary ids with individual tag splitting."""
        del kwargs
        return self._tokenize_to_ids(
            text,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
        )

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Tokenize ``text`` and return ``input_ids`` and ``attention_mask``."""
        del kwargs
        ids = self._tokenize_to_ids(
            text,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
        )
        mask = [1] * len(ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([mask], dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": mask}


def _make_encoder(**kwargs: Any) -> tuple[PromptEncoder, _FakeTokenizer]:
    """Build a ``PromptEncoder`` backed by a fresh offline ``_FakeTokenizer``."""
    tok = _FakeTokenizer()
    encoder = PromptEncoder(
        tokenizer_name="offline/fake-tokenizer",
        img_size=224,
        tokenizer=tok,
        **kwargs,
    )
    return encoder, tok


def test_default_token_multiplicity_parameters() -> None:
    """``num_world_tokens_per_frame`` and ``num_action_query_tokens`` default to 1."""
    params = inspect.signature(PromptEncoder.__init__).parameters
    assert params["num_world_tokens_per_frame"].default == 1
    assert params["num_action_query_tokens"].default == 1


@pytest.mark.parametrize("prompt_style", ["droid", "simulation_bc"])
def test_encode_returns_tensors_with_exact_multi_token_counts(
    prompt_style: str,
) -> None:
    """``encode()`` returns 1D tensors containing 24 world and 4 action query tokens."""
    encoder, tok = _make_encoder(
        num_predict_frames=6,
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    input_ids, attention_mask = encoder.encode(
        instruction="pick up the cup",
        num_images=1,
        num_states=1,
        cameras=None,
        prompt_style=prompt_style,
    )

    assert isinstance(input_ids, torch.Tensor)
    assert isinstance(attention_mask, torch.Tensor)
    assert input_ids.ndim == 1
    assert attention_mask.shape == input_ids.shape
    assert torch.all(attention_mask == 1)

    world_id = tok.convert_tokens_to_ids("<halo_world_video>")
    action_id = tok.convert_tokens_to_ids("<halo_action>")
    assert int((input_ids == world_id).sum().item()) == 24
    assert int((input_ids == action_id).sum().item()) == 4


def test_encode_raises_on_partial_action_truncation() -> None:
    """Truncating mid-way through ``<halo_action>`` tokens raises ``ValueError``."""
    full_encoder, tok = _make_encoder(
        max_seq_len=512,
        num_predict_frames=6,
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    full_ids, _ = full_encoder.encode(
        instruction="pick up the cup",
        num_images=1,
        num_states=1,
        cameras=None,
    )
    action_id = tok.convert_tokens_to_ids("<halo_action>")
    action_positions = (full_ids == action_id).nonzero(as_tuple=True)[0].tolist()
    assert len(action_positions) == 4
    # Keep 2 of the 4 <halo_action> tokens to trigger partial truncation.
    truncated_len = action_positions[2]

    trunc_encoder, _ = _make_encoder(
        max_seq_len=truncated_len,
        num_predict_frames=6,
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    with pytest.raises(ValueError):
        trunc_encoder.encode(
            instruction="pick up the cup",
            num_images=1,
            num_states=1,
            cameras=None,
        )


def test_encode_raises_on_partial_world_truncation() -> None:
    """Truncating mid-way through ``<halo_world_video>`` tokens raises ``ValueError``."""
    full_encoder, tok = _make_encoder(
        max_seq_len=512,
        num_predict_frames=6,
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    full_ids, _ = full_encoder.encode(
        instruction="pick up the cup",
        num_images=1,
        num_states=1,
        cameras=None,
    )
    world_id = tok.convert_tokens_to_ids("<halo_world_video>")
    world_positions = (full_ids == world_id).nonzero(as_tuple=True)[0].tolist()
    assert len(world_positions) == 24
    # Keep 20 of the 24 <halo_world_video> tokens to trigger partial truncation.
    truncated_len = world_positions[20]

    trunc_encoder, _ = _make_encoder(
        max_seq_len=truncated_len,
        num_predict_frames=6,
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    with pytest.raises(ValueError):
        trunc_encoder.encode(
            instruction="pick up the cup",
            num_images=1,
            num_states=1,
            cameras=None,
        )


def test_encode_default_counts_with_future_frames() -> None:
    """Default multiplicity encodes 1 world token per future frame and 1 action token."""
    encoder, tok = _make_encoder(num_predict_frames=6)
    input_ids, _ = encoder.encode(
        instruction="open the drawer",
        num_images=1,
        num_states=1,
        cameras=None,
    )
    world_id = tok.convert_tokens_to_ids("<halo_world_video>")
    action_id = tok.convert_tokens_to_ids("<halo_action>")
    assert int((input_ids == world_id).sum().item()) == 6
    assert int((input_ids == action_id).sum().item()) == 1


@pytest.mark.parametrize(
    ("num_predict_frames", "world_per_frame", "action_queries"),
    [
        (0, 1, 1),
        (0, 4, 3),
        (3, 2, 5),
        (6, 4, 4),
    ],
)
def test_encode_scales_world_and_action_tokens_linearly(
    num_predict_frames: int,
    world_per_frame: int,
    action_queries: int,
) -> None:
    """Encoded world tokens equal ``frames * world_per_frame``; action tokens match."""
    encoder, tok = _make_encoder(
        num_predict_frames=num_predict_frames,
        num_world_tokens_per_frame=world_per_frame,
        num_action_query_tokens=action_queries,
    )
    input_ids, _ = encoder.encode(
        instruction="place block on plate",
        num_images=1,
        num_states=1,
        cameras=None,
    )
    world_id = tok.convert_tokens_to_ids("<halo_world_video>")
    action_id = tok.convert_tokens_to_ids("<halo_action>")
    assert int((input_ids == world_id).sum().item()) == num_predict_frames * world_per_frame
    assert int((input_ids == action_id).sum().item()) == action_queries


def test_encode_is_deterministic() -> None:
    """Repeated ``encode()`` calls with identical inputs produce identical tensors."""
    encoder, _ = _make_encoder(
        num_predict_frames=6,
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    first_ids, first_mask = encoder.encode(
        instruction="stack the cubes",
        num_images=1,
        num_states=1,
        cameras=None,
    )
    second_ids, second_mask = encoder.encode(
        instruction="stack the cubes",
        num_images=1,
        num_states=1,
        cameras=None,
    )
    assert torch.equal(first_ids, second_ids)
    assert torch.equal(first_mask, second_mask)
