"""Unit tests for ``Navik_VLA.data.datasets.droid_dataset.droid_prompt.DroidPromptMixin``."""

from __future__ import annotations

import re
from typing import Any

import pytest

from Navik_VLA.core.config.tokens import get_all_custom_tokens
from Navik_VLA.rl.policy.prompt_encoder import PromptEncoder


class _FakeTokenizer:
    """Minimal offline tokenizer stub tracking registered special tokens."""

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
        self.registration_order: list[str] = []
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
                    self.registration_order.append(tok_str)
                    added += 1
                if (
                    key == "additional_special_tokens"
                    and tok_str not in self.additional_special_tokens
                ):
                    self.additional_special_tokens.append(tok_str)
        return added

    def add_tokens(self, tokens: str | list[str]) -> int:
        """Register regular tokens in the fake vocabulary."""
        items = [tokens] if isinstance(tokens, str) else list(tokens)
        added = 0
        for tok in items:
            tok_str = str(tok)
            if tok_str not in self._vocab:
                self._vocab[tok_str] = len(self._vocab)
                self.registration_order.append(tok_str)
                added += 1
        return added

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        """Map one token or a list of tokens to vocabulary ids."""
        if isinstance(tokens, str):
            return self._vocab.get(tokens, self.unk_token_id)
        return [self._vocab.get(tok, self.unk_token_id) for tok in tokens]


def test_setup_tokenizer_registers_camera_tokens_when_tokenizer_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_setup_tokenizer(None)`` loads the tokenizer and registers camera tokens."""
    fake_tok = _FakeTokenizer()
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: fake_tok,
    )
    encoder = PromptEncoder(
        tokenizer_name="offline/fake-tokenizer",
        img_size=224,
        tokenizer=None,
    )
    assert encoder.tokenizer is fake_tok
    assert "<overhead_cam_start>" in fake_tok.get_vocab()
    assert "<overhead_cam_start>" in fake_tok.additional_special_tokens


@pytest.mark.parametrize(
    ("cameras", "num_predict_frames", "world_per_frame", "action_queries"),
    [
        (None, 6, 4, 4),
        (("overhead_cam",), 4, 2, 3),
        (("overhead_cam", "wrist_cam"), 6, 4, 4),
        (("overhead_cam", "left_cam", "right_cam"), 2, 3, 5),
    ],
)
def test_build_text_scales_world_tokens_by_cameras_frames_and_multiplicity(
    cameras: tuple[str, ...] | None,
    num_predict_frames: int,
    world_per_frame: int,
    action_queries: int,
) -> None:
    """World tokens equal ``n_cams * num_predict_frames * num_world_tokens_per_frame``."""
    encoder = PromptEncoder(
        tokenizer_name="offline/fake-tokenizer",
        img_size=224,
        tokenizer=_FakeTokenizer(),
        num_predict_frames=num_predict_frames,
        num_world_tokens_per_frame=world_per_frame,
        num_action_query_tokens=action_queries,
    )
    # ``cfg.cameras`` controls predicted future world-video camera count.
    encoder.cfg.cameras = cameras
    user_text, assistant_text = encoder._build_text(
        task="lift the mug",
        num_images=1,
        num_states=1,
        cameras=cameras,
    )
    combined = f"{user_text} {assistant_text}"
    n_cams = len(cameras) if cameras is not None else 1
    expected_world = n_cams * num_predict_frames * world_per_frame
    assert combined.count("<halo_world_video>") == expected_world
    assert combined.count("<halo_action>") == action_queries
    if cameras is not None and len(cameras) > 1:
        for cam in cameras:
            assert f"<{cam}_start>" in combined


def test_setup_tokenizer_keeps_action_token_ids_contiguous_before_camera_tokens() -> None:
    """Custom tokens -> ``ActionTokenVocab`` -> camera tokens preserves contiguous IDs."""
    encoder = PromptEncoder(
        tokenizer_name="offline/fake-tokenizer",
        img_size=224,
        tokenizer=_FakeTokenizer(),
    )
    encoder.cfg.action_tokens = True
    encoder.cfg.action_token_bins = 256
    encoder.cfg.cameras = ("overhead_cam", "wrist_cam")

    fresh_tok = _FakeTokenizer()
    # Pad base vocab to 49152 (cosmo2 base size) so <act_0> lands at 49156 after 4 structural tokens.
    for idx in range(len(fresh_tok), 49152):
        fresh_tok._vocab[f"<base_{idx}>"] = idx
    base_vocab_size = len(fresh_tok)
    assert base_vocab_size == 49152
    encoder._setup_tokenizer(fresh_tok)

    vocab = fresh_tok.get_vocab()
    custom_tokens = list(get_all_custom_tokens())
    for tok in custom_tokens:
        assert tok in vocab

    # Extract registered <act_i> tokens sorted numerically by i.
    act_entries = sorted(
        (int(m.group(1)), tok)
        for tok in vocab
        if (m := re.fullmatch(r"<act_(\d+)>", tok)) is not None
    )
    assert len(act_entries) > 0
    act_tokens = [tok for _, tok in act_entries]
    act_ids = [vocab[tok] for tok in act_tokens]

    # Action IDs must be strictly contiguous starting right after the pre-action vocab.
    expected_start = base_vocab_size + len(
        [t for t in custom_tokens if t not in {"<pad>", "<eos>", "<bos>", "<unk>"}]
    )
    assert act_ids[0] == expected_start
    assert act_ids == list(range(expected_start, expected_start + len(act_ids)))

    # Camera boundary tokens must be registered strictly after action tokens.
    assert "<overhead_cam_start>" in vocab
    assert vocab["<overhead_cam_start>"] > act_ids[-1]
    assert fresh_tok.registration_order.index("<overhead_cam_start>") > max(
        fresh_tok.registration_order.index(tok) for tok in act_tokens
    )
