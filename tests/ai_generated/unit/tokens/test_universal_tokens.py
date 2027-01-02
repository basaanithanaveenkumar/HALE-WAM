"""Unit tests for universal VLA + discrete action special tokens."""

from __future__ import annotations

from transformers import AutoTokenizer

from Navik_VLA.data.action_tokens.action_token_vocab import ActionTokenVocab
from Navik_VLA.core.config.tokens import get_universal_special_tokens, register_universal_special_tokens


def test_universal_tokens_contiguous_on_cosmo2() -> None:
    """Registering universal tokens adds structural + contiguous <act_k> ids."""
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/cosmo2-tokenizer", local_files_only=True)
    ids = register_universal_special_tokens(tok, action_token_bins=16)
    expected = get_universal_special_tokens(action_token_bins=16)
    assert set(expected) == set(ids)
    act_ids = [ids[f"<act_{k}>"] for k in range(16)]
    assert act_ids == list(range(act_ids[0], act_ids[0] + 16))

    vocab = ActionTokenVocab.for_tokenizer(tok, bins=16, register=False)
    assert vocab.first_id == act_ids[0]
    assert vocab.end_id == act_ids[0] + 16
