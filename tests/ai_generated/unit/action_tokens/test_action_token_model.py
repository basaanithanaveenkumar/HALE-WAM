"""Vocabulary, config, prompt and decoding of the action tokens (no tokenizer download)."""

import numpy as np
import pytest
import torch

from Navik_VLA.data.action_tokens import ActionTokenVocab
from Navik_VLA.data.action_tokens.action_token_vocab import FIRST_ACTION_TOKEN_ID
from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.evaluation.action_token_decoder import ActionTokenDecoder


class FakeTokenizer:
    """Just enough of a Hugging Face tokenizer: a vocabulary that grows at the end."""

    def __init__(self, size):
        self.vocab = {f"base_{i}": i for i in range(size)}

    def get_vocab(self):
        return self.vocab

    def add_special_tokens(self, spec):
        for token in spec["additional_special_tokens"]:
            self.vocab.setdefault(token, len(self.vocab))

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[t] for t in tokens]


def test_vocab_ids_follow_the_custom_tokens_and_round_trip():
    vocab = ActionTokenVocab(8)
    assert FIRST_ACTION_TOKEN_ID == 49156 and vocab.end_id == 49164
    tokenizer = FakeTokenizer(49156)
    vocab.add_to(tokenizer)
    vocab.add_to(tokenizer)  # twice: nothing new
    assert tokenizer.convert_tokens_to_ids(["<act_0>", "<act_7>"]) == [49156, 49163]
    assert vocab.text(np.array([[1, 2], [7, 0]])) == "<act_1><act_2><act_7><act_0>"
    np.testing.assert_array_equal(vocab.to_bins(np.array([49156, 49163])), [0, 7])
    with pytest.raises(ValueError):
        vocab.to_bins(np.array([49164]))
    with pytest.raises(NavikVLAConfigError, match="expected"):
        ActionTokenVocab(8).add_to(FakeTokenizer(49000))  # a different base vocabulary


def test_config_grows_the_vocabulary_only_with_tokens():
    assert NavikVLMConfig().vocab_size == 49156 and not NavikVLMConfig().uses_action_tokens
    config = NavikVLMConfig(action_decoding="both", action_token_bins=256, action_chunk_size=16)
    assert config.vocab_size == 49156 + 256 and config.resolved_action_token_steps == 16
    assert (
        NavikVLMConfig(action_decoding="tokens", action_token_steps=4).resolved_action_token_steps
        == 4
    )
    with pytest.raises(NavikVLAConfigError):
        NavikVLMConfig(action_decoding="words")
    llm_tok_cfg = NavikVLMConfig(action_decoding="tokens", llm_backbone="slm4all-v1")
    assert llm_tok_cfg.uses_action_tokens


class ScriptedModel(torch.nn.Module):
    """Prefers a non-action token, then action bins 3, 1, 4 ... in order."""

    def __init__(self, vocab, wanted):
        super().__init__()
        self.vocab, self.wanted, self.calls = vocab, wanted, 0

    def forward(self, images, input_ids, attention_mask, states, image_mask=None):
        logits = torch.zeros(1, input_ids.size(1) + 2, self.vocab.end_id + 5)
        logits[0, -1, 0] = 100.0  # an ordinary word scores highest; it must never be chosen
        logits[0, -1, self.vocab.first_id + self.wanted[self.calls]] = 10.0
        self.calls += 1
        return logits, None, None, None


def test_decoder_picks_only_action_tokens_and_feeds_them_back():
    vocab = ActionTokenVocab(8)
    model = ScriptedModel(vocab, [3, 1, 4])
    ids = torch.tensor([[5, 6]])
    bins = ActionTokenDecoder(model, vocab).decode(None, ids, torch.ones_like(ids), None, count=3)
    assert bins.tolist() == [3, 1, 4] and model.calls == 3
