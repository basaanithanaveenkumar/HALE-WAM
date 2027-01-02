"""Stand-ins so the tests need no downloads: a tokenizer and a vision-language model."""

import re

import numpy as np
import pytest
import torch

from Navik_VLA.core.config.tokens import get_all_custom_tokens


class FakeTokenizer:
    """One id per word; the model's custom tokens get the ids the model config expects."""

    eos_token = "<eos>"
    pad_token = "<pad>"
    pad_token_id = 0

    def __init__(self):
        self.vocab = {self.pad_token: 0, self.eos_token: 1}

    def get_vocab(self):
        return self.vocab

    def add_special_tokens(self, spec):
        for offset, token in enumerate(spec["additional_special_tokens"]):
            self.vocab[token] = 49152 + offset

    def __call__(self, text, return_tensors=None, **_):
        specials = "|".join(map(re.escape, get_all_custom_tokens()))
        words = re.findall(f"{specials}|\\w+|[^\\w\\s]", text)
        ids = [self.vocab.get(w, 2 + sum(map(ord, w)) % 40_000) for w in words]
        if return_tensors is None:
            return {"input_ids": ids}
        ids = torch.tensor([ids])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class FakeVlm:
    """Puts all probability on the answer given by the frame's brightness."""

    def answer_probabilities(self, frames, question, answers):
        rows = np.zeros((len(frames), len(answers)), np.float32)
        for row, frame in zip(rows, frames):
            row[min(int(frame.mean() / 256 * len(answers)), len(answers) - 1)] = 1.0
        return rows


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def fake_vlm():
    return FakeVlm()
