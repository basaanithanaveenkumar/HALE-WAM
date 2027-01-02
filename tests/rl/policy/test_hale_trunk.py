"""Unit tests for ``Navik_VLA.rl.policy.hale_trunk.HaleTrunk``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from Navik_VLA.rl.config.trunk_config import TrunkConfig
from Navik_VLA.rl.policy.hale_trunk import HaleTrunk


class _FakeNavikVLM(nn.Module):
    """Minimal offline ``NavikVLM`` stand-in returning deterministic multi-query hidden states."""

    def __init__(
        self,
        emb_dim: int = 8,
        state_dim: int = 3,
        num_queries: int = 4,
        *,
        return_none_hidden: bool = False,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_queries = num_queries
        self.return_none_hidden = return_none_hidden
        self.config = SimpleNamespace(
            emb_dim=emb_dim,
            state_dim=state_dim,
            img_size=32,
            img_mean=(0.485, 0.456, 0.406),
            img_std=(0.229, 0.224, 0.225),
            use_world_model=False,
            use_3d=False,
        )
        self.proj = nn.Linear(emb_dim, emb_dim, bias=True)
        # Fixed pattern so pooling across queries is non-trivial and reproducible.
        query_pattern = torch.arange(num_queries * emb_dim, dtype=torch.float32).reshape(
            1, num_queries, emb_dim
        ) / float(num_queries * emb_dim)
        self.register_buffer("query_pattern", query_pattern)
        self.last_hidden: torch.Tensor | None = None

    def forward(self, *args: Any, **kwargs: Any) -> tuple[None, torch.Tensor | None, None, None]:
        """Return ``(None, hidden, None, None)`` without running any LLM or DiT."""
        del args
        input_ids = kwargs.get("input_ids")
        if input_ids is not None:
            batch_size = int(input_ids.shape[0])
        else:
            state = kwargs.get("state")
            batch_size = int(state.shape[0]) if state is not None else 1

        if self.return_none_hidden:
            self.last_hidden = None
            return None, None, None, None

        base = self.query_pattern.expand(batch_size, -1, -1)
        hidden = self.proj(base)
        self.last_hidden = hidden
        return None, hidden, None, None


def _make_trunk(
    *,
    emb_dim: int = 8,
    state_dim: int = 3,
    num_queries: int = 4,
    return_none_hidden: bool = False,
) -> tuple[HaleTrunk, _FakeNavikVLM]:
    """Create a CPU ``HaleTrunk`` wired to ``_FakeNavikVLM`` and a pre-encoded prompt."""
    fake_vlm = _FakeNavikVLM(
        emb_dim=emb_dim,
        state_dim=state_dim,
        num_queries=num_queries,
        return_none_hidden=return_none_hidden,
    )
    prompt = (
        torch.tensor([1, 2, 3, 4], dtype=torch.long),
        torch.ones(4, dtype=torch.long),
    )
    trunk = HaleTrunk(
        config=TrunkConfig(),
        state_dim=state_dim,
        prompt=prompt,
        vlm=fake_vlm,  # type: ignore[arg-type]
    )
    trunk.set_state_statistics(torch.zeros(state_dim), torch.ones(state_dim))
    return trunk, fake_vlm


def test_build_model_config_preserves_multi_token_counts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``_build_model_config`` keeps ``num_world_tokens_per_frame`` and ``num_action_query_tokens``."""
    vla_yaml = tmp_path / "midtrain.yaml"
    vla_yaml.write_text("# dummy config path\n", encoding="utf-8")

    fake_vla_cfg = SimpleNamespace(
        model=SimpleNamespace(
            num_world_tokens_per_frame=4,
            num_action_query_tokens=4,
            world_model=SimpleNamespace(num_world_tokens_per_frame=4),
            action=SimpleNamespace(num_action_query_tokens=4),
            img_size=224,
            emb_dim=64,
            llm_backbone="fake/llm",
            prompt_template="auto",
        ),
        data=SimpleNamespace(
            num_sample_frames=2,
            num_predict_frames=6,
            cameras=("overhead_cam",),
        ),
    )
    fake_args = SimpleNamespace(
        img_size=224,
        emb_dim=64,
        llm_backbone="fake/llm",
        prompt_template="auto",
        state_dim=7,
    )

    class _FakeModelFactory:
        def __init__(self, args: Any, *extra_args: Any, **kwargs: Any) -> None:
            del extra_args, kwargs
            self._args = args

        def config(self) -> SimpleNamespace:
            # Start at 1/1 so the test proves _build_model_config copies 4/4 from vla_cfg.
            return SimpleNamespace(
                num_world_tokens_per_frame=1,
                num_action_query_tokens=1,
                enable_visual_dit=False,
                use_world_model=False,
                state_dim=getattr(self._args, "state_dim", 7),
            )

    monkeypatch.setattr(
        "Navik_VLA.core.config.run_config.load_vla_config",
        lambda *args, **kwargs: fake_vla_cfg,
    )
    monkeypatch.setattr(
        "Navik_VLA.training.train_arg_parser.parse_args",
        lambda *args, **kwargs: fake_args,
    )
    monkeypatch.setattr(
        "Navik_VLA.training.model_factory.ModelFactory",
        _FakeModelFactory,
    )

    trunk_cfg = TrunkConfig(vla_config=str(vla_yaml))
    model_cfg = HaleTrunk._build_model_config(trunk_cfg, state_dim=7)

    assert model_cfg.num_world_tokens_per_frame == 4
    assert model_cfg.num_action_query_tokens == 4


def test_forward_pools_multi_query_hidden_and_concatenates_state() -> None:
    """``forward`` pools ``[B, 4, emb_dim]`` hidden states with ``[B, S]`` state deterministically."""
    torch.manual_seed(0)
    trunk, fake_vlm = _make_trunk(emb_dim=8, state_dim=3, num_queries=4)
    images = torch.zeros(2, 32, 32, 3, dtype=torch.uint8)
    states = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)

    out_first = trunk(images, states)
    out_second = trunk(images, states)

    assert out_first.shape == (2, 11)
    assert torch.equal(out_first, out_second)
    assert fake_vlm.last_hidden is not None
    expected_pooled = fake_vlm.last_hidden.mean(dim=1)
    expected = torch.cat([expected_pooled, states], dim=-1)
    assert torch.allclose(out_first, expected)


def test_state_dict_round_trip_preserves_forward_output() -> None:
    """Saving and reloading ``state_dict`` reproduces identical trunk outputs."""
    torch.manual_seed(1)
    trunk, _ = _make_trunk(emb_dim=8, state_dim=3, num_queries=4)
    images = torch.zeros(2, 32, 32, 3, dtype=torch.uint8)
    states = torch.tensor([[0.5, -1.0, 2.0], [-0.5, 1.5, 0.0]], dtype=torch.float32)

    expected = trunk(images, states).detach().clone()
    saved_state = {k: v.clone() for k, v in trunk.state_dict().items()}

    with torch.no_grad():
        for param in trunk.parameters():
            param.add_(5.0)

    trunk.load_state_dict(saved_state)
    restored = trunk(images, states)
    assert torch.allclose(restored, expected)


def test_forward_raises_when_hidden_is_none() -> None:
    """Missing action hidden states raise ``ValueError``."""
    trunk, _ = _make_trunk(emb_dim=8, state_dim=3, return_none_hidden=True)
    images = torch.zeros(1, 32, 32, 3, dtype=torch.uint8)
    states = torch.zeros(1, 3, dtype=torch.float32)

    with pytest.raises(ValueError):
        trunk(images, states)
