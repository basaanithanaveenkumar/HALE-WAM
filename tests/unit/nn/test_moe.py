"""Mixture of experts: routers, the registry and the sparse dispatch."""

from __future__ import annotations

import pytest
import torch

from Halo_VLA.deploy.graphs.dense_moe import DenseMoE
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.nn.moe import ROUTERS, DeepseekMoE, build_router


@pytest.mark.parametrize("name", ["best_k", "noisy_best_k"])
def test_router_weights_cover_exactly_best_k_experts(name: str) -> None:
    weights, indices = build_router(name, 8, 5, 2)(torch.randn(3, 4, 8))
    assert indices.shape == (3, 4, 2)
    assert torch.all((weights > 0).sum(-1) == 2)
    torch.testing.assert_close(weights.sum(-1), torch.ones(3, 4))


def test_noise_is_only_added_while_training() -> None:
    router = build_router("noisy_best_k", 8, 5, 2)
    x = torch.randn(4, 8)
    router.eval()
    torch.testing.assert_close(router.logits(x), router.gate_layer(x))
    router.train()
    assert not torch.allclose(router.logits(x), router.gate_layer(x))


@pytest.mark.parametrize(("name", "experts", "best_k"), [("nope", 4, 2), ("best_k", 4, 5), ("best_k", 4, 0)])
def test_invalid_router_settings_are_rejected(name: str, experts: int, best_k: int) -> None:
    with pytest.raises(HaloVLAConfigError):
        build_router(name, 8, experts, best_k)


@pytest.mark.parametrize("router", list(ROUTERS))
def test_sparse_moe_equals_its_dense_export_form(router: str) -> None:
    torch.manual_seed(0)
    moe = DeepseekMoE(8, 12, num_routed_experts=4, best_k=2, num_shared_experts=1, router=router).eval()
    x = torch.randn(2, 6, 8)
    torch.testing.assert_close(moe(x), DenseMoE(moe).eval()(x))
