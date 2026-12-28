"""Unit tests for cross-stage ``init_from`` warm-starting and partial DiT target channel transfer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.core.exceptions import CheckpointNotFoundError, ModelStateError
from Halo_VLA.nn.models.halo_vla import HaloVLM
from Halo_VLA.rl.config.vlm_ppo_config import VlmPpoConfig
from Halo_VLA.training.lora_checkpoint import LoRACheckpoint
from Halo_VLA.training.warm_start_loader import WarmStartLoader


def _tiny_cfg(targets: tuple[str, ...]) -> HaloVLMConfig:
    return HaloVLMConfig(
        emb_dim=64,
        img_size=64,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_time_freq_dim=64,
        dit_max_resolution=64,
        world_model_targets=targets,
        action_dim=4,
        state_dim=4,
        action_chunk_size=4,
        state_hidden_dims=(32, 64),
        flow_hidden_dim=64,
        flow_time_embed_dim=32,
        gradient_checkpointing=False,
    )


def test_warm_start_reads_model_state_dict_and_expands_rgb_to_depth(tmp_path: Path) -> None:
    torch.manual_seed(0)
    src_cfg = _tiny_cfg(("rgb",))
    src_model = HaloVLM(src_cfg)
    with torch.no_grad():
        src_model.meanflow_visual_predictor.dit_rgb.unpatch_embed.weight.fill_(0.25)
    ckpt = tmp_path / "stage1_rgb.pt"
    torch.save({"epoch": 3, "model_state_dict": src_model.state_dict(), "config": src_cfg}, ckpt)

    dst_cfg = _tiny_cfg(("rgb", "depth"))
    dst_model = HaloVLM(dst_cfg)
    report = WarmStartLoader.load(dst_model, ckpt, config=dst_cfg)

    assert report.loaded > 0
    assert report.transferred_partial == 3  # patch_embed.weight, unpatch_embed.weight, unpatch_embed.bias
    torch.testing.assert_close(
        dst_model.state_encoder.mlp[0].weight,
        src_model.state_encoder.mlp[0].weight,
    )

    # RGB channels [0:3] transferred into 4-channel [rgb, depth] DiT patch_embed; depth ch [3] kept fresh.
    src_pe = src_model.meanflow_visual_predictor.dit_rgb.patch_embed.weight
    dst_pe = dst_model.meanflow_visual_predictor.dit_rgb.patch_embed.weight
    assert dst_pe.shape[1] == 4
    torch.testing.assert_close(dst_pe[:, :3], src_pe)

    # unpatch_embed.weight packs [p*p, out_C, hidden_size] -> RGB slice [0:3] matches 0.25, depth slice stays 0.0.
    dst_up = dst_model.meanflow_visual_predictor.dit_rgb.unpatch_embed.weight.view(64, 4, 64)
    torch.testing.assert_close(dst_up[:, :3, :], torch.full((64, 3, 64), 0.25))
    torch.testing.assert_close(dst_up[:, 3:, :], torch.zeros((64, 1, 64)))


def test_warm_start_disjoint_world_targets_skips_mismatched_layers_cleanly(tmp_path: Path) -> None:
    src_cfg = _tiny_cfg(("rgb",))
    src_model = HaloVLM(src_cfg)
    ckpt = tmp_path / "rgb_only.pt"
    torch.save({"model_state_dict": src_model.state_dict(), "config": src_cfg}, ckpt)

    dst_cfg = _tiny_cfg(("depth", "optical_flow"))
    dst_model = HaloVLM(dst_cfg)
    report = WarmStartLoader.load(dst_model, ckpt, config=dst_cfg)

    assert report.transferred_partial == 0
    assert report.skipped_mismatched == 3
    torch.testing.assert_close(
        dst_model.flow_matching_action_decoder.action_in_proj.weight,
        src_model.flow_matching_action_decoder.action_in_proj.weight,
    )


def test_warm_start_missing_path_strict_vs_optional(tmp_path: Path) -> None:
    model = HaloVLM(_tiny_cfg(("rgb",)))
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(CheckpointNotFoundError):
        WarmStartLoader.load(model, missing)
    assert WarmStartLoader.warm_start_optional(model, missing) is None


def test_midtrain_finetune_and_posttrain_configs_declare_init_from() -> None:
    from hale_core.config import load_registered_config

    for tier in ("nimbus", "base"):
        mid = load_vla_config(f"configs/{tier}/midtrain.yaml")
        assert mid.train.init_from in (
            f"outputs/experiments/{tier}_pretrain/halo_vla_best.pt",
            f"outputs/experiments/{tier}_pretrain_mix/halo_vla_best.pt",
        )
        assert mid.train_arguments()["init_from"] == mid.train.init_from
        assert mid.train.checkpoint.keep_last == 1

        for algo in ("ppo", "grpo"):
            post = load_registered_config(f"configs/{tier}/{algo}.yaml", schema="vlm_ppo")
            assert isinstance(post, VlmPpoConfig)
            assert post.algorithm == algo
            assert post.bc_warm_start is False
            assert post.init_from == f"outputs/experiments/{tier}_midtrain/halo_vla_best.pt"
            assert post.trunk.vla_config == f"configs/{tier}/midtrain.yaml"
            assert post.task.kind in ("lift", "transfer", "hurdle_transfer")

    nimbus_post = load_registered_config("configs/rl/vlm_ppo_nimbus.yaml", schema="vlm_ppo")
    assert isinstance(nimbus_post, VlmPpoConfig)
    assert nimbus_post.init_from == "outputs/experiments/nimbus_midtrain/halo_vla_best.pt"


def test_vlm_ppo_pipeline_load_policy_uses_init_from(tmp_path: Path) -> None:
    from Halo_VLA.rl.config.trunk_config import TrunkConfig
    from Halo_VLA.rl.pipelines.vlm_ppo_pipeline import VlmPpoPipeline

    class _FakeTok:
        pad_token = "<pad>"
        eos_token = "</s>"
        pad_token_id = 0

        def __init__(self) -> None:
            self.vocab = {"<pad>": 0, "<image>": 1, "<halo_action>": 2, "<state>": 3, "<halo_world_video>": 4}

        def get_vocab(self):
            return self.vocab

        def add_special_tokens(self, d):
            for tok in d.get("additional_special_tokens", []):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)

        def encode(self, text, **kwargs):
            return [1, 3, 2]

        def __call__(self, text, **kwargs):
            ids = torch.tensor([[1, 3, 2]], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    cfg = VlmPpoConfig(
        device="cpu",
        trunk=TrunkConfig(img_size=64, patch_size=16, emb_dim=64, num_layers=1, num_heads=4),
    )
    pipe = VlmPpoPipeline(cfg, tokenizer=_FakeTok())
    trunk, _ = pipe.new_policy()
    with torch.no_grad():
        trunk.vlm.state_encoder.mlp[0].weight.fill_(0.125)
    ckpt = tmp_path / "stage3.pt"
    torch.save({"model_state_dict": trunk.vlm.state_dict(), "config": trunk.model_config}, ckpt)

    cfg.init_from = str(ckpt)
    cfg.pretrain.checkpoint = str(tmp_path / "nonexistent_bc.pt")
    loaded_trunk, _ = pipe.load_policy()
    torch.testing.assert_close(
        loaded_trunk.vlm.state_encoder.mlp[0].weight,
        torch.full_like(trunk.vlm.state_encoder.mlp[0].weight, 0.125),
    )


class _TinyPeftLM(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)  # (B, D) -> (B, D)


class _TinyPeftLanguage(nn.Module):
    def __init__(self, r: int = 4, alpha: int = 8, dim: int = 8) -> None:
        super().__init__()
        base = _TinyPeftLM(dim)
        lora_cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=["proj"], bias="none")
        self.model = get_peft_model(base, lora_cfg)


class _TinyPeftModel(nn.Module):
    def __init__(self, r: int = 4, alpha: int = 8, dim: int = 8, extra_layers: int = 10) -> None:
        super().__init__()
        self.language = _TinyPeftLanguage(r=r, alpha=alpha, dim=dim)
        self.head = nn.Linear(dim, dim, bias=False)
        self.extra = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(extra_layers)])
        self.config = HaloVLMConfig(llm_lora_r=r, llm_lora_alpha=alpha)


def test_warm_start_empty_state_dict_raises_in_strict_and_optional(tmp_path: Path) -> None:
    model = _TinyPeftModel(r=4, alpha=8, dim=8, extra_layers=2)
    ckpt = tmp_path / "empty_state.pt"
    torch.save({"epoch": 0, "model_state_dict": {}}, ckpt)  # empty state dict on disk

    with pytest.raises(ModelStateError, match="empty"):
        WarmStartLoader.load(model, ckpt, config=model.config)

    with pytest.raises(ModelStateError, match="empty"):
        WarmStartLoader.warm_start_optional(model, ckpt, config=model.config)

    # PEFT wrapper must still be intact after early rejection.
    assert LoRACheckpoint.find_peft_module(model) is not None
    assert model.language.model.peft_config["default"].r == 4


def test_warm_start_zero_matches_and_low_coverage_raise_and_preserve_peft(tmp_path: Path) -> None:
    model = _TinyPeftModel(r=4, alpha=8, dim=8, extra_layers=10)  # 12 base tensors total
    head_before = model.head.weight.detach().clone()

    # Case 1: non-empty checkpoint with 0 matching keys.
    zero_ckpt = tmp_path / "zero_match.pt"
    torch.save({"model_state_dict": {"unrelated.layer.weight": torch.ones(8, 8)}}, zero_ckpt)
    with pytest.raises(ModelStateError, match="0/12"):
        WarmStartLoader.load(model, zero_ckpt, config=model.config)
    assert LoRACheckpoint.find_peft_module(model) is not None
    assert model.language.model.peft_config["default"].r == 4
    torch.testing.assert_close(model.head.weight, head_before)

    # Case 2: 1/12 matching keys (8.3%) falls below default min_loaded_fraction (10%).
    low_ckpt = tmp_path / "low_coverage.pt"
    torch.save({"model_state_dict": {"head.weight": torch.full((8, 8), 2.0)}}, low_ckpt)
    with pytest.raises(ModelStateError, match="1/12"):
        WarmStartLoader.load(model, low_ckpt, config=model.config)
    with pytest.raises(ModelStateError, match="1/12"):
        WarmStartLoader.warm_start_optional(model, low_ckpt, config=model.config)

    # PEFT wrapper remains active and base weights were not partially overwritten.
    assert LoRACheckpoint.find_peft_module(model) is not None
    assert model.language.model.peft_config["default"].r == 4
    torch.testing.assert_close(model.head.weight, head_before)

