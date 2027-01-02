"""Unit tests for Apache-2.0 native VLM master suites, ViT/projector flags, and hand validity."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from hale_core.config import load_registered_config
from pydantic import ValidationError
from transformers import AutoConfig, AutoModelForImageTextToText

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.run_config import load_vla_config
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.models.llm_registry import register_hale_wam_llms
from Navik_VLA.nn.models.omni import NativeVLMDecoder
from Navik_VLA.rl.config import VlmPpoConfig  # noqa: F401
from Navik_VLA.training.train_arg_parser import parse_args
from Navik_VLA.training.train_dataloaders import _geometry_targets

ROOT = Path(__file__).resolve().parents[4]


class _MinimalTokenizer:
    pad_token = "<pad>"
    eos_token = "</s>"

    def __init__(self, base_size: int = 128) -> None:
        self._vocab = {"<pad>": 0, "</s>": 1}
        for i in range(2, base_size):
            self._vocab[f"tok_{i}"] = i

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, payload: dict[str, list[str]]) -> int:
        added = 0
        for tok in payload.get("additional_special_tokens", []):
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
                added += 1
        return added

    def convert_tokens_to_ids(self, toks):
        if isinstance(toks, list):
            return [self._vocab[t] for t in toks]
        return self._vocab[toks]


def _tiny_hf_vlm(repo: str) -> tuple[torch.nn.Module, _MinimalTokenizer]:
    cfg = AutoConfig.from_pretrained(repo)
    if hasattr(cfg, "vision_config"):
        if hasattr(cfg.vision_config, "depth"):
            cfg.vision_config.depth = 1
        if hasattr(cfg.vision_config, "num_hidden_layers"):
            cfg.vision_config.num_hidden_layers = 1
        if cfg.model_type == "smolvlm":
            cfg.vision_config.image_size = 64
            cfg.vision_config.hidden_size = 64
            cfg.vision_config.intermediate_size = 128
            cfg.vision_config.num_attention_heads = 4
            cfg.scale_factor = 2
    if hasattr(cfg, "text_config"):
        cfg.text_config.num_hidden_layers = 4
        if hasattr(cfg.text_config, "layer_types") and cfg.text_config.layer_types:
            cfg.text_config.layer_types = cfg.text_config.layer_types[:4]
        cfg.text_config.vocab_size = 128
        cfg.text_config.pad_token_id = 0
        cfg.text_config.eos_token_id = 1
        if cfg.model_type == "qwen3_5":
            cfg.text_config.hidden_size = 64
            cfg.text_config.intermediate_size = 128
            cfg.text_config.num_attention_heads = 4
            cfg.text_config.num_key_value_heads = 2
            cfg.text_config.head_dim = 16
            cfg.text_config.linear_num_key_heads = 2
            cfg.text_config.linear_num_value_heads = 2
            cfg.text_config.linear_key_head_dim = 16
            cfg.text_config.linear_value_head_dim = 16
            cfg.vision_config.hidden_size = 64
            cfg.vision_config.intermediate_size = 128
            cfg.vision_config.num_heads = 4
            cfg.vision_config.out_hidden_size = 64
        else:
            cfg.text_config.hidden_size = 64
            cfg.text_config.intermediate_size = 128
            cfg.text_config.num_attention_heads = 4
            cfg.text_config.num_key_value_heads = 2
            cfg.text_config.head_dim = 16
    if hasattr(cfg, "vocab_size"):
        cfg.vocab_size = 128
    model = AutoModelForImageTextToText.from_config(cfg)
    return model, _MinimalTokenizer(128)


def test_lfm_archive_branch_exists_and_lfm_choices_rejected() -> None:
    out = subprocess.check_output(["git", "branch", "--list", "archive/lfm-models"], cwd=ROOT, text=True)
    assert "archive/lfm-models" in out

    from Navik_VLA.core.config.sections.model.llm_config import LLMConfig

    for bad in ("lfm3-1.7b-base", "lfm3-omni-2b", "lfm2.5-350m"):
        with pytest.raises((NavikVLAConfigError, ValidationError), match="archive/lfm-models"):
            LLMConfig.model_validate({"choice": bad})


@pytest.mark.parametrize(
    ("repo", "llm_name", "expected_tokens"),
    [
        ("qvac/VisionPsy2-490M", "visionpsy2-490m", 4),
        ("Qwen/Qwen3.5-0.8B", "qwen3.5-0.8b", 4),
        ("HuggingFaceTB/SmolVLM2-256M-Video-Instruct", "smolvlm2-256m", 4),
    ],
)
@pytest.mark.parametrize("finetune_vision", [False, True])
@pytest.mark.parametrize("finetune_projector", [False, True])
def test_native_vlm_decoder_finetune_flags_and_forward_backward(
    repo: str,
    llm_name: str,
    expected_tokens: int,
    finetune_vision: bool,
    finetune_projector: bool,
) -> None:
    register_hale_wam_llms()
    hf_model, tok = _tiny_hf_vlm(repo)
    cfg = NavikVLMConfig(
        emb_dim=32,
        img_size=64,
        vision_encoder="none",
        vision_freeze=not finetune_vision,
        finetune_projector=finetune_projector,
        llm_backbone=llm_name,
        llm_dtype="float32",
        llm_finetune="lora",
        llm_lora_r=4,
        llm_lora_alpha=8,
        action_dim=20,
        state_dim=20,
        action_token_bins=8,
        enable_visual_dit=False,
        depth_action_consistency_enabled=False,
    )
    decoder = NativeVLMDecoder(cfg, hf_model=hf_model, tokenizer=tok)
    assert decoder.num_tokens_per_image == expected_tokens

    vit, proj, _, _ = decoder._submodules()
    proj_ids = {id(p) for p in proj.parameters()}
    vit_only_params = [p for p in vit.parameters() if id(p) not in proj_ids]
    assert vit_only_params and all(p.requires_grad is finetune_vision for p in vit_only_params)
    assert all(p.requires_grad is finetune_projector for p in proj.parameters())

    images = torch.randn(1, 3, 64, 64)
    img_feats = decoder.encode_images(images)
    assert img_feats.shape == (1, expected_tokens, 64)
    txt_emb = decoder.embed_text(torch.tensor([[0, cfg.state_token_id, cfg.action_token_id]]))
    seq = torch.cat([img_feats, txt_emb.to(img_feats.dtype)], dim=1)
    mask = torch.ones(1, seq.size(1), dtype=torch.long)
    logits, mapped = decoder(seq, mask)
    assert logits.shape == (1, seq.size(1), len(tok))
    assert mapped.shape == (1, seq.size(1), 32)
    (logits.sum() + mapped.sum()).backward()


def test_navik_vlm_with_native_vlm_and_dit_context_bridge(monkeypatch) -> None:
    hf_model, tok = _tiny_hf_vlm("qvac/VisionPsy2-490M")

    def _fake_init(self, config, *, hf_model=None, tokenizer=None):
        orig_init(self, config, hf_model=_tiny_hf_vlm("qvac/VisionPsy2-490M")[0], tokenizer=tok)

    orig_init = NativeVLMDecoder.__init__
    monkeypatch.setattr(NativeVLMDecoder, "__init__", _fake_init)

    cfg = NavikVLMConfig(
        emb_dim=32,
        img_size=64,
        vision_encoder="none",
        vision_freeze=True,
        finetune_projector=True,
        llm_backbone="visionpsy2-490m",
        llm_dtype="float32",
        llm_finetune="frozen",
        action_dim=20,
        state_dim=20,
        action_token_bins=8,
        enable_visual_dit=True,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_patch_size=16,
        dit_max_resolution=64,
        world_model_targets=("rgb",),
        num_visual_predict_frames=2,
        depth_action_consistency_enabled=False,
    )
    model = NavikVLM(cfg)
    assert model.vlm is not None and model.spatial_lifter is None
    from Navik_VLA.metrics.diagnostics.param_count import log_module_parameters

    stats = log_module_parameters(model, model_name="NavikVLM")
    assert {"vlm.vision_encoder", "vlm.projector", "vlm.llm_backbone"}.issubset(stats.keys())
    vlm_parts_total = (
        stats["vlm.vision_encoder"]["total"]
        + stats["vlm.projector"]["total"]
        + stats["vlm.llm_backbone"]["total"]
    )
    vlm_unique_total = sum(p.numel() for p in model.vlm.parameters())
    assert vlm_parts_total == vlm_unique_total
    ids = torch.tensor([[cfg.image_token_id, cfg.state_token_id, cfg.action_token_id]])
    logits, act_h, vis_ctx, _ = model(
        images=torch.randn(1, 1, 3, 64, 64),
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=torch.randn(1, 1, 20),
    )
    assert logits.shape[-1] == cfg.vocab_size
    assert act_h is not None and act_h.shape == (1, 1, 32)
    assert vis_ctx is not None and vis_ctx.shape == (1, 4, 32)


def test_horizon_sampler_hand_validity_prevents_zero_interpolation() -> None:
    sampler = HorizonWindowSampler(
        fps=15.0,
        prediction_horizon_seconds=1.0,
        history_horizon_seconds=0.5,
        stride_horizon_seconds=0.5,
        num_sample_frames=3,
        num_predict_frames=5,
        action_horizon=4,
    )
    actions = np.zeros((16, 20), dtype=np.float32)
    actions[0, :10] = 2.0
    actions[1, :10] = 4.0
    # Left hand valid at 0..3, drops out at 4..7; both invalid at 8..15.
    actions[2, :10] = 6.0
    actions[3, :10] = 8.0
    hand_valid = np.zeros((16, 2), dtype=bool)
    hand_valid[:4, 0] = True

    out, valid = sampler.interpolate_actions(actions, 0, hand_valid=hand_valid)
    # pos = [0.0, 3.75, 7.5, 11.25, ...]
    assert out[0, 0] == pytest.approx(2.0)
    # At pos=3.75, lo=3 (valid=8.0) and hi=4 (invalid=0.0): must NOT blend toward 0.0.
    assert out[1, 0] == pytest.approx(0.0)
    assert valid.tolist() == [1, 0, 0, 0]

    # When valid hand is closer (pos=3.25), keep 8.0 instead of blending with 0.0.
    sampler_fine = HorizonWindowSampler(
        fps=15.0,
        prediction_horizon_seconds=1.0,
        num_predict_frames=5,
        action_horizon=15,
    )
    out2, valid2 = sampler_fine.interpolate_actions(actions, 0, hand_valid=hand_valid)
    assert out2[3, 0] == pytest.approx(8.0)  # pos=3.0
    assert valid2[3] == 1
    assert valid2[4] == 0  # pos=4.0 (neither hand valid)


def test_geometry_targets_excludes_dino_and_cli_finetune_flags(tmp_path: Path) -> None:
    cfg_path = tmp_path / "pretrain.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "world_model": {
                        "targets": ["rgb", "dino"],
                        "context_window": 3,
                    }
                },
                "data": {
                    "prediction_horizon_seconds": 3.0,
                    "history_horizon_seconds": 1.0,
                    "stride_horizon_seconds": 1.0,
                },
                "train": {
                    "optimizer": {
                        "choice": "muon",
                        "aux_fused": True,
                        "aux_foreach": False,
                    }
                },
            }
        )
    )
    args = parse_args(["--config", str(cfg_path)])
    assert _geometry_targets(args) == []
    assert args.finetune_vision is None
    assert isinstance(args.finetune_projector, bool)
    assert args.num_predict_frames == 6
    assert args.muon_aux_fused is True
    assert args.muon_aux_foreach is False


def test_teacher_target_annotator_dino_release_and_loss_without_encoder() -> None:
    from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
    from Navik_VLA.training.teacher_target_annotator import TeacherTargetAnnotator

    class _FakeDinoEncoder(torch.nn.Module):
        def forward(self, rgb: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
            return torch.ones(rgb.size(0), rows * cols, 384, dtype=torch.float32) * 0.25

    source_samples = [{"future_frames": torch.randn(2, 3, 64, 64)}]
    annotator = TeacherTargetAnnotator(
        source_samples,
        targets=("rgb", "dino"),
        img_size=64,
        dit_patch_size=16,
        device="cpu",
        dino_encoder=_FakeDinoEncoder(),
    )
    annotated = list(annotator)
    assert len(annotated) == 1
    assert annotator._dino_encoder is None

    dino_targets = annotated[0]["future_dino_targets"].unsqueeze(0)
    assert dino_targets.dtype == torch.float16
    assert dino_targets.shape == (1, 2, 16, 384)

    cfg = NavikVLMConfig(
        emb_dim=32,
        img_size=64,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_patch_size=16,
        dit_max_resolution=64,
        world_model_targets=("rgb", "dino"),
        dino_precompute=True,
        num_visual_predict_frames=2,
        enable_visual_dit=True,
    )
    predictor = RGBFramePredictor(cfg, num_predict_frames=2)
    assert predictor.dino_encoder is None
    out = predictor.compute_loss(
        future_rgb=torch.randn(1, 2, 3, 64, 64),
        text_emb=torch.randn(1, 4, 32),
        num_frames=2,
        future_dino_targets=dino_targets,
    )
    assert "loss_dino_flow" in out
    assert torch.isfinite(out["loss_dino_flow"])


def test_muon_aux_fused_foreach_plumbs_on_cpu() -> None:
    from types import SimpleNamespace

    from Navik_VLA.training.optimizers.optimizer_factory import OptimizerFactory

    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.LayerNorm(16))
    args = SimpleNamespace(
        optimizer="muon",
        lr=1e-4,
        weight_decay=0.01,
        muon_aux_fused=True,
        muon_aux_foreach=False,
    )
    opt = OptimizerFactory.build(model, model.parameters(), args)
    assert opt._aux is not None
    assert not opt._aux.param_groups[0].get("fused")
    assert opt._aux.param_groups[0].get("foreach") is False


def test_camera_boundary_tokens_preserve_action_ids_and_format_prompts() -> None:
    from Navik_VLA.core.config.tokens import (
        get_all_custom_tokens,
        get_camera_special_tokens,
        get_universal_special_tokens,
        get_vocab_size,
    )
    from Navik_VLA.core.prompts import get_prompt_template

    assert get_vocab_size() == 49156
    universal = get_universal_special_tokens(action_token_bins=64)
    first_action_idx = universal.index("<act_0>")
    assert 49152 + first_action_idx == 49156
    cam_toks = get_camera_special_tokens()
    for tok in (
        "<ego_cam_start>",
        "<ego_cam_end>",
        "<overhead_cam_start>",
        "<overhead_cam_end>",
        "<wrist_cam_left_start>",
        "<wrist_cam_left_end>",
        "<wrist_cam_right_start>",
        "<wrist_cam_right_end>",
    ):
        assert tok in cam_toks
        assert universal.index(tok) >= len(get_all_custom_tokens()) + 64

    tmpl = get_prompt_template("chatml")
    assert tmpl.format_camera_tokens(("ego_cam",), 3) == "<ego_cam_start> <image> <image> <image> <ego_cam_end>"
    multi = tmpl.format_camera_tokens(("overhead_cam", "wrist_cam_left", "wrist_cam_right"), 2)
    assert multi == (
        "<overhead_cam_start> <image> <image> <overhead_cam_end> "
        "<wrist_cam_left_start> <image> <image> <wrist_cam_left_end> "
        "<wrist_cam_right_start> <image> <image> <wrist_cam_right_end>"
    )


def test_hale_trunk_resolves_derived_num_predict_frames(tmp_path: Path) -> None:
    from Navik_VLA.rl.config import TrunkConfig
    from Navik_VLA.rl.policy.hale_trunk import HaleTrunk

    cfg_path = tmp_path / "midtrain.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "prediction_horizon_seconds": 3.0,
                    "history_horizon_seconds": 1.0,
                    "stride_horizon_seconds": 1.0,
                }
            }
        )
    )
    cfg = TrunkConfig(vla_config=str(cfg_path), use_world_tokens=True)
    assert HaleTrunk._resolve_num_predict_frames(cfg) == 6


def test_llm_config_rejects_contradicting_lora_and_freeze_flags() -> None:
    from Navik_VLA.core.config.sections.model.llm_config import LLMConfig

    with pytest.raises((NavikVLAConfigError, ValidationError), match="contradicting"):
        LLMConfig.model_validate({"choice": "visionpsy2-490m", "use_lora": True, "freeze_llm": True})


def test_model_overrides_summary_is_valid_yaml() -> None:
    from Navik_VLA.core.config.overrides import format_model_overrides_summary

    rendered = format_model_overrides_summary(
        {"emb_dim": 512, "flow_hidden_dim": 576, "state_hidden_dims": (256, 512), "dino_loss_weight": 1.0}
    )
    parsed = yaml.safe_load(rendered)
    assert parsed["LLM / Backbone"]["emb_dim"] == 512
    assert parsed["Action / Flow"]["state_hidden_dims"] == [256, 512]
    assert parsed["World Model / DiT"]["dino_loss_weight"] == 1.0
