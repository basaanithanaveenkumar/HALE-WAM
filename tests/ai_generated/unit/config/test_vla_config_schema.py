"""Unit tests for the strict single-choice ``VLARunConfig`` schema and ``NavikVLAConfigError`` rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from Navik_VLA.core.config.run_config import VLARunConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError


def _valid_llm_model() -> dict:
    return {
        "latent_dim": 512,
        "vision": {"choice": "fastvit_t8", "image_size": 224, "pretrained": True},
        "projector": {"choice": "mlp"},
        "lifter": {"choice": "tpvformer", "resolution": [12, 12, 4]},
        "llm": {"choice": "slm4all-v1", "use_lora": True, "lora_r": 16},
        "action": {"choice": "navik_flow", "action_dim": 14, "state_dim": 14, "chunk_size": 16},
        "world_model": {"choice": "meanflow_dit", "targets": ["rgb"]},
        "consistency": {"choice": "none"},
        "dual_system": {"choice": "none"},
    }


def _assert_config_error(model_dict: dict, match: str | None = None) -> None:
    with pytest.raises((NavikVLAConfigError, ValidationError)) as exc:
        VLARunConfig.model_validate({"variant": "test", "model": model_dict})
    if match is not None:
        assert match in str(exc.value), str(exc.value)


def test_pretrained_llm_rejects_from_scratch_navik_decoder_block() -> None:
    model = _valid_llm_model()
    model["llm"]["navik_decoder"] = {"num_layers": 4}
    _assert_config_error(model, "navik_decoder")


def test_pretrained_llm_rejects_disabled_lora_options() -> None:
    model = _valid_llm_model()
    model["llm"] = {"choice": "slm4all-v1", "use_lora": False, "lora_r": 16}
    _assert_config_error(model, "lora_r")


def test_from_scratch_decoder_and_mot_are_selected_under_llm_and_forbid_hf_fields() -> None:
    for choice, expected_mot in (("navik_decoder", False), ("navik_mot", True)):
        cfg = VLARunConfig.model_validate(
            {
                "model": {
                    "latent_dim": 256,
                    "vision": {"choice": "navik_vit", "navik_vit": {"num_layers": 2, "num_heads": 4, "mlp_dim": 256}},
                    "projector": {"choice": "mlp"},
                    "lifter": {"choice": "none"},
                    "llm": {"choice": choice, "navik_decoder": {"num_layers": 2, "num_heads": 4, "mlp_dim": 256}},
                    "action": {"choice": "navik_flow", "action_dim": 7, "state_dim": 7},
                    "world_model": {"choice": "none"},
                    "consistency": {"choice": "none"},
                }
            }
        )
        assert cfg.train_arguments()["llm_backbone"] is None
        assert cfg.model_overrides()["use_mot"] is expected_mot
        assert cfg.model_overrides()["emb_dim"] == 256

    bad = _valid_llm_model()
    bad["llm"] = {"choice": "navik_mot", "lora_r": 8}
    _assert_config_error(bad, "lora_r")


def test_fastvit_rejects_navik_vit_block_and_navik_vit_rejects_model_id() -> None:
    bad_fastvit = _valid_llm_model()
    bad_fastvit["vision"]["navik_vit"] = {"patch_size": 16}
    _assert_config_error(bad_fastvit, "navik_vit")

    bad_navik_vit = _valid_llm_model()
    bad_navik_vit["vision"] = {"choice": "navik_vit", "model_id": "google/siglip-base-patch16-224"}
    _assert_config_error(bad_navik_vit, "model_id")


def test_projector_rejects_unused_sibling_blocks_and_matches_vision() -> None:
    bad_mlp = _valid_llm_model()
    bad_mlp["projector"] = {"choice": "mlp", "qformer": {"num_queries": 32}}
    _assert_config_error(bad_mlp, "qformer")

    bad_qformer = _valid_llm_model()
    bad_qformer["projector"] = {"choice": "qformer", "gated_cross_attention": {"num_latents": 16}}
    _assert_config_error(bad_qformer, "gated_cross_attention")

    bad_none = _valid_llm_model()
    bad_none["projector"] = {"choice": "none"}
    _assert_config_error(bad_none, "projector")


def test_lifter_none_rejects_geometry_params() -> None:
    model = _valid_llm_model()
    model["lifter"] = {"choice": "none", "resolution": [12, 12, 4]}
    _assert_config_error(model, "resolution")

    model_share = _valid_llm_model()
    model_share["lifter"] = {"choice": "none", "share_image_features": True}
    _assert_config_error(model_share, "share_image_features")

    good = _valid_llm_model()
    good["lifter"]["share_image_features"] = True
    cfg = VLARunConfig.model_validate({"model": good})
    assert cfg.model_overrides()["lifting_share_image_features"] is True


def test_native_vlm_requires_vision_none_projector_none_and_forbids_lifting() -> None:
    bad_lift = _valid_llm_model()
    bad_lift["vision"] = {"choice": "none"}
    bad_lift["projector"] = {"choice": "none"}
    bad_lift["lifter"] = {"choice": "tpvformer"}
    bad_lift["llm"] = {"choice": "visionpsy2-490m"}
    _assert_config_error(bad_lift, "does not use 3D lifting")

    bad_text_only = _valid_llm_model()
    bad_text_only["vision"] = {"choice": "none"}
    bad_text_only["projector"] = {"choice": "none"}
    bad_text_only["lifter"] = {"choice": "none"}
    bad_text_only["llm"] = {"choice": "slm4all-v1"}
    _assert_config_error(bad_text_only, "vision-language")

    good_native = _valid_llm_model()
    good_native["vision"] = {"choice": "none", "finetune": True}
    good_native["projector"] = {"choice": "none", "finetune": False}
    good_native["lifter"] = {"choice": "none"}
    good_native["llm"] = {"choice": "visionpsy2-490m"}
    cfg = VLARunConfig.model_validate({"model": good_native})
    assert cfg.train_arguments()["vision_freeze"] is False
    assert cfg.train_arguments()["finetune_projector"] is False

    bad_lfm = _valid_llm_model()
    bad_lfm["llm"] = {"choice": "lfm3-1.7b-base"}
    _assert_config_error(bad_lfm, "archive/lfm-models")


def test_action_decoder_rejects_unused_mode_blocks() -> None:
    bad_tokens = _valid_llm_model()
    bad_tokens["action"] = {"choice": "rt2_tokens", "navik_flow": {"num_ode_steps": 16}}
    _assert_config_error(bad_tokens, "navik_flow")

    bad_flow = _valid_llm_model()
    bad_flow["action"] = {"choice": "navik_flow", "rt2_tokens": {"token_bins": 256}}
    _assert_config_error(bad_flow, "rt2_tokens")


def test_world_model_none_rejects_world_fields_and_target_specific_weights_validated() -> None:
    bad_none = _valid_llm_model()
    bad_none["world_model"] = {"choice": "none", "targets": ["rgb"]}
    _assert_config_error(bad_none, "targets")

    bad_rgb_loss = _valid_llm_model()
    bad_rgb_loss["world_model"] = {"choice": "meanflow_dit", "targets": ["depth"], "ssim_weight": 0.4}
    _assert_config_error(bad_rgb_loss, "ssim_weight")


def test_consistency_requires_active_world_model_with_depth_target() -> None:
    bad_rgb = _valid_llm_model()
    bad_rgb["consistency"] = {"choice": "depth_action", "weight": 1.0}
    _assert_config_error(bad_rgb, "depth")

    bad_no_wm = _valid_llm_model()
    bad_no_wm["world_model"] = {"choice": "none"}
    bad_no_wm["consistency"] = {"choice": "depth_action"}
    _assert_config_error(bad_no_wm, "world_model")

    bad_none_params = _valid_llm_model()
    bad_none_params["consistency"] = {"choice": "none", "weight": 1.0}
    _assert_config_error(bad_none_params, "weight")

    good = _valid_llm_model()
    good["world_model"] = {"choice": "meanflow_dit", "targets": ["depth", "normal"]}
    good["consistency"] = {"choice": "depth_action", "weight": 1.0}
    cfg = VLARunConfig.model_validate({"model": good})
    assert cfg.train_arguments()["consistency_enabled"] is True
    assert cfg.model_overrides()["depth_action_consistency_enabled"] is True


def test_lifter_projector_validation_and_language_dream_removed() -> None:
    model = _valid_llm_model()
    model.pop("projector")
    model["lifter"]["projector"] = {"choice": "qformer", "qformer": {"num_queries": 16}}
    cfg = VLARunConfig.model_validate({"model": model})
    assert cfg.train_arguments()["projector_type"] == "qformer"
    assert cfg.model_overrides()["qformer_num_queries"] == 16
    assert not hasattr(cfg.data, "language_dream")
    assert "language_dream_enabled" not in cfg.train_arguments()

    bad_none_lifter = _valid_llm_model()
    bad_none_lifter["lifter"] = {"choice": "none", "projector": {"choice": "mlp"}}
    _assert_config_error(bad_none_lifter, "projector")

    bad_none_proj = _valid_llm_model()
    bad_none_proj["lifter"]["projector"] = {"choice": "none"}
    _assert_config_error(bad_none_proj, "none")

    bad_conflict = _valid_llm_model()
    bad_conflict["projector"] = {"choice": "mlp"}
    bad_conflict["lifter"]["projector"] = {"choice": "qformer"}
    _assert_config_error(bad_conflict, "conflicting projector choices")
