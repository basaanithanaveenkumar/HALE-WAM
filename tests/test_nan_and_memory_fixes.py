"""Unit and regression tests for refactored training, MeanFlow JVP, and sliding-window world model."""

from types import SimpleNamespace

import torch

from Halo_VLA.core.config.model_config import HaloVLMConfig
from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.core.exceptions import ModelInputError
from Halo_VLA.nn.models.halo_vla import HaloVLM
from Halo_VLA.nn.models.visual_prediction.frame_target_assembler import (
    assemble_world_targets,
    build_sliding_context_windows,
)
from Halo_VLA.losses.composite.visual_prediction_loss import _ssim_loss
from Halo_VLA.nn.models.visual_prediction.mean_flow import MeanFlow
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Halo_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Halo_VLA.nn.models.backbones.dit import DiT
from Halo_VLA.training.amp_precision import resolve_amp_dtype


def _tiny_dit() -> DiT:
    cfg = SimpleNamespace(
        dit_hidden_size=192,
        dit_patch_size=8,
        dit_num_heads=4,
        dit_depth=2,
        dit_in_channels=3,
        dit_out_channels=3,
        dit_max_resolution=32,
        dit_mlp_ratio=4.0,
        emb_dim=16,
        dit_time_freq_dim=32,
    )
    return DiT(cfg)


def test_meanflow_target_is_finite_with_fused_attention() -> None:
    model = _tiny_dit()
    ctx = torch.randn(2, 16)
    fn = lambda z, r, t: model(z, r, ctx, interval=t - r)  # noqa: E731
    z, v = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    r, t = torch.tensor([0.1, 0.2]), torch.tensor([0.6, 0.9])
    target = MeanFlow.target(fn, z, r, t, v)
    assert target.shape == z.shape and torch.isfinite(target).all()


def test_ssim_is_finite_and_zero_for_identical_images_under_bf16_autocast() -> None:
    img = torch.rand(2, 3, 32, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = _ssim_loss(img.bfloat16(), img.bfloat16())
    assert torch.isfinite(loss) and abs(loss.item()) < 1e-3


def test_resolve_amp_dtype() -> None:
    assert resolve_amp_dtype("fp32", torch.device("cpu")) == (None, False)
    assert resolve_amp_dtype("bf16", torch.device("cpu")) == (torch.bfloat16, False)
    assert resolve_amp_dtype("auto", torch.device("mps")) == (torch.bfloat16, False)


def test_assemble_world_targets_and_sliding_windows() -> None:
    spec = WorldModelTargets(("rgb", "depth"))
    rgb = torch.rand(2, 3, 3, 16, 16)
    geo = torch.rand(2, 3, 4, 16, 16)
    valid = torch.ones(2, 3, 1, 16, 16)
    stacked, valid_out = assemble_world_targets(
        spec, future_rgb=rgb, num_frames=2, future_geometry=geo, geometry_valid=valid
    )
    assert stacked.shape == (2, 2, 4, 16, 16)
    assert valid_out is not None and valid_out.shape == (2, 2, 1, 16, 16)

    history = torch.arange(2 * 2 * 4 * 8, dtype=torch.float32).view(2, 2, 4, 8)
    future = torch.arange(2 * 2 * 4 * 8, dtype=torch.float32).view(2, 2, 4, 8) + 1000.0
    windows = build_sliding_context_windows(history, future, num_frames=3, context_window=2)
    assert windows.shape == (2, 3, 8, 8)
    # Step 0: [H0, H1]; Step 1: [H1, F0]; Step 2: [F0, F1]
    assert torch.equal(windows[:, 0], history.reshape(2, 8, 8))
    assert torch.equal(windows[:, 1, :4], history[:, 1])
    assert torch.equal(windows[:, 1, 4:], future[:, 0])
    assert torch.equal(windows[:, 2], future.reshape(2, 8, 8))

    try:
        assemble_world_targets(spec, future_rgb=rgb, num_frames=2)
        raise AssertionError("Expected ModelInputError when geometry is missing")
    except ModelInputError:
        pass


def test_rgb_frame_predictor_sliding_window_and_autoregressive_rollout() -> None:
    torch.manual_seed(0)
    cfg = HaloVLMConfig(
        emb_dim=32,
        dit_hidden_size=192,
        dit_patch_size=8,
        dit_num_heads=4,
        dit_depth=2,
        dit_max_resolution=32,
        dit_time_freq_dim=32,
        world_model_targets=("rgb",),
        world_model_context_window=2,
    )
    predictor = RGBFramePredictor(cfg, num_predict_frames=3)
    assert not hasattr(predictor, "context_frame_enc")

    out = predictor.compute_loss(
        torch.rand(2, 3, 3, 32, 32),
        torch.randn(2, 2 * 4, 32),
        num_frames=3,
        future_context_emb=torch.randn(2, 2, 4, 32),
    )
    assert "loss_rgb_edge" in out and torch.isfinite(out["loss_rgb_total"])
    out["loss_rgb_total"].backward()
    assert predictor.dit_rgb.unpatch_embed.weight.grad is not None

    encode_calls = []

    def fake_encoder(img: torch.Tensor) -> torch.Tensor:
        encode_calls.append(img.shape)
        return torch.randn(img.size(0), 4, 32)

    sampled = predictor.eval().predict_future_frames(
        32, 32, torch.randn(1, 8, 32), num_frames=3, frame_encoder=fake_encoder
    )
    assert sampled.shape == (1, 3, 3, 32, 32)
    assert len(encode_calls) == 2


def test_halo_vlm_passes_only_last_context_window_tokens() -> None:
    cfg = HaloVLMConfig(
        img_size=32,
        patch_size=16,
        emb_dim=32,
        vit_num_layers=1,
        vit_num_heads=2,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=2,
        dec_mlp_dim=64,
        dit_hidden_size=192,
        dit_patch_size=8,
        dit_num_heads=4,
        dit_depth=1,
        dit_max_resolution=32,
        world_model_targets=("rgb",),
        world_model_context_window=2,
    )
    model = HaloVLM(cfg).eval()
    ids = torch.randint(0, 100, (1, 10))
    ids[0, :3] = cfg.image_token_id
    ids[0, 3] = cfg.state_token_id
    _, _, visual_ctx, _ = model(
        images=torch.randn(1, 3, 3, 32, 32),
        input_ids=ids,
        attention_mask=torch.ones(1, 10, dtype=torch.long),
        states=torch.randn(1, 1, cfg.state_dim),
    )
    # 3 history images with context_window=2 -> only last 2 frames' tokens (2 * 4 = 8)
    assert visual_ctx is not None and visual_ctx.shape == (1, 8, 32)


def test_master_tpv_pretrain_config_has_context_window_2() -> None:
    cfg = load_vla_config("configs/nimbus_tpv/pretrain.yaml")
    assert cfg.model.world_model.context_window == 2
    assert cfg.model.action.rt2_tokens.token_bins == 64
    assert cfg.model.lifter.projector.choice == "pixel_unshuffle"


def test_qformer_tpv_compression_and_tpv_tensorboard_panel() -> None:
    from Halo_VLA.visualization.tpv_tensorboard import build_tpv_epoch_panel

    cfg = HaloVLMConfig(
        img_size=32,
        patch_size=16,
        emb_dim=32,
        vit_num_layers=1,
        vit_num_heads=2,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=2,
        dec_mlp_dim=64,
        lifting_type="tpvformer",
        lifting_resolution=(4, 4, 2),
        lifting_channels=16,
        lifting_num_layers=1,
        lifting_num_heads=2,
        lifting_output_triplanes=True,
        lifting_share_image_features=True,
        proj_type="qformer",
        qformer_num_queries=8,
        qformer_hidden_dim=32,
        qformer_num_layers=1,
        qformer_num_heads=2,
        world_model_targets=("rgb",),
        world_model_context_window=1,
    )
    model = HaloVLM(cfg).eval()
    ids = torch.randint(0, 100, (1, 10))
    ids[0, :2] = cfg.image_token_id
    ids[0, 2] = cfg.state_token_id
    batch = {
        "images": torch.randn(1, 2, 3, 32, 32),
        "input_ids": ids,
        "attention_mask": torch.ones(1, 10, dtype=torch.long),
        "states": torch.randn(1, 1, cfg.state_dim),
    }
    _, _, visual_ctx, _ = model(**batch)
    # 3 TPV planes * 8 queries + 1 raw 2D * 8 queries = 32 tokens per frame (for last 1 frame).
    assert visual_ctx is not None and visual_ctx.shape == (1, 32, 32)

    panel = build_tpv_epoch_panel(model, batch)
    assert panel is not None and panel.shape == (3, 32, 128)
    assert torch.isfinite(panel).all() and panel.min() >= 0.0 and panel.max() <= 1.0


def test_pixel_unshuffle_projector_merges_square_grids_and_preserves_depth_planes() -> None:
    from Halo_VLA.core.config.sections.vision.projector_config import ProjectorConfig
    from Halo_VLA.nn.blocks.projectors import PixelUnshuffleProjector

    cfg = ProjectorConfig(choice="pixel_unshuffle")
    assert cfg.choice == "pixel_unshuffle"

    proj = PixelUnshuffleProjector(vision_dim=16, llm_dim=32)
    xy = proj(torch.randn(2, 144, 16))   # 12x12 -> 6x6 = 36
    xz = proj(torch.randn(2, 48, 16))    # 12x4  -> kept at 48
    raw = proj(torch.randn(2, 196, 16))  # 14x14 -> 7x7 = 49
    assert xy.shape == (2, 36, 32)
    assert xz.shape == (2, 48, 32)
    assert raw.shape == (2, 49, 32)


def test_hale_trunk_accepts_camera_calibration() -> None:
    from Halo_VLA.rl.config.trunk_config import TrunkConfig
    from Halo_VLA.rl.policy.hale_trunk import HaleTrunk

    cfg = TrunkConfig(img_size=32, patch_size=8, emb_dim=32, num_layers=1, num_heads=2)
    prompt = (torch.randint(0, 100, (1, 16)), torch.ones(1, 16, dtype=torch.long))
    trunk = HaleTrunk(cfg, state_dim=14, prompt=prompt)
    trunk.input_ids[0, 5] = trunk.model_config.action_token_id
    trunk.set_camera_calibration(torch.eye(3).unsqueeze(0), torch.eye(4).unsqueeze(0))
    assert bool(trunk.has_calibration.item())
    out = trunk(torch.randint(0, 255, (2, 32, 32, 3), dtype=torch.uint8), torch.randn(2, 14))
    assert out.shape == (2, 46) and torch.isfinite(out).all()


def test_hale_trunk_supports_3_cameras_and_calibration() -> None:
    from Halo_VLA.rl.config.trunk_config import TrunkConfig
    from Halo_VLA.rl.policy.hale_trunk import HaleTrunk

    cfg = TrunkConfig(img_size=32, patch_size=8, emb_dim=32, num_layers=1, num_heads=2)
    prompt = (torch.randint(0, 100, (1, 16)), torch.ones(1, 16, dtype=torch.long))
    trunk = HaleTrunk(cfg, state_dim=14, prompt=prompt)
    trunk.model_config.num_cameras = 3
    trunk.camera_intrinsics = torch.zeros(3, 3, 3)
    trunk.camera_extrinsics = torch.zeros(3, 4, 4)
    trunk.input_ids[0, :3] = trunk.model_config.image_token_id
    trunk.input_ids[0, 5] = trunk.model_config.action_token_id
    trunk.set_camera_calibration(torch.eye(3).expand(3, 3, 3).clone(), torch.eye(4).expand(3, 4, 4).clone())
    out = trunk(torch.randint(0, 255, (2, 3, 32, 32, 3), dtype=torch.uint8), torch.randn(2, 14))
    assert out.shape == (2, 46) and torch.isfinite(out).all()


def test_training_logger_logs_grad_and_param_norms() -> None:
    import tempfile
    from types import SimpleNamespace
    from Halo_VLA.training.training_logger import TrainingLogger

    with tempfile.TemporaryDirectory() as tmpdir:
        args = SimpleNamespace(log_every=1, tensorboard_dir=tmpdir, tb_run_name="test", tb_image_every=0)
        tl = TrainingLogger(args, is_main=True)
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        x = torch.randn(2, 4)
        model(x).sum().backward()

        logged: dict[str, float] = {}
        histograms: dict[str, int] = {}
        tl.writer.add_scalar = lambda tag, val, step: logged.__setitem__(tag, float(val))  # type: ignore[assignment]
        tl.writer.add_histogram = lambda tag, vals, step: histograms.__setitem__(tag, int(vals.numel()))  # type: ignore[assignment]
        tl.log_module_grad_norms(model, global_step=1)
        tl.epoch_params(epoch=1, model=model)
        step_out = SimpleNamespace(
            lang=torch.tensor(1.0), act=torch.tensor(1.0), vis=torch.tensor(1.0),
            total=torch.tensor(3.0), vis_sub={},
        )
        tl.step(1, 1, 1, 1, step_out, 1e-4, torch.zeros(1, 1, 3, 8, 8), grad_norm=0.5)
        tl.close()
        assert "grad_norm/0/weight" in logged and "param_norm/0/weight" in logged and "param_std/0/weight" in logged
        assert "params/0/weight" in histograms and "grads/0/weight" in histograms
        assert "grads/0_norm" not in logged and "params/0_norm" not in logged
        assert logged.get("optim/grad_norm") == 0.5


def test_midtrain_config_has_3_input_cameras_and_overhead_predict_camera() -> None:
    from Halo_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset

    cfg = load_vla_config("configs/nimbus/midtrain.yaml")
    assert cfg.data.sim_cameras == ["overhead_cam", "wrist_cam_left", "wrist_cam_right"]
    assert cfg.data.sim_predict_cameras == ["overhead_cam"]
    assert cfg.train_arguments()["num_predict_frames"] == 6
    _, rigs, _ = SimulationBCDataset.consistency_metadata(
        32, cameras=("overhead_cam", "wrist_cam_left", "wrist_cam_right")
    )
    assert [r.name for r in rigs] == ["overhead_cam", "wrist_cam_left", "wrist_cam_right"]


def test_depth_action_consistency_handles_unmatched_camera_rows() -> None:
    from Halo_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
    from Halo_VLA.nn.models.consistency import DepthActionConsistency

    tree, rigs, action_scale = SimulationBCDataset.consistency_metadata(32)
    term = DepthActionConsistency(
        tree, rigs, frame_stride=1, chunk_size=16, weight=1.0, warmup_steps=0, ramp_steps=1,
        action_mode="delta", action_scale=action_scale,
    )
    term.train()
    # Camera index 1 has no rig in single-rig `rigs`; must return 0 instead of torch.cat([]) ValueError.
    rows = torch.tensor([[0, 1, 0]], dtype=torch.long)
    loss, info = term(
        depth_predicted=torch.ones(1, 1, 32, 32),
        rows=rows,
        actions=torch.zeros(1, 16, 14),
        flow_time=torch.ones(1),
        states=torch.zeros(1, 10, 14),
        depth_now=torch.ones(1, 1, 1, 32, 32),
        depth_true=torch.ones(1, 1, 10, 1, 32, 32),
    )
    assert loss.item() == 0.0 and info["consistency"] == 0.0


def test_tier_configs_inherit_model_dataset_training_while_master_stays_standalone() -> None:
    from pathlib import Path
    import yaml
    from hale_core.config.load import load_yaml_tree
    from Halo_VLA.cli.trace import _inheritance_chain

    for master_yaml in sorted(Path("configs/nimbus").glob("*.yaml")):
        raw = yaml.safe_load(master_yaml.read_text())
        assert "inherits" not in raw and "_base_" not in raw, f"{master_yaml} must stay standalone"

    for tier in ("pico", "nano", "base"):
        for stage in ("pretrain", "midtrain"):
            p = Path(f"configs/{tier}/{stage}.yaml")
            raw = yaml.safe_load(p.read_text())
            assert isinstance(raw.get("inherits"), list) and len(raw["inherits"]) == 3
            assert len(_inheritance_chain(p)) == 4
            cfg = load_vla_config(p)
            assert cfg.variant == raw["variant"]
        for rl_stage in ("ppo", "grpo"):
            p = Path(f"configs/{tier}/{rl_stage}.yaml")
            raw = yaml.safe_load(p.read_text())
            assert isinstance(raw.get("inherits"), list)
            rl_cfg = load_yaml_tree(p)
            assert rl_cfg["algorithm"] == rl_stage
