"""Unit tests for LeRobot-style action chunk telemetry plot & visualization fixes."""

from __future__ import annotations

import numpy as np
import torch

from Halo_VLA.visualization.attention_rollout_video import AttentionRolloutVideo
from Halo_VLA.visualization.rollout.lerobot_action_plot import LeRobotActionChunkPlot
from Halo_VLA.visualization.rollout.model_view_film import WIDTH
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm


def test_lerobot_action_chunk_plot_renders_non_blank_uint8_panel() -> None:
    plotter = LeRobotActionChunkPlot(width=916, height=344, max_dims=6)
    pred = np.zeros((16, 70), dtype=np.float32)
    truth = np.zeros((16, 70), dtype=np.float32)
    state_hist = np.zeros((4, 70), dtype=np.float32)
    t = np.linspace(0.0, 2.0 * np.pi, 16, dtype=np.float32)
    for j in range(14):
        pred[:, 56 + j] = np.sin(t + 0.2 * j)
        truth[:, 56 + j] = np.cos(t + 0.1 * j)
        state_hist[:, 56 + j] = 0.25 * (j + 1) / 14.0
    mask = np.zeros(70, dtype=np.float32)
    mask[56:70] = 1.0

    img = plotter.render(
        pred,
        truth,
        state_history=state_hist,
        action_dim_mask=mask,
        cursor_idx=5,
        horizon_seconds=3.0,
    )
    assert img.size == (916, 344)
    arr = np.asarray(img)
    assert arr.dtype == np.uint8 and arr.shape == (344, 916, 3)
    assert int(arr.std()) > 10


def test_batch_quadrant_film_full_width_and_depth_stage() -> None:
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    depth_frame = np.full((64, 64, 3), 180, dtype=np.uint8)
    pred_act = np.random.default_rng(0).normal(size=(16, 14)).astype(np.float32)
    true_act = np.random.default_rng(1).normal(size=(16, 14)).astype(np.float32)
    sample = ShowcasePrediction(
        instruction="pick the orange bar",
        context=[frame, frame, frame],
        future=[frame, frame],
        sampling=[[frame, frame], [frame, frame]],
        state=np.zeros(14, dtype=np.float32),
        true_actions=true_act,
        predicted_actions=pred_act,
        footnote="epoch 1",
        predicted_answer="grasping with both grippers",
        sampling_depth=[[depth_frame, depth_frame], [depth_frame, depth_frame]],
        gt_depth=[depth_frame, depth_frame],
    )
    film = BatchQuadrantFilm(sample, pace=1.0, dataset="simulation_bc")
    frames = list(film.frames())
    assert len(frames) >= 2
    img0, dur0 = frames[0]
    assert img0.size[0] == WIDTH
    assert dur0 > 0


def test_attention_rollout_project_512_action_to_llm_hidden_dim() -> None:
    class _DummyVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_llm = torch.nn.Linear(512, 1024, dtype=torch.float32)

        def project_in(self, x: torch.Tensor) -> torch.Tensor:
            return self.to_llm(x.to(self.to_llm.weight.dtype))

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("C", (), {"img_size": 32, "llm_hidden_size": 1024})()
            self.vlm = _DummyVLM()

    viz = AttentionRolloutVideo()
    spatial = torch.randn(1024, 4, 4)
    act_h = torch.randn(512, dtype=torch.bfloat16)
    hmap = viz._llm_action_to_image_map(_DummyModel(), spatial, act_h, (32, 32))
    assert hmap.shape == (4, 4)
    assert torch.isfinite(hmap).all()


def test_lerobot_select_dims_prefers_active_gt_over_zero_padded_noise() -> None:
    plotter = LeRobotActionChunkPlot(width=916, height=344, max_dims=6)
    t = np.linspace(0.0, 2.0 * np.pi, 16, dtype=np.float32)
    truth = np.zeros((16, 20), dtype=np.float32)
    pred = np.random.default_rng(7).normal(scale=2.0, size=(16, 20)).astype(np.float32)
    active_gt_dims = [0, 1, 2, 10, 11, 12]
    for d in active_gt_dims:
        truth[:, d] = 0.8 * np.sin(t + 0.3 * d)
    chosen = plotter._select_dims(pred, truth, 20)
    assert chosen == active_gt_dims


def test_world_model_action_film_renders_rgb_depth_and_action_chunks() -> None:
    from Halo_VLA.visualization.rollout import RunLabel, WorldModelActionFilm
    from Halo_VLA.visualization.rollout.episode_recording import EpisodeRecording
    from Halo_VLA.visualization.rollout.replan import Replan

    rgb = np.full((64, 64, 3), 110, dtype=np.uint8)
    depth = np.full((64, 64, 3), 170, dtype=np.uint8)
    t = np.linspace(0.0, 1.5, 16, dtype=np.float32)
    gt = np.zeros((16, 14), dtype=np.float32)
    pred = np.zeros((16, 14), dtype=np.float32)
    for j in range(14):
        gt[:, j] = np.sin(t + 0.1 * j)
        pred[:, j] = 0.9 * gt[:, j]
    replan = Replan(
        step=0,
        history=[rgb, rgb, rgb],
        future=[rgb] * 6,
        reply="pick up orange bar",
        chunk=pred,
        future_depth=[depth] * 6,
        gt_chunk=gt,
        gt_future=[rgb] * 6,
        gt_future_depth=[depth] * 6,
        state_history=np.zeros((3, 14), dtype=np.float32),
    )
    rec = EpisodeRecording(
        task="transfer",
        instruction="Grasp orange bar",
        success=True,
        frames=[rgb] * 20,
        positions=[np.zeros(1) for _ in range(20)],
        states=[np.zeros(14, dtype=np.float32) for _ in range(20)],
        replans=[replan],
        expert=gt,
    )
    film = WorldModelActionFilm(rec, RunLabel("MuJoCo", "nimbus"), fps=10)
    frames = list(film.frames(every=4))
    assert len(frames) >= 2
    img0, dur0 = frames[0]
    assert img0.size == (1680, 960)
    assert dur0 > 0
    assert int(np.asarray(img0).std()) > 10


def test_simulation_bc_horizon_packs_aloha_56_70_and_sample_episode() -> None:
    from Halo_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
    from Halo_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset

    cfg = HFStreamingConfig(
        img_size=32,
        action_dim=70,
        state_dim=70,
        num_sample_frames=3,
        num_predict_frames=6,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        action_horizon=16,
        max_samples=2,
        max_episodes=1,
    )
    ds = SimulationBCDataset(cfg, task_kind="transfer", num_tasks=1)
    sample = next(iter(ds))
    assert sample["actions"].shape == (16, 70)
    assert float(sample["actions"][:, 56:70].abs().max()) > 0.01
    assert float(sample["actions"][:, :56].abs().max()) == 0.0
    ep = ds.sample_episode(max_frames=30)
    assert ep is not None
    assert len(ep["frames"]) == 30 and len(ep["depth_frames"]) == 30
    assert ep["action_dim_mask"].shape == (70,) and float(ep["action_dim_mask"][56:70].sum()) == 14.0


def test_stage_progression_resizes_mismatched_height_without_black_padding(tmp_path) -> None:
    from PIL import Image

    from Halo_VLA.visualization.rollout.stage_progression_film import StageProgressionFilm

    f_small = np.full((224, 224, 3), 200, dtype=np.uint8)
    f_big = np.full((448, 448, 3), 180, dtype=np.uint8)
    p1 = StageProgressionFilm.record_stage(tmp_path / "s1", "before_pretrain", [f_small, f_small])
    p2 = StageProgressionFilm.record_stage(tmp_path / "s2", "after_rl", [f_big, f_big])
    out_gif = StageProgressionFilm.compose_progression(
        {"before_pretrain": p1, "after_rl": p2}, tmp_path / "prog.gif", fps=5
    )
    arr = np.asarray(Image.open(out_gif).convert("RGB"))
    # Height is header (36) + target_h (224) = 260; width is 224 + 224 = 448 (zero black padding).
    assert arr.shape == (260, 448, 3)
    assert float(arr[40:, :224].mean()) > 150.0
    assert float(arr[40:, 224:].mean()) > 150.0


def test_ppo_zero_reward_batch_zeroes_advantages() -> None:
    from Halo_VLA.rl.algorithms.ppo_trainer import PPOTrainer
    from Halo_VLA.rl.config.ppo_config import PPOConfig
    from Halo_VLA.rl.rollout.episode import Episode

    actor = torch.nn.Linear(4, 2)
    critic = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    orig_forward = critic.forward
    critic.forward = lambda x: orig_forward(x).squeeze(-1)
    trainer = PPOTrainer(actor, critic, pool=None, config=PPOConfig(epochs=1, batch_size=4))
    ep = Episode(
        obs=np.zeros((6, 4), dtype=np.float32),
        last_obs=np.zeros(4, dtype=np.float32),
        act=np.zeros((6, 2), dtype=np.float32),
        log_prob=np.zeros(6, dtype=np.float32),
        reward=np.zeros(6, dtype=np.float32),
        terminated=False,
    )
    _, _, _, adv, _, _ = trainer._batch([ep])
    assert torch.allclose(adv, torch.zeros_like(adv))


def test_prompt_encoder_simulation_bc_style() -> None:
    from Halo_VLA.rl.policy.prompt_encoder import PromptEncoder

    enc = PromptEncoder("dummy-tok", 224, tokenizer=_TinyTokenizer())
    user_body, asst_body = enc._build_text(
        "Grasp the orange bar.",
        num_images=3,
        num_states=3,
        prompt_style="simulation_bc",
    )
    assert "Predict the future geometry, camera motion, visual rollout, and next action." in user_body
    assert "Step plan: Execute bimanual trajectory." in asst_body


class _TinyTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab = {"<pad>": 0, "<eos>": 1}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, mapping: dict[str, list[str]]) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
                added += 1
        return added


def test_bimanual_env_and_task_apply_gripper_offset() -> None:
    from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
    from Halo_VLA.simulation.config.env_config import EnvConfig
    from Halo_VLA.simulation.config.scene_config import SceneConfig
    from Halo_VLA.simulation.config.task_config import TaskConfig
    from Halo_VLA.simulation.tasks.transfer_task import TransferTask

    env = BimanualEnv(SceneConfig(), EnvConfig())
    env.reset(np.random.default_rng(42))
    left_0 = env.data.site_xpos[env.left.site].copy()
    right_0 = env.data.site_xpos[env.right.site].copy()
    env.apply_gripper_offset((0.03, 0.0, 0.0))
    left_1 = env.data.site_xpos[env.left.site].copy()
    right_1 = env.data.site_xpos[env.right.site].copy()
    assert env.t == 0
    assert float(np.linalg.norm((left_1 - left_0) - np.array([-0.03, 0.0, 0.0]))) < 0.002
    assert float(np.linalg.norm((right_1 - right_0) - np.array([0.03, 0.0, 0.0]))) < 0.002

    task = TransferTask(SceneConfig(), EnvConfig(), TaskConfig(kind="transfer"))
    task.reset(42)
    t_left_0 = task.env.data.site_xpos[task.env.left.site].copy()
    t_right_0 = task.env.data.site_xpos[task.env.right.site].copy()
    task.apply_gripper_offset((0.02, 0.02, -0.015))
    t_left_1 = task.env.data.site_xpos[task.env.left.site].copy()
    t_right_1 = task.env.data.site_xpos[task.env.right.site].copy()
    assert task.env.t == 0
    assert float(np.linalg.norm((t_left_1 - t_left_0) - np.array([-0.02, 0.02, -0.015]))) < 0.0025
    assert float(np.linalg.norm((t_right_1 - t_right_0) - np.array([0.02, 0.02, -0.015]))) < 0.0025


def test_viz_gripper_init_offset_configs_for_midtrain_and_rl() -> None:
    from hale_core.config.load import load_registered_config

    import Halo_VLA.rl.config.vlm_ppo_config  # noqa: F401
    from Halo_VLA.core.config.run_config import load_vla_config

    mid_cfg = load_vla_config("configs/nimbus_smoke/midtrain.yaml")
    assert tuple(mid_cfg.viz.gripper_init_offset) == (0.03, 0.0, 0.0)
    assert tuple(mid_cfg.train_arguments()["vis_gripper_init_offset"]) == (0.03, 0.0, 0.0)

    ppo_cfg = load_registered_config("configs/nimbus_smoke/ppo.yaml", schema="vlm_ppo")
    assert tuple(ppo_cfg.viz.gripper_init_offset) == (0.02, 0.02, -0.015)


def test_attention_rollout_uses_inference_frames_for_midtrain_and_dataset_for_pretrain(
    tmp_path, monkeypatch
) -> None:
    from Halo_VLA.visualization import attention_rollout_video as arv_mod
    from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer

    captured: list[tuple[str, list[np.ndarray] | None, str | None]] = []

    class _FakeAttnVideo:
        def render(self, out_dir, **kwargs):
            captured.append((kwargs["stage_label"], kwargs["episode_frames"], kwargs["instruction"]))
            p = out_dir / "attention_rollout.gif"
            p.write_bytes(b"GIF89a")
            return p

    monkeypatch.setattr(arv_mod, "AttentionRolloutVideo", _FakeAttnVideo)

    inf_frames = [np.full((8, 8, 3), 10, dtype=np.uint8)]
    ds_frames = [np.full((8, 8, 3), 200, dtype=np.uint8)]
    viz = EpochVisualizer(gif_width=320)
    viz.last_episode_frames = inf_frames
    viz.last_episode_instruction = "inference task"
    viz.last_dataset_episode_frames = ds_frames
    viz.last_dataset_instruction = "dataset task"

    dummy_model = torch.nn.Linear(2, 2)
    viz.render_epoch(
        tmp_path,
        epoch=1,
        global_step=1,
        model=dummy_model,
        quadrant=False,
        rollout_model_view=False,
        world_model_action=False,
        rollout_task=False,
        attention_rollout=True,
        stage_label="MIDTRAIN",
        dataset="simulation_bc",
    )
    viz.render_epoch(
        tmp_path,
        epoch=2,
        global_step=2,
        model=dummy_model,
        quadrant=False,
        rollout_model_view=False,
        world_model_action=False,
        rollout_task=False,
        attention_rollout=True,
        stage_label="PRETRAIN",
        dataset="airbot_mmk2",
    )
    assert captured[0][0] == "MIDTRAIN" and captured[0][1] is inf_frames and captured[0][2] == "inference task"
    assert captured[1][0] == "PRETRAIN" and captured[1][1] is ds_frames and captured[1][2] == "dataset task"


def test_flow_data_prediction_masks_inactive_dims_and_overfits_cleanly() -> None:
    from Halo_VLA.nn.models.halo_vla.flow_action_head_mixin import FlowActionHeadMixin
    from Halo_VLA.nn.blocks.heads.flow_action_decoder import FlowActionDecoder

    class _Head(FlowActionHeadMixin):
        def __init__(self) -> None:
            self.action_chunk_size = 4
            self.action_dim = 70
            self.flow_num_ode_steps = 8
            self.config = type("C", (), {"flow_sde_enabled": False, "delta_actions_enabled": False, "action_smoothness_weight": 0.0})()
            self.flow_matching_action_decoder = FlowActionDecoder(
                action_dim_flat=4 * 70,
                obs_dim=32,
                hidden_dim=64,
                prediction="data",
                chunk_size=4,
                action_dim=70,
                num_layers=2,
                num_heads=4,
            )

    torch.manual_seed(0)
    head = _Head()
    dim_mask = torch.zeros(1, 70)
    dim_mask[0, 56:70] = 1.0
    target = torch.zeros(1, 4, 70)
    target[0, :, 56:70] = 0.25 * torch.linspace(-1.0, 1.0, 14).unsqueeze(0)
    act_mask = torch.ones(1, 4)
    cond = torch.randn(1, 1, 32)
    opt = torch.optim.Adam(head.flow_matching_action_decoder.parameters(), lr=3e-3)
    loss_val = 1.0
    for _ in range(45):
        loss = head.compute_flow_loss(cond, target, act_mask, action_dim_mask=dim_mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.item())
    assert loss_val < 0.01
    sampled = head.sample_actions(cond, num_steps=8, action_dim_mask=dim_mask)
    assert sampled.shape == (1, 1, 4, 70)
    assert float(sampled[:, :, :, :56].abs().max()) == 0.0
