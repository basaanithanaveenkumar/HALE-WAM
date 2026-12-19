"""The stages of a run: pretrain the trunk, check the judge, run PPO, draw the results."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.rl.algorithms.recording_grpo_trainer import RecordingGRPOTrainer
from Halo_VLA.rl.algorithms.recording_ppo_trainer import RecordingPPOTrainer
from Halo_VLA.rl.bc.demo_collector import DemoCollector
from Halo_VLA.rl.bc.trunk_pretrainer import TrunkPretrainer
from Halo_VLA.rl.config.vlm_ppo_config import VlmPpoConfig
from Halo_VLA.rl.policy.critic import Critic
from Halo_VLA.rl.policy.flow_actor import FlowActor
from Halo_VLA.rl.policy.hale_trunk import HaleTrunk
from Halo_VLA.rl.policy.image_resizer import ImageResizer
from Halo_VLA.rl.policy.policy_checkpoint import PolicyCheckpoint
from Halo_VLA.rl.policy.prompt_encoder import PromptEncoder
from Halo_VLA.rl.policy.trunk_checkpoint import TrunkCheckpoint
from Halo_VLA.rl.vlm_reward.judge_builder import JudgeBuilder
from Halo_VLA.rl.vlm_reward.judge_fidelity import FidelityResult, JudgeFidelity
from Halo_VLA.rl.vlm_reward.judged_episode import JudgedEpisode
from Halo_VLA.rl.vlm_reward.judged_rollout_pool import JudgedRolloutPool
from Halo_VLA.rl.vlm_reward.reward_judge import RewardJudge
from Halo_VLA.rl.vlm_reward.rollout_summary import RolloutSummary
from Halo_VLA.simulation.tasks import MANIPULATION_TASKS, ManipulationTask
from Halo_VLA.utils import log_module_parameters


class VlmPpoPipeline:
    """Builds the pieces a config describes and runs one stage at a time.

    Args:
        config: the validated run.
        judge: override the configured judge (tests pass a fake one).
        tokenizer: override the downloaded tokenizer (tests).
    """

    def __init__(
        self, config: VlmPpoConfig, judge: RewardJudge | None = None, tokenizer=None
    ) -> None:
        self.config = config
        self._judge, self._tokenizer = judge, tokenizer
        self.device = self._resolve_device(config.device)
        self.output = Path(config.output_dir)

    @staticmethod
    def _resolve_device(name: str) -> str:
        if name != "auto":
            return name
        if torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"

    @cached_property
    def judge(self) -> RewardJudge:
        """Built on first use: a VLM takes memory that pretraining does not need."""
        return self._judge or JudgeBuilder().build(
            self.config.judge, self.config.task.instruction, self.device
        )

    def new_task(self) -> ManipulationTask:
        kind = self.config.task.kind
        if kind not in MANIPULATION_TASKS:
            raise HaloVLAConfigError(
                f"unknown task kind {kind!r}; registered tasks: {sorted(MANIPULATION_TASKS)}"
            )
        task_cls = MANIPULATION_TASKS.get(kind)
        return task_cls(self.config.scene, self.config.env, self.config.task)

    @cached_property
    def _task_dims(self) -> tuple[int, int]:
        task = self.new_task()
        return task.state_dim, task.act_dim

    def new_policy(self) -> tuple[HaleTrunk, FlowActor]:
        """An untrained trunk (pico or full tier ``vla_config``) and flow-matching actor sized to the task."""
        cfg = self.config
        state_dim, act_dim = self._task_dims
        if cfg.trunk.vla_config:
            trunk = HaleTrunk(cfg.trunk, state_dim, prompt=None, instruction=cfg.task.instruction)
        else:
            prompt = PromptEncoder(
                cfg.trunk.tokenizer, cfg.trunk.img_size, self._tokenizer
            ).encode(cfg.task.instruction)
            trunk = HaleTrunk(cfg.trunk, state_dim, prompt)
        self._apply_sim_calibration(trunk)
        return trunk, FlowActor(trunk, act_dim, cfg.initial_std)

    def _apply_sim_calibration(self, trunk: HaleTrunk) -> None:
        """Pass the MuJoCo camera intrinsics and cam_to_ego extrinsics into ``trunk``."""
        import mujoco
        import numpy as np
        import torch

        from Halo_VLA.camera import SimulatorCalibration
        from Halo_VLA.models.kinematics import CameraRig
        from Halo_VLA.models.kinematics.camera_rig import MUJOCO_TO_OPENCV

        task = self.new_task()
        num_cams = max(1, int(getattr(trunk.model_config, "num_cameras", 1)))
        cam_names = (
            ["overhead_cam", "wrist_cam_left", "wrist_cam_right"][:num_cams]
            if num_cams > 1
            else [task.camera_names[0]]
        )
        mujoco.mj_forward(task.model, task.data)
        intrinsics_list, extrinsics_list = [], []
        for camera_name in cam_names:
            camera_id = task.model.camera(camera_name).id
            rig = CameraRig.from_mujoco(
                task.model, camera_name, camera_name, trunk.model_config.img_size
            )
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = task.data.cam_xmat[camera_id].reshape(3, 3) @ MUJOCO_TO_OPENCV
            pose[:3, 3] = task.data.cam_xpos[camera_id]
            calibration = SimulatorCalibration.from_poses(
                np.asarray(rig.intrinsics), pose[None, ...]
            )
            intrinsics_list.append(calibration.intrinsics)
            extrinsics_list.append(calibration.cam_to_ego[0])
        trunk.set_camera_calibration(
            torch.stack(intrinsics_list, dim=0),
            torch.stack(extrinsics_list, dim=0),
        )

    def load_policy(self) -> tuple[HaleTrunk, FlowActor]:
        """Load a pre-existing checkpoint (Stage 1-3 ``init_from`` or ``pretrain.checkpoint``) if present."""
        trunk, actor = self.new_policy()
        if self.config.init_from:
            from Halo_VLA.utils.warm_start_loader import WarmStartLoader

            WarmStartLoader.warm_start_optional(
                trunk.vlm, self.config.init_from, config=trunk.model_config
            )
        ckpt = Path(self.config.pretrain.checkpoint)
        if ckpt.is_file():
            TrunkCheckpoint.load(ckpt, trunk, actor)
            logger.info("loaded RL starting policy from {}", ckpt)
        elif not self.config.init_from or not Path(self.config.init_from).is_file():
            logger.info("initializing RL policy directly without Behavior Cloning warm-start")
        trunk.to(self.device).eval().requires_grad_(False)
        # Keep the trunk frozen, but make the entire FlowActor (midtrain weights + adapters) trainable.
        actor.restore_trainable_adapters(pretrained_lora=False)
        return trunk, actor.to(self.device).eval()

    def pretrain(self) -> float:
        """Stage 1: behaviour cloning. Returns the final action error."""
        cfg = self.config
        torch.manual_seed(cfg.pretrain.seed)
        resize = ImageResizer(cfg.trunk.img_size)
        demos = DemoCollector(self.new_task(), resize, cfg.pretrain).collect()
        trunk, actor = self.new_policy()
        log_module_parameters(trunk.vlm, model_name="HaloVLM (BC pretrain)", logger_fn=logger)
        log_module_parameters(actor, model_name="Actor (BC pretrain)", logger_fn=logger)
        error = TrunkPretrainer(cfg.pretrain, self.device).train(trunk, actor, demos)
        TrunkCheckpoint.save(cfg.pretrain.checkpoint, trunk, actor)
        logger.info("saved {}", cfg.pretrain.checkpoint)
        return error

    def probe(self) -> FidelityResult:
        """Stage 2: how well the judge follows the true height."""
        result = JudgeFidelity(self.new_task(), self.judge).measure()
        logger.info("judge fidelity: {}", result)
        self._write_json(
            "fidelity.json",
            {
                "judge": self.config.judge.model_dump(),
                "spearman": result.spearman,
                "auc": result.auc,
                "lifts": result.lifts.tolist(),
                "scores": result.scores.tolist(),
            },
        )
        writer = self._tb_writer()
        if writer is not None:
            writer.add_scalar("probe/spearman", float(result.spearman), 0)
            writer.add_scalar("probe/auc", float(result.auc), 0)
            writer.add_scalar("probe/score_min", float(result.scores.min()), 0)
            writer.add_scalar("probe/score_max", float(result.scores.max()), 0)
            writer.close()
        return result

    def train(self) -> tuple[RolloutSummary, RolloutSummary]:
        """Stage 3: evaluate, run PPO, evaluate again on the same seeds -> before, after."""
        cfg = self.config
        trunk, actor = self.load_policy()
        # JudgedRolloutPool returns CPU features and calls action.numpy(), so keep actor/critic on CPU.
        actor = actor.cpu()
        torch.manual_seed(cfg.grpo.seed if cfg.algorithm == "grpo" else cfg.ppo.seed)
        critic = Critic(trunk.feature_dim)
        log_module_parameters(trunk.vlm, model_name="HaloVLM (RL)", logger_fn=logger)
        log_module_parameters(actor, model_name=f"Actor ({cfg.algorithm.upper()})", logger_fn=logger)
        if cfg.algorithm == "ppo":
            log_module_parameters(critic, model_name="Critic (PPO)", logger_fn=logger)
        seeds = list(range(cfg.eval_first_seed, cfg.eval_first_seed + cfg.eval_episodes))
        pool = JudgedRolloutPool(
            self.new_task,
            trunk,
            self.judge,
            cfg.judge.every_steps,
            self.device,
            baseline_score=cfg.judge.baseline_score,
            progress_weight=cfg.judge.progress_weight,
        )
        writer = self._tb_writer()
        try:
            before = pool.collect(actor, seeds, explore=False)
            logger.info("before {}: {}", cfg.algorithm.upper(), RolloutSummary.of(before))
            if cfg.algorithm == "grpo":
                trainer = RecordingGRPOTrainer(actor, pool, cfg.grpo, writer=writer)
            else:
                trainer = RecordingPPOTrainer(actor, critic, pool, cfg.ppo, writer=writer)
            trainer.train()
            after = pool.collect(actor, seeds, explore=False)
        finally:
            pool.close()
        summaries = RolloutSummary.of(before), RolloutSummary.of(after)
        logger.info("A/B  before: {}  |  after: {}", *summaries)
        if writer is not None:
            for tag, summary in (("before", summaries[0]), ("after", summaries[1])):
                writer.add_scalar(f"eval/{tag}_judge_score", summary.judge_score, 0)
                writer.add_scalar(f"eval/{tag}_final_lift_cm", summary.final_lift * 100.0, 0)
                writer.add_scalar(f"eval/{tag}_max_lift_cm", summary.max_lift * 100.0, 0)
                writer.add_scalar(f"eval/{tag}_success_rate", summary.success_rate, 0)
            writer.close()

        ckpt_out = cfg.grpo.checkpoint if cfg.algorithm == "grpo" else cfg.ppo.checkpoint
        PolicyCheckpoint.save(ckpt_out, actor, critic)
        self._save_episode("before.npz", before[0])
        self._save_episode("after.npz", after[0])
        self._write_json(
            "results.json",
            {
                "config": cfg.model_dump(),
                "before": summaries[0].as_dict(),
                "after": summaries[1].as_dict(),
                "history": trainer.history,
            },
        )
        return summaries

    def _save_episode(self, name: str, episode: JudgedEpisode) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        payload = {
            "frames": episode.frames,
            "scores": episode.scores,
            "lifts": episode.lifts,
            "score_steps": episode.score_steps,
        }
        if episode.positions.size:
            payload["positions"] = episode.positions
        np.savez_compressed(self.output / name, **payload)

    def _write_json(self, name: str, payload: dict) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / name).write_text(json.dumps(payload, indent=1))

    def _tb_writer(self):
        if not getattr(self.config, "tensorboard", True):
            return None
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = self.output / "tb"
        tb_dir.mkdir(parents=True, exist_ok=True)
        logger.info("TensorBoard log dir: {}  (tensorboard --logdir {})", tb_dir, tb_dir)
        return SummaryWriter(log_dir=str(tb_dir))
