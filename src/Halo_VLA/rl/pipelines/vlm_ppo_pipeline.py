"""The stages of a run: pretrain the trunk, check the judge, run PPO, draw the results."""

from __future__ import annotations

import json
from contextlib import nullcontext
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Halo_VLA.core.device import get_device
from Halo_VLA.core.exceptions import HaloVLAConfigError
from Halo_VLA.logging_utils.gpu_utilization_monitor import GpuUtilizationMonitor
from Halo_VLA.metrics.diagnostics.param_count import log_module_parameters
from Halo_VLA.rl.algorithms.flow_grpo.recording_flow_grpo_trainer import RecordingFlowGRPOTrainer
from Halo_VLA.rl.algorithms.fpo.recording_fpo_trainer import RecordingFPOTrainer
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_policy import PiRLPolicy
from Halo_VLA.rl.algorithms.pi_rl.recording_pi_rl_trainer import RecordingPiRLTrainer
from Halo_VLA.rl.algorithms.ram.recording_ram_trainer import RecordingRAMTrainer
from Halo_VLA.rl.algorithms.recording_grpo_trainer import RecordingGRPOTrainer
from Halo_VLA.rl.algorithms.recording_ppo_trainer import RecordingPPOTrainer
from Halo_VLA.rl.algorithms.reinflow.recording_reinflow_trainer import RecordingReinFlowTrainer
from Halo_VLA.rl.algorithms.reinflow.reinflow_policy import ReinFlowPolicy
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
        self.gpu_monitor: GpuUtilizationMonitor | None = (
            GpuUtilizationMonitor(
                device=self.device,
                gap_threshold_pct=float(getattr(config, "gpu_gap_threshold", 20.0)),
            )
            if getattr(config, "gpu_monitor", False)
            else None
        )

    @staticmethod
    def _resolve_device(name: str) -> str:
        return get_device(name)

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

        from Halo_VLA.data.camera import SimulatorCalibration
        from Halo_VLA.nn.blocks.kinematics import CameraRig
        from Halo_VLA.nn.blocks.kinematics.camera_rig import MUJOCO_TO_OPENCV

        task = self.new_task()
        num_cams = max(1, int(getattr(trunk.model_config, "num_cameras", 1)))
        if len(task.camera_names) >= num_cams:
            cam_names = list(task.camera_names[:num_cams])
        elif num_cams > 1:
            cam_names = ["overhead_cam", "wrist_cam_left", "wrist_cam_right"][:num_cams]
        else:
            cam_names = [task.camera_names[0]]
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
            from Halo_VLA.training.warm_start_loader import WarmStartLoader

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
        ctx = self.gpu_monitor.phase("probe") if self.gpu_monitor is not None else nullcontext()
        with ctx:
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

    def _build_trainer(
        self,
        actor: FlowActor,
        critic: Critic,
        pool: JudgedRolloutPool,
        writer,
    ) -> tuple[object, torch.nn.Module]:
        """Instantiate the configured RL trainer and matching evaluation policy wrapper."""
        cfg = self.config
        algo = cfg.algorithm
        if algo == "grpo":
            return RecordingGRPOTrainer(actor, pool, cfg.grpo, writer=writer, gpu_monitor=self.gpu_monitor), actor
        if algo == "reinflow":
            policy = ReinFlowPolicy(actor, config=cfg.reinflow).to(self.device)
            return RecordingReinFlowTrainer(policy, critic, pool, cfg.reinflow, writer=writer, gpu_monitor=self.gpu_monitor), policy
        if algo == "fpo":
            trainer = RecordingFPOTrainer(actor, critic, pool, cfg.fpo, writer=writer, gpu_monitor=self.gpu_monitor)
            return trainer, trainer.policy
        if algo == "flow_grpo":
            trainer = RecordingFlowGRPOTrainer(actor, pool, cfg.flow_grpo, writer=writer, gpu_monitor=self.gpu_monitor)
            return trainer, trainer.policy
        if algo == "ram":
            trainer = RecordingRAMTrainer(actor, pool, cfg.ram, writer=writer, gpu_monitor=self.gpu_monitor)
            return trainer, trainer.policy
        if algo == "pi_rl":
            policy = PiRLPolicy(actor, config=cfg.pi_rl).to(self.device)
            return RecordingPiRLTrainer(policy, critic, pool, cfg.pi_rl, writer=writer, gpu_monitor=self.gpu_monitor), policy
        return RecordingPPOTrainer(actor, critic, pool, cfg.ppo, writer=writer, gpu_monitor=self.gpu_monitor), actor

    def train(self) -> tuple[RolloutSummary, RolloutSummary]:
        """Stage 3: evaluate, run configured RL algorithm, evaluate again -> before, after."""
        cfg = self.config
        self.output.mkdir(parents=True, exist_ok=True)
        log_sink = logger.add(self.output / "train.log", level="INFO", mode="a", encoding="utf-8")
        try:
            trunk, actor = self.load_policy()
            algo_cfg = getattr(cfg, cfg.algorithm)
            torch.manual_seed(int(algo_cfg.seed))
            critic = Critic(trunk.feature_dim).to(self.device)
            log_module_parameters(trunk.vlm, model_name="HaloVLM (RL)", logger_fn=logger)
            log_module_parameters(actor, model_name=f"Actor ({cfg.algorithm.upper()})", logger_fn=logger)
            if cfg.algorithm in ("ppo", "reinflow", "fpo", "pi_rl"):
                log_module_parameters(critic, model_name=f"Critic ({cfg.algorithm.upper()})", logger_fn=logger)
            seeds = list(range(cfg.eval_first_seed, cfg.eval_first_seed + cfg.eval_episodes))
            pool = JudgedRolloutPool(
                self.new_task,
                trunk,
                self.judge,
                cfg.judge.every_steps,
                self.device,
                baseline_score=cfg.judge.baseline_score,
                progress_weight=cfg.judge.progress_weight,
                gpu_monitor=self.gpu_monitor,
                default_gripper_offset=tuple(cfg.viz.gripper_init_offset),
            )
            writer = self._tb_writer()
            try:
                trainer, eval_actor = self._build_trainer(actor, critic, pool, writer)
                before = pool.collect(
                    eval_actor,
                    seeds,
                    explore=False,
                    gripper_offset=cfg.viz.gripper_init_offset,
                )
                logger.info("before {}: {}", cfg.algorithm.upper(), RolloutSummary.of(before))
                trainer.train()
                after = pool.collect(
                    eval_actor,
                    seeds,
                    explore=False,
                    gripper_offset=cfg.viz.gripper_init_offset,
                )
            finally:
                pool.close()
            summaries = RolloutSummary.of(before), RolloutSummary.of(after)
            logger.info("A/B  before: {}  |  after: {}", *summaries)
            if self.gpu_monitor is not None:
                self.gpu_monitor.log_tensorboard(writer, step=len(trainer.history))
                self.gpu_monitor.log_summary(logger_fn=logger, title=cfg.variant)
                self.gpu_monitor.save_json(self.output / "gpu_utilization.json")
            if writer is not None:
                for tag, summary in (("before", summaries[0]), ("after", summaries[1])):
                    writer.add_scalar(f"eval/{tag}_judge_score", summary.judge_score, 0)
                    writer.add_scalar(f"eval/{tag}_final_lift_cm", summary.final_lift * 100.0, 0)
                    writer.add_scalar(f"eval/{tag}_max_lift_cm", summary.max_lift * 100.0, 0)
                    writer.add_scalar(f"eval/{tag}_success_rate", summary.success_rate, 0)
                writer.close()

            ckpt_out = algo_cfg.checkpoint
            if cfg.algorithm in ("ppo", "grpo"):
                PolicyCheckpoint.save(ckpt_out, actor, critic)
            else:
                Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
                torch.save(trainer.state_dict(), ckpt_out)
            from Halo_VLA.training.checkpoint_loader import CheckpointLoader
            from Halo_VLA.training.lora_checkpoint import LoRACheckpoint

            self.output.mkdir(parents=True, exist_ok=True)
            base_sd = LoRACheckpoint.extract_base_state_dict(trunk.vlm)
            # Carry forward trained Stage 2 world-model weights missing from the DiT-free RL trunk.
            if cfg.init_from and Path(str(cfg.init_from)).is_file():
                init_payload = CheckpointLoader.load(str(cfg.init_from), map_location="cpu")
                init_sd = init_payload.get("model_state_dict", init_payload) if isinstance(init_payload, dict) else {}
                for key, val in init_sd.items():
                    if key not in base_sd and key.startswith(
                        ("meanflow_visual_predictor.", "visual_predictor.", "world_video")
                    ):
                        base_sd[key] = val
            torch.save(
                {
                    "model_state_dict": base_sd,
                    "config": trunk.model_config,
                },
                self.output / "halo_vla_best.pt",
            )
            LoRACheckpoint.save_adapter(trunk.vlm, self.output)
            self._save_episode("before.npz", before[0], seed=seeds[0])
            self._save_episode("after.npz", after[0], seed=seeds[0])
            if after and len(after[0].positions) > 0:
                import mujoco

                from Halo_VLA.visualization.rollout.stage_progression_film import (
                    StageProgressionFilm,
                )

                prog_task = self.new_task()
                prog_renderer = mujoco.Renderer(prog_task.model, 224, 224)
                overhead_frames = []
                try:
                    for qpos in after[0].positions:
                        prog_task.data.qpos[:] = qpos
                        mujoco.mj_forward(prog_task.model, prog_task.data)
                        prog_renderer.update_scene(prog_task.data, camera=prog_task.camera_names[0])
                        overhead_frames.append(prog_renderer.render().copy())
                finally:
                    prog_renderer.close()
                StageProgressionFilm.record_stage(self.output, "after_rl", overhead_frames)
                try:
                    StageProgressionFilm.compose_for_experiment(self.output)
                except Exception as exc:
                    logger.warning("StageProgressionFilm composition skipped: {}", exc)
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
        finally:
            logger.remove(log_sink)

    def _expert_actions_for_seed(self, seed: int, steps: int) -> np.ndarray | None:
        """Roll out the task's scripted expert deterministically to record GT RL actions."""
        if steps <= 0:
            return None
        try:
            task = self.new_task()
            task.reset(seed)
            task.apply_gripper_offset(self.config.viz.gripper_init_offset)
            task.prepare_expert()
            acts = []
            for t in range(steps):
                act = np.asarray(task.expert_action(t), dtype=np.float32)
                acts.append(act)
                task.step(act)
            return np.stack(acts, axis=0)
        except Exception as exc:
            logger.debug("expert_actions capture skipped: {}", exc)
            return None

    def release_models(self) -> None:
        """Free GPU memory held by the cached reward judge after RL training finishes."""
        import gc

        from Halo_VLA.core.device import empty_cache

        if "judge" in self.__dict__:
            self.__dict__.pop("judge", None)
        self._judge = None
        gc.collect()
        empty_cache(self.device)

    def _save_episode(self, name: str, episode: JudgedEpisode, *, seed: int = 0) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        payload = {
            "frames": episode.frames,
            "scores": episode.scores,
            "lifts": episode.lifts,
            "score_steps": episode.score_steps,
        }
        if episode.positions.size:
            payload["positions"] = episode.positions
        if episode.act.size:
            payload["actions"] = episode.act
            expert_actions = self._expert_actions_for_seed(seed, len(episode.act))
            if expert_actions is not None:
                payload["expert_actions"] = expert_actions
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
