"""The stages of a run: pretrain the trunk, check the judge, run PPO, draw the results."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Halo_VLA.rl.bimanual.policy.actor import Actor
from Halo_VLA.rl.bimanual.policy.critic import Critic
from Halo_VLA.rl.bimanual.policy.policy_checkpoint import PolicyCheckpoint
from Halo_VLA.rl.vlm_ppo.config.vlm_ppo_config import VlmPpoConfig
from Halo_VLA.rl.vlm_ppo.judge_fidelity import FidelityResult, JudgeFidelity
from Halo_VLA.rl.vlm_ppo.reward.judge_builder import JudgeBuilder
from Halo_VLA.rl.vlm_ppo.reward.reward_judge import RewardJudge
from Halo_VLA.rl.vlm_ppo.rollout.judged_episode import JudgedEpisode
from Halo_VLA.rl.vlm_ppo.rollout.judged_rollout_pool import JudgedRolloutPool
from Halo_VLA.rl.vlm_ppo.rollout.rollout_summary import RolloutSummary
from Halo_VLA.rl.vlm_ppo.task.lift_task import LiftTask
from Halo_VLA.rl.vlm_ppo.training.recording_ppo_trainer import RecordingPPOTrainer
from Halo_VLA.rl.vlm_ppo.trunk.demo_collector import DemoCollector
from Halo_VLA.rl.vlm_ppo.trunk.hale_trunk import HaleTrunk
from Halo_VLA.rl.vlm_ppo.trunk.image_resizer import ImageResizer
from Halo_VLA.rl.vlm_ppo.trunk.prompt_encoder import PromptEncoder
from Halo_VLA.rl.vlm_ppo.trunk.trunk_checkpoint import TrunkCheckpoint
from Halo_VLA.rl.vlm_ppo.trunk.trunk_pretrainer import TrunkPretrainer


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
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    @cached_property
    def judge(self) -> RewardJudge:
        """Built on first use: a VLM takes memory that pretraining does not need."""
        return self._judge or JudgeBuilder().build(
            self.config.judge, self.config.task.instruction, self.device
        )

    def new_task(self) -> LiftTask:
        return LiftTask(self.config.scene, self.config.env, self.config.task)

    def new_policy(self) -> tuple[HaleTrunk, Actor]:
        """An untrained trunk and actor head of the configured size."""
        cfg = self.config
        prompt = PromptEncoder(
            cfg.trunk.tokenizer, cfg.trunk.img_size, self._tokenizer
        ).encode(cfg.task.instruction)
        trunk = HaleTrunk(cfg.trunk, LiftTask.STATE_DIM, prompt)
        return trunk, Actor(trunk.feature_dim, LiftTask.ACT_DIM, cfg.initial_std)

    def load_policy(self) -> tuple[HaleTrunk, Actor]:
        """The pretrained, frozen trunk on the device and its cloned actor head."""
        trunk, actor = self.new_policy()
        TrunkCheckpoint.load(self.config.pretrain.checkpoint, trunk, actor)
        trunk.to(self.device).eval().requires_grad_(False)
        return trunk, actor.eval()

    def pretrain(self) -> float:
        """Stage 1: behaviour cloning. Returns the final action error."""
        cfg = self.config
        torch.manual_seed(cfg.pretrain.seed)
        resize = ImageResizer(cfg.trunk.img_size)
        demos = DemoCollector(self.new_task(), resize, cfg.pretrain).collect()
        trunk, actor = self.new_policy()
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
        torch.manual_seed(cfg.ppo.seed)
        critic = Critic(trunk.feature_dim)
        seeds = list(range(cfg.eval_first_seed, cfg.eval_first_seed + cfg.eval_episodes))
        pool = JudgedRolloutPool(
            self.new_task, trunk, self.judge, cfg.judge.every_steps, self.device
        )
        writer = self._tb_writer()
        try:
            before = pool.collect(actor, seeds, explore=False)
            logger.info("before PPO: {}", RolloutSummary.of(before))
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

        PolicyCheckpoint.save(cfg.ppo.checkpoint, actor, critic)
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
        np.savez_compressed(
            self.output / name,
            frames=episode.frames,
            scores=episode.scores,
            lifts=episode.lifts,
            score_steps=episode.score_steps,
        )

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
