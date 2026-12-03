"""PostTrainDatasetRegistry: postTrainDatasetRegistry."""

from __future__ import annotations

from typing import Any

from Halo_VLA.exceptions import DatasetError
from loguru import logger
from torch.utils.data import ConcatDataset, DataLoader

from Halo_VLA.dataloader.stages.hf_robot_dataset import HFRobotDataset
from Halo_VLA.dataloader.stages.post_train.local_robot_dataset import LocalRobotDataset

POST_TRAIN_DATASETS: dict[str, dict[str, Any]] = {
    # -----------------------------------------------------------------------
    # VLM instruction-following fine-tuning datasets
    # -----------------------------------------------------------------------
    "llava-instruct-665k": {
        "hf_path": "liuhaotian/LLaVA-Instruct-150K",
        "description": "LLaVA Instruct 665K — multi-turn conversation SFT with GPT-4.",
        "paper_reference": "Liu et al. (2023) LLaVA",
        "n_episodes_approx": 665_000,
        "data_type": "vlm",
    },
    "textvqa": {
        "hf_path": "lmms-lab/textvqa",
        "description": "TextVQA — 28K reading-comprehension VQA on scene text.",
        "paper_reference": "Singh et al. (2019) TextVQA",
        "n_episodes_approx": 28_000,
        "data_type": "vlm",
    },
    "scienceqa": {
        "hf_path": "derek-thomas/ScienceQA",
        "description": "ScienceQA — 21K multi-modal science questions with explanations.",
        "paper_reference": "Lu et al. (2022) ScienceQA",
        "n_episodes_approx": 21_208,
        "data_type": "vlm",
    },
    "chartqa": {
        "hf_path": "HuggingFaceM4/ChartQA",
        "description": "ChartQA — 20K chart-based reasoning questions.",
        "paper_reference": "Masry et al. (2022) ChartQA",
        "n_episodes_approx": 20_000,
        "data_type": "vlm",
    },
    "infographics-vqa": {
        "hf_path": "jordyvl/DocVQA_InfographicsVQA_questions_answers",
        "description": "InfographicsVQA — 30K document and infographic VQA pairs.",
        "paper_reference": "Mathew et al. (2021) InfographicVQA",
        "n_episodes_approx": 30_035,
        "data_type": "vlm",
    },
    "seed-bench": {
        "hf_path": "AILab-CVC/SEED-Bench",
        "description": "SEED-Bench — 19K multiple-choice VQA spanning 12 dimensions.",
        "paper_reference": "Li et al. (2023) SEED-Bench",
        "n_episodes_approx": 19_242,
        "data_type": "vlm",
    },
    "llava-plus": {
        "hf_path": "liuhaotian/LLaVA-Plus-Data",
        "description": "LLaVA-Plus — tool-augmented multi-step instruction-following SFT.",
        "paper_reference": "Liu et al. (2023) LLaVA-Plus",
        "n_episodes_approx": 100_000,
        "data_type": "vlm",
    },
    # -----------------------------------------------------------------------
    # VLA task-specific fine-tuning datasets
    # -----------------------------------------------------------------------
    "droid-task": {
        "hf_path": "lerobot/droid_100",
        "description": (
            "DROID task-specific subset — filter by task keyword for "
            "targeted fine-tuning on a specific manipulation skill."
        ),
        "paper_reference": "Khazatsky et al. (2024) DROID",
        "n_episodes_approx": 500,  # per task after filtering
        "data_type": "vla",
    },
    "eo-data-task": {
        "hf_path": "IPEC-COMMUNITY/EO-Data1.5M",
        "subsets": [
            "qa-process_verification",
            "qa-relation_reasoning",
            "qa-object_referring_qa",
            "qa-physical_common_sense",
            "qa-points_qa",
        ],
        "description": "EO-Data1.5M task-targeted subsets for physical reasoning fine-tuning.",
        "paper_reference": "EO-Data1.5M (IPEC-COMMUNITY, 2024)",
        "n_episodes_approx": 50_000,
        "data_type": "vla",
    },
    "airoa-task": {
        "hf_path": "airoa-org/airoa-moma",
        "description": (
            "AIRoA-MoMA task-filtered episodes. "
            "Set airoa_data_root to local LFS clone path."
        ),
        "paper_reference": "AIRoA-MoMA (2024)",
        "n_episodes_approx": None,
        "data_type": "vla",
    },
    "libero-goal": {
        "hf_path": "lerobot/libero_goal",
        "description": "LIBERO-Goal — 10 goal-conditioned tasks on a Franka arm (sim).",
        "paper_reference": "Liu et al. (2023) LIBERO",
        "n_episodes_approx": 500,
        "data_type": "vla",
    },
    "libero-spatial": {
        "hf_path": "lerobot/libero_spatial",
        "description": "LIBERO-Spatial — 10 spatial-reasoning tasks on a Franka arm (sim).",
        "paper_reference": "Liu et al. (2023) LIBERO",
        "n_episodes_approx": 500,
        "data_type": "vla",
    },
    "libero-object": {
        "hf_path": "lerobot/libero_object",
        "description": "LIBERO-Object — 10 object-manipulation tasks on a Franka arm (sim).",
        "paper_reference": "Liu et al. (2023) LIBERO",
        "n_episodes_approx": 500,
        "data_type": "vla",
    },
    "libero-100": {
        "hf_path": "lerobot/libero_10",
        "description": "LIBERO-100 — full 100-task benchmark, 5 demo suites on Franka.",
        "paper_reference": "Liu et al. (2023) LIBERO",
        "n_episodes_approx": 1_693,
        "data_type": "vla",
    },
    "aloha-bimanual": {
        "hf_path": "lerobot/aloha_mobile_cabinet",
        "description": "ALOHA real bimanual demos — 200 cabinet-manipulation episodes.",
        "paper_reference": "Zhao et al. (2023) ACT",
        "n_episodes_approx": 200,
        "data_type": "vla",
    },
    "metaworld-mt50": {
        "hf_path": "lerobot/metaworld_mt50",
        "description": "Meta-World MT50 — 50 tasks, 2,500 episodes on a Sawyer arm.",
        "paper_reference": "Yu et al. (2020) Meta-World",
        "n_episodes_approx": 2_500,
        "data_type": "vla",
    },
    # -----------------------------------------------------------------------
    # Preference / DPO-style datasets  (winner / loser trajectory pairs)
    # Require LOCAL collection via robot deployment — hf_path is None.
    # The registry skips these gracefully when no local_path is configured.
    # -----------------------------------------------------------------------
    "flowpro-pairs": {
        "hf_path": None,
        "description": (
            "FlowPRO rollback preference pairs — single operator intervention yields "
            "(winner, loser) trajectory pair via rollback horizon. "
            "No separate positive/negative recordings needed. "
            "Requires local robot deployment to collect."
        ),
        "paper_reference": "FlowPRO (2025)",
        "n_episodes_approx": None,
        "data_type": "vla",
        "requires_local_collection": True,
        "local_path_key": "flowpro_data_root",
    },
    "apo-interventions": {
        "hf_path": None,
        "description": (
            "APO (Action Preference Optimisation) — human-in-the-loop intervention "
            "preference data with adaptive reweighting. Learns from sub-optimal "
            "correction trajectories. Requires local collection."
        ),
        "paper_reference": "APO (2025)",
        "n_episodes_approx": None,
        "data_type": "vla",
        "requires_local_collection": True,
        "local_path_key": "apo_data_root",
    },
    # -----------------------------------------------------------------------
    # Offline RL / hindsight relabeling
    # -----------------------------------------------------------------------
    "hindsight-relabeled": {
        "hf_path": None,
        "description": (
            "LfH (Learning from Hindsight) hindsight-relabeled rollouts — "
            "failed trajectories are scored against tasks actually achieved and "
            "reused as positives. Useful when early policies rarely succeed."
        ),
        "paper_reference": "LfH (2024)",
        "n_episodes_approx": None,
        "data_type": "vla",
        "requires_local_collection": True,
        "local_path_key": "hindsight_data_root",
    },
    # -----------------------------------------------------------------------
    # DAgger / interactive imitation
    # -----------------------------------------------------------------------
    "dagger-corrections": {
        "hf_path": None,
        "description": (
            "DAgger-style interactive correction trajectories — human operator "
            "takes over at failure modes, producing corrective demos that "
            "cover the state distribution induced by the current policy."
        ),
        "paper_reference": "Ross et al. (2011) DAgger",
        "n_episodes_approx": None,
        "data_type": "vla",
        "requires_local_collection": True,
        "local_path_key": "dagger_data_root",
    },
}


class PostTrainDatasetRegistry:
    """Factory that assembles a post-training DataLoader from registered datasets."""

    def __init__(self, **config_overrides) -> None:
        from .post_train_dataset_config import (
            PostTrainDatasetConfig,  # lazy: avoids an import cycle
        )
        self.cfg = PostTrainDatasetConfig(**config_overrides)

    def build(self) -> DataLoader:
        """Build and return a DataLoader covering all registered post-train datasets."""
        from Halo_VLA.dataloader.eo_dataset import EODataset, EODatasetConfig, eo_collate_fn

        datasets = []
        for name in self.cfg.dataset_names:
            if name not in POST_TRAIN_DATASETS:
                logger.warning("post-train dataset {!r} not registered — skipping", name)
                continue
            spec = POST_TRAIN_DATASETS[name]

            # Local-collection datasets require an explicit data root; skip silently
            # when it has not been configured (not an error — just not collected yet).
            if spec.get("requires_local_collection"):
                local_path_key = spec.get("local_path_key", "")
                local_root = getattr(self.cfg, local_path_key, None)
                if not local_root:
                    logger.debug(
                        "skipping local-collection dataset {!r} — "
                        "set {} to enable it",
                        name,
                        local_path_key,
                    )
                    continue
                # Delegate to a generic local dataset loader
                datasets.append(LocalRobotDataset(name=name, spec=spec, data_root=local_root))
                logger.info("adding local-collection dataset name={} root={}", name, local_root)
                continue

            logger.info("adding post-train dataset name={}", name)

            if name == "droid-task" and self.cfg.droid_data_root:
                from Halo_VLA.dataloader.droid_dataset import DroidDataset

                datasets.append(
                    DroidDataset(
                        data_root=self.cfg.droid_data_root,
                        img_size=self.cfg.img_size,
                        task_filter=self.cfg.task_filter,
                    )
                )
            elif name == "airoa-task" and self.cfg.airoa_data_root:
                from Halo_VLA.dataloader.airoa_moma_dataset import AiroaMomaDataset

                datasets.append(
                    AiroaMomaDataset(
                        data_root=self.cfg.airoa_data_root,
                        img_size=self.cfg.img_size,
                        task_filter=self.cfg.task_filter,
                    )
                )
            elif name == "eo-data-task":
                for subset in spec.get("subsets", ["qa-process_verification"]):
                    cfg = EODatasetConfig(
                        dataset_name=spec["hf_path"],
                        subset=subset,
                        split=self.cfg.split,
                        img_size=self.cfg.img_size,
                        max_seq_len=self.cfg.max_seq_len,
                        max_action_len=self.cfg.max_action_len,
                        action_dim=self.cfg.action_dim,
                    )
                    datasets.append(EODataset(cfg))
            else:
                datasets.append(
                    HFRobotDataset(
                        name=name,
                        spec=spec,
                        cfg=self.cfg,
                        stage="post-train",
                        streaming_cap=5_000,
                    )
                )

        if not datasets:
            raise DatasetError(
                "No post-train datasets available. "
                "Provide droid_data_root / airoa_data_root for local datasets."
            )

        combined = ConcatDataset(datasets)
        return DataLoader(
            combined,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            collate_fn=eo_collate_fn,
            pin_memory=self.cfg.pin_memory,
            drop_last=False,
        )
