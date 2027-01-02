"""The model's own flow-matching action head against a VITA head on the same frozen features."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger

from Navik_VLA.core.config.sections.benchmark import DroidCompareConfig
from Navik_VLA.core.exceptions import CheckpointNotFoundError
from Navik_VLA.evaluation.benchmark.droid_episode import DroidEpisode
from Navik_VLA.evaluation.benchmark.episode_features import EpisodeFeatures
from Navik_VLA.evaluation.benchmark.episode_scorer import EpisodeScorer
from Navik_VLA.evaluation.benchmark.feature_extractor import FeatureExtractor
from Navik_VLA.metrics.performance.latency_meter import LatencyMeter
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.models.vita.feature_vita_builder import FeatureVitaBuilder
from Navik_VLA.nn.models.vita.feature_vita_policy import FeatureVitaPolicy
from Navik_VLA.training.vita_head_trainer import VitaHeadTrainer


class HeadComparison:
    """Trains VITA heads on the baseline run's features and measures both kinds of head.

    The baseline's own head was trained together with the decoder; the VITA head only sees the
    finished decoder.

    Args:
        config: the comparison.
        episode: the data.
    """

    def __init__(self, config: DroidCompareConfig, episode: DroidEpisode) -> None:
        self.config, self.episode = config, episode

    def _error(self, policy: FeatureVitaPolicy, features: EpisodeFeatures, steps: int) -> dict:
        every = torch.arange(len(features), device=features.actions.device)
        chunks = torch.cat(
            [policy.predict_actions(features.select(part), steps) for part in every.split(16)]
        )
        batch = {"actions": features.actions, "action_mask": features.action_mask}
        squared, absolute, count = EpisodeScorer.action_errors(chunks, batch)
        return {"mse": squared / count, "mae": absolute / count}

    def accuracy(self, model: NavikVLM, device: torch.device, folder: Path) -> dict:
        """Trains the VITA heads, saves them in ``folder`` and returns their action errors."""
        config = self.config
        features = FeatureExtractor(model, self.episode, device).extract_episode(8)
        real = features.actions[features.action_mask]
        results: dict = {
            "constant_mean_action": {
                "mse": float((real - real.mean(0)).pow(2).mean()),
                "mae": float((real - real.mean(0)).abs().mean()),
            },
            "vita": [],
        }
        for rollout in config.vita_rollout_steps:
            for seed in config.vita_seeds:
                torch.manual_seed(seed)
                policy = FeatureVitaBuilder(config.vita_model).build(features).to(device)
                train = config.vita_train.model_copy(update={"rollout_steps": rollout})
                logger.info("VITA head: rollout steps {}, seed {}", rollout, seed)
                history = VitaHeadTrainer(policy, features, train).train()
                results["vita"].append(
                    {
                        "rollout_steps": rollout,
                        "seed": seed,
                        "history": history,
                        "error": {
                            k: self._error(policy, features, k) for k in config.vita_eval_steps
                        },
                    }
                )
                results["vita_parameters"] = sum(p.numel() for p in policy.parameters())
                results["vita_inference_parameters"] = results["vita_parameters"] - sum(
                    p.numel() for p in policy.action_encoder.parameters()
                )
                torch.save(policy.state_dict(), self._head_path(folder, rollout, seed))
        results["flow_head_parameters"] = sum(
            p.numel() for p in model.flow_matching_action_decoder.parameters()
        )
        return results

    @staticmethod
    def _head_path(folder: Path, rollout: int, seed: int) -> Path:
        return folder / f"vita_head_k{rollout}_seed{seed}.pt"

    def load_head(self, model: NavikVLM, device: torch.device, folder: Path) -> FeatureVitaPolicy:
        """The first trained head, as saved by :meth:`accuracy`.

        Raises:
            CheckpointNotFoundError: when the heads have not been trained yet.
        """
        path = self._head_path(folder, self.config.vita_rollout_steps[0], self.config.vita_seeds[0])
        if not path.is_file():
            raise CheckpointNotFoundError(f"{path} not found: run the 'vita' part first")
        features = FeatureExtractor(model, self.episode, device).extract_episode(8)
        policy = FeatureVitaBuilder(self.config.vita_model).build(features)
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return policy

    def speed(self, model: NavikVLM, policy: FeatureVitaPolicy, device: torch.device) -> dict:
        """Head-only and end-to-end latency of both heads, interleaved."""
        config = self.config
        model.to(device).eval()
        policy.to(device).eval()
        extractor = FeatureExtractor(model, self.episode, device)
        operations = {}
        for size in config.batch_sizes:
            batch = self.episode.batch(list(range(size)), device)
            cached = extractor.extract(batch)

            def forward(batch=batch):
                with torch.no_grad():
                    return model(
                        images=batch["images"],
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        states=batch["states"],
                        image_mask=batch.get("image_mask"),
                    )

            for steps in config.action_steps:
                operations[f"batch_{size}/flow_head_{steps}"] = (
                    lambda cached=cached, steps=steps: model.sample_actions(
                        cached["action_hiddens"], num_steps=steps
                    )
                )
                operations[f"batch_{size}/flow_total_{steps}"] = (
                    lambda forward=forward, steps=steps: model.sample_actions(
                        forward()[1], num_steps=steps
                    )
                )
            for steps in config.vita_rollout_steps:
                operations[f"batch_{size}/vita_head_{steps}"] = (
                    lambda cached=cached, steps=steps: policy.predict_actions(cached, steps)
                )
                operations[f"batch_{size}/vita_total_{steps}"] = (
                    lambda batch=batch, steps=steps: policy.predict_actions(
                        extractor.extract(batch), steps
                    )
                )
        stats = LatencyMeter(device, config.repeats).measure(operations)
        return {name: vars(value) for name, value in stats.items()}
