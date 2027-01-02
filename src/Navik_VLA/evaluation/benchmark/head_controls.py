"""Controls that separate the method from differences in input and training budget."""

from __future__ import annotations

from dataclasses import replace

import torch
from loguru import logger

from Navik_VLA.core.config.sections.benchmark import DroidCompareConfig
from Navik_VLA.evaluation.benchmark.droid_episode import DroidEpisode
from Navik_VLA.evaluation.benchmark.episode_features import EpisodeFeatures
from Navik_VLA.evaluation.benchmark.episode_scorer import EpisodeScorer
from Navik_VLA.evaluation.benchmark.feature_extractor import FeatureExtractor
from Navik_VLA.losses.objectives.vita_loss import VitaLoss
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.models.vita.feature_vita_builder import FeatureVitaBuilder
from Navik_VLA.training.flow_head_trainer import FlowHeadTrainer
from Navik_VLA.training.vita_head_trainer import VitaHeadTrainer


class HeadControls:
    """Three controls for :class:`~Navik_VLA.evaluation.benchmark.head_comparison.HeadComparison`:

    * the model's own kind of head, retrained from scratch with the VITA head's budget;
    * a VITA head that sees only what the model's head sees: the ``<halo_action>`` state;
    * a plain MLP regressing the chunk from that state, with no flow at all.

    Args:
        config: the comparison.
        episode: the data.
    """

    def __init__(self, config: DroidCompareConfig, episode: DroidEpisode) -> None:
        self.config, self.episode = config, episode

    def run(self, model: NavikVLM, device: torch.device) -> dict:
        """Action errors of the controls, per seed."""
        config = self.config
        features = FeatureExtractor(model, self.episode, device).extract_episode(8)
        batch = {"actions": features.actions, "action_mask": features.action_mask}
        narrow = replace(
            features,
            memory=features.action_hiddens,
            words=features.action_hiddens,
            word_mask=torch.ones(
                features.action_hiddens.shape[:2], dtype=torch.bool, device=device
            ),
            state=torch.zeros_like(features.state),
        )
        results: dict = {
            "retrained_flow_head": [],
            "vita_action_state_only": [],
            "mlp_regression": [],
        }
        for seed in config.vita_seeds:
            # 1. The current head, same features and budget.
            torch.manual_seed(seed)
            logger.info("control: retrained flow head, seed {}", seed)
            original = model.flow_matching_action_decoder
            head = FlowHeadTrainer(model, features, config.vita_train).train()
            model.flow_matching_action_decoder = head
            errors = {}
            for steps in config.action_steps:
                torch.manual_seed(seed)
                chunks = model.sample_actions(features.action_hiddens, num_steps=steps)
                squared, absolute, count = EpisodeScorer.action_errors(chunks.flatten(1, 2), batch)
                errors[steps] = {"mse": squared / count, "mae": absolute / count}
            model.flow_matching_action_decoder = original
            results["retrained_flow_head"].append({"seed": seed, "error": errors})
            # 2. The VITA head with the same input as the current head.
            torch.manual_seed(seed)
            logger.info("control: VITA head on the action state only, seed {}", seed)
            policy = FeatureVitaBuilder(config.vita_model).build(narrow).to(device)
            VitaHeadTrainer(policy, narrow, config.vita_train).train()
            chunks = policy.predict_actions(narrow.select(torch.arange(len(narrow), device=device)))
            squared, absolute, count = EpisodeScorer.action_errors(chunks, batch)
            results["vita_action_state_only"].append(
                {"seed": seed, "error": {1: {"mse": squared / count, "mae": absolute / count}}}
            )
            # 3. No flow: regress the chunk directly.
            logger.info("control: MLP regression, seed {}", seed)
            results["mlp_regression"].append(
                {"seed": seed, "error": self.regression(features, seed)}
            )
        return results

    def regression(self, features: EpisodeFeatures, seed: int) -> dict:
        """Action error of an MLP of the flow head's width, trained with an L1 loss."""
        train = self.config.vita_train
        torch.manual_seed(seed)
        hidden = features.action_hiddens.flatten(1)  # [N, D]
        scaler = FeatureVitaBuilder(self.config.vita_model).build(features).to(hidden.device)
        targets = scaler.normalise(features.actions)  # [N, T, A], the VITA head's action range
        width = 1024
        net = torch.nn.Sequential(
            torch.nn.Linear(hidden.size(1), width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, targets[0].numel()),
        ).to(hidden.device)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=train.learning_rate, weight_decay=train.weight_decay
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, train.steps, eta_min=train.min_learning_rate
        )
        for _ in range(train.steps):
            rows = torch.randint(0, len(features), (train.batch_size,), device=hidden.device)
            predicted = net(hidden[rows]).view_as(targets[rows])
            loss = VitaLoss.action_l1(predicted, targets[rows], ~features.action_mask[rows])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), train.grad_clip)
            optimizer.step()
            schedule.step()
        with torch.no_grad():
            chunks = net(hidden).view_as(targets)
        chunks = chunks * scaler.action_scale + scaler.action_center  # dataset units
        batch = {"actions": features.actions, "action_mask": features.action_mask}
        squared, absolute, count = EpisodeScorer.action_errors(chunks, batch)
        return {"mse": squared / count, "mae": absolute / count}
