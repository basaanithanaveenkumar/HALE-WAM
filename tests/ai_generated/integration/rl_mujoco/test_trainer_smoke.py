"""The loop end to end on InvertedPendulum, with a stand-in algorithm that only counts."""

import json
from pathlib import Path

import pytest
import torch

from Halo_VLA.cli.rl_mujoco import main
from Halo_VLA.rl.mujoco.algorithms import AlgorithmConfig, OnPolicyAlgorithm
from Halo_VLA.rl.mujoco.registry import ALGORITHMS

pytest.importorskip("gymnasium.envs.mujoco")
BASE = Path(__file__).parents[4] / "configs" / "rl_mujoco" / "base.yaml"


class CountingConfig(AlgorithmConfig):
    n_steps: int = 32


class CountingAlgorithm(OnPolicyAlgorithm):
    config_class = CountingConfig

    def __init__(self, *args):
        super().__init__(*args)
        self._optimizer = torch.optim.SGD(self.policy.parameters(), lr=0.1)

    @property
    def steps_per_env(self):
        return self.config.n_steps

    @property
    def optimizers(self):
        return [self._optimizer]

    def update(self, batch):
        return {"mean_reward": float(batch.rewards.mean())}


if "counting_test" not in ALGORITHMS:
    ALGORITHMS.register_module(name="counting_test")(CountingAlgorithm)


def test_train_then_eval_from_the_command_line(tmp_path, capsys):
    out = tmp_path / "run"
    settings = [
        "algorithm={type: counting_test, n_steps: 32}",
        "train.total_steps=128",
        "train.eval_every_steps=64",
        "train.eval_episodes=2",
        "train.checkpoint_every_steps=64",
        f"train.output_dir={out}",
        "train.tensorboard=false",
        "env.num_envs=2",
        "train.lr_schedule=linear",
    ]
    main(["train", "--config", str(BASE), "--env", "InvertedPendulum-v5", "--set", *settings])
    trained = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]

    assert [r["steps"] for r in records if r["kind"] == "train"] == [64, 128]
    assert sum(r["kind"] == "eval" for r in records) == 3  # at 64, at 128 and the final one
    assert (out / "checkpoint.pt").exists() and (out / "final.pt").exists()

    main(["eval", "--checkpoint", str(out / "final.pt"), "--episodes", "2"])
    evaluated = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert evaluated["mean_return"] == pytest.approx(trained["mean_return"])


def test_unknown_algorithm_is_a_config_error(tmp_path):
    from Halo_VLA.exceptions import HaloVLAConfigError

    with pytest.raises(HaloVLAConfigError, match="registered algorithms"):
        main(
            [
                "train",
                "--config",
                str(BASE),
                "--set",
                "algorithm={type: nope}",
                f"train.output_dir={tmp_path}",
            ]
        )
