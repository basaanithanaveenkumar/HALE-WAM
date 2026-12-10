import pytest
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_ppo_runs_on_every_task(task, tmp_path):
    run_smoke(
        "configs/rl_mujoco/ppo.yaml",
        task,
        tmp_path,
        [
            "algorithm.n_steps=50",
            "algorithm.minibatch_size=25",
            "algorithm.epochs=2",
            "algorithm.target_kl=0.02",
            "algorithm.clip_range_value=0.2",
        ],
    )
