import pytest
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_a2c_runs_on_every_task(task, tmp_path):
    run_smoke(
        "configs/rl_mujoco/a2c.yaml",
        task,
        tmp_path,
        ["algorithm.n_steps=10", "algorithm.gae_lambda=0.95", "algorithm.optimizer=adam"],
    )
