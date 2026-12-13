import pytest
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_trpo_runs_on_every_task(task, tmp_path):
    run_smoke(
        "configs/rl_mujoco/trpo.yaml",
        task,
        tmp_path,
        ["algorithm.n_steps=50", "algorithm.value_epochs=2", "algorithm.value_minibatch_size=25"],
    )
