import pytest
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_reinforce_runs_on_every_task(task, tmp_path):
    run_smoke(
        "configs/rl_mujoco/reinforce.yaml",
        task,
        tmp_path,
        ["algorithm.episodes_per_update=3", "algorithm.value_epochs=1"],
    )
