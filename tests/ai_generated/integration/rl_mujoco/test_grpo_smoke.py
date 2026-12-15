import pytest
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_grpo_runs_on_every_task(task, tmp_path):
    run_smoke(
        "configs/rl_mujoco/grpo.yaml",
        task,
        tmp_path,
        [
            "algorithm.group_size=2",
            "algorithm.groups_per_update=2",
            "algorithm.epochs=2",
            "algorithm.kl_coef=0.04",
            "algorithm.supervision=process",
        ],
    )
