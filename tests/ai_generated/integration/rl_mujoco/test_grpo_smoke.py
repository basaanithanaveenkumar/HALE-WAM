import pytest
import yaml
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_grpo_runs_on_every_task(task, tmp_path):
    cfg_path = tmp_path / "grpo.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "algorithm": {
                    "type": "grpo",
                    "group_size": 2,
                    "groups_per_update": 2,
                    "epochs": 2,
                    "kl_coef": 0.04,
                    "supervision": "process",
                }
            }
        )
    )
    run_smoke(str(cfg_path), task, tmp_path, [])
