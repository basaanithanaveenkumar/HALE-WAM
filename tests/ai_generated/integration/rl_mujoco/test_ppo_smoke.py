import pytest
import yaml
from smoke import all_tasks, run_smoke


@pytest.mark.parametrize("task", all_tasks())
def test_ppo_runs_on_every_task(task, tmp_path):
    cfg_path = tmp_path / "ppo.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "algorithm": {
                    "type": "ppo",
                    "n_steps": 50,
                    "minibatch_size": 25,
                    "epochs": 2,
                    "target_kl": 0.02,
                    "clip_range_value": 0.2,
                }
            }
        )
    )
    run_smoke(str(cfg_path), task, tmp_path, [])
