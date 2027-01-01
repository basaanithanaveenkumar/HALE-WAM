# Robotics ML Engineer (L40) Curriculum Notebooks

Fifteen standalone, beginner-friendly, CPU-runnable Jupyter notebooks covering the full **Robotics ML Engineer (L40)** curriculum — from imitation and RL foundations through GPU-parallel simulation, diffusion policies, whole-body control, and hard real-time on-robot safety.

Every notebook runs end-to-end on CPU in `.venv` (no GPU, robot hardware, ROS 2 daemon, or external downloads required), saves a 4-panel static overview (`*_overview.png`) and a 20-frame looping animation (`*_animation.gif`) under [`assets/`](assets/), prints real measured metrics, and ends with an honest **What to Notice & Real-World Limits** section.

## Quick Start

```bash
# Run any notebook's Python cells on CPU (e.g., Module 1)
CUDA_VISIBLE_DEVICES="" uv run python - <<'EOF'
import json
from pathlib import Path
nb = json.loads(Path("notebooks/robotics_ml_curriculum/01_bc_vs_offline_rl_vs_online_rl.ipynb").read_text())
ns = {}
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        exec("".join(cell["source"]), ns)
EOF
```

## Module Index

### Module 1 — Robot Learning Foundations

| # | Notebook | Key Result (Measured on CPU) | Visuals |
| --- | --- | --- | --- |
| `01` | [`01_bc_vs_offline_rl_vs_online_rl.ipynb`](01_bc_vs_offline_rl_vs_online_rl.ipynb) | BC `0.0%` success (0 sim steps) · IQL/AWR `93.8%` (0 sim steps) · PPO `100.0%` (`0.0%` collision, 18,816 sim steps) | [`overview`](assets/01_bc_offline_online_overview.png) · [`gif`](assets/01_bc_offline_online_animation.gif) |
| `02` | [`02_action_representations_and_embodiments.ipynb`](02_action_representations_and_embodiments.ipynb) | Joint copy 2→3 link RMSE `0.2019 m` vs Delta-EE DLS-IK `0.0000 m`; chunking cuts jerk `1.74×` (`0.0526 → 0.0302`) | [`overview`](assets/02_action_reps_overview.png) · [`gif`](assets/02_action_reps_animation.gif) |
| `03` | [`03_vla_families_vs_task_specific.ipynb`](03_vla_families_vs_task_specific.ipynb) | Specialist: `100%` spec / `0.0%` unseen (`52.5k Hz`) · MiniPi0 (Flow): `93.1%` seen / `40.0%` unseen (`4.7k Hz`) | [`overview`](assets/03_vla_families_overview.png) · [`gif`](assets/03_vla_families_animation.gif) |

### Module 2 — Simulators, Sim-to-Real, and Digital Twins

| # | Notebook | Key Result (Measured on CPU) | Visuals |
| --- | --- | --- | --- |
| `04` | [`04_gpu_parallel_sim_isaac_mjx.ipynb`](04_gpu_parallel_sim_isaac_mjx.ipynb) | MuJoCo vs batched PyTorch parity `2.70e-04 rad`; `N=4096` hits `7.17M steps/s` (`52.0×` vs serial) | [`overview`](assets/04_parallel_sim_overview.png) · [`gif`](assets/04_parallel_sim_animation.gif) |
| `05` | [`05_domain_randomization_and_sysid.ipynb`](05_domain_randomization_and_sysid.ipynb) | Chirp RMSE `5.6908 → 0.0276 rad`; Real RMSE: Nominal `0.1391` → Wide DR `0.0810` → SysID+DR `0.0513 rad` | [`overview`](assets/05_dr_sysid_overview.png) · [`gif`](assets/05_dr_sysid_animation.gif) |
| `06` | [`06_real2sim_and_digital_twins.ipynb`](06_real2sim_and_digital_twins.ipynb) | Residual `2519.9 → 43.07 mm`; Spearman `ρ = 0.619 → 1.000`, failure recall `25% → 100%` (recovers true winner `P3`) | [`overview`](assets/06_real2sim_twin_overview.png) · [`gif`](assets/06_real2sim_twin_animation.gif) |

### Module 3 — Diffusion Policies and Imitation Learning

| # | Notebook | Key Result (Measured on CPU) | Visuals |
| --- | --- | --- | --- |
| `07` | [`07_diffusion_policy_end_to_end.ipynb`](07_diffusion_policy_end_to_end.ipynb) | MSE BC `100.0%` barrier collision vs DDPM-40 `1.6%` (`145.6 ms`) and DDIM-10 `6.2%` (`36.6 ms`) | [`overview`](assets/07_diffusion_policy_overview.png) · [`gif`](assets/07_diffusion_policy_animation.gif) |
| `08` | [`08_teleop_rig_and_embodiment_dataset.ipynb`](08_teleop_rig_and_embodiment_dataset.ipynb) | Causal sync eliminates `42/80 → 0/80` future leaks; IK error `0.000000 m`; clean ep split reveals `1.9×` higher MSE | [`overview`](assets/08_teleop_dataset_overview.png) · [`gif`](assets/08_teleop_dataset_animation.gif) |
| `09` | [`09_act_vs_diffusion_benchmark.ipynb`](09_act_vs_diffusion_benchmark.ipynb) | ACT precision error `0.0048 m` (`0.90 ms`) vs DDIM-10 `0.2117 m` (`2.83 ms`); ensembling cuts jerk `0.0375 → 0.0132` | [`overview`](assets/09_act_vs_diffusion_overview.png) · [`gif`](assets/09_act_vs_diffusion_animation.gif) |

### Module 4 — Reinforcement Learning for Whole-Body Control

| # | Notebook | Key Result (Measured on CPU) | Visuals |
| --- | --- | --- | --- |
| `10` | [`10_locomotion_ppo_sac_parallel_sim.ipynb`](10_locomotion_ppo_sac_parallel_sim.ipynb) | PPO (`N=64`): `134.03` return (`28,672` steps, `1.36 s`) · SAC (`N=8`): `134.32` return (`5,600` steps, `1.74 s`) | [`overview`](assets/10_locomotion_ppo_sac_overview.png) · [`gif`](assets/10_locomotion_ppo_sac_animation.gif) |
| `11` | [`11_reward_curricula_contact_rich_wbc.ipynb`](11_reward_curricula_contact_rich_wbc.ipynb) | Reward-hacked `0.0%` success vs Adaptive Curriculum `100.0%` with `47%` lower GRF spikes (`1.12 → 0.59 N`) | [`overview`](assets/11_reward_curriculum_overview.png) · [`gif`](assets/11_reward_curriculum_animation.gif) |
| `12` | [`12_sim2real_deploy_and_degradation_debug.ipynb`](12_sim2real_deploy_and_degradation_debug.ipynb) | Sim `94.36` → Broken HW `27.99` → +ObsFix `87.61` → +IMU Bias `89.92` → +DR/Delay FT `92.41` | [`overview`](assets/12_sim2real_debug_overview.png) · [`gif`](assets/12_sim2real_debug_animation.gif) |

### Module 5 — On-Robot Deployment and Safety

| # | Notebook | Key Result (Measured on CPU) | Visuals |
| --- | --- | --- | --- |
| `13` | [`13_ros2_hard_realtime_policy_shipping.ipynb`](13_ros2_hard_realtime_policy_shipping.ipynb) | Sync blocking RMSE `0.2966 rad` vs Async + Watchdog `0.1251 rad` (`118 ms` safe hold during `150 ms` stall) | [`overview`](assets/13_ros2_realtime_overview.png) · [`gif`](assets/13_ros2_realtime_animation.gif) |
| `14` | [`14_safety_envelopes_interlocks_monitors.ipynb`](14_safety_envelopes_interlocks_monitors.ipynb) | Violations: Unfiltered `35.0%` → Hard Clamp `31.9%` → CBF + Interlock `0.0%` (`min h_obs = +0.0010`) | [`overview`](assets/14_safety_envelopes_overview.png) · [`gif`](assets/14_safety_envelopes_animation.gif) |
| `15` | [`15_on_robot_telemetry_and_failure_logging.ipynb`](15_on_robot_telemetry_and_failure_logging.ipynb) | Ring buffer saves `25.3%` storage (`900 → 671.9 MB`); `100.0%` core retention across 4 flywheel rounds | [`overview`](assets/15_telemetry_flywheel_overview.png) · [`gif`](assets/15_telemetry_flywheel_animation.gif) |

## Companion Blog Post

Read the beginner-friendly walkthrough with embedded looping animations and honest caveats at [`project-page/blog/robotics-ml-engineer-curriculum/`](../../project-page/blog/robotics-ml-engineer-curriculum/index.html).
