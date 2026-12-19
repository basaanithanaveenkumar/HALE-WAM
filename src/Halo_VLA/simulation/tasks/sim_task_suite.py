"""Parametric 100-task MuJoCo bimanual manipulation suite for multi-task midtraining and RL."""

from __future__ import annotations

from dataclasses import dataclass

from Halo_VLA.simulation.config.scene_config import SceneConfig


@dataclass(frozen=True)
class SimTaskSpec:
    """One parameterized bimanual manipulation task specification."""

    task_id: str
    family: str
    instruction: str
    scene: SceneConfig
    lift_height: float
    perturbation_impulse: float = 0.0


class SimTaskSuite:
    """Generates and serves 100 distinct, deterministic MuJoCo bimanual tasks.

    Midtraining can select any prefix ``tasks[:num_tasks]`` (e.g. ``50`` by default,
    tunable from ``1`` to ``100`` via ``data.sim_num_tasks``) so behavior cloning trains
    across a diverse multi-task distribution rather than a single task.
    """

    TOTAL_TASKS = 100

    @classmethod
    def all_tasks(cls) -> list[SimTaskSpec]:
        """Return all 100 deterministic task specifications across 5 manipulation families."""
        tasks: list[SimTaskSpec] = []
        for idx in range(cls.TOTAL_TASKS):
            family_idx = idx % 5
            variant = idx // 5
            frac = variant / 19.0

            if family_idx == 0:
                start_y = round(-0.075 + 0.03 * frac, 4)
                shift = round(0.10 + 0.05 * ((variant % 5) / 4.0), 4)
                mass = round(0.035 + 0.045 * ((variant % 4) / 3.0), 4)
                lift = round(0.08 + 0.03 * ((variant % 3) / 2.0), 4)
                bar_len = round(0.075 + 0.015 * ((variant % 2)), 4)
                scene = SceneConfig(
                    start_y=start_y, shift=shift, bar_mass=mass,
                    bar_half_size=(bar_len, 0.01, 0.01),
                )
                tasks.append(SimTaskSpec(
                    task_id=f"task_{idx:03d}_transfer",
                    family="transfer",
                    instruction=(
                        f"Grasp the {mass*1000:.0f}g orange bar at y={start_y:+.3f}m with both ALOHA arms "
                        f"and transfer it {shift:.2f}m to the goal stand (variant {variant + 1})."
                    ),
                    scene=scene,
                    lift_height=lift,
                ))
            elif family_idx == 1:
                hurdle_h = round(0.135 + 0.03 * frac, 4)
                hurdle_hy = round(0.009 + 0.006 * ((variant % 4) / 3.0), 4)
                shift = round(0.11 + 0.03 * ((variant % 3) / 2.0), 4)
                lift = round(0.12 + 0.02 * frac, 4)
                scene = SceneConfig(
                    start_y=-0.06, shift=shift,
                    hurdle_height=hurdle_h, hurdle_half_y=hurdle_hy,
                )
                tasks.append(SimTaskSpec(
                    task_id=f"task_{idx:03d}_hurdle",
                    family="hurdle_transfer",
                    instruction=(
                        f"Lift the orange bar {lift:.2f}m high to clear the {hurdle_h:.3f}m central hurdle "
                        f"and place it cleanly on the goal stand (variant {variant + 1})."
                    ),
                    scene=scene,
                    lift_height=lift,
                ))
            elif family_idx == 2:
                bar_z = round(0.11 + 0.02 * frac, 4)
                stand_hx = round(0.016 + 0.006 * ((variant % 3) / 2.0), 4)
                stand_hy = round(0.020 + 0.008 * ((variant % 4) / 3.0), 4)
                mass = round(0.04 + 0.04 * ((variant % 5) / 4.0), 4)
                scene = SceneConfig(
                    bar_z=bar_z, stand_half_x=stand_hx, stand_half_y=stand_hy, bar_mass=mass,
                )
                tasks.append(SimTaskSpec(
                    task_id=f"task_{idx:03d}_precision",
                    family="precision_place",
                    instruction=(
                        f"Pick up the orange bar from height {bar_z:.3f}m and align it onto the "
                        f"narrow {stand_hx*2:.3f}m x {stand_hy*2:.3f}m goal stand (variant {variant + 1})."
                    ),
                    scene=scene,
                    lift_height=0.10,
                ))
            elif family_idx == 3:
                mass = round(0.075 + 0.055 * frac, 4)
                shift = round(0.11 + 0.04 * ((variant % 4) / 3.0), 4)
                start_y = round(-0.07 + 0.02 * ((variant % 3) / 2.0), 4)
                lift = round(0.10 + 0.04 * ((variant % 5) / 4.0), 4)
                scene = SceneConfig(start_y=start_y, shift=shift, bar_mass=mass)
                tasks.append(SimTaskSpec(
                    task_id=f"task_{idx:03d}_heavy",
                    family="heavy_carry",
                    instruction=(
                        f"Grip the heavy {mass*1000:.0f}g orange bar firmly with both ALOHA grippers "
                        f"and carry it {shift:.2f}m to the target stand (variant {variant + 1})."
                    ),
                    scene=scene,
                    lift_height=lift,
                ))
            else:
                hurdle_h = round(0.14 + 0.025 * frac, 4)
                impulse = round(0.06 + 0.08 * ((variant % 5) / 4.0), 4)
                start_y = round(-0.065 + 0.015 * ((variant % 3) / 2.0), 4)
                scene = SceneConfig(
                    start_y=start_y, shift=0.12, hurdle_height=hurdle_h,
                )
                tasks.append(SimTaskSpec(
                    task_id=f"task_{idx:03d}_perturbed_hurdle",
                    family="perturbed_hurdle",
                    instruction=(
                        f"Clear the {hurdle_h:.3f}m central barrier with the orange bar, stabilize against "
                        f"mid-carry disturbance, and settle on the goal stand (variant {variant + 1})."
                    ),
                    scene=scene,
                    lift_height=0.14,
                    perturbation_impulse=impulse,
                ))
        return tasks

    @classmethod
    def subset(cls, num_tasks: int) -> list[SimTaskSpec]:
        """Return ``num_tasks`` tasks (``1 <= num_tasks <= 100``)."""
        if not 1 <= num_tasks <= cls.TOTAL_TASKS:
            raise ValueError(f"num_tasks must be in [1, {cls.TOTAL_TASKS}], got {num_tasks}")
        return cls.all_tasks()[:num_tasks]
