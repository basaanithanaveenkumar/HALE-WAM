"""Native MuJoCo BimanualPanda (16-DoF) scene builder reusing Menagerie & RoboEval."""

from __future__ import annotations

from pathlib import Path

import mujoco

from Navik_VLA.simulation.assets.menagerie import MenagerieAssets

#: Left/right arm base positions (m) on the shared table mount.
LEFT_BASE_POS = (0.0, -0.45, 0.75)
RIGHT_BASE_POS = (0.0, 0.45, 0.75)
ARM_HOME_QPOS = (0.0, -0.35, 0.0, -1.85, 0.0, 1.55, 0.785, 0.04, 0.04)


class BimanualPandaScene:
    """Composes two Apache-2.0 ``franka_emika_panda`` arms with RoboEval cameras & props."""

    #: RoboEval camera poses adapted from ``ext_pkgs/RoboEval/roboeval/robots/configs/panda.py``.
    CAMERA_SPECS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float], float]] = {
        "head": ((-0.7, 0.0, 1.65), (0.6124, 0.3536, -0.3536, -0.6124), 60.0),
        "front": ((1.4, 0.0, 1.60), (0.6124, 0.3536, 0.3536, 0.6124), 80.0),
        "external": ((0.0, -1.35, 1.45), (0.7660, 0.6428, 0.0, 0.0), 60.0),
    }

    _SUPPORTED_FAMILIES = frozenset(
        {"lift_pot", "lift_tray", "pack_box", "cube_handover", "rotate_valve"}
    )

    def __init__(
        self,
        task_family: str = "lift_pot",
        panda_xml: str | Path | None = None,
    ) -> None:
        if task_family not in self._SUPPORTED_FAMILIES:
            raise ValueError(
                f"unknown task_family {task_family!r}; choose from {sorted(self._SUPPORTED_FAMILIES)}"
            )
        self.task_family = task_family
        if panda_xml is not None:
            self.panda_xml = MenagerieAssets.resolve(panda_xml)
        else:
            root = Path(MenagerieAssets.default_root())
            self.panda_xml = root / "franka_emika_panda" / "panda.xml"
        if not self.panda_xml.is_file():
            raise FileNotFoundError(
                f"Panda MJCF not found at {self.panda_xml}; initialize ext_pkgs/mujoco_menagerie."
            )

    def _add_pot_geoms(self, body) -> None:
        """Add kitchen pot cylinder and dual side handles with torsional grip friction."""
        body.add_geom(name="pot_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.09, 0.06, 0.0], rgba=[0.78, 0.32, 0.14, 1.0], mass=0.6)
        body.add_geom(name="handle_left", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, -0.125, 0.02], size=[0.022, 0.032, 0.015], rgba=[0.2, 0.2, 0.22, 1.0], mass=0.05, condim=4, friction=[2.0, 0.05, 0.001])
        body.add_geom(name="handle_right", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.125, 0.02], size=[0.022, 0.032, 0.015], rgba=[0.2, 0.2, 0.22, 1.0], mass=0.05, condim=4, friction=[2.0, 0.05, 0.001])

    def _add_prop(self, world: mujoco.MjSpec) -> None:
        """Attach the task's primary free-joint object on top of the shared table."""
        body = world.add_body(name="task_object", pos=[0.42, 0.0, 0.82])
        body.add_freejoint(name="task_object_free")
        if self.task_family == "lift_pot":
            self._add_pot_geoms(body)
            return
        prop_map = {
            "lift_tray": ("tray_plate", mujoco.mjtGeom.mjGEOM_BOX, [0.12, 0.18, 0.015], [0.25, 0.55, 0.72, 1.0], 0.5),
            "rotate_valve": ("valve_rim", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.08, 0.02, 0.0], [0.85, 0.22, 0.22, 1.0], 0.35),
            "pack_box": ("pack_item", mujoco.mjtGeom.mjGEOM_BOX, [0.045, 0.045, 0.045], [0.2, 0.7, 0.35, 1.0], 0.25),
            "cube_handover": ("cube_obj", mujoco.mjtGeom.mjGEOM_BOX, [0.035, 0.035, 0.035], [0.92, 0.65, 0.15, 1.0], 0.15),
        }
        name, gtype, size, rgba, mass = prop_map[self.task_family]
        body.add_geom(name=name, type=gtype, size=size, rgba=rgba, mass=mass)

    def _add_wrist_camera(self, arm_spec: mujoco.MjSpec, cam_name: str, x_offset: float) -> None:
        """Attach a wrist camera to the arm's ``hand`` body when present."""
        hand = arm_spec.body("hand")
        if hand is not None:
            hand.add_camera(
                name=cam_name,
                pos=[x_offset, 0.0, 0.02],
                quat=[0.0, 1.0, 0.0, 0.0],
                fovy=60.0,
            )

    def build_spec(self) -> mujoco.MjSpec:
        """Construct the full MuJoCo ``MjSpec`` containing table, 2 Pandas, cameras, and prop."""
        spec = mujoco.MjSpec()
        spec.modelname = f"bimanual_panda_{self.task_family}"
        spec.option.timestep = 0.002
        spec.option.gravity = [0.0, 0.0, -9.81]
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.7, 0.7, 0.7]

        world = spec.worldbody
        world.add_light(pos=[0.5, 0.0, 2.5], dir=[0.0, 0.0, -1.0], diffuse=[0.9, 0.9, 0.9])
        world.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[3.0, 3.0, 0.05],
            rgba=[0.22, 0.25, 0.30, 1.0],
        )
        table = world.add_body(name="table", pos=[0.35, 0.0, 0.375])
        table.add_geom(
            name="table_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.55, 0.75, 0.375],
            rgba=[0.82, 0.74, 0.60, 1.0],
        )
        for cam_name, (pos, quat, fovy) in self.CAMERA_SPECS.items():
            world.add_camera(name=cam_name, pos=list(pos), quat=list(quat), fovy=fovy)

        left_spec = mujoco.MjSpec.from_file(str(self.panda_xml))
        self._add_wrist_camera(left_spec, "wrist", 0.05)
        right_spec = mujoco.MjSpec.from_file(str(self.panda_xml))
        self._add_wrist_camera(right_spec, "wrist", -0.05)

        left_site = world.add_frame(name="left_mount", pos=list(LEFT_BASE_POS))
        right_site = world.add_frame(name="right_mount", pos=list(RIGHT_BASE_POS))
        spec.attach(left_spec, prefix="left/", frame=left_site)
        spec.attach(right_spec, prefix="right/", frame=right_site)

        self._add_prop(world)
        return spec

    def compile(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Compile the ``BimanualPanda`` scene into ``(MjModel, MjData)``."""
        model = self.build_spec().compile()
        # Scale Menagerie Panda gripper stiffness to match real Franka Panda grasp force (~20-70 N).
        for act_name in ("left/actuator8", "right/actuator8"):
            act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if act_id >= 0:
                model.actuator_gainprm[act_id, 0] *= 16.0
                model.actuator_biasprm[act_id, 1] = -1600.0
                model.actuator_biasprm[act_id, 2] = -40.0
                model.actuator_forcerange[act_id] = [-150.0, 150.0]
        model.opt.impratio = 10.0
        data = mujoco.MjData(model)
        return model, data
