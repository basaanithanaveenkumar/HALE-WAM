"""A two-joint arm, a camera on its wrist and a fixed camera, small enough to read."""

import dataclasses

import mujoco
import numpy as np

from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree

XML = """
<mujoco>
  <worldbody>
    <camera name="fixed" pos="0.3 -1.0 0.5" xyaxes="1 0 0 0 0.3 1"/>
    <body name="base">
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3 3"/>
        <geom type="box" size="0.02 0.02 0.1"/>
        <body name="link2" pos="0.2 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-3 3"/>
          <geom type="box" size="0.1 0.02 0.02"/>
          <camera name="wrist" pos="0 0 0.05" xyaxes="1 0 0 0 -1 0"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator><position joint="j1" kp="50"/><position joint="j2" kp="50"/></actuator>
</mujoco>
"""
JOINTS = ["j1", "j2"]


def build(points_per_link: int = 12):
    """``(model, data, tree, rigs)``; surface points are the corners and edge centres of the links."""
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    tree = KinematicTree.from_mujoco(model, data, JOINTS)
    rng = np.random.default_rng(0)
    bodies, points = [], []
    for name, half in (("link1", (0.02, 0.02, 0.1)), ("link2", (0.1, 0.02, 0.02))):
        local = rng.uniform(-1, 1, (points_per_link, 3)) * np.array(half)
        bodies += [model.body(name).id] * points_per_link
        points.append(local)
    tree = dataclasses.replace(
        tree, point_body=np.array(bodies), point_local=np.concatenate(points)
    )
    rigs = [
        CameraRig.from_mujoco(model, "wrist", "wrist", 64),
        CameraRig.from_mujoco(model, "fixed", "fixed", 64),
    ]
    return model, data, tree, rigs
