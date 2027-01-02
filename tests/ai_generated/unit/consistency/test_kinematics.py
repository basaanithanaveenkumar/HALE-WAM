import mujoco
import numpy as np
import torch

from Navik_VLA.nn.blocks.kinematics import KinematicTree, TorchKinematics
from Navik_VLA.nn.blocks.kinematics.camera_rig import MUJOCO_TO_OPENCV

from .tiny_robot import JOINTS, build


def mujoco_poses(model, q):
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)  # fills cam_xpos / cam_xmat
    return data


def test_link_and_camera_poses_match_mujoco():
    model, _, tree, rigs = build()
    fk = TorchKinematics(tree)
    for q in ([0.0, 0.0], [0.7, -0.4], [-1.2, 1.9]):
        data = mujoco_poses(model, q)
        links = [model.body("link1").id, model.body("link2").id]
        poses = fk.body_poses(torch.tensor([q], dtype=torch.float64), links)[0].numpy()
        for pose, body in zip(poses, links, strict=True):
            np.testing.assert_allclose(pose[:3, 3], data.xpos[body], atol=1e-12)
            np.testing.assert_allclose(pose[:3, :3], data.xmat[body].reshape(3, 3), atol=1e-12)
        wrist, fixed = rigs
        camera = fk.camera_poses(torch.tensor([q], dtype=torch.float64), wrist)[0].numpy()
        cid = model.camera("wrist").id
        np.testing.assert_allclose(camera[:3, 3], data.cam_xpos[cid], atol=1e-12)
        np.testing.assert_allclose(
            camera[:3, :3], data.cam_xmat[cid].reshape(3, 3) @ MUJOCO_TO_OPENCV, atol=1e-12
        )
        assert wrist.mount == "moving" and fixed.mount == "static" and wrist.body == "link2"
        static = fk.camera_poses(torch.tensor([q], dtype=torch.float64), fixed)[0].numpy()
        np.testing.assert_allclose(
            static[:3, 3], data.cam_xpos[model.camera("fixed").id], atol=1e-12
        )  # q does not matter


def test_surface_points_follow_their_links_and_gradients_flow():
    model, _, tree, _ = build()
    fk = TorchKinematics(tree)
    q = torch.tensor([[0.3, 0.5]], dtype=torch.float64, requires_grad=True)
    points = fk.surface_points(q)
    data = mujoco_poses(model, q.detach()[0].numpy())
    first = model.body("link1").id
    expected = data.xmat[first].reshape(3, 3) @ tree.point_local[0] + data.xpos[first]
    np.testing.assert_allclose(points[0, 0].detach().numpy(), expected, atol=1e-12)
    points.sum().backward()
    assert q.grad.abs().sum() > 0


def test_tree_round_trips_through_a_file(tmp_path):
    _, _, tree, _ = build()
    tree.save(tmp_path / "k.npz")
    loaded = KinematicTree.load(tmp_path / "k.npz")
    q = torch.tensor([[0.4, -0.2]], dtype=torch.float64)
    np.testing.assert_allclose(
        TorchKinematics(loaded).surface_points(q).numpy(),
        TorchKinematics(tree).surface_points(q).numpy(),
    )
    assert loaded.input_names == JOINTS and loaded.body_names == tree.body_names


def test_a_loose_body_keeps_its_reference_pose():
    xml = """<mujoco><worldbody><body name="arm"><joint name="j" type="hinge" axis="0 0 1"/><geom size=".05"/></body>
             <body name="box" pos="0 0 1"><freejoint/><geom size=".05"/></body></worldbody>
             <actuator><position joint="j"/></actuator></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    fk = TorchKinematics(KinematicTree.from_mujoco(model, data, ["j"]))
    pose = fk.body_poses(torch.zeros(1, 1, dtype=torch.float64), [model.body("box").id])[0, 0]
    np.testing.assert_allclose(pose[:3, 3].numpy(), [0, 0, 1])
    assert fk.driven_bodies() == [model.body("arm").id]
