import numpy as np
import torch

from Navik_VLA.data.datasets.droid_dataset.joint_scaler import JointScaler
from Navik_VLA.nn.models.consistency import DepthActionConsistency
from Navik_VLA.nn.blocks.kinematics import CameraRig

from .tiny_robot import build

SIZE = 32


def term(rigs=None, **settings):
    model, _, tree, _ = build()
    rigs = rigs or [
        CameraRig.from_mujoco(model, "wrist", "wrist", SIZE),
        CameraRig.from_mujoco(model, "fixed", "fixed", SIZE),
    ]
    defaults = dict(
        frame_stride=2, chunk_size=6, warmup_steps=0, ramp_steps=1, dynamic_threshold=100.0
    )
    return DepthActionConsistency(tree, rigs, **{**defaults, **settings})


def inputs(frames=2, batch=1, cameras=1, q=(0.2, -0.3), move=0.0):
    """No motion: every action equals the starting joints; ``move`` adds a wrist-joint offset."""
    rows = torch.tensor(
        [[b, c, f] for b in range(batch) for c in range(cameras) for f in range(frames)]
    )
    start = torch.tensor(q, dtype=torch.float32)
    actions = start.repeat(batch, 6, 1)
    actions[..., 1] += move
    states = start.repeat(batch, frames + 1, 1)
    depth = torch.full((len(rows), 1, SIZE, SIZE), 1.0)
    now = torch.full((batch, cameras, 1, SIZE, SIZE), 1.0)
    true = torch.full((batch, cameras, frames, 1, SIZE, SIZE), 1.0)
    return depth, rows, actions, torch.ones(batch), states, now, true


def test_frame_to_action_timing_and_chunk_limit():
    consistency = term(frame_stride=2, chunk_size=6)
    assert [consistency.action_step(f) for f in range(4)] == [1, 3, 5, 7]
    _, info = consistency(
        *inputs(frames=4)
    )  # frame 3 would need action 7 of a 6-step chunk: skipped, not an error
    assert info["consistency"] >= 0.0


def test_the_weight_is_zero_in_warm_up_then_ramps_linearly():
    consistency = term(weight=2.0, warmup_steps=2, ramp_steps=4)
    weights = []
    for _ in range(8):
        _, info = consistency(*inputs(move=0.3))
        weights.append(round(consistency.scale(), 3))
    assert weights[:2] == [0.0, 0.0]  # the first two training steps
    assert weights[2:6] == [0.5, 1.0, 1.5, 2.0] and weights[-1] == 2.0


def test_agreeing_heads_cost_nothing_and_a_real_move_costs_something():
    consistency = term()
    still, _ = consistency(*inputs(move=0.0, cameras=2))
    moved, info = consistency(*inputs(move=0.6, cameras=2))
    assert still < 1e-6 < moved
    assert (
        "wrist/valid_fraction" in info and "fixed/visible_points" in info
    )  # one rule per camera mount


def test_actions_are_taken_back_to_radians_before_kinematics():
    scaler = JointScaler(
        mean=np.array([0.1, -0.1], np.float32), std=np.array([1.3, 1.5], np.float32)
    )
    consistency = term(action_scaler=scaler, tolerance=0.0)
    depth, rows, actions, flow_time, states, now, true = inputs(move=0.0)
    scaled = (actions - torch.tensor(scaler.mean)) / torch.tensor(
        scaler.std
    )  # what the action head outputs
    right, _ = consistency(depth, rows, scaled, flow_time, states, now, true)
    wrong, _ = consistency(
        depth, rows, actions, flow_time, states, now, true
    )  # forgot to scale back
    assert right < 1e-6 < wrong


def test_noisy_samples_count_less():
    consistency = term()
    depth, rows, actions, _, states, now, true = inputs(move=0.6)
    full, _ = consistency(depth, rows, actions, torch.tensor([1.0]), states, now, true)
    noisy, _ = consistency(depth, rows, actions, torch.tensor([0.2]), states, now, true)
    assert abs(float(noisy) - 0.2 * float(full)) < 1e-6 * max(float(full), 1.0)


def test_depth_is_detached_by_default_and_trainable_on_request():
    for detach, expect in ((True, False), (False, True)):
        consistency = term(detach_depth=detach)
        depth, rows, actions, flow_time, states, now, true = inputs(move=0.6)
        depth = (depth * 1.1).requires_grad_(True)
        loss, _ = consistency(depth, rows, actions, flow_time, states, now, true)
        if loss.requires_grad:
            loss.backward()
        assert (depth.grad is not None and float(depth.grad.abs().sum()) > 0) == expect


def test_the_gravity_offset_of_the_commanded_targets_is_subtracted():
    consistency = term(tolerance=0.0)
    depth, rows, _, flow_time, states, now, true = inputs(move=0.0)
    offset = torch.tensor(
        [0.05, 0.12]
    )  # what the generator adds so a position servo holds the arm up
    commanded = states[:, :1].repeat(1, 6, 1) + offset  # the recorded action = aimed pose + offset
    offsets = offset.repeat(1, 2, 1)  # at each of the 2 predicted frames
    right, _ = consistency(depth, rows, commanded, flow_time, states, now, true, offsets=offsets)
    raw, _ = consistency(depth, rows, commanded, flow_time, states, now, true)
    assert right < 1e-6 < raw
