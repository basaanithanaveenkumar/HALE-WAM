"""Replay generated simulator episodes to render every camera with exact depth and poses."""

from hale_core.registry import NamedRegistry

#: robot name -> :class:`ReplayRobot` subclass
REPLAY_ROBOTS = NamedRegistry("replay robot")

from Navik_VLA.data.generation.sim_replay.aloha_replay_robot import AlohaReplayRobot  # noqa: E402
from Navik_VLA.data.generation.sim_replay.frame_recorder import FrameRecorder  # noqa: E402
from Navik_VLA.data.generation.sim_replay.g1_replay_robot import G1ReplayRobot  # noqa: E402
from Navik_VLA.data.generation.sim_replay.replay_robot import ReplayRobot  # noqa: E402
from Navik_VLA.data.generation.sim_replay.sim_replay_pipeline import SimReplayPipeline  # noqa: E402

__all__ = [
    "REPLAY_ROBOTS",
    "AlohaReplayRobot",
    "FrameRecorder",
    "G1ReplayRobot",
    "ReplayRobot",
    "SimReplayPipeline",
]
