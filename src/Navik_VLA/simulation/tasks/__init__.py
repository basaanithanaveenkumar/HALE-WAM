"""Universal manipulation task interface, registry, and built-in tasks."""

from Navik_VLA.simulation.tasks.hurdle_transfer_task import HurdleTransferTask
from Navik_VLA.simulation.tasks.lift_task import LiftTask
from Navik_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS, ManipulationTask
from Navik_VLA.simulation.tasks.roboeval_task import RoboEvalTask
from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSpec, RoboEvalTaskSuite
from Navik_VLA.simulation.tasks.sim_task_spec import SimTaskSpec
from Navik_VLA.simulation.tasks.sim_task_suite import SimTaskSuite
from Navik_VLA.simulation.tasks.transfer_task import TransferTask

__all__ = [
    "HurdleTransferTask",
    "LiftTask",
    "MANIPULATION_TASKS",
    "ManipulationTask",
    "RoboEvalTask",
    "RoboEvalTaskSpec",
    "RoboEvalTaskSuite",
    "SimTaskSpec",
    "SimTaskSuite",
    "TransferTask",
]
