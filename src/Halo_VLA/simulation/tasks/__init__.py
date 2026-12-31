"""Universal manipulation task interface, registry, and built-in tasks."""

from Halo_VLA.simulation.tasks.hurdle_transfer_task import HurdleTransferTask
from Halo_VLA.simulation.tasks.lift_task import LiftTask
from Halo_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS, ManipulationTask
from Halo_VLA.simulation.tasks.roboeval_task import RoboEvalTask
from Halo_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSpec, RoboEvalTaskSuite
from Halo_VLA.simulation.tasks.sim_task_spec import SimTaskSpec
from Halo_VLA.simulation.tasks.sim_task_suite import SimTaskSuite
from Halo_VLA.simulation.tasks.transfer_task import TransferTask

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
