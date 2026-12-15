"""Universal manipulation task interface, registry, and built-in tasks."""

from Halo_VLA.simulation.tasks.lift_task import LiftTask
from Halo_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS, ManipulationTask
from Halo_VLA.simulation.tasks.transfer_task import TransferTask

__all__ = [
    "LiftTask",
    "MANIPULATION_TASKS",
    "ManipulationTask",
    "TransferTask",
]
