"""Scripted bimanual expert for the hurdle-transfer task with high vertical clearance."""

from __future__ import annotations

from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert


class HurdleTransferExpert(ScriptedExpert):
    """7-waypoint carry-and-release controller with ``0.14 m`` lift clearance over the hurdle."""

    LIFT = 0.14
