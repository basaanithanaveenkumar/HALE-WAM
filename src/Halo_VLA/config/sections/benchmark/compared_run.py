"""One finished training run to compare."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel


class ComparedRun(StrictModel):
    """A label, the checkpoint and the YAML it was trained with."""

    name: str
    checkpoint: str
    run_config: str
