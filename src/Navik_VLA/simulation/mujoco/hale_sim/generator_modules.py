"""Makes the dataset generator's simulator code importable."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from Navik_VLA.core.exceptions import NavikVLAConfigError

#: the generator's scenes use MuJoCo 4 features; older versions fail to compile them
MINIMUM_MUJOCO_MAJOR = 4


class GeneratorModules:
    """The generator ships with the dataset (``code_and_configs.zip``), not with this package.

    Args:
        sim_dir: folder with its ``.py`` files.
        menagerie_dir: ``mujoco_menagerie`` checkout.
        scene_variable: environment variable the generator reads the scene path from.
        scene_file: the robot's scene inside ``menagerie_dir``.
    """

    def __init__(
        self, sim_dir: str | Path, menagerie_dir: str | Path, scene_variable: str, scene_file: str
    ) -> None:
        self.sim_dir = Path(sim_dir).resolve()
        self.scene = Path(menagerie_dir).resolve() / scene_file
        self.scene_variable = scene_variable

    def load(self) -> None:
        """Check the files and the MuJoCo version, then put the code on ``sys.path``.

        Raises:
            NavikVLAConfigError: a file is missing or MuJoCo is older than 4.
        """
        for path in (self.sim_dir, self.scene):
            if not path.exists():
                raise NavikVLAConfigError(f"simulator file not found: {path}")
        import mujoco

        if int(mujoco.__version__.split(".")[0]) < MINIMUM_MUJOCO_MAJOR:
            raise NavikVLAConfigError(
                f"the ALOHA / G1 scenes need MuJoCo {MINIMUM_MUJOCO_MAJOR}.x, found "
                f"{mujoco.__version__}; put outputs/data/sim_code/pylib first on PYTHONPATH"
            )
        os.environ[self.scene_variable] = str(self.scene)  # read by the generator at import
        if str(self.sim_dir) not in sys.path:
            sys.path.insert(0, str(self.sim_dir))
