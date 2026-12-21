"""MuJoCo simulation environments, tasks, experts, and menagerie assets."""

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
