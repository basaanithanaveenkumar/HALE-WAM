"""Deployment of Halo-VLA policies to NVIDIA, Apple, AMD and Qualcomm targets.

Built on HaleBlocks' ``hale_core.deploy``. Importing this package (``custom_imports:
[Halo_VLA.deploy]`` in a deploy config) registers the adapters in the ``halo_vla`` scope. See ``docs/deploy.md``.
"""

from Halo_VLA.deploy import adapters  # noqa: F401 - registers the adapters
from Halo_VLA.deploy.model_factory import HaloModelFactory
from Halo_VLA.deploy.prompt_io_signature import PromptIOSignature
from Halo_VLA.deploy.registry import HALO_VLA_ADAPTERS

__all__ = ["HALO_VLA_ADAPTERS", "HaloModelFactory", "PromptIOSignature", "adapters"]
