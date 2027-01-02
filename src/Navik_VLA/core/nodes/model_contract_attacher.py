"""Non-invasive forward-hook attacher for registered Section 9 models."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from loguru import logger

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.ports.port_validator import PortValidator


class ModelContractAttacher:
    """Attaches and detaches ``PortValidator`` hooks without wrapping any module."""

    @classmethod
    def attach(cls, model: nn.Module, node_path: str = "model") -> list[Any]:
        """Attach zero-sync port hooks across ``model.named_modules()`` in place."""
        collected: list[Any] = []
        for rel_name, sub in model.named_modules():
            if getattr(sub, "_port_hook_handles", None):
                continue  # GraphModule already manages its own port hooks
            if getattr(sub, "_section9_hook_handles", None):
                continue  # avoid double-hooking already attached subtrees
            in_ports: tuple[PortSpec, ...] = tuple(getattr(sub, "input_ports", ()))
            out_ports: tuple[PortSpec, ...] = tuple(getattr(sub, "output_ports", ()))
            if not in_ports and not out_ports:
                continue  # module declares no Section 9 port contract
            full_path = f"{node_path}.{rel_name}" if rel_name else node_path
            handles = PortValidator.attach_hooks(sub, in_ports, out_ports, full_path)
            sub._section9_hook_handles = list(handles)  # mark submodule to prevent double-hooking
            collected.extend(handles)
        logger.debug("Attached {} Section 9 hook(s) on '{}'.", len(collected), node_path)
        return collected

    @classmethod
    def detach(cls, model: nn.Module) -> int:
        """Remove all Section 9 and nested ``GraphModule`` hooks attached to ``model``."""
        removed = 0
        for mod in model.modules():
            handles = getattr(mod, "_section9_hook_handles", None)
            if handles:
                for handle in handles:
                    handle.remove()  # unregister PyTorch hook handle
                removed += len(handles)
                handles.clear()
            detach_graph = getattr(mod, "detach_port_hooks", None)
            if callable(detach_graph):
                removed += int(detach_graph())  # detach nested GraphModule hooks
        return removed
