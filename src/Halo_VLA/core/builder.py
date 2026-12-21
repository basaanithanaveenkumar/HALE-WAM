"""Generic config-driven component builder backed by NamedRegistry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def build_from_config(registry: Any, cfg: Mapping[str, Any], **extra_kwargs: Any) -> Any:
    """Instantiate a registered component from a config mapping containing ``type``.

    Args:
        registry: A ``NamedRegistry`` instance holding the registered classes or factories.
        cfg: Mapping with a required ``"type"`` key plus constructor keyword arguments.
        **extra_kwargs: Runtime arguments overriding or supplementing ``cfg``.

    Returns:
        The constructed component returned by calling the registered target.

    Raises:
        ValueError: If ``cfg`` is missing the required ``"type"`` key.
        KeyError: If ``cfg["type"]`` is not registered (via ``RegistryError``).
    """
    if "type" not in cfg:
        raise ValueError(f"Config for {getattr(registry, 'kind', 'component')} must contain a 'type' key")
    component_type = cfg["type"]
    target = registry.get(component_type)
    kwargs = {key: value for key, value in cfg.items() if key != "type"}
    kwargs.update(extra_kwargs)
    return target(**kwargs)
