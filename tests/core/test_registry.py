"""Unit tests for Navik_VLA.core.registry from the Wave 1 public API specification."""

import pytest

from Navik_VLA.core.registry import (
    ALL_REGISTRIES,
    BLOCKS,
    DATASETS,
    GENERATORS,
    LAYERS,
    LOADERS,
    LOSSES,
    METRICS,
    MODELS,
    OPTIMIZERS,
    PROCESSORS,
    SCHEDULES,
    VISUALIZERS,
    NamedRegistry,
    RegistryError,
)


class SampleComponent:
    """Minimal component class used to verify registry registration."""

    def __init__(self, width: int) -> None:
        self.width = width


def _sample_factory(scale: int = 2) -> int:
    """Minimal callable used to verify function registration."""
    return scale * 3


def test_twelve_global_registries_and_mapping() -> None:
    """Spec 1 / Section 4 & 9.2: all 12 NamedRegistry singletons and ALL_REGISTRIES exist."""
    expected_registries = {
        "LAYERS": LAYERS,
        "BLOCKS": BLOCKS,
        "MODELS": MODELS,
        "LOSSES": LOSSES,
        "METRICS": METRICS,
        "DATASETS": DATASETS,
        "LOADERS": LOADERS,
        "PROCESSORS": PROCESSORS,
        "GENERATORS": GENERATORS,
        "VISUALIZERS": VISUALIZERS,
        "OPTIMIZERS": OPTIMIZERS,
        "SCHEDULES": SCHEDULES,
    }

    for registry in expected_registries.values():
        assert isinstance(registry, NamedRegistry)

    assert len({id(reg) for reg in expected_registries.values()}) == 12
    assert isinstance(ALL_REGISTRIES, dict)
    assert len(ALL_REGISTRIES) == 12

    normalized_map = {name.upper(): reg for name, reg in ALL_REGISTRIES.items()}
    assert set(normalized_map.keys()) == set(expected_registries.keys())
    for name, expected_reg in expected_registries.items():
        assert normalized_map[name] is expected_reg


def test_add_and_get_class_and_callable() -> None:
    """Spec 1 / Section 4: reg.add registers and returns obj; reg.get retrieves it."""
    registry = NamedRegistry("wave1_unit_components")

    returned_cls = registry.add("sample_component", SampleComponent)
    returned_fn = registry.add("sample_factory", _sample_factory)

    assert returned_cls is SampleComponent
    assert returned_fn is _sample_factory
    assert registry.get("sample_component") is SampleComponent
    assert registry.get("sample_factory") is _sample_factory

    instance = registry.get("sample_component")(width=16)
    assert instance.width == 16
    assert registry.get("sample_factory")(scale=4) == 12


def test_isolated_registries_do_not_collide() -> None:
    """Spec 1 / Section 4: separate NamedRegistry instances keep independent namespaces."""
    first_registry = NamedRegistry("namespace_alpha")
    second_registry = NamedRegistry("namespace_beta")

    first_registry.add("shared_name", SampleComponent)
    second_registry.add("shared_name", _sample_factory)

    assert first_registry.get("shared_name") is SampleComponent
    assert second_registry.get("shared_name") is _sample_factory


def test_duplicate_name_raises_registry_error_value_error() -> None:
    """Spec 1 / Section 4: duplicate reg.add raises RegistryError (ValueError subclass)."""
    assert issubclass(RegistryError, ValueError)
    registry = NamedRegistry("duplicate_check")
    registry.add("encoder", SampleComponent)

    with pytest.raises(RegistryError) as exc_info:
        registry.add("encoder", _sample_factory)

    assert isinstance(exc_info.value, ValueError)
    assert registry.get("encoder") is SampleComponent


def test_unknown_name_raises_registry_error_key_error() -> None:
    """Spec 1 / Section 4: unknown reg.get raises RegistryError (KeyError subclass)."""
    assert issubclass(RegistryError, KeyError)
    registry = NamedRegistry("lookup_check")
    registry.add("ExactCaseName", SampleComponent)

    with pytest.raises(RegistryError) as missing_exc:
        registry.get("nonexistent_component")
    assert isinstance(missing_exc.value, KeyError)

    with pytest.raises(RegistryError) as case_exc:
        registry.get("exactcasename")
    assert isinstance(case_exc.value, KeyError)

    with pytest.raises(RegistryError):
        LAYERS.get("__nonexistent_wave1_layer__")
