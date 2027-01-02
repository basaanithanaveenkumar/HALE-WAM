"""Static and zero-sync runtime forward-hook validator for Section 9 PortSpec contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from Navik_VLA.core.errors.dtype_mismatch_error import DTypeMismatchError
from Navik_VLA.core.errors.missing_input_error import MissingInputError
from Navik_VLA.core.errors.output_contract_error import OutputContractError
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.ports.port_spec import PortSpec


class PortValidator:
    """Validates tensor shapes/dtypes and attaches non-invasive forward hooks."""

    @staticmethod
    def dtype_family(dtype: torch.dtype) -> str:
        """Map a PyTorch dtype to its Section 9.2 family (``floating``, ``int64``, ``bool``)."""
        if dtype.is_floating_point:
            return "floating"  # fp16/bf16/fp32/fp64
        if dtype == torch.int64:
            return "int64"
        if dtype == torch.bool:
            return "bool"
        return str(dtype)

    @classmethod
    def check_tensor(
        cls,
        tensor: Tensor,
        spec: PortSpec,
        bindings: dict[str, int],
        node_path: str,
        source: str = "caller",
    ) -> None:
        """Check ``tensor.dtype`` and ``tensor.shape`` only (never reads tensor values)."""
        actual_family = cls.dtype_family(tensor.dtype)  # dtype family string
        if actual_family != spec.dtype:
            raise DTypeMismatchError(
                f"{node_path}, port '{spec.name}': expected dtype '{spec.dtype}' "
                f"from {source}, got '{actual_family}' ({tensor.dtype})."
            )
        cls._check_shape(tensor.shape, spec, bindings, node_path, source)

    @staticmethod
    def _check_shape(
        actual: torch.Size,
        spec: PortSpec,
        bindings: dict[str, int],
        node_path: str,
        source: str,
    ) -> None:
        """Match actual tensor dimensions against ``spec.shape`` and update symbol bindings."""
        pattern = spec.shape
        if pattern and pattern[0] == "...":
            suffix = pattern[1:]  # trailing required dimensions
            if len(actual) < len(suffix):
                raise ShapeMismatchError(
                    f"{node_path}, port '{spec.name}': expected rank >= {len(suffix)} "
                    f"{list(pattern)} from {source}, got {list(actual)}."
                )
            dims_to_check = actual[len(actual) - len(suffix) :]
            pattern = suffix
        else:
            if len(actual) != len(pattern):
                raise ShapeMismatchError(
                    f"{node_path}, port '{spec.name}': expected shape {list(pattern)} "
                    f"from {source}, got {list(actual)}."
                )
            dims_to_check = actual
        for sym, size in zip(pattern, dims_to_check, strict=True):
            if isinstance(sym, int):
                if size != sym:
                    raise ShapeMismatchError(
                        f"{node_path}, port '{spec.name}': expected {list(spec.shape)} "
                        f"from {source}, got {list(actual)}."
                    )
            elif sym in bindings:
                if size != bindings[sym]:
                    raise ShapeMismatchError(
                        f"{node_path}, port '{spec.name}': expected {sym}={bindings[sym]} "
                        f"in {list(spec.shape)} from {source}, got {list(actual)}."
                    )
            else:
                bindings[sym] = size  # bind symbolic dimension on first observation

    @staticmethod
    def map_outputs(
        raw_output: Any,
        output_ports: Sequence[PortSpec],
        node_path: str,
    ) -> dict[str, Any]:
        """Map a tensor, dict, int-keyed offset dict, or tuple return to declared output ports."""
        declared = [p.name for p in output_ports]
        if isinstance(raw_output, Tensor):
            required = [p for p in output_ports if not p.optional]
            if len(output_ports) == 1:
                return {declared[0]: raw_output}
            if len(required) == 1:
                return {required[0].name: raw_output}
            raise OutputContractError(
                f"{node_path}: returned single Tensor, expected outputs {declared}."
            )
        if isinstance(raw_output, Mapping):
            is_int_map = bool(raw_output) and all(
                isinstance(k, int) and isinstance(v, Tensor) for k, v in raw_output.items()
            )
            if len(output_ports) == 1 and is_int_map:
                return {declared[0]: raw_output}  # single-port int-keyed tensor map
            actual_keys = set(raw_output.keys())
            expected = {p.name for p in output_ports}
            required = {p.name for p in output_ports if not p.optional}
            if (required - actual_keys) or (actual_keys - expected):
                raise OutputContractError(
                    f"{node_path}: output keys mismatch; expected {sorted(expected)}, "
                    f"got {sorted(actual_keys)}."
                )
            return {k: v for k, v in raw_output.items() if isinstance(v, Tensor)}
        if isinstance(raw_output, tuple):
            req_n = sum(1 for p in output_ports if not p.optional)
            if not (req_n <= len(raw_output) <= len(output_ports)):
                raise OutputContractError(
                    f"{node_path}: returned {len(raw_output)} tuple items, "
                    f"expected {len(output_ports)} ({declared})."
                )
            for omitted in output_ports[len(raw_output) :]:
                if not omitted.optional:
                    raise OutputContractError(
                        f"{node_path}: omitted required output port '{omitted.name}'."
                    )
            mapped: dict[str, Any] = {}
            for p, item in zip(output_ports, raw_output, strict=False):
                if item is None:
                    if not p.optional:
                        raise OutputContractError(
                            f"{node_path}: returned None for required output port '{p.name}'."
                        )
                    continue
                if isinstance(item, Tensor):
                    mapped[p.name] = item
            return mapped
        raise OutputContractError(
            f"{node_path}: unsupported return type {type(raw_output).__name__} "
            f"for outputs {declared}."
        )

    @classmethod
    def _check_mapped_value(
        cls,
        val: Any,
        spec: PortSpec,
        bindings: dict[str, int],
        node_path: str,
    ) -> None:
        """Check a single tensor or mapping of tensors against ``spec``."""
        if isinstance(val, Tensor):
            if spec.optional and val.numel() == 0:
                return  # allow empty sentinel tensor on optional outputs
            cls.check_tensor(val, spec, bindings, node_path, source=node_path)
        elif isinstance(val, Mapping):
            for item in val.values():
                if isinstance(item, Tensor):
                    cls.check_tensor(item, spec, bindings, node_path, source=node_path)

    @classmethod
    def attach_hooks(
        cls,
        module: nn.Module,
        input_ports: Sequence[PortSpec],
        output_ports: Sequence[PortSpec],
        node_path: str,
        static_bindings: Mapping[str, int] | None = None,
    ) -> list[Any]:
        """Attach shape/dtype-only forward pre/post hooks sharing symbol bindings per call."""
        call_state: dict[str, int] = {}

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            call_state.clear()  # reset per-call symbol bindings
            call_state.update(static_bindings or {})
            for idx, spec in enumerate(input_ports):
                val = kwargs.get(spec.name) if spec.name in kwargs else (
                    args[idx] if idx < len(args) else None
                )
                if val is None:
                    if not spec.optional:
                        raise MissingInputError(
                            f"{node_path}, input '{spec.name}': required input is missing."
                        )
                    continue
                if isinstance(val, Tensor):
                    cls.check_tensor(val, spec, call_state, node_path)

        def _post_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            mapped = cls.map_outputs(output, output_ports, node_path)
            for spec in output_ports:
                if spec.name in mapped:
                    cls._check_mapped_value(mapped[spec.name], spec, call_state, node_path)

        pre_handle = module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        post_handle = module.register_forward_hook(_post_hook)
        return [pre_handle, post_handle]
