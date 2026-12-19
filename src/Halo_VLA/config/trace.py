"""Trace a YAML config's inheritance chain and resolved values for easy backtracking."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from Halo_VLA.config.run_config import load_vla_config


def _inheritance_chain(path: Path) -> list[Path]:
    chain: list[Path] = []
    seen: set[Path] = set()

    def _walk(cur: Path) -> None:
        cur = cur.resolve()
        if cur in seen or not cur.exists():
            return
        seen.add(cur)
        raw = yaml.safe_load(cur.read_text()) or {}
        inherits = raw.get("inherits") or raw.get("_base_")
        bases = [inherits] if isinstance(inherits, str) else list(inherits or [])
        for base in bases:
            _walk(cur.parent / base)
        chain.append(cur)

    _walk(path)
    return chain


def main(argv: list[str] | None = None) -> None:
    """Print inheritance chain, per-file overrides, and resolved config."""
    parser = argparse.ArgumentParser(description="Inspect HALE-WAM YAML inheritance and values.")
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)

    root = Path.cwd().resolve()
    chain = _inheritance_chain(args.config)
    rel = [str(p.relative_to(root)) if p.is_relative_to(root) else str(p) for p in chain]
    print("Inheritance chain:", " -> ".join(rel))
    print("\nResolved config:")
    resolved = load_vla_config(args.config)
    print(yaml.safe_dump(resolved.model_dump(mode="json"), sort_keys=False))


if __name__ == "__main__":
    main()
