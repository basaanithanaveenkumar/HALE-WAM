"""Trace a YAML config's inheritance chain and resolved values for easy backtracking."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from Halo_VLA.config.run_config import load_vla_config


def _inheritance_chain(path: Path) -> list[Path]:
    chain: list[Path] = []
    cur: Path | None = path.resolve()
    while cur is not None and cur.exists():
        chain.append(cur)
        raw = yaml.safe_load(cur.read_text()) or {}
        inherits = raw.get("inherits")
        cur = (cur.parent / inherits).resolve() if inherits else None
    return list(reversed(chain))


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
