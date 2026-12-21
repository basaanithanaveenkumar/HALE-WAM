"""MuJoCo Menagerie asset resolver integrated into HALE-WAM simulation."""

from __future__ import annotations

from pathlib import Path


class MenagerieAssets:
    """Resolve MuJoCo Menagerie roots and robot XML files cleanly.

    Checks ``<repo>/mujoco_menagerie``, ``<repo>/ext_pkgs/mujoco_menagerie``,
    and ``<repo>/outputs/data/mujoco_menagerie`` in order so simulation tasks
    and rollouts work seamlessly across setups.
    """

    CANDIDATES: tuple[str, ...] = (
        "mujoco_menagerie",
        "ext_pkgs/mujoco_menagerie",
        "outputs/data/mujoco_menagerie",
    )

    @classmethod
    def _roots(cls) -> tuple[Path, ...]:
        repo_root = Path(__file__).resolve().parents[4]
        cwd = Path.cwd()
        return (cwd, repo_root) if repo_root != cwd else (cwd,)

    @classmethod
    def default_root(cls) -> str:
        """Return the first existing Menagerie directory relative to repo root, or canonical default."""
        for base in cls._roots():
            for rel in cls.CANDIDATES:
                candidate = base / rel
                if (candidate / "aloha" / "scene.xml").is_file() or (
                    candidate.is_dir() and any(candidate.iterdir())
                ):
                    return str(candidate) if base != Path.cwd() else rel
        return cls.CANDIDATES[1]

    @classmethod
    def default_aloha_scene(cls) -> str:
        """Return the first existing ``aloha/scene.xml`` path."""
        for base in cls._roots():
            for rel in cls.CANDIDATES:
                candidate = base / rel / "aloha" / "scene.xml"
                if candidate.is_file():
                    return str(candidate) if base != Path.cwd() else str(Path(rel) / "aloha" / "scene.xml")
        return "ext_pkgs/mujoco_menagerie/aloha/scene.xml"

    @classmethod
    def resolve(cls, configured_path: str | Path) -> Path:
        """Return ``configured_path`` if present, else search alternative Menagerie roots."""
        path = Path(configured_path)
        if path.exists():
            return path
        text = str(path).replace("\\", "/")
        for prefix in cls.CANDIDATES:
            marker = f"{prefix}/"
            if marker in text:
                suffix = text.split(marker, 1)[1]
                for base in cls._roots():
                    for alt in cls.CANDIDATES:
                        candidate = base / alt / suffix
                        if candidate.exists():
                            return candidate
        return path
