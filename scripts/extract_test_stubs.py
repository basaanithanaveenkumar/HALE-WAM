"""AST stub extractor for CLAUDE.md Section 10.1 stub-only Test Agent isolation.

Rewrites function and method bodies to ``...`` while preserving imports, class and
function signatures, type annotations, class attributes, decorators, and docstrings.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from loguru import logger


class TestStubExtractor:
    """Strips implementation bodies from Python source files using the stdlib AST."""

    @staticmethod
    def _strip_body(body: list[ast.stmt]) -> list[ast.stmt]:
        """Keep a leading docstring if present and replace the remaining body with ``...``."""
        new_body: list[ast.stmt] = []
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            new_body.append(body[0])  # preserve public docstring
        ellipsis_node = ast.Expr(value=ast.Constant(value=...))  # stub placeholder body
        new_body.append(ellipsis_node)
        return new_body

    @classmethod
    def _strip_node(cls, node: ast.AST) -> ast.AST:
        """Recursively strip function/method bodies inside classes and nested scopes."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = cls._strip_body(node.body)
            return node
        if isinstance(node, ast.ClassDef):
            node.body = [cls._strip_node(stmt) for stmt in node.body]
            return node
        return node

    @classmethod
    def extract_text(cls, source_text: str) -> str:
        """Return stub Python source with all function and method bodies removed."""
        tree = ast.parse(source_text)  # parse AST without executing source
        tree.body = [cls._strip_node(stmt) for stmt in tree.body]  # strip bodies top-down
        ast.fix_missing_locations(tree)
        return ast.unparse(tree) + "\n"

    @classmethod
    def extract_file(cls, source_path: Path, out_dir: Path) -> Path:
        """Write a stub for ``source_path`` into ``out_dir`` preserving relative layout."""
        raw_text = source_path.read_text(encoding="utf-8")
        stub_text = cls.extract_text(raw_text)
        target = out_dir / source_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(stub_text, encoding="utf-8")
        logger.info("Wrote AST stub -> {}", target)
        return target


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating stub-only files for Section 10 test agents."""
    parser = argparse.ArgumentParser(description="Extract AST stubs without implementation bodies.")
    parser.add_argument("--out", required=True, help="Output directory for generated stubs.")
    parser.add_argument("files", nargs="+", help="Python source files to convert to stubs.")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    for raw_file in args.files:
        TestStubExtractor.extract_file(Path(raw_file), out_dir)


if __name__ == "__main__":
    main()
