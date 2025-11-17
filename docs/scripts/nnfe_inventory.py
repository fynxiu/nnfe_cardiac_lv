#!/usr/bin/env python3
"""Quick inventory of NNFE references across the repo.

Usage:
    python docs/scripts/nnfe_inventory.py
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Tuple

ROOT = Path(__file__).resolve().parents[2]
# Allow some obvious text/code extensions; skip binaries.
INCLUDE_EXTS = {
    ".py",
    ".pyi",
    ".sh",
    ".bash",
    ".md",
    ".rst",
    ".txt",
    ".yaml",
    ".yml",
    ".json",
    ".cfg",
    ".ini",
    ".toml",
    ".mk",
    ".cmake",
    ".ipynb",
    ".pt",
    ".ckpt",
    ".log",
    ".db",
}


def iter_files(entry: Path) -> Iterable[Path]:
    if entry.is_dir():
        for path in entry.rglob("*"):
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix and path.suffix.lower() not in INCLUDE_EXTS:
                continue
            if "__pycache__" in path.parts:
                continue
            yield path
    else:
        yield entry


def main() -> None:
    totals = {"with": 0, "without": 0}
    rows: Dict[str, Tuple[str, int, int]] = {}
    for entry in sorted(
        p for p in ROOT.iterdir() if not p.name.startswith(".") and p.name != "__pycache__"
    ):
        related = unrelated = 0
        for path in iter_files(entry):
            try:
                data = path.read_bytes().lower()
            except Exception:
                continue
            if b"nnfe" in data:
                related += 1
            else:
                unrelated += 1
        typ = "dir" if entry.is_dir() else "file"
        rows[str(entry.relative_to(ROOT))] = (typ, related, unrelated)
        totals["with"] += related
        totals["without"] += unrelated

    print(f"files referencing nnfe:\t{totals['with']}")
    print(f"files without nnfe:\t{totals['without']}\n")
    print("entry\ttype\twith_nnfe\tno_nnfe")
    for entry in sorted(rows):
        typ, related, unrelated = rows[entry]
        print(f"{entry}\t{typ}\t{related}\t{unrelated}")


if __name__ == "__main__":
    main()
