#!/usr/bin/env python3
"""Find which subagent owns a file.

Usage: python .three-rs/tools/find_owner.py <path> [<path> ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = os.path.join(HERE, "..", "TASKS")
ROOT = os.path.dirname(os.path.dirname(HERE))


def norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p)).replace("\\", "/")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: find_owner.py <path> [...]")
        return 2

    owners: dict[str, list[int]] = {}
    for path in sorted(glob.glob(os.path.join(TASKS, "agent_*.json"))):
        with open(path, encoding="utf-8") as fh:
            task = json.load(fh)
        for f in task.get("owned_files", []):
            if not os.path.isabs(f):
                f = os.path.join(ROOT, f)
            owners.setdefault(norm(f), []).append(task["id"])

    rc = 0
    for arg in sys.argv[1:]:
        n = norm(arg if os.path.isabs(arg) else os.path.join(ROOT, arg))
        hits = owners.get(n, [])
        if hits:
            print(f"{arg} -> agent {hits[0]:02d}")
        else:
            print(f"{arg} -> ORCHESTRATOR / unowned")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
