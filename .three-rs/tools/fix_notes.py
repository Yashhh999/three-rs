#!/usr/bin/env python3
"""Join continuation lines of unterminated double-quoted strings.

Handles triple-quoted regions (skipped) and escaped quotes.
"""
from __future__ import annotations

import io
import shutil
import sys

PATH = ".three-rs/tools/gen_tasks.py"


def count_unescaped_quotes(s: str) -> int:
    cnt = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            cnt += 1
        i += 1
    return cnt


def main() -> int:
    shutil.copyfile(PATH, PATH + ".bak")
    lines = io.open(PATH, encoding="utf-8").read().split("\n")

    out: list[str] = []
    in_triple = False
    in_single = False
    joined = 0

    for line in lines:
        stripped = line.strip()

        if in_triple:
            out.append(line)
            if '"""' in line:
                in_triple = False
            continue

        if not in_single:
            out.append(line)
            if line.count('"""') % 2 == 1:
                in_triple = True
                continue
            if count_unescaped_quotes(line) % 2 == 1:
                in_single = True
            continue

        # Inside a single-quoted string that started on a previous line.
        prev = out.pop()
        out.append(prev.rstrip() + " " + stripped)
        joined += 1
        if count_unescaped_quotes(stripped) % 2 == 1:
            in_single = False

    io.open(PATH, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    print(f"joined {joined} continuation lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
