#!/usr/bin/env python3
"""Run a three-rs verification gate and record the result.

Usage:
    python .three-rs/tools/gate.py gate0|gate1|gate2|gate3|gate4 [--no-push]

Updates .three-rs/STATE.json and appends to .three-rs/JOURNAL.md.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STATE = os.path.join(HERE, "..", "STATE.json")
JOURNAL = os.path.join(HERE, "..", "JOURNAL.md")
LOGS = os.path.join(HERE, "..", "logs")

GATES = {
    "gate0": ["cargo", "check", "--workspace"],
    "gate1": [
        "cargo", "test",
        "-p", "three-math", "-p", "three-core", "-p", "three-geometries",
        "-p", "three-materials", "-p", "three-lights", "-p", "three-animation",
    ],
    "gate2": ["cargo", "test", "-p", "three-tsl", "-p", "three-wgpu"],
    "gate3": ["cargo", "test", "--workspace", "--all-targets"],
    "gate3b": ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def count_warnings(text: str) -> int:
    return len(re.findall(r"^warning", text, re.MULTILINE))


def parse_tests(text: str) -> tuple[int, int, int]:
    """Return (passed, failed, ignored) summed over all 'test result' lines."""
    passed = failed = ignored = 0
    for m in re.finditer(
        r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored", text
    ):
        passed += int(m.group(2))
        failed += int(m.group(3))
        ignored += int(m.group(4))
    return passed, failed, ignored


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in GATES:
        print("usage: gate.py gate0|gate1|gate2|gate3|gate3b|gate4")
        return 2

    gate = sys.argv[1]
    cmd = GATES[gate]
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, f"{gate}-{now().replace(':', '')}.log")

    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(output)

    warnings = count_warnings(output)
    passed, failed, ignored = parse_tests(output)
    ok = proc.returncode == 0

    print(f"exit={proc.returncode} warnings={warnings} tests_passed={passed} tests_failed={failed}")
    print(f"log: {os.path.relpath(log_path, ROOT)}")
    if not ok:
        tail = "\n".join(output.splitlines()[-40:])
        print(tail)

    # --- update STATE.json ---
    with open(STATE, encoding="utf-8") as fh:
        state = json.load(fh)
    state["gates"][gate] = {
        "passed": ok,
        "command": " ".join(cmd),
        "exit_code": proc.returncode,
        "warnings": warnings,
        "tests_passed": passed,
        "tests_failed": failed,
        "tests_ignored": ignored,
        "log": os.path.relpath(log_path, ROOT),
        "completed_at": now(),
    }
    state["last_updated"] = now()
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
        fh.write("\n")

    # --- append to JOURNAL.md ---
    with open(JOURNAL, "a", encoding="utf-8") as fh:
        fh.write("\n### Gate result — " + gate + " (" + now() + ")\n")
        fh.write("```\n$ " + " ".join(cmd) + "\n")
        fh.write(f"exit={proc.returncode} warnings={warnings} "
                 f"tests_passed={passed} tests_failed={failed} tests_ignored={ignored}\n")
        fh.write("```\n")
        if not ok:
            fh.write("\n<details><summary>failure tail</summary>\n\n```\n")
            fh.write("\n".join(output.splitlines()[-60:]))
            fh.write("\n```\n</details>\n")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
