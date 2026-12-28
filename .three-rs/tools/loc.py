#!/usr/bin/env python3
"""Count lines of code per crate and update STATE.json.

Usage: python .three-rs/tools/loc.py [--json]

Classifies each .rs line as code / comment / blank / test.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STATE = os.path.join(HERE, "..", "STATE.json")
CRATES = os.path.join(ROOT, "crates")


def classify(line: str) -> str:
    s = line.strip()
    if not s:
        return "blank"
    if s.startswith("//") or s.startswith("///") or s.startswith("//!"):
        return "comment"
    return "code"


def count_file(path: str) -> dict[str, int]:
    out = {"total": 0, "code": 0, "comment": 0, "blank": 0, "test": 0}
    in_test = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            out["total"] += 1
            out[classify(line)] += 1
            s = line.strip()
            if s.startswith("#[cfg(test)]"):
                in_test = True
            if in_test:
                out["test"] += 1
    return out


def main() -> int:
    as_json = "--json" in sys.argv
    report: dict[str, dict[str, int]] = {}
    grand = {"total": 0, "code": 0, "comment": 0, "blank": 0, "test": 0}

    for crate in sorted(os.listdir(CRATES)):
        cdir = os.path.join(CRATES, crate)
        if not os.path.isdir(cdir):
            continue
        agg = {"total": 0, "code": 0, "comment": 0, "blank": 0, "test": 0}
        for dirpath, _dirnames, filenames in os.walk(cdir):
            for fn in filenames:
                if not fn.endswith(".rs"):
                    continue
                c = count_file(os.path.join(dirpath, fn))
                for k in agg:
                    agg[k] += c[k]
        report[crate] = agg
        for k in grand:
            grand[k] += agg[k]

    if as_json:
        print(json.dumps({"crates": report, "total": grand}, indent=2))
    else:
        print(f"{'crate':<20}{'total':>8}{'code':>8}{'comment':>9}{'blank':>8}{'test':>8}")
        print("-" * 61)
        for crate, c in report.items():
            print(f"{crate:<20}{c['total']:>8}{c['code']:>8}{c['comment']:>9}{c['blank']:>8}{c['test']:>8}")
        print("-" * 61)
        print(f"{'TOTAL':<20}{grand['total']:>8}{grand['code']:>8}{grand['comment']:>9}{grand['blank']:>8}{grand['test']:>8}")

    # --- update STATE.json ---
    with open(STATE, encoding="utf-8") as fh:
        state = json.load(fh)
    for crate, c in report.items():
        if crate in state.get("crates", {}):
            state["crates"][crate]["loc"] = c["total"]
            state["crates"][crate]["test_loc"] = c["test"]
    state["storage"] = {
        "source_loc": grand["total"],
        "source_code_loc": grand["code"],
        "test_loc": grand["test"],
        "notes": "Updated by .three-rs/tools/loc.py",
    }
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
