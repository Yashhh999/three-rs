#!/usr/bin/env python3
"""Rewrite every commit on the current branch to add a Co-authored-by trailer.

Uses `git commit-tree` + `git update-ref` so the working tree and index are
NEVER touched — safe to run while other processes are writing files.

Usage: python .three-rs/tools/add_coauthor.py "Yash Gupta <Yashhh999@users.noreply.github.com>"
"""
from __future__ import annotations

import os
import subprocess
import sys

TRAILER = sys.argv[1] if len(sys.argv) > 1 else "Yash Gupta <Yashhh999@users.noreply.github.com>"
BRANCH = "refs/heads/main"


def git(*args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(
        ["git", *args], env=env, stderr=subprocess.DEVNULL
    ).decode("utf-8", errors="replace").strip()


def main() -> int:
    commits = git("rev-list", "--reverse", "HEAD").split()
    print(f"rewriting {len(commits)} commits with Co-authored-by: {TRAILER}")

    new_parent: str | None = None
    rewritten = 0
    for commit in commits:
        tree = git("rev-parse", f"{commit}^{{tree}}")
        msg = git("log", "-1", "--format=%B", commit)
        author = git("log", "-1", "--format=%an", commit)
        author_email = git("log", "-1", "--format=%ae", commit)
        committer = git("log", "-1", "--format=%cn", commit)
        committer_email = git("log", "-1", "--format=%ce", commit)

        # Skip if the trailer is already present.
        if f"Co-authored-by: {TRAILER}" in msg:
            new_msg = msg
        else:
            new_msg = msg.rstrip("\n") + f"\n\nCo-authored-by: {TRAILER}\n"

        env = os.environ.copy()
        env["GIT_AUTHOR_NAME"] = author
        env["GIT_AUTHOR_EMAIL"] = author_email
        env["GIT_COMMITTER_NAME"] = committer
        env["GIT_COMMITTER_EMAIL"] = committer_email

        args = ["git", "commit-tree", tree, "-m", new_msg]
        if new_parent:
            args += ["-p", new_parent]
        new_commit = subprocess.check_output(args, env=env).decode().strip()
        new_parent = new_commit
        rewritten += 1

    # Update the branch ref (working tree untouched).
    subprocess.check_call(["git", "update-ref", BRANCH, new_parent])
    print(f"rewrote {rewritten} commits; HEAD is now {new_parent[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
