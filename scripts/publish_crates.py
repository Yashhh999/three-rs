#!/usr/bin/env python3
"""Ordered, verified crates.io publishing for the three-rs workspace.

The workspace has 14 members.  Eleven of them are published to crates.io in
dependency order.  Two are ``publish = false`` (three-wasm, three-js) and are
skipped.  One (three-cuda) is an optional accelerator that is published
out-of-band; the default run verifies that a compatible version already exists
on crates.io instead of re-publishing it.  Pass ``--include-external`` to
publish it in the same topological run.  The default 11-crate order is exactly
the order used by ``.github/workflows/release.yml`` with three-cuda removed.

Modes
-----
``--dry-run``   Read every manifest, build the dependency graph, validate it
                and print the exact ``cargo publish`` command for each crate.
                The registry is never contacted and nothing is published.
                Exit 0 when the plan is valid, 1 when it is not.

``--execute``   Publish the crates with ``cargo publish -p <crate> --no-verify``
                in topological order, stopping at the first failure.  Requires
                ``--yes``.  Crates that are already published at the target
                version are skipped (idempotent).  HTTP 429 responses are
                retried after the server-provided delay, or aborted with a
                clear message when ``--rate-limit=abort`` is given.

Examples
--------
    python scripts/publish_crates.py --dry-run
    python scripts/publish_crates.py --execute --yes
    python scripts/publish_crates.py --execute --yes --include-external
    python scripts/publish_crates.py --self-test

Exit codes
----------
    0  plan valid / all publishes succeeded
    1  validation failed / a publish failed
    2  command-line usage error (for example --execute without --yes)

The script is standard-library only and needs Python 3.11+ (``tomllib``).
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Sequence

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    sys.stderr.write("error: Python 3.11+ is required (standard-library tomllib)\n")
    raise SystemExit(2)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "0.1.0"
USER_AGENT = (
    f"three-rs-publish/{SCRIPT_VERSION} (+https://github.com/Yashhh999/three-rs)"
)
DEFAULT_REGISTRY = "https://crates.io"

# Workspace members that are published out-of-band.  three-cuda is an optional
# NVIDIA CUDA accelerator; it is a path dependency of three-addons but is
# released on its own cadence, so the default run verifies that a compatible
# version already exists on crates.io instead of re-publishing it.  Pass
# --include-external to publish it in the same topological run.
EXTERNALLY_PUBLISHED: frozenset[str] = frozenset({"three-cuda"})

# Dependency tables that cargo package keeps in the published manifest.
# dev-dependencies are stripped from the .crate and do not create edges.
PUBLISHED_DEP_KINDS = ("dependencies", "build-dependencies")
ALL_DEP_KINDS = PUBLISHED_DEP_KINDS + ("dev-dependencies",)

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_USAGE = 2  # argparse's parser.error() exits with this code
EXIT_PUBLISH_FAILED = 3

RULE = "=" * 78


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InternalDep:
    """A path dependency that points at another workspace member."""

    name: str
    req: str | None
    optional: bool
    kind: str
    target: str | None

    def label(self) -> str:
        text = f"{self.name} {self.req}" if self.req else f"{self.name} (no version)"
        if self.optional:
            text += " [optional]"
        if self.target:
            text += f" [target {self.target}]"
        if self.kind != "dependencies":
            text += f" [{self.kind}]"
        return text


@dataclass
class Crate:
    name: str
    version: str
    directory: Path
    manifest: Path
    relative_path: str
    publishable: bool
    workspace_index: int
    description: str | None
    license: str | None
    license_file: str | None
    repository: str | None
    readme: str | None
    deps: list[InternalDep] = field(default_factory=list)


@dataclass
class Workspace:
    root: Path
    version: str
    crates: list[Crate]
    by_name: dict[str, Crate]
    publish_set: list[Crate]
    skipped: list[Crate]
    external: list[Crate]

    @property
    def publish_names(self) -> set[str]:
        return {crate.name for crate in self.publish_set}


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checks: list[tuple[bool, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class Plan:
    order: list[str]
    edges: list[tuple[str, str]]
    validation: Validation


class DiscoverError(Exception):
    """The workspace or a manifest cannot be read."""


class SemVerError(Exception):
    """A version or version requirement cannot be parsed."""


class TopoError(Exception):
    """The dependency graph has a cycle or the order is invalid."""


class PublishError(Exception):
    """A registry check or a cargo publish failed."""


# ---------------------------------------------------------------------------
# Semantic versions and version requirements
# ---------------------------------------------------------------------------


_VERSION_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>[0-9A-Za-z.-]+))?"
    r"(?:\+(?P<build>[0-9A-Za-z.-]+))?$"
)

_COMPARATOR_RE = re.compile(
    r"(?P<op>>=|<=|>|<|=|\^|~)?\s*"
    r"(?P<ver>[0-9xX*]+(?:\.[0-9xX*]+)*"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)"
)

_GAP_RE = re.compile(r"^[\s,]*$")


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    pre: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.pre:
            text += "-" + ".".join(self.pre)
        return text


def parse_semver(text: str) -> SemVer | None:
    match = _VERSION_RE.match(text.strip())
    if match is None:
        return None
    pre = tuple(match.group("pre").split(".")) if match.group("pre") else ()
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        pre,
    )


def _compare_pre(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    if not a and not b:
        return 0
    if not a:
        return 1  # a release outranks any pre-release
    if not b:
        return -1
    for left, right in zip(a, b):
        if left == right:
            continue
        left_num, right_num = left.isdigit(), right.isdigit()
        if left_num and right_num:
            return -1 if int(left) < int(right) else 1
        if left_num:
            return -1
        if right_num:
            return 1
        return -1 if left < right else 1
    if len(a) == len(b):
        return 0
    return -1 if len(a) < len(b) else 1


def compare_semver(a: SemVer, b: SemVer) -> int:
    left = (a.major, a.minor, a.patch)
    right = (b.major, b.minor, b.patch)
    if left != right:
        return -1 if left < right else 1
    return _compare_pre(a.pre, b.pre)


def _expand_token(op: str, token: str) -> list[tuple[str, SemVer]]:
    """Expand one comparator token into simple (operator, full SemVer) pairs."""
    token = token.strip()
    if token in ("*", "x", "X"):
        return []  # any version
    if "*" in token or "x" in token.lower():
        numbers: list[int] = []
        for part in token.split("."):
            if part in ("*", "x", "X"):
                break
            if not part.isdigit():
                raise SemVerError(f"invalid wildcard version {token!r}")
            numbers.append(int(part))
        if not numbers:
            return []
        if len(numbers) == 1:
            low = SemVer(numbers[0], 0, 0)
            high = SemVer(numbers[0] + 1, 0, 0)
        elif len(numbers) == 2:
            low = SemVer(numbers[0], numbers[1], 0)
            high = SemVer(numbers[0], numbers[1] + 1, 0)
        else:
            low = SemVer(numbers[0], numbers[1], numbers[2])
            high = SemVer(numbers[0], numbers[1], numbers[2] + 1)
        return [(">=", low), ("<", high)]

    base = token.split("+", 1)[0]
    pre: tuple[str, ...] = ()
    if "-" in base:
        base, pre_text = base.split("-", 1)
        pre = tuple(pre_text.split("."))
    parts = base.split(".")
    if len(parts) > 3:
        raise SemVerError(f"invalid version {token!r}")
    numbers = []
    for part in parts:
        if not part.isdigit():
            raise SemVerError(f"invalid version {token!r}")
        numbers.append(int(part))
    while len(numbers) < 3:
        numbers.append(0)
    version = SemVer(numbers[0], numbers[1], numbers[2], pre)
    partial = len(parts)
    op = op or "^"  # a bare version is a caret requirement (Cargo/npm rule)

    if op == "=":
        return [("=", version)]
    if op == "^":
        if partial == 1:
            high = SemVer(version.major + 1, 0, 0)
        elif partial == 2:
            high = (
                SemVer(0, version.minor + 1, 0)
                if version.major == 0
                else SemVer(version.major + 1, 0, 0)
            )
        elif version.major > 0:
            high = SemVer(version.major + 1, 0, 0)
        elif version.minor > 0:
            high = SemVer(0, version.minor + 1, 0)
        else:
            high = SemVer(0, 0, version.patch + 1)
        return [(">=", version), ("<", high)]
    if op == "~":
        high = (
            SemVer(version.major + 1, 0, 0)
            if partial <= 1
            else SemVer(version.major, version.minor + 1, 0)
        )
        return [(">=", version), ("<", high)]
    if op == ">=":
        return [(">=", version)]
    if op == "<=":
        if partial == 2:
            return [("<", SemVer(version.major, version.minor + 1, 0))]
        if partial == 1:
            return [("<", SemVer(version.major + 1, 0, 0))]
        return [("<=", version)]
    if op == ">":
        if partial == 2:
            return [(">=", SemVer(version.major, version.minor + 1, 0))]
        if partial == 1:
            return [(">=", SemVer(version.major + 1, 0, 0))]
        return [(">", version)]
    if op == "<":
        return [("<", version)]
    raise SemVerError(f"unsupported operator {op!r}")


def parse_requirement(requirement: str) -> list[tuple[str, SemVer]]:
    """Parse a Cargo-style version requirement into simple comparators.

    Supports caret (``^``), tilde (``~``), comparison operators, wildcards,
    comma- or space-separated comparator sets, and hyphen ranges.  A bare
    version is a caret requirement, matching Cargo and npm.
    """
    text = requirement.strip()
    if not text:
        return []
    # Hyphen ranges: "1.2.3 - 2.3.4" -> ">= 1.2.3, <= 2.3.4".
    text = re.sub(
        r"(\S+)\s+-\s+(\S+)",
        lambda m: f">= {m.group(1)}, <= {m.group(2)}",
        text,
    )
    comparators: list[tuple[str, SemVer]] = []
    position = 0
    found = False
    for match in _COMPARATOR_RE.finditer(text):
        if not _GAP_RE.match(text[position : match.start()]):
            raise SemVerError(
                f"cannot parse version requirement {requirement!r} "
                f"(at {text[position : match.start()]!r})"
            )
        comparators.extend(_expand_token(match.group("op") or "", match.group("ver")))
        position = match.end()
        found = True
    if not _GAP_RE.match(text[position:]):
        raise SemVerError(
            f"cannot parse version requirement {requirement!r} "
            f"(at {text[position:]!r})"
        )
    if not found:
        raise SemVerError(f"cannot parse version requirement {requirement!r}")
    # A requirement such as "*" expands to zero comparators and matches any
    # version; requirement_satisfies treats an empty comparator list as "any".
    return comparators


def requirement_satisfies(requirement: str, version: str) -> bool:
    candidate = parse_semver(version)
    if candidate is None:
        raise SemVerError(f"invalid version {version!r}")
    comparators = parse_requirement(requirement)
    if not comparators:
        return True
    # npm rule: a pre-release only satisfies a requirement when at least one
    # comparator carries the same major.minor.patch and a pre-release.
    if candidate.pre and not any(
        comp.pre
        and (comp.major, comp.minor, comp.patch)
        == (candidate.major, candidate.minor, candidate.patch)
        for _, comp in comparators
    ):
        return False
    for op, comp in comparators:
        ordering = compare_semver(candidate, comp)
        if op == ">=" and ordering < 0:
            return False
        if op == ">" and ordering <= 0:
            return False
        if op == "<=" and ordering > 0:
            return False
        if op == "<" and ordering >= 0:
            return False
        if op == "=" and ordering != 0:
            return False
    return True


# ---------------------------------------------------------------------------
# Workspace discovery
# ---------------------------------------------------------------------------


@dataclass
class RawDep:
    key: str
    name: str
    req: str | None
    path: str | None
    optional: bool
    kind: str
    target: str | None


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except OSError as exc:
        raise DiscoverError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise DiscoverError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DiscoverError(f"{path} is not a TOML document")
    return data


def _resolve_metadata(package: dict[str, Any], ws_package: dict[str, Any], key: str) -> Any:
    value = package.get(key)
    if isinstance(value, dict) and value.get("workspace"):
        return ws_package.get(key)
    return value


def _parse_dep_table(
    table: dict[str, Any],
    kind: str,
    target: str | None,
    ws_deps: dict[str, Any],
    manifest: Path,
) -> list[RawDep]:
    deps: list[RawDep] = []
    for key, value in table.items():
        if isinstance(value, str):
            deps.append(
                RawDep(key, key, value, None, False, kind, target)
            )
            continue
        if not isinstance(value, dict):
            raise DiscoverError(
                f"{manifest}: dependency {key!r} must be a string or a table"
            )
        if value.get("workspace"):
            base = ws_deps.get(key)
            if base is None:
                raise DiscoverError(
                    f"{manifest}: dependency {key!r} uses workspace = true but "
                    "[workspace.dependencies] has no matching entry"
                )
            if isinstance(base, str):
                base = {"version": base}
            if not isinstance(base, dict):
                raise DiscoverError(
                    f"{manifest}: [workspace.dependencies] entry {key!r} is invalid"
                )
            merged = dict(base)
            merged.update({k: v for k, v in value.items() if k != "workspace"})
            value = merged
        name = value.get("package", key)
        if not isinstance(name, str) or not name:
            raise DiscoverError(f"{manifest}: dependency {key!r} has an invalid package name")
        req = value.get("version")
        if req is not None and not isinstance(req, str):
            raise DiscoverError(f"{manifest}: dependency {key!r} has an invalid version")
        path = value.get("path")
        if path is not None and not isinstance(path, str):
            raise DiscoverError(f"{manifest}: dependency {key!r} has an invalid path")
        optional = value.get("optional", False)
        if not isinstance(optional, bool):
            raise DiscoverError(f"{manifest}: dependency {key!r} has an invalid optional flag")
        deps.append(RawDep(key, name, req, path, optional, kind, target))
    return deps


def discover_workspace(root: Path, include_external: bool = False) -> Workspace:
    root = root.resolve()
    manifest_path = root / "Cargo.toml"
    if not manifest_path.is_file():
        raise DiscoverError(f"workspace manifest not found: {manifest_path}")
    data = _load_toml(manifest_path)
    workspace = data.get("workspace")
    if not isinstance(workspace, dict):
        raise DiscoverError(f"{manifest_path} has no [workspace] table")
    ws_package = workspace.get("package")
    if not isinstance(ws_package, dict):
        raise DiscoverError(f"{manifest_path} has no [workspace.package] table")
    if not isinstance(ws_package.get("version"), str) or not ws_package["version"].strip():
        raise DiscoverError(f"{manifest_path}: [workspace.package] version must be a non-empty string")
    version = ws_package["version"].strip()

    ws_deps = workspace.get("dependencies", {}) or {}
    if not isinstance(ws_deps, dict):
        raise DiscoverError(f"{manifest_path}: [workspace.dependencies] must be a table")

    members_raw = workspace.get("members")
    if not isinstance(members_raw, list) or not members_raw:
        raise DiscoverError(f"{manifest_path}: [workspace] members must be a non-empty array")

    member_dirs: list[Path] = []
    for entry in members_raw:
        if not isinstance(entry, str):
            raise DiscoverError(f"{manifest_path}: [workspace] members entry is not a string: {entry!r}")
        if any(char in entry for char in "*?["):
            matches = sorted(Path(p) for p in glob.glob(str(root / entry), recursive=True))
            if not matches:
                raise DiscoverError(f"{manifest_path}: [workspace] member glob matched nothing: {entry}")
            member_dirs.extend(p.resolve() for p in matches)
        else:
            directory = (root / entry).resolve()
            if not directory.is_dir():
                raise DiscoverError(f"{manifest_path}: [workspace] member directory does not exist: {entry}")
            member_dirs.append(directory)

    seen: set[Path] = set()
    unique_dirs: list[Path] = []
    for directory in member_dirs:
        if directory not in seen:
            seen.add(directory)
            unique_dirs.append(directory)

    crates: list[Crate] = []
    by_dir: dict[str, Crate] = {}
    for index, directory in enumerate(unique_dirs):
        crate_manifest = directory / "Cargo.toml"
        if not crate_manifest.is_file():
            raise DiscoverError(f"workspace member has no Cargo.toml: {directory}")
        crate_data = _load_toml(crate_manifest)
        package = crate_data.get("package")
        if not isinstance(package, dict):
            raise DiscoverError(f"{crate_manifest} has no [package] table")
        name = package.get("name")
        if not isinstance(name, str) or not name:
            raise DiscoverError(f"{crate_manifest} has no package.name")

        raw_version = package.get("version")
        if isinstance(raw_version, dict) and raw_version.get("workspace"):
            crate_version = version
        elif isinstance(raw_version, str) and raw_version.strip():
            crate_version = raw_version.strip()
        else:
            raise DiscoverError(
                f"{crate_manifest}: package.version must be a string or version.workspace = true"
            )

        raw_publish = package.get("publish", True)
        if isinstance(raw_publish, dict) and raw_publish.get("workspace"):
            raw_publish = ws_package.get("publish", True)
        if isinstance(raw_publish, bool):
            publishable = raw_publish
        elif isinstance(raw_publish, list):
            publishable = len(raw_publish) > 0
        else:
            raise DiscoverError(
                f"{crate_manifest}: package.publish must be a boolean or an array"
            )

        try:
            relative_path = directory.relative_to(root).as_posix()
        except ValueError:
            relative_path = str(directory)

        crate = Crate(
            name=name,
            version=crate_version,
            directory=directory,
            manifest=crate_manifest,
            relative_path=relative_path,
            publishable=publishable,
            workspace_index=index,
            description=_resolve_metadata(package, ws_package, "description"),
            license=_resolve_metadata(package, ws_package, "license"),
            license_file=_resolve_metadata(package, ws_package, "license-file"),
            repository=_resolve_metadata(package, ws_package, "repository"),
            readme=_resolve_metadata(package, ws_package, "readme"),
        )
        crates.append(crate)
        by_dir[os.path.normcase(str(directory))] = crate

    by_name: dict[str, Crate] = {}
    for crate in crates:
        if crate.name in by_name:
            raise DiscoverError(f"duplicate package name {crate.name!r}")
        by_name[crate.name] = crate

    # Second pass: resolve path dependencies now that every member is known.
    for crate in crates:
        crate_data = _load_toml(crate.manifest)
        raw_deps: list[RawDep] = []
        for kind in ALL_DEP_KINDS:
            table = crate_data.get(kind)
            if isinstance(table, dict):
                raw_deps.extend(_parse_dep_table(table, kind, None, ws_deps, crate.manifest))
        target_table = crate_data.get("target")
        if isinstance(target_table, dict):
            for target_cfg, tables in target_table.items():
                if not isinstance(tables, dict):
                    continue
                for kind in ALL_DEP_KINDS:
                    table = tables.get(kind)
                    if isinstance(table, dict):
                        raw_deps.extend(
                            _parse_dep_table(table, kind, target_cfg, ws_deps, crate.manifest)
                        )
        for raw in raw_deps:
            if raw.path is None:
                continue
            path = Path(raw.path)
            if not path.is_absolute():
                path = crate.directory / path
            path = path.resolve()
            target = by_dir.get(os.path.normcase(str(path)))
            if target is None:
                if (path / "Cargo.toml").is_file():
                    raise DiscoverError(
                        f"{crate.name}: path dependency {raw.path!r} points at a crate "
                        f"outside the workspace ({path})"
                    )
                raise DiscoverError(
                    f"{crate.name}: path dependency {raw.path!r} has no Cargo.toml ({path})"
                )
            if target.name == crate.name:
                raise DiscoverError(
                    f"{crate.name}: self-dependency via path {raw.path!r}"
                )
            crate.deps.append(
                InternalDep(
                    name=target.name,
                    req=raw.req,
                    optional=raw.optional,
                    kind=raw.kind,
                    target=raw.target,
                )
            )

    publishable_crates = [crate for crate in crates if crate.publishable]
    skipped = [crate for crate in crates if not crate.publishable]
    if include_external:
        publish_set = publishable_crates
        external: list[Crate] = []
    else:
        publish_set = [
            crate for crate in publishable_crates if crate.name not in EXTERNALLY_PUBLISHED
        ]
        external = [
            crate for crate in publishable_crates if crate.name in EXTERNALLY_PUBLISHED
        ]

    return Workspace(
        root=root,
        version=version,
        crates=crates,
        by_name=by_name,
        publish_set=publish_set,
        skipped=skipped,
        external=external,
    )


# ---------------------------------------------------------------------------
# Topological sort
# ---------------------------------------------------------------------------


def compute_publish_order(ws: Workspace) -> tuple[list[str], list[tuple[str, str]]]:
    """Kahn's algorithm with workspace-member order as the tie-break."""
    names = [crate.name for crate in ws.publish_set]
    index = {crate.name: crate.workspace_index for crate in ws.publish_set}
    indegree = {name: 0 for name in names}
    dependents: dict[str, list[str]] = {name: [] for name in names}
    edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()

    for crate in ws.publish_set:
        for dep in crate.deps:
            if dep.kind not in PUBLISHED_DEP_KINDS:
                continue
            if dep.name not in indegree or dep.name == crate.name:
                continue
            edge = (dep.name, crate.name)
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            indegree[crate.name] += 1
            dependents[dep.name].append(crate.name)
            edges.append(edge)

    ready = [(index[name], name) for name in names if indegree[name] == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        _, name = heapq.heappop(ready)
        order.append(name)
        for dependent in sorted(set(dependents[name]), key=lambda n: index[n]):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, (index[dependent], dependent))

    if len(order) != len(names):
        remaining = sorted(set(names) - set(order))
        raise TopoError(
            "dependency cycle among: " + ", ".join(remaining)
        )

    position = {name: i for i, name in enumerate(order)}
    for before, after in edges:
        if position[before] >= position[after]:
            raise TopoError(
                f"topological order invalid: {before} must precede {after}"
            )
    if set(order) != set(names):
        raise TopoError("topological order does not cover the publish set")
    return order, edges


# ---------------------------------------------------------------------------
# Validation / planning
# ---------------------------------------------------------------------------


def build_plan(ws: Workspace) -> Plan:
    validation = Validation()
    publish_names = ws.publish_names

    # 1. Every workspace member is at the workspace version.
    mismatched = [crate for crate in ws.crates if crate.version != ws.version]
    if mismatched:
        for crate in mismatched:
            validation.errors.append(
                f"{crate.name} is at version {crate.version}, but the workspace "
                f"version is {ws.version}"
            )
        validation.checks.append(
            (False, f"all {len(ws.crates)} workspace members are at version {ws.version}")
        )
    else:
        validation.checks.append(
            (True, f"all {len(ws.crates)} workspace members are at version {ws.version}")
        )

    # 2. Every internal path dependency carries a matching version requirement.
    bad_requirements: list[str] = []
    internal_dep_count = 0
    for crate in ws.publish_set:
        for dep in crate.deps:
            target = ws.by_name.get(dep.name)
            if target is None:
                continue
            if dep.kind in PUBLISHED_DEP_KINDS:
                internal_dep_count += 1
                if dep.req is None:
                    bad_requirements.append(
                        f"{crate.name} -> {dep.name}: published path dependency has no version requirement"
                    )
                else:
                    try:
                        matches = requirement_satisfies(dep.req, target.version)
                    except SemVerError as exc:
                        bad_requirements.append(
                            f"{crate.name} -> {dep.name}: {exc}"
                        )
                    else:
                        if not matches:
                            bad_requirements.append(
                                f"{crate.name} -> {dep.name}: requirement {dep.req!r} "
                                f"does not match {target.version}"
                            )
            elif dep.req is None:
                validation.warnings.append(
                    f"{crate.name} -> {dep.name}: dev-dependency has no version "
                    "requirement (harmless; dev-dependencies are not published)"
                )
    if bad_requirements:
        validation.errors.extend(bad_requirements)
        validation.checks.append(
            (False, "every internal path dependency carries a matching version requirement")
        )
    else:
        validation.checks.append(
            (
                True,
                f"all {internal_dep_count} internal path dependencies carry a version "
                f"requirement matching {ws.version}",
            )
        )

    # 3. No unpublished internal dependency remains.
    unpublished: list[str] = []
    for crate in ws.publish_set:
        for dep in crate.deps:
            if dep.kind not in PUBLISHED_DEP_KINDS:
                continue
            target = ws.by_name.get(dep.name)
            if target is None:
                continue
            if target.name in publish_names or target.name in EXTERNALLY_PUBLISHED:
                continue
            if not target.publishable:
                unpublished.append(
                    f"{crate.name} depends on {target.name}, which is publish = false "
                    "and cannot be satisfied from crates.io"
                )
            else:
                unpublished.append(
                    f"{crate.name} depends on {target.name}, which is neither in the "
                    "publish set nor an external prerequisite"
                )
    if unpublished:
        validation.errors.extend(unpublished)
        validation.checks.append((False, "no unpublished internal dependency remains"))
    else:
        validation.checks.append((True, "no unpublished internal dependency remains"))

    # 4. Externally published prerequisites are real, publishable members.
    external_problems: list[str] = []
    for name in sorted(EXTERNALLY_PUBLISHED):
        crate = ws.by_name.get(name)
        if crate is None:
            external_problems.append(
                f"EXTERNALLY_PUBLISHED names {name!r}, but it is not a workspace member"
            )
        elif not crate.publishable:
            external_problems.append(
                f"EXTERNALLY_PUBLISHED names {name!r}, but it is publish = false"
            )
    if external_problems:
        validation.errors.extend(external_problems)
        validation.checks.append(
            (False, "externally published prerequisites are publishable workspace members")
        )
    elif EXTERNALLY_PUBLISHED:
        validation.checks.append(
            (
                True,
                "externally published prerequisites are publishable workspace members ("
                + ", ".join(sorted(EXTERNALLY_PUBLISHED))
                + ")",
            )
        )

    # 5. Package metadata that cargo publish requires.
    metadata_problems: list[str] = []
    for crate in ws.publish_set:
        if not crate.description:
            metadata_problems.append(
                f"{crate.name}: package.description is missing (cargo publish requires it)"
            )
        if not crate.license and not crate.license_file:
            metadata_problems.append(
                f"{crate.name}: neither package.license nor package.license-file is set "
                "(cargo publish requires one)"
            )
        if not crate.repository:
            validation.warnings.append(f"{crate.name}: package.repository is not set")
        if crate.readme:
            readme_path = (crate.directory / crate.readme).resolve()
            if not readme_path.is_file():
                validation.warnings.append(
                    f"{crate.name}: package.readme points at {crate.readme!r}, which does not exist"
                )
    if metadata_problems:
        validation.errors.extend(metadata_problems)
        validation.checks.append(
            (False, "package metadata is publishable (description and license present)")
        )
    else:
        validation.checks.append(
            (
                True,
                f"package metadata is publishable (description and license present on "
                f"all {len(ws.publish_set)} crates)",
            )
        )

    # 6. Topological order.
    try:
        order, edges = compute_publish_order(ws)
    except TopoError as exc:
        validation.errors.append(str(exc))
        validation.checks.append((False, "publish order is a valid topological sort"))
        order, edges = [], []
    else:
        validation.checks.append(
            (
                True,
                f"publish order is a valid topological sort ({len(order)} crates, "
                f"{len(edges)} internal edges, 0 cycles)",
            )
        )

    return Plan(order=order, edges=edges, validation=validation)


# ---------------------------------------------------------------------------
# Registry client and rate limits
# ---------------------------------------------------------------------------


@dataclass
class HttpResult:
    status: int
    headers: dict[str, str]
    body: str


class RegistryClient:
    def __init__(self, api_base: str, timeout: float, user_agent: str = USER_AGENT):
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.user_agent = user_agent

    def get(self, path: str) -> HttpResult:
        url = self.api_base + path
        request = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return HttpResult(
                    status=response.status,
                    headers={key.lower(): value for key, value in response.headers.items()},
                    body=response.read().decode("utf-8", "replace"),
                )
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:  # pragma: no cover - defensive
                body = ""
            headers = (
                {key.lower(): value for key, value in exc.headers.items()}
                if exc.headers is not None
                else {}
            )
            return HttpResult(status=exc.code, headers=headers, body=body)
        except urllib.error.URLError as exc:
            raise PublishError(f"network error contacting {url}: {exc.reason}") from exc
        except OSError as exc:
            raise PublishError(f"network error contacting {url}: {exc}") from exc

    def get_with_rate_limit(
        self,
        path: str,
        args: argparse.Namespace,
        log: Any,
    ) -> HttpResult:
        attempt = 0
        while True:
            result = self.get(path)
            if result.status != 429:
                return result
            wait, source = parse_retry_after(result.headers, result.body)
            if args.rate_limit == "abort":
                raise PublishError(
                    f"crates.io rate limited {path} (HTTP 429); {source}; "
                    "aborting (--rate-limit=abort)"
                )
            if attempt + 1 >= args.max_rate_limit_attempts:
                raise PublishError(
                    f"crates.io rate limited {path} (HTTP 429) "
                    f"{args.max_rate_limit_attempts} time(s); aborting"
                )
            if wait is None:
                wait = min(5.0 * (2**attempt), 60.0)
                source = "exponential backoff (no retry-after information)"
            if wait > args.max_rate_limit_wait:
                raise PublishError(
                    f"crates.io asked to retry {path} after {wait:.0f}s ({source}), "
                    f"which exceeds --max-rate-limit-wait={args.max_rate_limit_wait:.0f}s; "
                    "aborting"
                )
            log(
                f"rate limited (429) on {path}; waiting {wait:.0f}s ({source}); "
                f"attempt {attempt + 1}/{args.max_rate_limit_attempts}"
            )
            time.sleep(wait)
            attempt += 1


def _seconds_until(text: str) -> float | None:
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00").replace(" ", "T", 1))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return max(0.0, (moment - datetime.now(timezone.utc)).total_seconds())


def parse_retry_after(
    headers: dict[str, str], body: str
) -> tuple[float | None, str]:
    """Extract a retry delay from HTTP headers or a response body.

    Understands ``Retry-After`` as seconds or an HTTP date, and bodies that
    mention ``try again after <timestamp>`` or ``retry after N seconds``.
    """
    lowered = {key.lower(): value for key, value in headers.items()}
    for key in ("retry-after", "x-ratelimit-reset"):
        value = lowered.get(key)
        if not value:
            continue
        value = value.strip()
        if value.isdigit():
            return float(value), f"Retry-After header ({value}s)"
        try:
            moment = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            continue
        if moment is None:
            continue
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        seconds = (moment - datetime.now(timezone.utc)).total_seconds()
        if seconds >= 0:
            return seconds, f"Retry-After header (HTTP date {value})"

    if body:
        timestamp_re = (
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?"
        )
        match = re.search(
            r"try again after\s+(" + timestamp_re + r")", body, re.IGNORECASE
        )
        if match:
            seconds = _seconds_until(match.group(1))
            if seconds is not None:
                return seconds, f"response body timestamp ({match.group(1)})"
        match = re.search(r"retry after\s+([0-9]+)\s*seconds?", body, re.IGNORECASE)
        if match:
            return float(match.group(1)), "response body (retry after N seconds)"
        match = re.search("(" + timestamp_re + ")", body)
        if match:
            seconds = _seconds_until(match.group(1))
            if seconds is not None:
                return seconds, f"response body timestamp ({match.group(1)})"
    return None, "no retry-after information"


def looks_like_rate_limit(text: str) -> bool:
    return re.search(
        r"\b429\b|too many requests|rate limit|try again after", text, re.IGNORECASE
    ) is not None


def looks_like_already_uploaded(text: str) -> bool:
    return re.search(
        r"already (?:been )?(?:uploaded|published)|previously uploaded",
        text,
        re.IGNORECASE,
    ) is not None


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _log(message: str = "") -> None:
    print(message, flush=True)


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line else line for line in text.splitlines())


def print_plan(ws: Workspace, plan: Plan, args: argparse.Namespace) -> None:
    mode = (
        "dry-run (no registry contact, nothing is published)"
        if args.dry_run
        else "execute (cargo publish -p <crate> --no-verify, in order)"
    )
    _log("three-rs crates.io publish planner")
    _log(RULE)
    _log(f"mode:              {mode}")
    _log(f"workspace:         {ws.root}")
    _log(f"workspace version: {ws.version} (read from [workspace.package] version)")
    _log(f"registry:          {args.registry}")
    _log()
    _log(f"Workspace members: {len(ws.crates)}")
    _log(
        f"  {'publish set (' + str(len(ws.publish_set)) + '):':<30}"
        + ", ".join(crate.name for crate in ws.publish_set)
    )
    _log(
        f"  {'publish = false, skipped (' + str(len(ws.skipped)) + '):':<30}"
        + (", ".join(crate.name for crate in ws.skipped) or "(none)")
    )
    _log(
        f"  {'external prerequisites (' + str(len(ws.external)) + '):':<30}"
        + (", ".join(crate.name for crate in ws.external) or "(none)")
    )
    if ws.external:
        _log("    (published out-of-band; verified against crates.io before dependents)")
    _log()
    _log("Validation")
    for passed, text in plan.validation.checks:
        _log(f"  [{'PASS' if passed else 'FAIL'}] {text}")
    for error in plan.validation.errors:
        _log(f"  [ERROR] {error}")
    for warning in plan.validation.warnings:
        _log(f"  [WARN] {warning}")
    for note in plan.validation.notes:
        _log(f"  [NOTE] {note}")
    _log()

    if plan.order:
        _log("Resolved publish order (topological; ties broken by workspace member order)")
        width = max(len(crate.name) for crate in ws.publish_set)
        for position, name in enumerate(plan.order, start=1):
            crate = ws.by_name[name]
            _log(
                f"  {position:>2}. {crate.name:<{width}}  {crate.version}  "
                f"{crate.relative_path}"
            )
        _log()
        _log("Per-crate plan")
        total = len(plan.order)
        for position, name in enumerate(plan.order, start=1):
            crate = ws.by_name[name]
            _log(f"  [{position:>2}/{total}] {crate.name} {crate.version}")
            _log(f"    path: {crate.relative_path}")
            deps = [dep for dep in crate.deps if dep.kind in PUBLISHED_DEP_KINDS]
            if deps:
                for dep in deps:
                    _log(f"    internal dependency: {dep.label()}")
            else:
                _log("    internal dependencies: (none)")
            command = f"cargo publish -p {crate.name} --no-verify"
            if args.allow_dirty:
                command += " --allow-dirty"
            _log(f"    command: {command}")
        _log()

    if args.dry_run:
        _log("Idempotency: dry-run does not contact the registry. --execute queries")
        _log("https://crates.io/api/v1/crates/<name>/<version> and skips crates already")
        _log(
            f"published at {ws.version}; yanked versions abort instead of being "
            "re-uploaded."
        )
        _log()


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------


def _is_published(
    client: RegistryClient, crate: Crate, args: argparse.Namespace, log: Any
) -> bool:
    result = client.get_with_rate_limit(
        f"/crates/{crate.name}/{crate.version}", args, log
    )
    if result.status == 200:
        try:
            data = json.loads(result.body)
        except json.JSONDecodeError:
            data = {}
        version = data.get("version") or {}
        if bool(version.get("yanked", False)):
            raise PublishError(
                f"{crate.name} {crate.version} exists on crates.io but is YANKED; "
                "crates.io does not allow re-uploading a yanked version. Bump the "
                "version instead."
            )
        return True
    if result.status == 404:
        return False
    raise PublishError(
        f"cannot check whether {crate.name} {crate.version} is already published: "
        f"HTTP {result.status}: {result.body[:300]}"
    )


def _verify_published(
    client: RegistryClient, crate: Crate, args: argparse.Namespace, log: Any
) -> None:
    try:
        result = client.get_with_rate_limit(
            f"/crates/{crate.name}/{crate.version}", args, log
        )
    except PublishError as exc:
        log(
            f"  WARNING: could not verify {crate.name} {crate.version} on "
            f"crates.io ({exc}); the upload may still have succeeded"
        )
        return
    if result.status == 200:
        log(f"  verified on crates.io: {crate.name} {crate.version}")
    else:
        log(
            f"  WARNING: crates.io returned HTTP {result.status} for "
            f"{crate.name} {crate.version} after a successful upload; the index "
            "may still be propagating"
        )


def _publish_crate(
    client: RegistryClient,
    ws: Workspace,
    crate: Crate,
    position: int,
    total: int,
    args: argparse.Namespace,
    log: Any,
) -> str:
    if _is_published(client, crate, args, log):
        log(
            f"[{position}/{total}] {crate.name} {crate.version} is already published "
            "on crates.io; skipping"
        )
        return "skipped"

    command = ["cargo", "publish", "-p", crate.name, "--no-verify"]
    if args.allow_dirty:
        command.append("--allow-dirty")
    log(
        f"[{position}/{total}] publishing {crate.name} {crate.version} "
        f"({crate.relative_path})"
    )
    log(f"  $ {' '.join(command)}")
    started = time.monotonic()
    attempts = 0
    while True:
        completed = subprocess.run(
            command,
            cwd=str(ws.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        output = ((completed.stdout or "") + (completed.stderr or "")).strip()
        if completed.returncode == 0:
            elapsed = time.monotonic() - started
            log(f"  cargo publish exited 0 in {elapsed:.1f}s")
            if output:
                log(_indent(output, "  "))
            _verify_published(client, crate, args, log)
            return "published"
        if looks_like_rate_limit(output):
            attempts += 1
            if args.rate_limit == "abort":
                raise PublishError(
                    f"cargo publish for {crate.name} was rate limited (HTTP 429); "
                    "aborting (--rate-limit=abort)\n" + _indent(output, "  ")
                )
            if attempts > args.max_rate_limit_attempts:
                raise PublishError(
                    f"cargo publish for {crate.name} was rate limited {attempts} "
                    f"time(s); aborting\n" + _indent(output, "  ")
                )
            wait, source = parse_retry_after({}, output)
            if wait is None:
                wait = min(5.0 * (2 ** (attempts - 1)), 60.0)
                source = "exponential backoff (no retry-after in cargo output)"
            if wait > args.max_rate_limit_wait:
                raise PublishError(
                    f"cargo publish for {crate.name} was asked to retry after "
                    f"{wait:.0f}s ({source}), which exceeds "
                    f"--max-rate-limit-wait={args.max_rate_limit_wait:.0f}s; aborting"
                )
            log(
                f"  crates.io rate limited the upload (429); waiting {wait:.0f}s "
                f"({source}); attempt {attempts}/{args.max_rate_limit_attempts}"
            )
            time.sleep(wait)
            continue
        if looks_like_already_uploaded(output):
            log("  crates.io reports the version is already uploaded; treating as published")
            return "skipped"
        raise PublishError(
            f"cargo publish failed for {crate.name} {crate.version} "
            f"(exit {completed.returncode})\n" + _indent(output, "  ")
        )


def _verify_external_prerequisites(
    client: RegistryClient, ws: Workspace, args: argparse.Namespace, log: Any
) -> None:
    for crate in ws.external:
        requirements = sorted(
            {
                dep.req
                for dependent in ws.publish_set
                for dep in dependent.deps
                if dep.name == crate.name
                and dep.kind in PUBLISHED_DEP_KINDS
                and dep.req
            }
        )
        if not requirements:
            log(
                f"external prerequisite {crate.name} {crate.version} is not depended "
                "on by the publish set; nothing to verify"
            )
            continue
        exact = client.get_with_rate_limit(
            f"/crates/{crate.name}/{crate.version}", args, log
        )
        if exact.status == 200:
            try:
                data = json.loads(exact.body)
            except json.JSONDecodeError:
                data = {}
            version = data.get("version") or {}
            if bool(version.get("yanked", False)):
                raise PublishError(
                    f"{crate.name} {crate.version} is yanked on crates.io; a yanked "
                    "version cannot satisfy a dependency"
                )
            for requirement in requirements:
                if not requirement_satisfies(requirement, crate.version):
                    raise PublishError(
                        f"{crate.name} {crate.version} does not satisfy {requirement!r}"
                    )
            log(
                f"external prerequisite {crate.name} {crate.version} satisfies "
                + ", ".join(requirements)
            )
            continue
        if exact.status != 404:
            raise PublishError(
                f"cannot verify external prerequisite {crate.name}: HTTP {exact.status}"
            )
        info = client.get_with_rate_limit(f"/crates/{crate.name}", args, log)
        if info.status != 200:
            raise PublishError(
                f"cannot verify external prerequisite {crate.name}: HTTP {info.status}"
            )
        try:
            data = json.loads(info.body)
        except json.JSONDecodeError:
            data = {}
        crate_info = data.get("crate") or {}
        candidates = [
            crate_info.get("max_version"),
            crate_info.get("max_stable_version"),
        ]
        for requirement in requirements:
            if not any(
                candidate and requirement_satisfies(requirement, candidate)
                for candidate in candidates
            ):
                raise PublishError(
                    f"{crate.name} is an external prerequisite but crates.io has "
                    f"{candidates[0]!r}, which does not satisfy {requirement!r}; "
                    f"publish {crate.name} first (or pass --include-external)"
                )
        log(
            f"external prerequisite {crate.name}: crates.io max_version="
            f"{candidates[0]} satisfies " + ", ".join(requirements)
        )


def run_execute(ws: Workspace, plan: Plan, args: argparse.Namespace) -> int:
    cargo = shutil.which("cargo")
    if cargo is None:
        print("error: cargo was not found on PATH; cannot publish", file=sys.stderr)
        return EXIT_PUBLISH_FAILED
    _log(f"cargo: {cargo}")
    client = RegistryClient(
        api_base=args.registry.rstrip("/") + "/api/v1", timeout=args.timeout
    )
    try:
        if ws.external:
            _verify_external_prerequisites(client, ws, args, _log)
        published = 0
        skipped = 0
        total = len(plan.order)
        for position, name in enumerate(plan.order, start=1):
            crate = ws.by_name[name]
            outcome = _publish_crate(
                client, ws, crate, position, total, args, _log
            )
            if outcome == "published":
                published += 1
            else:
                skipped += 1
        _log(f"done: {published} published, {skipped} skipped, 0 failed")
        return EXIT_OK
    except (PublishError, SemVerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PUBLISH_FAILED


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _test_workspace(spec: dict[str, list[str]]) -> Workspace:
    crates: list[Crate] = []
    for index, (name, dependencies) in enumerate(spec.items()):
        crates.append(
            Crate(
                name=name,
                version="0.0.0",
                directory=Path("/tmp") / name,
                manifest=Path("/tmp") / name / "Cargo.toml",
                relative_path=name,
                publishable=True,
                workspace_index=index,
                description="test",
                license="MIT",
                license_file=None,
                repository="https://example.com",
                readme=None,
                deps=[
                    InternalDep(dep, "0.0.0", False, "dependencies", None)
                    for dep in dependencies
                ],
            )
        )
    return Workspace(
        root=Path("/tmp"),
        version="0.0.0",
        crates=crates,
        by_name={crate.name: crate for crate in crates},
        publish_set=crates,
        skipped=[],
        external=[],
    )


def _validation_workspace(spec: dict[str, dict[str, Any]]) -> Workspace:
    """Build a synthetic workspace for validation tests.

    ``spec`` maps a crate name to ``{"deps": [(name, req)], "version": str,
    "publishable": bool}``.  The externally published member is added
    automatically so the EXTERNALLY_PUBLISHED invariant can be checked.
    """
    if "three-cuda" not in spec:
        spec = {**spec, "three-cuda": {}}
    crates: list[Crate] = []
    for index, (name, info) in enumerate(spec.items()):
        crates.append(
            Crate(
                name=name,
                version=info.get("version", "0.0.0"),
                directory=Path("/tmp") / name,
                manifest=Path("/tmp") / name / "Cargo.toml",
                relative_path=name,
                publishable=info.get("publishable", True),
                workspace_index=index,
                description="test",
                license="MIT",
                license_file=None,
                repository="https://example.com",
                readme=None,
                deps=[
                    InternalDep(dep, req, False, "dependencies", None)
                    for dep, req in info.get("deps", [])
                ],
            )
        )
    return Workspace(
        root=Path("/tmp"),
        version="0.0.0",
        crates=crates,
        by_name={crate.name: crate for crate in crates},
        publish_set=[
            crate
            for crate in crates
            if crate.publishable and crate.name not in EXTERNALLY_PUBLISHED
        ],
        skipped=[crate for crate in crates if not crate.publishable],
        external=[
            crate
            for crate in crates
            if crate.publishable and crate.name in EXTERNALLY_PUBLISHED
        ],
    )


def run_self_test() -> int:
    failures = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal failures
        if condition:
            print(f"PASS {name}")
        else:
            failures += 1
            print(f"FAIL {name} {detail}")

    requirement_cases = [
        ("0.6.0", "0.6.0", True),
        ("0.6.0", "0.6.1", True),
        ("0.6.0", "0.7.0", False),
        ("0.6.0", "0.5.9", False),
        ("^0.6.0", "0.6.9", True),
        ("^0.6.0", "0.7.0", False),
        ("^0.0.3", "0.0.4", False),
        ("~0.6.0", "0.6.9", True),
        ("~0.6.0", "0.7.0", False),
        ("=0.6.0", "0.6.1", False),
        (">=0.5.0, <0.7.0", "0.6.0", True),
        (">=0.5.0 <0.7.0", "0.6.0", True),
        ("*", "0.6.0", True),
        ("1.*", "1.9.9", True),
        ("1.*", "2.0.0", False),
        ("1.2.*", "1.2.7", True),
        ("1.2.*", "1.3.0", False),
        (">=1.2", "1.2.0", True),
        (">1.2", "1.2.9", False),
        (">1.2", "1.3.0", True),
        # npm semantics: <=1.2 := <1.3.0 and >1.2 := >=1.3.0.
        ("<=1.2", "1.2.9", True),
        ("<=1.2", "1.3.0", False),
        ("<=1.2", "1.2.0", True),
        ("1.2.3 - 2.3.4", "2.0.0", True),
        ("1.2.3 - 2.3.4", "2.4.0", False),
        ("^1.2.3-alpha", "1.2.3-alpha.1", True),
        ("^1.2.3", "1.2.3-alpha", False),
    ]
    for requirement, version, expected in requirement_cases:
        try:
            actual = requirement_satisfies(requirement, version)
        except SemVerError as exc:
            actual = f"error: {exc}"
        check(
            f"requirement_satisfies({requirement!r}, {version!r}) == {expected}",
            actual == expected,
            f"(got {actual!r})",
        )

    retry_cases = [
        ({"Retry-After": "120"}, "", 120.0),
        ({"retry-after": "0"}, "", 0.0),
        ({}, '{"errors":[{"detail":"try again after 2030-01-01T00:00:00Z"}]}', "timestamp"),
        ({}, "retry after 30 seconds", 30.0),
        ({}, "no information", None),
    ]
    for headers, body, expected in retry_cases:
        seconds, source = parse_retry_after(headers, body)
        if expected == "timestamp":
            check(
                f"parse_retry_after({headers!r}, {body!r}) parses a timestamp",
                seconds is not None and seconds > 0,
                f"(got {seconds!r}, {source})",
            )
        else:
            check(
                f"parse_retry_after({headers!r}, {body!r}) == {expected}",
                seconds == expected,
                f"(got {seconds!r}, {source})",
            )

    diamond = _test_workspace({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]})
    order, edges = compute_publish_order(diamond)
    check("topo sort diamond", order == ["a", "b", "c", "d"], f"(got {order})")
    check("topo sort diamond edges", len(edges) == 4, f"(got {edges})")

    cycle = _test_workspace({"a": ["b"], "b": ["a"]})
    try:
        compute_publish_order(cycle)
        check("topo sort cycle", False, "(no error raised)")
    except TopoError:
        check("topo sort cycle", True)

    # Validation paths.
    valid = build_plan(
        _validation_workspace({"a": {}, "b": {"deps": [("a", "0.0.0")]}})
    )
    check("validation accepts a valid plan", valid.validation.ok, str(valid.validation.errors))
    check(
        "validation order",
        valid.order == ["a", "b"],
        f"(got {valid.order})",
    )

    mismatched = build_plan(
        _validation_workspace(
            {"a": {}, "b": {"deps": [("a", "0.0.0")], "version": "0.1.0"}}
        )
    )
    check(
        "validation rejects a version mismatch",
        not mismatched.validation.ok
        and any("workspace version" in e for e in mismatched.validation.errors),
        str(mismatched.validation.errors),
    )

    missing_req = build_plan(
        _validation_workspace({"a": {}, "b": {"deps": [("a", None)]}})
    )
    check(
        "validation rejects a missing version requirement",
        not missing_req.validation.ok
        and any("no version requirement" in e for e in missing_req.validation.errors),
        str(missing_req.validation.errors),
    )

    wrong_req = build_plan(
        _validation_workspace({"a": {}, "b": {"deps": [("a", "0.1.0")]}})
    )
    check(
        "validation rejects a non-matching version requirement",
        not wrong_req.validation.ok
        and any("does not match" in e for e in wrong_req.validation.errors),
        str(wrong_req.validation.errors),
    )

    unpublished = build_plan(
        _validation_workspace(
            {"a": {"publishable": False}, "b": {"deps": [("a", "0.0.0")]}}
        )
    )
    check(
        "validation rejects a publish = false dependency",
        not unpublished.validation.ok
        and any("publish = false" in e for e in unpublished.validation.errors),
        str(unpublished.validation.errors),
    )

    print()
    if failures:
        print(f"self-test: {failures} failure(s)")
        return EXIT_INVALID
    print("self-test: all checks passed")
    return EXIT_OK


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="publish_crates.py",
        description="Ordered, verified crates.io publishing for the three-rs workspace.",
        epilog=(
            "exit codes: 0 valid/success, 1 invalid plan or publish failure, "
            "2 usage error"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print the plan; never contacts the registry",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="publish the crates in topological order",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="required with --execute; confirms the publish",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="workspace root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--registry",
        default=DEFAULT_REGISTRY,
        help="crates.io registry root (default: %(default)s)",
    )
    parser.add_argument(
        "--include-external",
        action="store_true",
        help="publish externally-managed members (three-cuda) in the same run",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="pass --allow-dirty to cargo publish",
    )
    parser.add_argument(
        "--rate-limit",
        choices=("wait", "abort"),
        default="wait",
        help="HTTP 429 policy (default: %(default)s)",
    )
    parser.add_argument(
        "--max-rate-limit-wait",
        type=float,
        default=300.0,
        help="abort if the server asks to wait longer than this many seconds "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-rate-limit-attempts",
        type=int,
        default=5,
        help="maximum 429 retries per request (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the internal unit tests and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.dry_run == args.execute:
        parser.error("exactly one of --dry-run or --execute is required")
    if args.execute and not args.yes:
        parser.error(
            "--execute requires --yes; the script will not publish without "
            "explicit confirmation"
        )
    if args.max_rate_limit_attempts < 1:
        parser.error("--max-rate-limit-attempts must be at least 1")
    if args.max_rate_limit_wait <= 0:
        parser.error("--max-rate-limit-wait must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    root = args.workspace or Path(__file__).resolve().parents[1]
    try:
        ws = discover_workspace(root, include_external=args.include_external)
    except DiscoverError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID

    plan = build_plan(ws)
    print_plan(ws, plan, args)

    if not plan.validation.ok:
        print(
            f"Result: INVALID - {len(plan.validation.errors)} error(s), "
            f"{len(plan.validation.warnings)} warning(s).",
            file=sys.stderr,
        )
        return EXIT_INVALID

    if args.dry_run:
        print(
            f"Result: VALID - {len(plan.order)} crates would be published in the "
            "order above (registry not contacted)."
        )
        return EXIT_OK

    return run_execute(ws, plan, args)


if __name__ == "__main__":
    raise SystemExit(main())
