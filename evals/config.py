# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""The cluster's settings the runner needs: each role's model, context and node, from
cluster.properties (the installed copy, ~/ai-env/cluster/cluster.properties) and roles.toml."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROPERTIES = Path.home() / "ai-env" / "cluster" / "cluster.properties"
ROLES_FILE = Path(__file__).resolve().parent.parent / "roles.toml"
_REF = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")


def read_properties(path: Path) -> dict[str, str]:
    """A Java properties file's keys and values: comments and blank lines skipped, ${key} and
    ${key:default} references resolved (as Spring does for cluster.properties)."""
    raw: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line[0] in "#!":
            continue
        key, sep, value = line.partition("=")
        if sep:
            raw[key.strip()] = value.strip()

    def resolve(value: str, depth: int = 0) -> str:
        if depth > 10:
            return value
        return _REF.sub(
            lambda m: resolve(raw.get(m.group(1), m.group(2) or ""), depth + 1), value
        )

    return {key: resolve(value) for key, value in raw.items()}


@dataclass(frozen=True)
class Role:
    """Where and how a role's model is called."""

    name: str
    model: str
    num_ctx: int
    url: str  # the node's chat endpoint: the router's pass-through, else the node itself
    think: bool
    num_predict: int


def roles(properties: dict[str, str], roles_file: Path = ROLES_FILE) -> dict[str, Role]:
    """Each role in roles.toml, with its model and context from cluster.properties. Calls go
    through the router's pass-through (cluster.ollama.<node>.gateway-url, background priority) when
    it has one, so a run never delays a chat; else straight to the node."""
    spec = tomllib.loads(roles_file.read_text())
    out: dict[str, Role] = {}
    for name, entry in spec.items():
        node = entry["node"]
        base = properties.get(f"cluster.ollama.{node}.gateway-url") or properties.get(
            f"cluster.ollama.{node}.url", ""
        )
        if not base:
            raise ValueError(f"role {name}: no URL for node {node} in cluster.properties")
        model = properties.get(f"cluster.model.{entry['model']}", "")
        if not model:
            raise ValueError(f"role {name}: no cluster.model.{entry['model']}")
        out[name] = Role(
            name=name,
            model=model,
            num_ctx=int(properties.get(f"cluster.num-ctx.{entry['model']}", "0") or 0),
            url=base.rstrip("/") + "/api/chat",
            think=bool(entry.get("think", False)),
            num_predict=int(entry.get("num_predict", 12000)),
        )
    return out


def properties_path() -> Path:
    """cluster.properties: $CLUSTER_CONFIG, else the installed copy."""
    return Path(os.environ.get("CLUSTER_CONFIG", DEFAULT_PROPERTIES))
