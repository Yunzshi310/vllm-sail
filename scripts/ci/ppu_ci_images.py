#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate and export the single-source PPU CI runtime image configuration."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("ppu_ci_images.json")
_REPO_SEGMENT_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?$")
_HOST_PORT_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::[0-9]{1,5})?$")
_TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _validate_repo(repo: str) -> None:
    if not repo or ".." in repo or "//" in repo or "@" in repo:
        raise ValueError(f"Invalid image repository: {repo!r}")
    parts = repo.split("/")
    if len(parts) < 2 or not _HOST_PORT_RE.fullmatch(parts[0]):
        raise ValueError(f"Invalid image registry host: {repo!r}")
    if any(not _REPO_SEGMENT_RE.fullmatch(seg) for seg in parts[1:]):
        raise ValueError(f"Invalid image repository path: {repo!r}")


def validate_runtime_image(value: object) -> str:
    """Validate a tagged or digest-pinned container image reference."""
    if not isinstance(value, str) or not value:
        raise ValueError("runtime_image must be a non-empty string")
    if any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ValueError("runtime_image must not contain whitespace or control chars")
    if "@" in value:
        repo, digest = value.split("@", 1)
        _validate_repo(repo)
        if not _DIGEST_RE.fullmatch(digest):
            raise ValueError(f"Invalid image digest in runtime_image: {value!r}")
        return value
    last_segment = value.rsplit("/", 1)[-1]
    if ":" not in last_segment:
        raise ValueError(
            f"runtime_image must include an explicit tag or digest: {value!r}"
        )
    repo, tag = value.rsplit(":", 1)
    _validate_repo(repo)
    if not _TAG_RE.fullmatch(tag):
        raise ValueError(f"Invalid image tag in runtime_image: {value!r}")
    return value


def load_ci_images(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, object]:
    """Load and validate ``ppu_ci_images.json``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"schema", "runtime_image"}:
        raise ValueError(
            "ppu_ci_images.json must contain exact keys: schema, runtime_image"
        )
    if raw["schema"] != 1 or isinstance(raw["schema"], bool):
        raise ValueError("ppu_ci_images.json schema must be integer 1")
    runtime_image = validate_runtime_image(raw["runtime_image"])
    return {"schema": 1, "runtime_image": runtime_image}


def _append_kv(target: Path, key: str, value: str) -> None:
    if "\n" in value or "\r" in value or "\0" in value:
        raise ValueError(f"Refusing multiline value for {key}")
    with target.open("a", encoding="utf-8") as handle:
        handle.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for GitHub Actions and local validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to ppu_ci_images.json",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Append runtime_image=<ref> to a GITHUB_OUTPUT file",
    )
    parser.add_argument(
        "--github-env",
        type=Path,
        default=None,
        help="Append PPU_CI_RUNTIME_IMAGE=<ref> to a GITHUB_ENV file",
    )
    parser.add_argument(
        "--print-runtime-image",
        action="store_true",
        help="Print validated runtime_image to stdout",
    )
    args = parser.parse_args(argv)

    config = load_ci_images(args.config)
    runtime_image = str(config["runtime_image"])
    if args.github_output is not None:
        _append_kv(args.github_output, "runtime_image", runtime_image)
    if args.github_env is not None:
        _append_kv(args.github_env, "PPU_CI_RUNTIME_IMAGE", runtime_image)
    if args.print_runtime_image:
        print(runtime_image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
