"""Read external environment configuration without loading model dependencies."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

def parse_env_file(path: Path, *, service_name: str) -> dict[str, str]:
    path = Path(path)
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise RuntimeError(
                f"Invalid {service_name} env line {line_number} in {path}: expected KEY=VALUE."
            )
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise RuntimeError(
                f"Invalid {service_name} env line {line_number} in {path}: empty key."
            )
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values

def load_external_env(
    *,
    prefix: str,
    service_name: str,
    default_env_path: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    process_env = dict(os.environ if environ is None else environ)
    env_file: Path | None = None
    explicit = process_env.get(f"{prefix}_ENV_FILE")
    if explicit:
        env_file = Path(explicit).expanduser()
        if not env_file.exists():
            example = f"examples/integrations/{prefix.lower()}.env.example"
            raise RuntimeError(
                f"{prefix}_ENV_FILE points to {env_file}, but that file does "
                f"not exist. Copy {example} to {default_env_path} or update "
                f"{prefix}_ENV_FILE."
            )
    elif default_env_path.exists():
        env_file = default_env_path

    loaded = parse_env_file(env_file, service_name=service_name) if env_file is not None else {}
    if env_file is not None:
        loaded[f"_{prefix}_ENV_FILE"] = str(env_file)
    loaded.update(
        (key, value) for key, value in process_env.items() if key.startswith(f"{prefix}_")
    )
    return loaded

def configured_path(
    args: Any,
    env: Mapping[str, str],
    *,
    argument: str,
    environment_key: str,
) -> Path | None:
    explicit = getattr(args, argument, None)
    if explicit:
        return Path(explicit).expanduser()
    env_path = env.get(environment_key)
    return Path(env_path).expanduser() if env_path else None
