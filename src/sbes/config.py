from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else _project_root() / "config" / "project.toml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}. "
            "Copy config/project.example.toml to config/project.toml and update its paths."
        )

    with config_path.open("rb") as file:
        config = tomllib.load(file)

    for section, values in config.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if isinstance(value, str) and "${roots." in value:
                start = value.index("${roots.") + len("${roots.")
                end = value.index("}", start)
                placeholder = value[value.index("${roots."):end + 1]
                root_name = value[start:end]
                values[key] = value.replace(placeholder, config["roots"][root_name])

    return config
