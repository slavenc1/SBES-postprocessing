# SBES

Single-beam echo-sounder processing scripts.

## Setup

```powershell
Copy-Item config\project.example.toml config\project.toml
uv sync
```

Update [config/project.toml](config/project.toml) with machine-specific input and output paths.
That file is intentionally ignored by Git.

## Repository layout

- `src/sbes/`: reusable package code shared by scripts.
- `scripts/`: thin pipeline entry points, numbered in execution order.
- `config/`: machine-specific runtime configuration.
- `tests/`: automated tests.
- `data/`: optional small, versioned reference data. Large survey data should stay outside Git.

## Running a pipeline step

After activating the project environment:

```powershell
python scripts\step2_merge_parquet.py
```

Prefer the numbered scripts for exploratory workflows and move reusable transformations into
`src/sbes/` as they stabilize. Paths should belong in TOML configuration; science parameters can
remain in code only when they are constants for one algorithm.