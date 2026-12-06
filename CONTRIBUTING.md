# Contributing & Repository Conventions

See `docs/14_Developer_Guide.md` for full coding, architecture, and verification standards.

## Commit Conventions (`docs/14_Developer_Guide.md` §6)

- One logical change per commit.
- Prefix commit messages with the milestone or pre-build gate and requirement/decision IDs:
  - Example: `PB-01: repository layout, gitignore, changelog, task list`
  - Example: `PB-05 P-17: isolate working name and identifiers in core/identity.py`
  - Example: `M2 FR-E05: atomic export rename`
- Tag each milestone close (`M0`, `M1`, ..., `M7`).
- Never commit model weights, test footage, or logs.

## Dev Environment & Checks (`D:\` Containment)

Always dot-source the environment script before running tools or tests:

```powershell
. ".\scripts\dev_env.ps1"
.\.venv\Scripts\pytest -q
.\.venv\Scripts\ruff check src tests
.\.venv\Scripts\ruff format --check src tests
.\.venv\Scripts\mypy --strict src tests
```
