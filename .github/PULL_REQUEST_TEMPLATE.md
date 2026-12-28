## Summary
Brief description of what this PR changes and why.

## Verification Checklist
- [ ] `ruff format --check src tests` passes
- [ ] `ruff check src tests` passes
- [ ] `mypy --strict --platform win32 src tests` passes
- [ ] `pytest -n 2 tests/unit -q` passes (includes `tests/unit/test_boundaries.py` and `tests/unit/test_identity.py`)
- [ ] `pytest tests/integration -m "not gpu and not serial_watchdog" -q` passes
- [ ] `pytest -n 0 -m "serial_watchdog and not gpu" -q` passes (`0` stalls `> 100 ms`)
