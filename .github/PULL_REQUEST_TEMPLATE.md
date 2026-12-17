## Summary
Brief description of what this PR changes and why.

## Verification Checklist
- [ ] `ruff format --check src tests` passes
- [ ] `ruff check src tests` passes
- [ ] `mypy --strict src tests` passes
- [ ] `pytest -n 2 --dist loadgroup -m "not serial_watchdog" -q` passes
- [ ] `pytest -q -m serial_watchdog` passes (`0` stalls `> 100 ms`)
- [ ] `tests/unit/test_boundaries.py` passes (no `torch`/`workers` in `src/stridit/app/`)
