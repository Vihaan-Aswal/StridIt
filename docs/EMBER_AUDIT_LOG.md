# Ember Audit Log

- Base branch: v0.3 (b0fcd233ccac60b0b9b6f934863e62c53942258d)
- Base checkpoint SHA: 298125ec9ffa9b5164d1b839f92047fbacaefec0
- Quarantine branch: v0.3-ember
- Note: Gemini audits diff checkpoint_sha..HEAD (i.e. `298125ec9ffa9b5164d1b839f92047fbacaefec0..HEAD`).

| Commit SHA | Risk | Files Touched | Gates Run | Audit Notes for Gemini |
| --- | --- | --- | --- | --- |
| pending (this commit) | low | docs/EMBER_AUDIT_LOG.md | git diff --cached --check (clean at checkpoint) | Initializing this audit log; this row's own commit SHA cannot be known pre-commit and will be recorded by the next Ember commit. |
| pending (this commit) | MED | src/vmt/workers/tracker.py; tests/unit/test_v03b_gpu_and_gate.py; docs/EMBER_AUDIT_LOG.md | ruff format --check/ruff check/mypy --strict all exit 0; pytest -n 2 -q tests\unit exit 0 (168 passed, 8 skipped); 5-clip canonical A/B reviewer-verified PASS (must-track 0 lost, min_iou 1.0000, C10 166->50, overhead <=+3.74%) | Chunk-A true-luma + SAM2 output_dict eviction; canonical C10 166->50 (-70%); f97 collapse proven SAM2-internal even on fresh-init@72 (27–34 lost); Gemini to verify eviction safety and CR/review <15 target |
