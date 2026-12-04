# 14. Developer Guide

For people and AI coding assistants who write the code. Read `00`, then the specs for your milestone (`09`).

## 1. Environment (reproduces the measured setup, E-M09)

| Step | Command or action |
|---|---|
| 1 | Install FFmpeg: `winget install Gyan.FFmpeg`; open a new terminal; check `ffmpeg -version` |
| 2 | `python -m venv .venv` and dot-source `. ".\scripts\dev_env.ps1"` (activates `.venv` and sets `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `PYINSTALLER_CONFIG_DIR`, `TEMP`, `TMP`, and `VMT_DATA_DIR` under `D:\Video Masking Project Downloads\` so `C:\` stays untouched). Record `python --version` in the lock file |
| 3 | Install PyTorch with CUDA 12.x from the selector on pytorch.org (measurements used `torch 2.14.1+cu126`) |
| 4 | `pip install opencv-python numpy psutil PySide6` (PyAV only if P-02 chooses it) |
| 5 | `git clone https://github.com/facebookresearch/EdgeTAM.git`, then `pip install -e EdgeTAM` (a warning about a CUDA extension is expected and harmless in the spikes) |
| 6 | `pip install git+https://github.com/pq-yang/MatAnyone2.git`. Record the commit hash (R-22). Weights download from Hugging Face on first use |
| 7 | EdgeTAM checkpoint: follow the repository's checkpoint step; file `checkpoints/edgetam.pt` |
| 8 | Pin everything (P-07): exact versions, git commits, weight SHA-256. Do not upgrade without a CR (R-11) |

Run the four scripts in `spikes/` after setup; their results must match `12` section 3.1 within normal variation (speed within 15%).

## 2. Repository layout

```
vmt/
  pyproject.toml, requirements.lock
  src/vmt/
    app/        main_window.py, viewer.py, tools.py, jobs_panel.py, dialogs/
    core/       protocol.py, supervisor.py, workspace.py, config.py,
                hardware.py, models.py, logging.py
    pipeline/   sourceinfo.py, planner.py, postprocess.py, presets.py, masks_store.py
    workers/    __main__.py (role switch), media.py, tracker.py, matting.py, export.py
  tests/        unit/, integration/, perf/
  spikes/       the four measurement scripts (read-only evidence)
  docs/         this set
  third_party/  licenses/
  scripts/      lint, test, baseline collection
```
One role per worker module. The UI package imports nothing from `workers/` or any model library.

## 3. Coding standards

| Area | Rule |
|---|---|
| Language | Python, type hints on all public functions; `ruff` and `mypy --strict` clean |
| Size | Functions that do one thing; no function above about 60 lines without a reason in a comment |
| Requirement links | Each module's docstring lists the FR/NFR/D IDs it implements |
| Errors | Raise typed exceptions; convert to the error codes in `04` section 2.6 at the process boundary; never swallow an exception silently |
| Logging | `logging` only (no `print`); levels as `04`; no frame data or personal data in logs; paths allowed (local only) |
| Config | Read once through `core/config.py`; no scattered constants; defaults in `04` section 7 |
| Resources | Every file, process, shared-memory block and GPU model is owned by a context manager that releases it on error |
| Time and sizes | Seconds as floats, bytes as ints, frame indices 0-based |
| Identity | The app name and every identifier (data folder, executable, installer, registry keys) come from `core/identity.py` only. No other file contains the name (P-17) |
| Dependencies | No new dependency without a licence check and a row in `11` section 2 |
| Network | None except the model download (FR-Y06) |
| Files | Write only inside the session folder, `logs`, `models`, and the user's export destination; use the atomic-write helper (`04` section 5) |

## 4. Process and protocol rules

1. The UI process never imports PyTorch, EdgeTAM or MatAnyone.
2. All messages follow `04` section 1; unknown fields are ignored; every `cmd` gets exactly one `res` or `err`.
3. A shared-memory block is created by its sender, acknowledged, then unlinked by the sender; at most 4 outstanding per channel.
4. A worker exits when its stdin closes. The Supervisor never leaves a worker running after the app closes.
5. GPU workers check the VRAM guard before loading (`06` section 8). Only one GPU worker at a time.
6. Never block the UI thread; all worker calls are asynchronous.

## 5. Testing workflow

1. Write the test named in `08` for the requirement first, when the behaviour is checkable by a script (fidelity, storage, cleanup, protocol).
2. Run `pytest`; run the milestone's tests from `09`; run the relevant `spikes/` script when performance may have changed.
3. Record measured numbers in `12` section 3.1 as a new `E-Mnn` with script, arguments, date and raw numbers.
4. A milestone is closed only as defined in `09` section 1.

## 6. Version control

One logical change per commit; message starts with the milestone and requirement IDs (for example `M2 FR-E05: atomic export rename`). Tag each milestone close. Never commit model weights, test footage, or logs.

## 7. Rules for AI coding assistants

An assistant working on this project must:

1. Read `00_README.md` and the specs for the current milestone before writing code. Work only on tasks listed for that milestone in `09`.
2. **Never change a decision, requirement, threshold or licence assumption.** If one seems wrong, stop and write a CR (`12` section 4.2) with the evidence the table in section 4.3 requires. Do not "improve" the design silently.
3. Use only numbers that appear in the documents. Never invent a benchmark, size or licence statement; write "UNVERIFIED" when unknown.
4. Do not optimise by guesswork. Measure with the `spikes/` scripts or a test, then propose a CR if a decision must change.
5. Do not add dependencies, network calls, telemetry, background services, or files outside the paths in section 3 without a documented decision.
6. Keep the source video read-only. Every export goes through the atomic-write helper.
7. Prefer the simplest implementation that satisfies the requirement and its test; no speculative features (see the deferred list in `12` section 7).
8. When a pending decision (`P-nn`) is part of the task, implement the comparison, run the deciding test, and report the numbers; do not pick by preference.
9. If the task is ambiguous or the documents conflict, ask the owner and name the conflicting sections. Do not guess.
10. When finished, report: the requirement IDs satisfied, the tests run with results, new evidence entries, and anything left unverified.

### Task prompt template (owner gives this to the assistant)

```
Project: VMT. Read docs/00_README.md first.
Milestone: M{n}. Task: {one task row from docs/09_Build_Plan.md}.
Read: docs/{specs listed for the milestone}, and the requirements and tests it names.
Rules: docs/14_Developer_Guide.md section 7.
Deliver: code, tests named in docs/08, and a short report (IDs satisfied, tests run with
results, measurements to add to docs/12, open questions).
Do not change decisions. If something looks wrong, write a CR draft instead of changing it.
```

## 8. Definition of done (per task)

Code merged; unit and milestone tests pass; no new warnings from lint or type checks; requirement IDs listed in the module docstring; measurements recorded if performance-relevant; no temp files left after the tests; documents updated if behaviour changed (through a CR when a decision is affected).
