# 11. Compliance and Packaging

## 1. Purpose and status

States what the app may include and distribute, and how it is packaged. **This is engineering guidance, not legal advice.** Items marked **NOT RESEARCHED** were not checked in this project and must be verified at M6 (T-I04) before any build leaves the owner's machine.

## 2. Licence table

| Component | Code licence | Weights licence | What it requires | Status |
|---|---|---|---|---|
| **EdgeTAM** (includes the `sam2` code) | Apache-2.0 | Apache-2.0 ("model checkpoints and code") | Ship the licence text and a NOTICE; mark modified files | RESEARCHED (E-R04) |
| **SAM 2** (reference and fallback) | Apache-2.0 | Apache-2.0 | Same | RESEARCHED (E-R04) |
| **MatAnyone-E** (default matter, `CR-09`) | S-Lab License 1.0: **non-commercial only** | S-Lab License 1.0 (`matanyone_e.pth`, SHA-256 pinned in `models.json`) | Non-commercial use only (`D-01`); keep copyright notice in documentation for binary redistribution; commercial use needs authors' permission | VERIFIED (`E-M44`, `v0.2-C`) |
| **MatAnyone 2** (selectable fallback) | S-Lab License 1.0: **non-commercial only** | Hugging Face card has no licence field; treat the S-Lab text as governing | Non-commercial use only; keep the copyright notice in documentation for binary redistribution; commercial use needs the authors' permission | RESEARCHED (E-R04). Weights position implied (R-14) |
| **PyTorch** | BSD-3-style / mixed permissive (`Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT`, from wheel metadata 2.14.1+cu126; `torchvision` BSD) | n/a | Ship licence texts/notices at M6 | VERIFIED (PB-02 wheel metadata) |
| **CUDA / cuDNN runtime DLLs** (inside the PyTorch wheel) | NVIDIA EULA | n/a | Listed runtime libraries are redistributable if the application has material additional functionality and only the application accesses them | RESEARCHED (E-R03); re-read the EULA at M6 |
| **FFmpeg** | LGPL or GPL depending on the build (dev portable build: `9.1-full_build-www.gyan.dev` GPLv3) | n/a | LGPL build with dynamic linking can ship with a non-GPL app; any `--enable-gpl` build (needed for libx264/libx265) imposes GPL terms on that binary; `--enable-nonfree` builds cannot be redistributed | RESEARCHED (digest, E-R04); patents (H.264, HEVC, ProRes) not analysed |
| OpenCV, NumPy, psutil, nvidia-ml-py, PyAV | `opencv-python` Apache-2.0; `numpy` BSD-3-Clause / 0BSD / MIT / Zlib / CC0-1.0; `psutil` BSD-3-Clause; `nvidia-ml-py` BSD; `av==19.0.2` BSD-3-Clause (prebuilt `cp312-abi3` wheel with LGPL-2.1+ FFmpeg libraries) | n/a | Include permissive/LGPL licence texts/notices at M6 | VERIFIED (PB-02 / M1-03 wheel metadata) |
| PySide6 (Qt for Python) | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | n/a | Verify the LGPL conditions (dynamic linking, licence text) at M6 | VERIFIED (PB-02 wheel metadata) |
| Other runtime deps (`hydra-core`, `omegaconf`, `einops`, `huggingface_hub`, `safetensors`, `scipy`, `ImageIO`, `requests`, `PyYAML`, `tqdm`, `timm`) | `hydra-core`, `einops`, `tqdm`: MIT; `huggingface_hub`, `safetensors`, `requests`, `timm`: Apache-2.0; `omegaconf`, `scipy`: BSD-3-Clause; `ImageIO`: BSD-2-Clause | n/a | Include permissive licence texts/notices at M6 | VERIFIED (PB-02/PB-09 wheel metadata) |
| PyInstaller | `GPLv2-or-later` with a special exception allowing use to build and distribute non-free (including commercial) programs | n/a | Build tool only (not imported at runtime); verify bootloader terms at M6 | VERIFIED (PB-07 wheel metadata, `6.22.3`) |
| pytest-xdist | MIT | n/a | Dev/test runner only (never bundled) | VERIFIED (v0.2-A wheel metadata, `3.9.0`) |

## 3. Distribution rules

| Situation | Rule |
|---|---|
| **v1 on the owner's PC** | Allowed. Nothing is redistributed |
| Giving the app to other people **free of charge** | Only after M6 checks: all licence texts included, "non-commercial use only" shown in the installer and About, FFmpeg and CUDA conditions met. The S-Lab text permits non-commercial redistribution if its conditions are met (E-R04) |
| Selling, paid tiers, ads, donations tied to features, bundling in a commercial product | **Forbidden** with MatAnyone 2 (D-01, R-04). Requires replacing the matting model first (the `Matter` interface, `06` section 5) |
| Re-uploading model weights | Do not host weights; download from the official sources on the user's machine (section 7) |

### 3.1 Keeping the option to share open (costs almost nothing now)

The owner may share the tool free of charge later and has not decided (2 Dec 2026). Until decided, build so that sharing stays possible:

| # | Rule | Where |
|---|---|---|
| 1 | Matting stays behind the `Matter` interface | `06` section 5 |
| 2 | Record each dependency's licence the day it is added | PB-02, M6A-03 |
| 3 | No GPL or AGPL library inside the app's own process; FFmpeg stays a separate program | P-08 |
| 4 | The app name and identifiers exist in one place only, so the final name is a one-line change | M0-01, P-17 |
| 5 | Weights are never placed in the installer; they download from the official sources | section 7 |
| 6 | Make no support promise beyond the reference PC; show hardware and driver status clearly | R-29, FR-Y02, FR-Y12 |
| 7 | Decide the sharing question before M6B-03, when the FFmpeg build and the CUDA terms get fixed | `09` section 6.1 |

## 4. FFmpeg and codecs (P-08)

| Item | Rule |
|---|---|
| Development | Owner's build (GPL-enabled, includes libx264, libx265, NVENC, `prores_ks`, FFV1) is used for all measurements (E-M05) |
| Run mode | FFmpeg and ffprobe are **separate executables started by the app**, never linked into our code |
| Distribution choice (decide at M6) | **A:** LGPL build. Expected to keep ProRes (`prores_ks`), PNG, FFV1 and NVENC but to lose libx264/libx265, so the "x264 preview" preset and "maximum quality x264" would change (JUDGMENT, from FFmpeg build conventions: confirm with `ffmpeg -encoders` on the candidate build). **B:** GPL build as a separate program, with its licence text and a source offer. Record the choice with evidence |
| Patents and codecs (H.264, HEVC, ProRes) | Legal question, not analysed. Does not affect personal use |

## 5. CUDA, cuDNN and PyTorch size

- PyTorch `2.9.1+cu126` wheel for Windows is 2.58 GB to download and 4.10 GB installed, of which 3.6 GB is CUDA libraries; add Python, Qt and OpenCV for about 4.4 GB installed and about 2 GB installer (estimates, E-R02). The measured environment used torch 2.14.1+cu126 (E-M09); the final size is measured at M6.
- **Do not delete DLLs by hand**: `torch_cuda.dll` loads them at start (E-R02).
- Conflict in the research: one summary advised not to bundle NVIDIA DLLs; the detailed answer found explicit redistribution permission under conditions (E-R03, E-R04). Decision: follow the EULA conditions as read at M6; for personal use nothing is redistributed.

## 6. Packaging specification (D-13)

| Item | Specification | Evidence |
|---|---|---|
| Build tool | PyInstaller, **one-folder** mode (R-06 covers bundling problems). One-file mode is forbidden: it unpacks to `%TEMP%\_MEIxxxxxx` and leaves the folder behind after a crash or kill | E-R15 |
| Executables | `VMT.exe` (UI) and `vmt-worker.exe` (workers, started with a role argument) | `03` |
| Install location | Per-user install folder; runtime data root defaults to `%LOCALAPPDATA%\VMT\` when shipped and honors `VMT_DATA_DIR` when set | `04` |
| Installer tool | NSIS or Inno Setup: **PENDING P-11**, chosen at M6 by T-I01 (clean uninstall) | |
| Size | About 4.4 GB installed, about 2 GB installer (estimate); measured and published at M6 (R-05) | E-R02 |
| Cold start | About 4 to 9 s (estimate, not measured) | E-R02 |
| Models | Not bundled; downloaded on first run into `<data_root>\models` (`%LOCALAPPDATA%\VMT\models` by default, or `%VMT_DATA_DIR%\models` when overridden) (section 7) | E-R02 |
| Signing and updates | No code signing and no auto-update in v1 (unsigned installers may trigger Windows warnings: UNVERIFIED) | JUDGMENT |

## 7. First-run model download (FR-Y01)

| Item | Rule |
|---|---|
| Manifest | `models.json` shipped with the app: `name`, `version`, `url`, `size_bytes`, `sha256`, `licence_id`. URLs and SHA-256 are pinned at M0/M6 (P-07); do not invent them |
| Models | EdgeTAM checkpoint (official source; size recorded at M0); MatAnyone 2 weights from Hugging Face `PeiqingYang/MatAnyone2` (about 141 MB, 35.3M parameters, F32) |
| Consent | The app lists files and sizes and downloads only after the user presses "Download" (FR-Y06) |
| Transfer | Download to `<file>.partial`, resume with HTTP range requests, verify SHA-256, then atomic rename |
| Failure | SHA-256 mismatch deletes the file and offers a retry |
| Offline | After download no network use at all (T-I03) |

## 8. Uninstall (FR-Y07)

Removes the install folder, `%LOCALAPPDATA%\VMT\sessions`, `logs`, `config.json`, shortcuts and registry entries. Asks whether to delete `models\` (default: delete). A custom uninstall step is required because installers do not remove `%LOCALAPPDATA%` data by default (E-R02). Verified by T-I01.

## 9. About screen and notice file (FR-Y03)

Contents: app name and version; the sentence "Non-commercial use only"; for each component in section 2: name, version, licence name, full licence text (from `third_party/licenses/`); the S-Lab 1.0 text and copyright line in full; the Apache-2.0 NOTICE for EdgeTAM/SAM 2; the FFmpeg licence and source offer if a GPL build ships (P-08).

## 10. Privacy

No telemetry, no accounts, no crash upload, no analytics. The only network use is the user-initiated model download. Logs stay local, rotate, and may contain file paths (NFR-S1, FR-Y05).

## 11. Datasets

No model training in v1. For any future training: many matting and segmentation datasets are non-commercial, unlicensed or non-redistributable (MOSE, YouTubeMatte, V-HIM60, VideoMatte240K and others), while DAVIS, SA-V, P3M, AM-2K and UHRIM are usable with notices (E-R04).

## 12. Release checklist

| # | Item | Test |
|---|---|---|
| 1 | All Must requirements pass (`02`) | `08` |
| 2 | `10` has no open High risk without a recorded mitigation | |
| 3 | Licence files match section 2; About matches section 9 | T-I04 |
| 4 | Clean install, offline run, clean uninstall | T-I01, T-I03 |
| 5 | Model download resume and hash check | T-I02 |
| 6 | Known limits (`06` section 10) in the release notes | |
| 7 | Installer states size and "non-commercial use only" | |
| 8 | FFmpeg build choice and CUDA conditions recorded (P-08) | |
