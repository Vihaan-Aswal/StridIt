# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **StridIt**, please **do not** open a public issue with exploit details.

Instead, report it privately via **GitHub Security Advisories**:
https://github.com/Vihaan-Aswal/StridIt/security/advisories/new

Include:
- StridIt version (e.g., `1.2.0` Installer or Portable build)
- Steps to reproduce or a minimal proof of concept
- Any relevant sanitized output from **Help → Copy Diagnostics**

You should receive an acknowledgment within a few days and updates as a fix is prepared.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.2.x` | Yes |
| `< 1.2.0` | No (please upgrade to the latest release) |

## Offline & Network Security Posture

- **Zero Telemetry & Zero Background Network Calls:** StridIt performs 100% local AI inference with `HF_HUB_OFFLINE=1` enforced across launcher and worker processes.
- **User-Initiated Model Downloads Only:** The sole outbound network call is `download_model_weights()` (`src/stridit/core/models.py`), triggered only when the user clicks **Download / Resume** in **Help → Model Weights…**. Downloads enforce HTTPS-only URLs (GitHub upstream releases) and verify full **SHA-256** checksums before atomically installing weights.
- **Read-Only Source Media:** StridIt never modifies input video files. All configs, projects, and exports write atomically via `.partial` + `fsync` + `os.replace`.
- **Sanitized Diagnostics:** **Help → Copy Diagnostics** automatically redacts usernames, local drive paths, media filenames, and tracebacks before copying to the clipboard.
