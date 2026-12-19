"""Package entry point so ``python -m stridit`` launches the application."""

from __future__ import annotations

from stridit.app.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
