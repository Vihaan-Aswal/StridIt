"""Role-switch entry point: ``python -m vmt.workers <role>`` (M0-05, D-13)."""

from __future__ import annotations

import multiprocessing
import sys

from vmt.workers.base import configure_worker_stderr_logging
from vmt.workers.echo import EchoWorker
from vmt.workers.export import ExportWorker
from vmt.workers.media import MediaWorker

VALID_ROLES = frozenset({"echo", "media", "tracker", "matting", "gpu", "export"})


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in VALID_ROLES:
        sys.stderr.write(f"Usage: python -m vmt.workers <{'|'.join(sorted(VALID_ROLES))}>\n")
        return 2

    role = args[0]
    configure_worker_stderr_logging(role)

    if role == "echo":
        return EchoWorker().run()
    if role == "media":
        return MediaWorker().run()
    if role == "export":
        return ExportWorker().run()
    if role == "tracker":
        from vmt.workers.tracker import TrackerWorker

        return TrackerWorker().run()
    if role == "matting":
        from vmt.workers.matting import MattingWorker

        return MattingWorker().run()
    if role == "gpu":
        from vmt.workers.gpu import GpuWorker

        return GpuWorker().run()

    # Placeholder roles for remaining milestones that still speak handshake/heartbeat cleanly
    from vmt.workers.base import WorkerBase

    class _StubRoleWorker(WorkerBase):
        pass

    worker = _StubRoleWorker()
    worker.role = role
    return worker.run()


if __name__ == "__main__":
    raise SystemExit(main())
