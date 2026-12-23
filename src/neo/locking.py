"""Cross-process (and cross-thread) locks based on OS file locks.

OS file locks are released automatically when a process dies, so a killed
process can never leave a stale lock behind.

* ``activity`` lock: every chat turn holds it SHARED; consolidation takes it
  EXCLUSIVE, so consolidation never starts while any chat turn (in any process
  using the same database) is in progress.
* ``consolidation`` lock: EXCLUSIVE, at most one consolidation run at a time.

On Windows (msvcrt) only exclusive locks exist, so chat turns of two Neo
processes on the same database serialize; this is documented.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

if os.name == "nt":  # pragma: no cover - not exercised in CI here
    import msvcrt

    def _lock(fd: int, shared: bool, blocking: bool) -> bool:
        mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, mode, 1)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fd: int, shared: bool, blocking: bool) -> bool:
        flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            flags |= fcntl.LOCK_NB
        try:
            fcntl.flock(fd, flags)
            return True
        except (BlockingIOError, PermissionError):
            return False

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class FileLock:
    """One acquisition per instance; create a new instance per holder."""

    def __init__(self, path: Path, shared: bool = False):
        self.path = Path(path)
        self.shared = shared
        self._fd: int | None = None

    def acquire(self, timeout: float | None = None) -> bool:
        """timeout=None blocks forever, 0 tries once, >0 polls until timeout."""
        if self._fd is not None:
            raise RuntimeError("lock already held by this instance")
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o600)
        if timeout is None:
            ok = _lock(fd, self.shared, blocking=True)
        else:
            deadline = time.monotonic() + timeout
            while True:
                ok = _lock(fd, self.shared, blocking=False)
                if ok or time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
        if not ok:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd is not None:
            try:
                _unlock(self._fd)
            finally:
                os.close(self._fd)
                self._fd = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def __enter__(self) -> "FileLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def activity_lock_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".activity.lock")


def consolidation_lock_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".consolidation.lock")
