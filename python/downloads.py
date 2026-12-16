# this keeps track of how much satellite data this run has downloaded so a run stops at the cap the
# user set. pipeline --data-gb which is passed on as create_dataset --max-download-gb. this avoids pulling too much data by accident
# radar (create_dataset) and elevation (dem) downloads call check_download before and record_download after.

from __future__ import annotations

import shutil
import threading


def free_bytes(path: str) -> int:
    return shutil.disk_usage(path).free


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


class DownloadLimitReached(RuntimeError):
    pass


_lock = threading.Lock()  # our fires download in parallel threads
_bytes = 0
_limit: int | None = None


def set_download_limit(gb: float | None):
    """set the cap (None/0 = no cap) and reset the counter."""
    global _bytes, _limit
    _bytes = 0
    _limit = int(gb * 1024 ** 3) if gb else None


def limit_exhausted(need_bytes: int) -> bool:
    return _limit is not None and _bytes + need_bytes > _limit


def check_download(need_bytes: int, what: str):
    if limit_exhausted(need_bytes):
        raise DownloadLimitReached(f"Download limit reached: {human(_bytes)} of {human(_limit)} "
                                   f"used, {what} needs ~{human(need_bytes)} more.")


def record_download(nbytes: int):
    global _bytes
    with _lock:
        _bytes += int(nbytes)
