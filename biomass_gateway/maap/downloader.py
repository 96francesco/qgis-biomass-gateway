"""
Download MAAP product files into a local product folder.

Pure Python (urllib), no QGIS: the QgsTask wrapper in ui/download_task.py runs it in a
background thread. Files are written as <name>.part and renamed when complete, so an
interrupted download never leaves a truncated file that looks finished; a leftover .part
is resumed with an HTTP Range request.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.exceptions import MaapError
from ..core.logger import get_logger
from .client import DownloadFile, download_size

logger = get_logger("maap.downloader")

CHUNK_SIZE = 1024 * 1024
PART_SUFFIX = ".part"
USER_AGENT = "QGIS-Biomass-Gateway"


class DownloadCanceled(Exception):
    """Raised when the user cancels a download."""


@dataclass(frozen=True)
class DownloadProgress:
    """Snapshot passed to the progress callback."""
    bytes_done: int
    bytes_total: int
    current_file: str
    files_done: int
    files_total: int

    @property
    def fraction(self) -> float:
        if self.bytes_total > 0:
            return min(1.0, self.bytes_done / self.bytes_total)
        return self.files_done / self.files_total if self.files_total else 1.0


def is_complete(target: Path, expected_size: int | None) -> bool:
    """True if a downloaded file exists with the expected size (any size if unknown)."""
    if not target.is_file():
        return False
    return expected_size is None or target.stat().st_size == expected_size


def missing_files(plan: list[DownloadFile], product_dir: Path) -> list[DownloadFile]:
    """Files of the plan not yet completely downloaded into product_dir."""
    return [f for f in plan if not is_complete(product_dir / f.relative_path, f.asset.file_size)]


def download_product(
        plan: list[DownloadFile],
        product_dir: Path,
        token: str | None,
        progress: Callable[[DownloadProgress], None] | None = None,
        is_canceled: Callable[[], bool] = lambda: False,
        timeout: int = 60,
) -> Path:
    """Download every file of the plan into product_dir, skipping complete ones.

    Raises:
        DownloadCanceled: if is_canceled() turns True (the current .part is removed).
        MaapError: on HTTP or network errors (partial files are kept for resuming).
    """
    total, _ = download_size(plan)
    done = 0
    for index, entry in enumerate(plan):
        target = product_dir / entry.relative_path
        expected = entry.asset.file_size

        if is_complete(target, expected):
            done += expected or target.stat().st_size
            continue

        def report(file_bytes: int, _done: int = done, _index: int = index,
                   _name: str = entry.relative_path) -> None:
            if progress:
                progress(DownloadProgress(_done + file_bytes, total, _name, _index, len(plan)))

        done += _download_file(entry, target, token, report, is_canceled, timeout)

    if progress:
        progress(DownloadProgress(done, total, "", len(plan), len(plan)))
    return product_dir


def _download_file(
        entry: DownloadFile,
        target: Path,
        token: str | None,
        report: Callable[[int], None],
        is_canceled: Callable[[], bool],
        timeout: int,
) -> int:
    """Download one file via <target>.part, resuming a leftover part. Returns its size."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + PART_SUFFIX)
    offset = part.stat().st_size if part.is_file() else 0
    expected = entry.asset.file_size
    if expected is not None and offset > expected:
        part.unlink()
        offset = 0

    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if offset:
        headers["Range"] = f"bytes={offset}-"

    request = urllib.request.Request(entry.asset.href, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if offset and response.status != 206:
                # server ignored the Range header: start over
                offset = 0
            with open(part, "ab" if offset else "wb") as out:
                written = offset
                report(written)
                while chunk := response.read(CHUNK_SIZE):
                    if is_canceled():
                        raise DownloadCanceled()
                    out.write(chunk)
                    written += len(chunk)
                    report(written)
    except DownloadCanceled:
        part.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as err:
        if err.code == 416 and expected is not None and offset == expected:
            written = offset  # .part was already complete
        else:
            raise MaapError(_http_error_message(err, entry)) from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise MaapError(f"Download of {entry.relative_path} failed: {err}") from err

    if expected is not None and written != expected:
        raise MaapError(
            f"Download of {entry.relative_path} is incomplete ({written} of {expected} bytes); "
            "try again to resume."
        )
    part.replace(target)
    logger.debug("Downloaded %s (%d bytes)", entry.relative_path, written)
    return written


def _http_error_message(err: urllib.error.HTTPError, entry: DownloadFile) -> str:
    if err.code == 401:
        return "MAAP rejected the token (401). Check or renew your MAAP token in Settings."
    if err.code == 403:
        return "Your MAAP account has no access to this product (403)."
    return f"Download of {entry.relative_path} failed: HTTP {err.code} {err.reason}"
