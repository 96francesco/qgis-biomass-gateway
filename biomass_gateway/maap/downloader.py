"""
Download MAAP product files into a local product folder.

Pure Python (urllib), no QGIS: the QgsTask wrapper in ui/download_task.py runs it in a
background thread. Files are written as <name>.part and renamed when complete, so an
interrupted download never leaves a truncated file that looks finished; a leftover .part
is resumed with an HTTP Range request.

MAAP's data server sometimes stalls a request without sending anything, while the
same request a moment later answers in under a second. Network errors, timeouts and
5xx/429 answers are therefore retried a few times, each retry resuming from the .part.
"""
from __future__ import annotations

import http.client
import time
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
# seconds without any data before a request counts as stalled; short, so that
# Cancel is noticed quickly during a stall (it is checked between attempts)
READ_TIMEOUT_S = 20
# pauses before the 2nd, 3rd and 4th attempt of a file
RETRY_DELAYS_S = (2, 5, 15)


class DownloadCanceled(Exception):
    """Raised when the user cancels a download."""


class _TransientError(Exception):
    """A failure worth retrying: stall, dropped connection, 5xx or 429."""


@dataclass(frozen=True)
class DownloadProgress:
    """Snapshot passed to the progress callback."""
    bytes_done: int
    bytes_total: int
    current_file: str
    files_done: int
    files_total: int
    status: str = ""  # e.g. a retry notice; empty while all is well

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
        timeout: float = READ_TIMEOUT_S,
        retry_delays: tuple[float, ...] = RETRY_DELAYS_S,
) -> Path:
    """Download every file of the plan into product_dir, skipping complete ones.

    Raises:
        DownloadCanceled: if is_canceled() turns True (the current .part is removed).
        MaapError: on HTTP errors, or network errors that persist after the retries
            (partial files are kept for resuming).
    """
    total, _ = download_size(plan)
    done = 0
    for index, entry in enumerate(plan):
        target = product_dir / entry.relative_path
        expected = entry.asset.file_size

        if is_complete(target, expected):
            done += expected or target.stat().st_size
            continue

        def report(file_bytes: int, status: str = "", _done: int = done, _index: int = index,
                   _name: str = entry.relative_path) -> None:
            if progress:
                progress(DownloadProgress(_done + file_bytes, total, _name, _index, len(plan), status))

        done += _download_file(entry, target, token, report, is_canceled, timeout, retry_delays)

    if progress:
        progress(DownloadProgress(done, total, "", len(plan), len(plan)))
    return product_dir


def _download_file(
        entry: DownloadFile,
        target: Path,
        token: str | None,
        report: Callable[..., None],
        is_canceled: Callable[[], bool],
        timeout: float,
        retry_delays: tuple[float, ...],
) -> int:
    """Download one file, retrying transient failures. Returns its size."""
    attempts = len(retry_delays) + 1
    for attempt in range(attempts):
        try:
            return _attempt_download(entry, target, token, report, is_canceled, timeout)
        except _TransientError as err:
            if attempt == attempts - 1:
                raise MaapError(
                    f"Download of {entry.relative_path} failed after {attempts} attempts: {err}"
                ) from err
            delay = retry_delays[attempt]
            logger.warning(
                "Download of %s: %s; retrying in %s s (attempt %d of %d)",
                entry.relative_path, err, delay, attempt + 2, attempts,
            )
            part = target.with_name(target.name + PART_SUFFIX)
            report(part.stat().st_size if part.is_file() else 0,
                   f"MAAP not responding ({err}); retrying, attempt {attempt + 2} of {attempts}…")
            _sleep_unless_canceled(delay, is_canceled)
    raise AssertionError("unreachable")


def _sleep_unless_canceled(seconds: float, is_canceled: Callable[[], bool]) -> None:
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        if is_canceled():
            raise DownloadCanceled()
        time.sleep(min(0.2, remaining))


def _attempt_download(
        entry: DownloadFile,
        target: Path,
        token: str | None,
        report: Callable[..., None],
        is_canceled: Callable[[], bool],
        timeout: float,
) -> int:
    """One attempt: download via <target>.part, resuming a leftover part. Returns its size.

    Raises _TransientError for failures worth retrying (the .part is kept).
    """
    if is_canceled():
        raise DownloadCanceled()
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
            announced = response.headers.get("Content-Length")
            if announced is not None and announced.isdigit() and written - offset < int(announced):
                # the connection ended before the server's own announced length
                raise _TransientError(
                    f"connection closed early ({written - offset} of {announced} bytes)"
                )
    except DownloadCanceled:
        part.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as err:
        if err.code == 416 and expected is not None and offset == expected:
            written = offset  # .part was already complete
        elif err.code >= 500 or err.code == 429:
            raise _TransientError(f"HTTP {err.code} {err.reason}") from err
        else:
            raise MaapError(_http_error_message(err, entry)) from err
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as err:
        reason = getattr(err, "reason", None) or err or type(err).__name__
        raise _TransientError(str(reason)) from err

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
