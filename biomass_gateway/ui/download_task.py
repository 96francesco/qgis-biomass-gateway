"""
QgsTask running a MAAP product download in the background.

run() executes in a worker thread: it must not touch widgets. finished() runs on the
GUI thread and hands the result to the on_finished callback.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qgis.core import QgsTask

from ..core.exceptions import MaapError
from ..core.logger import get_logger
from ..maap.client import DownloadFile
from ..maap.downloader import DownloadCanceled, DownloadProgress, download_product

logger = get_logger("ui.download_task")


class ProductDownloadTask(QgsTask):
    """Download one product's files into product_dir, with progress and cancel."""

    def __init__(
            self,
            item_id: str,
            plan: list[DownloadFile],
            product_dir: Path,
            token: str | None,
            on_finished: Callable[[ProductDownloadTask, bool], None] | None = None,
    ) -> None:
        super().__init__(f"Downloading BIOMASS product {item_id}", QgsTask.Flag.CanCancel)
        self.item_id = item_id
        self.plan = plan
        self.product_dir = product_dir
        self.token = token
        self.on_finished = on_finished

        # read from the GUI thread on progressChanged; plain attribute writes are atomic
        self.last_progress: DownloadProgress | None = None
        self.error: str | None = None
        self.canceled_by_user = False

    def run(self) -> bool:
        try:
            download_product(
                self.plan,
                self.product_dir,
                self.token,
                progress=self._on_progress,
                is_canceled=self.isCanceled,
            )
            return True
        except DownloadCanceled:
            self.canceled_by_user = True
            return False
        except MaapError as err:
            self.error = str(err)
            return False
        except Exception as err:
            logger.exception("Download of %s failed", self.item_id)
            self.error = f"Unexpected error: {err}"
            return False

    def _on_progress(self, progress: DownloadProgress) -> None:
        self.last_progress = progress
        self.setProgress(progress.fraction * 100.0)

    def finished(self, result: bool) -> None:
        if self.isCanceled():
            self.canceled_by_user = True
        if self.on_finished:
            self.on_finished(self, result)
