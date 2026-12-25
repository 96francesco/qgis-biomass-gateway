"""
Quicklook preview: shows a product's public browse image, fetched in the background.
"""
from __future__ import annotations

from qgis.core import QgsNetworkAccessManager
from qgis.PyQt.QtCore import Qt, QUrl
from qgis.PyQt.QtGui import QPixmap
from qgis.PyQt.QtNetwork import QNetworkReply, QNetworkRequest
from qgis.PyQt.QtWidgets import QLabel

from ..core.logger import get_logger

logger = get_logger("ui.quicklook")


class QuicklookLabel(QLabel):
    """Label that downloads and shows a browse image of a fixed width.
    """

    def __init__(self, width: int, min_height: int, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setFixedWidth(width)
        self.setMinimumHeight(min_height)
        self.setVisible(False)
        self._reply: QNetworkReply | None = None

    def show_url(self, url: str | None) -> None:
        """Start showing the image at url ('No preview' if None)
        """
        self.cancel()
        self.clear()
        self.setVisible(True)
        if not url:
            self.setText("<i>No preview</i>")
            return

        self.setText("<i>Loading…</i>")
        reply = QgsNetworkAccessManager.instance().get(QNetworkRequest(QUrl(url)))
        self._reply = reply
        reply.finished.connect(lambda: self._on_finished(reply))

    def reset(self) -> None:
        """Hide the preview and drop any pending request
        """
        self.cancel()
        self.clear()
        self.setVisible(False)

    def cancel(self) -> None:
        """Abort the pending request, if any (on a new selection, and on plugin unload)
        """
        if self._reply is not None:
            reply, self._reply = self._reply, None
            reply.abort()

    def _on_finished(self, reply: QNetworkReply) -> None:
        try:
            if reply is not self._reply:
                return  # superseded or cancelled
            self._reply = None
            pixmap = QPixmap()
            if reply.error() != QNetworkReply.NetworkError.NoError or not pixmap.loadFromData(reply.readAll()):
                logger.info("No quicklook for %s: %s", reply.url().toString(), reply.errorString())
                self.setText("<i>No preview</i>")
                return
            self.setPixmap(
                pixmap.scaled(self.width(), max(self.height(), self.minimumHeight()),
                              Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        finally:
            reply.deleteLater()
