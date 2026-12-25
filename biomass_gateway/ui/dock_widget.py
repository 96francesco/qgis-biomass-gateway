"""
Main dockwidget panel for the ESA BIOMASS Gateway plugin.

Provides three tabs:
1. Local Product Browser - Inspect and georeference local BIOMASS directory products.
2. MAAP search - Discover remote BIOMASS collections via ESA MAAP STAC API and inspect
   product metadata and footprints.
3. Settings - Configure and test ESA MAAP Keycloak authentication credentials.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsGeometry,
    QgsJsonUtils,
    QgsProject,
    QgsSettings,
)
from qgis.gui import QgsCollapsibleGroupBox, QgsDockWidget, QgsFileWidget, QgsRubberBand
from qgis.PyQt.QtCore import QDate, Qt, QTimer
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..core.exceptions import MaapError, ProductReadError
from ..core.logger import get_logger, log_qgis_info, log_qgis_warning
from ..core.models import BiomassProduct, WarpConfig, WarpMethod
from ..maap.auth import AuthValidationResult, MAAPAuthManager
from ..maap.client import (
    BIOMASS_COLLECTIONS,
    CYCLE_PROPERTY,
    PRODUCT_TYPE_PROPERTY,
    MAAPSTACClient,
    STACItem,
    STACSearchResult,
    download_size,
)
from ..maap.downloader import missing_files
from ..maap.streaming import stream_stac_asset
from .download_task import ProductDownloadTask
from .quicklook import QuicklookLabel
from ..reader.folder_reader import is_biomass_folder, read_biomass_product
from ..reader.loader import load_biomass_product

logger = get_logger("ui.dock_widget")

# /queryables is a small JSON: don't let an unreachable catalogue freeze QGIS for long
QUERYABLES_TIMEOUT_S = 8
# the quicklook sits beside the product details: BIOMASS browse images are tall strips
QUICKLOOK_WIDTH = 90
DETAILS_HEIGHT = 120
RESULTS_MIN_HEIGHT = 130  # header plus about four rows
RESULTS_MIN_ID_WIDTH = 120
ROW_PADDING_PX = 8  # results rows: text height plus this, tighter than Qt's default

# results table columns: header and the cell text for an item
RESULT_COLUMNS: tuple[tuple[str, Callable[[STACItem], str]], ...] = (
    ("Collection", lambda item: item.collection),
    ("Product ID", lambda item: item.id),
    ("Acquisition Start", lambda item: item.sensing_start),
    ("Pols", lambda item: ", ".join(item.polarizations)),
    ("Cycle", lambda item: item.cycle),
    ("Frame", lambda item: item.frame),
    ("Orbit", lambda item: str(item.orbit or "")),
)
ID_COLUMN = 1  # gets the width the other columns leave


def _format_size(num_bytes: int | None) -> str:
    """Human-readable file size (e.g. '1.2 MB')
    """
    if num_bytes is None:
        return "size unknown"
    size = float(num_bytes)
    for unit in ("B", "kB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


# QgsSettings key remembering whether search footprints are drawn on the canvas
SETTINGS_SHOW_FOOTPRINTS_KEY = "biomass_gateway/show_footprints"

# QgsSettings key of the folder MAAP products are downloaded into (one subfolder per product)
SETTINGS_DOWNLOAD_DIR_KEY = "biomass_gateway/download_dir"
DEFAULT_DOWNLOAD_DIR = Path.home() / "BIOMASS"


def download_root() -> Path:
    """Folder MAAP products are downloaded into
    """
    value = QgsSettings().value(SETTINGS_DOWNLOAD_DIR_KEY, "", type=str)
    return Path(value) if value else DEFAULT_DOWNLOAD_DIR

# how often to check the MAAP access token, and how early to refresh it before expiry
TOKEN_CHECK_INTERVAL_MS = 60_000
TOKEN_REFRESH_MARGIN_S = 300


class BiomassDockWidget(QgsDockWidget):
    """Main dockwidget panel
    """
    def __init__(self, iface, parent=None):
        # set up main widget class
        super().__init__(parent)
        self.iface = iface

        # assign authentication manager
        self.auth_manager = MAAPAuthManager()

        # STAC API client and catalog search state
        self.stac_client = MAAPSTACClient()
        self.search_bbox: tuple[float, float, float, float] | None = None
        self.search_results: list[STACItem] = []
        self.selected_stac_item: STACItem | None = None
        self.current_start_record: int = 1
        self.next_start_record: int | None = None
        self.footprint_rubber_band: QgsRubberBand | None = None
        self.results_rubber_band: QgsRubberBand | None = None

        # allowed product types and cycles per collection (successful lookups only)
        self.queryables_client = MAAPSTACClient(timeout=QUERYABLES_TIMEOUT_S)
        self.queryables_cache: dict[str, dict[str, list[str]]] = {}

        # running product download (kept referenced, or Python garbage-collects the task)
        self.download_task: ProductDownloadTask | None = None

        # Local product browser state
        self.current_product: BiomassProduct | None = None

        # keep the MAAP access token (and so GDAL auth for streamed layers) fresh:
        # GDAL reads tiles lazily, so an expired token means blank tiles, not an error
        self.token_refresh_timer = QTimer(self)
        self.token_refresh_timer.setInterval(TOKEN_CHECK_INTERVAL_MS)
        self.token_refresh_timer.timeout.connect(self._refresh_access_token)
        self.token_refresh_timer.start()

        # set visible title, and internal object name, build UI
        self.setWindowTitle("BIOMASS Gateway")
        self.setObjectName("BiomassGatewayDockWidget")
        self.init_ui()


    def init_ui(self):
        """Build interface layout
        """
        # create widget and give it vertical box layout
        # items will be stacked top to bottom.
        main_widget = QWidget()
        layout = QVBoxLayout(main_widget)

        # create container with tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._create_browser_tab(), "Local Product Browser")
        self.tabs.addTab(self._create_search_tab(), "MAAP search")
        self.tabs.addTab(self._create_settings_tab(), "Settings")

        # add container to the layout, main_widget will be the central widget for this panel
        layout.addWidget(self.tabs)
        self.setWidget(main_widget)


    def _create_browser_tab(self) -> QWidget:
        """
        Create the Local Product Browser tab
        """
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # folder picker
        layout.addWidget(QLabel("<b>Select BIOMASS product folder:</b>"))
        self.file_widget = QgsFileWidget()
        self.file_widget.setStorageMode(QgsFileWidget.StorageMode.GetDirectory)
        self.file_widget.fileChanged.connect(self._on_folder_selected)
        layout.addWidget(self.file_widget)

        # Action buttons
        btn_layout = QHBoxLayout()
        self.btn_inspect = QPushButton("Inspect product")
        self.btn_inspect.clicked.connect(self._inspect_current_folder)
        btn_layout.addWidget(self.btn_inspect)

        # resampling method selector
        resample_layout = QHBoxLayout()
        resample_layout.addWidget(QLabel("<b>Resampling method:</b>"))
        self.cmb_resample = QComboBox()
        self.cmb_resample.addItems([
            "Nearest Neighbour",
            "Bilinear",
            "Cubic"
        ])
        self.cmb_resample.setCurrentIndex(0)
        resample_layout.addWidget(self.cmb_resample)
        layout.addLayout(resample_layout)

        self.btn_load_layer = QPushButton("Load layer on canvas")
        self.btn_load_layer.setEnabled(False)
        self.btn_load_layer.clicked.connect(self._load_layer_on_canvas)
        btn_layout.addWidget(self.btn_load_layer)
        layout.addLayout(btn_layout)

        # Metadata display
        layout.addWidget(QLabel("<b>Product details:</b>"))
        self.txt_details = QTextEdit()
        self.txt_details.setReadOnly(True)
        layout.addWidget(self.txt_details)

        return widget

    def _on_folder_selected(self, folder_path: str) -> None:
        """Handle folder selection change."""
        if not folder_path:
            return
        self._inspect_folder(Path(folder_path))

    def _inspect_current_folder(self) -> None:
        """Inspect product button click handler."""
        folder_path = self.file_widget.filePath()
        if not folder_path:
            QMessageBox.warning(
                self,
                "No folder selected",
                "Please select a BIOMASS product folder first.",
            )
            return
        self._inspect_folder(Path(folder_path))

    def _inspect_folder(self, folder_path: Path) -> None:
        """Parse folder metadata and update details view."""
        if not is_biomass_folder(folder_path):
            self.txt_details.setText("Warning: directory doesn't look like a BIOMASS product.")
            self.btn_load_layer.setEnabled(False)
            self.current_product = None
            return

        try:
            self.current_product = read_biomass_product(folder_path)
            p = self.current_product

            if p.is_geocoded:
                lut_status = "Not required (product is already map-projected)"
            elif p.has_lut and p.lut_grid_shape:
                lut_status = f"Found ({p.lut_grid_shape[0]} × {p.lut_grid_shape[1]} points)"
            else:
                lut_status = "Not found (using GCP/TPS fallback)"

            meas_label = "Amplitude" if not p.is_geocoded else "Measurement"

            summary = [
                f"<b>Product ID:</b> {p.product_id}",
                f"<b>Level:</b> {p.level.value} ({p.product_type})",
                f"<b>Swath:</b> {p.swath}",
                f"<b>Track:</b> {p.track or 'N/A'} | <b>Frame:</b> {p.frame or 'N/A'}",
                f"<b>Phase:</b> {p.mission_phase or 'N/A'}",
                f"<b>Sensing Start:</b> {p.sensing_start or 'N/A'}",
                f"<b>Sensing Stop:</b> {p.sensing_stop or 'N/A'}",
                f"<b>NetCDF Geolocation LUT:</b> {lut_status}",
                f"<b>Polarisations:</b> {', '.join(p.polarisations)}",
                f"<b>GCP Tie-Points:</b> {len(p.gcps)} points found",
                f"<b>{meas_label} File:</b> {'Found' if p.abs_file else 'Missing'}",
                f"<b>Phase File:</b> {'Found' if p.phase_file else 'Missing'}",
                f"<b>VRT File:</b> {'Found' if p.vrt_file else 'Missing'}",
            ]
            self.txt_details.setHtml("<br>".join(summary))
            self.btn_load_layer.setEnabled(p.has_measurements)

        except ProductReadError as e:
            QMessageBox.critical(self, "Read Error", str(e))
            self.txt_details.setText(f"Error reading product: {e}")
            self.btn_load_layer.setEnabled(False)
            self.current_product = None

    def _load_layer_on_canvas(self) -> None:
        """Load and georeference inspected local product onto QGIS canvas."""
        if not self.current_product:
            return

        self.btn_load_layer.setEnabled(False)
        self.btn_inspect.setEnabled(False)
        self.cmb_resample.setEnabled(False)
        if self.current_product.is_geocoded:
            self.btn_load_layer.setText("Loading...")
        else:
            self.btn_load_layer.setText("Warping (0%)...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()

        def update_progress(fraction: float, message: str = ""):
            try:
                pct = int(fraction * 100)
                if pct < 80:
                    self.btn_load_layer.setText(f"Warping ({pct}%)...")
                else:
                    self.btn_load_layer.setText(f"Building overviews ({pct}%)...")
                QApplication.processEvents()
            except Exception:
                pass

        try:
            resample_text = self.cmb_resample.currentText().lower()
            if "nearest" in resample_text:
                resample_alg = "nearest"
            elif "cubic" in resample_text:
                resample_alg = "cubic"
            else:
                resample_alg = "bilinear"

            warp_config = WarpConfig(
                method=WarpMethod.GEOLOCATION_ARRAY,
                resample_alg=resample_alg
            )
            layers = load_biomass_product(
                self.current_product,
                iface=self.iface,
                config=warp_config,
                progress_callback=update_progress,
            )
            if layers:
                self.txt_details.append(
                    f"<br><b style='color:green;'>✓ Successfully loaded on canvas ({len(layers)} layer(s)).</b>"
                )
        except Exception as err:
            QMessageBox.critical(self, "Load Error", f"Failed to load product:\n{err}")

        finally:
            QApplication.restoreOverrideCursor()
            self.btn_load_layer.setEnabled(True)
            self.btn_inspect.setEnabled(True)
            self.cmb_resample.setEnabled(True)
            self.btn_load_layer.setText("Load layer on canvas")


    def _create_search_tab(self) -> QWidget:
        """Build the MAAP STAC Catalog Search tab
        """
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # search filters group
        filters_box = QgsCollapsibleGroupBox("Search filters")
        filters_box.setSaveCollapsedState(False)
        filters_layout = QVBoxLayout(filters_box)

        # collection selector
        collection_layout = QHBoxLayout()
        collection_layout.addWidget(QLabel("<b>Collection:</b>"))
        self.cmb_collection = QComboBox()
        self.cmb_collection.addItem("All BIOMASS Collections", "ALL")
        for col in BIOMASS_COLLECTIONS:
            self.cmb_collection.addItem(col, col)
        self.cmb_collection.currentIndexChanged.connect(self._on_collection_changed)
        collection_layout.addWidget(self.cmb_collection, 1)
        filters_layout.addLayout(collection_layout)

        # product type, cycle and frame (filtered by the catalogue)
        product_layout = QHBoxLayout()
        product_layout.addWidget(QLabel("Product type:"))
        self.cmb_product_type = QComboBox()
        product_layout.addWidget(self.cmb_product_type, 1)
        filters_layout.addLayout(product_layout)

        cycle_frame_layout = QHBoxLayout()
        cycle_frame_layout.addWidget(QLabel("Cycle:"))
        self.cmb_cycle = QComboBox()
        cycle_frame_layout.addWidget(self.cmb_cycle, 1)
        cycle_frame_layout.addWidget(QLabel("Frame:"))
        self.spn_frame = QSpinBox()
        self.spn_frame.setRange(0, 999)
        self.spn_frame.setSpecialValueText("Any")
        self.spn_frame.setToolTip("Orbit frame number, e.g. 155 for F155 (WRS-11-155). 'Any' = no frame filter.")
        cycle_frame_layout.addWidget(self.spn_frame, 1)
        filters_layout.addLayout(cycle_frame_layout)
        self._on_collection_changed()

        # spatial extent filter
        filters_layout.addWidget(QLabel("<b>Spatial filter (Bounding box):</b>"))
        extent_btn_layout = QHBoxLayout()
        self.btn_canvas_extent = QPushButton("Use canvas extent")
        self.btn_canvas_extent.clicked.connect(self._use_canvas_extent)
        extent_btn_layout.addWidget(self.btn_canvas_extent)

        self.btn_clear_extent = QPushButton("Clear Extent")
        self.btn_clear_extent.clicked.connect(self._clear_canvas_extent)
        extent_btn_layout.addWidget(self.btn_clear_extent)
        filters_layout.addLayout(extent_btn_layout)

        self.lbl_extent_status = QLabel("<i>Extent: Global (no spatial filter)</i>")
        self.lbl_extent_status.setWordWrap(True)
        filters_layout.addWidget(self.lbl_extent_status)

        # filter by date
        self.chk_date_filter = QCheckBox("Filter by acquisition date")
        self.chk_date_filter.toggled.connect(self._toggle_date_filter)
        filters_layout.addWidget(self.chk_date_filter)

        date_layout = QHBoxLayout()
        date_layout.addWidget(QLabel("From:"))
        self.date_start = QDateEdit()
        self.date_start.setCalendarPopup(True)
        self.date_start.setDate(QDate(2026, 1, 1))
        self.date_start.setEnabled(False)
        date_layout.addWidget(self.date_start)

        date_layout.addWidget(QLabel("To:"))
        self.date_end = QDateEdit()
        self.date_end.setCalendarPopup(True)
        self.date_end.setDate(QDate.currentDate())
        self.date_end.setEnabled(False)
        date_layout.addWidget(self.date_end)
        filters_layout.addLayout(date_layout)

        # search button
        self.btn_search = QPushButton("Search MAAP catalog")
        self.btn_search.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_search.clicked.connect(self._on_search_clicked)

        layout.addWidget(filters_box)
        # outside the filters box, so it stays usable when the box is collapsed
        layout.addWidget(self.btn_search)

        # results summary
        self.lbl_search_summary = QLabel("<i>No search executed yet.</i>")
        self.lbl_search_summary.setWordWrap(True)
        layout.addWidget(self.lbl_search_summary)

        # footprints on/off (remembered across sessions)
        self.chk_show_footprints = QCheckBox("Show footprints on map")
        self.chk_show_footprints.setChecked(
            QgsSettings().value(SETTINGS_SHOW_FOOTPRINTS_KEY, True, type=bool)
        )
        self.chk_show_footprints.toggled.connect(self._on_show_footprints_toggled)
        layout.addWidget(self.chk_show_footprints)

        # results table
        self.tbl_results = QTableWidget()
        self.tbl_results.setColumnCount(len(RESULT_COLUMNS))
        self.tbl_results.setHorizontalHeaderLabels([header for header, _ in RESULT_COLUMNS])
        self.tbl_results.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_results.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.tbl_results.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        # every column can be dragged; the ID column starts with the width the others leave
        self.tbl_results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.tbl_results.itemSelectionChanged.connect(self._on_stac_item_selected)
        self.tbl_results.verticalHeader().setVisible(False)
        self.tbl_results.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + ROW_PADDING_PX)
        self.tbl_results.setMinimumHeight(RESULTS_MIN_HEIGHT)

        # product details, with the public browse image beside them
        details_widget = QWidget()
        details_layout = QVBoxLayout(details_widget)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addWidget(QLabel("<b>Selected product details:</b>"))
        details_row = QHBoxLayout()
        self.txt_stac_details = QTextEdit()
        self.txt_stac_details.setReadOnly(True)
        self.txt_stac_details.setMinimumHeight(DETAILS_HEIGHT)
        details_row.addWidget(self.txt_stac_details, 1)

        self.lbl_quicklook = QuicklookLabel(QUICKLOOK_WIDTH, DETAILS_HEIGHT)
        details_row.addWidget(self.lbl_quicklook)
        details_layout.addLayout(details_row)

        # draggable divider: the user decides how much room results and details get
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.tbl_results)
        splitter.addWidget(details_widget)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        # raster asset to load (e.g. forest height or quality layer)
        asset_layout = QHBoxLayout()
        asset_layout.addWidget(QLabel("Raster:"))
        self.cmb_stac_asset = QComboBox()
        self.cmb_stac_asset.setEnabled(False)
        asset_layout.addWidget(self.cmb_stac_asset, 1)
        layout.addLayout(asset_layout)

        # pagination & load buttons
        action_layout = QHBoxLayout()

        self.btn_prev_page = QPushButton("◀ Previous")
        self.btn_prev_page.setEnabled(False)
        self.btn_prev_page.clicked.connect(self._prev_page)
        action_layout.addWidget(self.btn_prev_page)

        self.btn_next_page = QPushButton("Next ▶")
        self.btn_next_page.setEnabled(False)
        self.btn_next_page.clicked.connect(self._next_page)
        action_layout.addWidget(self.btn_next_page)

        layout.addLayout(action_layout)

        # load (stream) & download buttons
        load_layout = QHBoxLayout()
        self.btn_load_stac_layer = QPushButton("Load to canvas")
        self.btn_load_stac_layer.setEnabled(False)
        self.btn_load_stac_layer.setStyleSheet("font-weight: bold;")
        self.btn_load_stac_layer.clicked.connect(self._load_stac_item)
        load_layout.addWidget(self.btn_load_stac_layer)

        self.btn_download_stac = QPushButton("Download")
        self.btn_download_stac.setEnabled(False)
        self.btn_download_stac.clicked.connect(self._download_stac_item)
        load_layout.addWidget(self.btn_download_stac)
        layout.addLayout(load_layout)

        # download progress (hidden when idle)
        self.download_progress_widget = QWidget()
        progress_layout = QVBoxLayout(self.download_progress_widget)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_download_status = QLabel()
        self.lbl_download_status.setWordWrap(True)
        progress_layout.addWidget(self.lbl_download_status)
        bar_layout = QHBoxLayout()
        self.download_progress_bar = QProgressBar()
        self.download_progress_bar.setRange(0, 100)
        bar_layout.addWidget(self.download_progress_bar, 1)
        self.btn_cancel_download = QPushButton("Cancel")
        self.btn_cancel_download.clicked.connect(self._cancel_download)
        bar_layout.addWidget(self.btn_cancel_download)
        progress_layout.addLayout(bar_layout)
        self.download_progress_widget.setVisible(False)
        layout.addWidget(self.download_progress_widget)

        return widget

    def _on_collection_changed(self, _index: int = -1) -> None:
        """Fill the product type and cycle lists with the collection's allowed values
        (disabled for 'All'; only 'Any' if the catalogue can't be reached)
        """
        collection = self.cmb_collection.currentData()
        tooltip = ""
        values: dict[str, list[str]] = {PRODUCT_TYPE_PROPERTY: [], CYCLE_PROPERTY: []}

        if collection == "ALL":
            tooltip = "Choose a single collection to filter by product type or cycle."
        elif collection in self.queryables_cache:
            values = self.queryables_cache[collection]
        else:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                values = self.queryables_client.queryables(collection)
                self.queryables_cache[collection] = values
            except Exception as err:
                logger.warning("Could not load the filter values of %s: %s", collection, err)
                tooltip = f"Could not load the allowed values from the MAAP catalogue ({err})."
            finally:
                QApplication.restoreOverrideCursor()

        for combo, prop in ((self.cmb_product_type, PRODUCT_TYPE_PROPERTY), (self.cmb_cycle, CYCLE_PROPERTY)):
            combo.clear()
            combo.addItem("Any", None)
            for value in values.get(prop, []):
                combo.addItem(value, value)
            combo.setEnabled(collection != "ALL")
            combo.setToolTip(tooltip if combo.count() == 1 else "")

    def _toggle_date_filter(self, enabled: bool) -> None:
        """Helper to enable or disable date edit pickers
        """
        self.date_start.setEnabled(enabled)
        self.date_end.setEnabled(enabled)

    def _use_canvas_extent(self) -> None:
        """Helper to extract current QGIS map canvas extent
        """
        canvas = self.iface.mapCanvas()
        extent = canvas.extent()
        src_crs = canvas.mapSettings().destinationCrs()
        dest_crs = QgsCoordinateReferenceSystem("EPSG:4326")

        try:
            transform = QgsCoordinateTransform(src_crs, dest_crs, QgsProject.instance())
            rect_wgs84 = transform.transformBoundingBox(extent)

            # clip coordinates to geographic lat/lon boundaries [-180, 180, -90, 90]
            min_lon = max(-180.0, min(180.0, rect_wgs84.xMinimum()))
            max_lon = max(-180.0, min(180.0, rect_wgs84.xMaximum()))
            min_lat = max(-90.0, min(90.0, rect_wgs84.yMinimum()))
            max_lat = max(-90.0, min(90.0, rect_wgs84.yMaximum()))

            self.search_bbox = (
                round(min_lon, 4),
                round(min_lat, 4),
                round(max_lon, 4),
                round(max_lat, 4),
            )
            self.lbl_extent_status.setText(
                f"<b style='color: #2e7d32;'>✓ Extent:</b> [{self.search_bbox[0]}, {self.search_bbox[1]} to {self.search_bbox[2]}, {self.search_bbox[3]}]"
            )
        except Exception as err:
            QMessageBox.warning(
                self,
                "Extent transform error",
                f"Could not transform canvas extent to WGS84: {err}",
            )


    def _clear_canvas_extent(self) -> None:
        """Helper to clear spatial bounding box filter
        """
        self.search_bbox = None
        self.lbl_extent_status.setText("<i>Extent: global (no spatial filter)</i>")


    def _on_search_clicked(self) -> None:
        """Helper to run fresh starting at record 1
        """
        self._execute_stac_search(start_record=1)


    def _prev_page(self) -> None:
        """Helper to fetch previous page of STAC search results
        """
        prev_record = max(1, self.current_start_record - 20)
        self._execute_stac_search(start_record=prev_record)


    def _next_page(self) -> None:
        """Fetch next page of STAC search results."""
        if self.next_start_record:
            self._execute_stac_search(start_record=self.next_start_record)


    def _execute_stac_search(self, start_record: int = 1) -> None:
        """Helper to run STAC query on ESA MAAP and populate
        results table
        """
        # define collections to query
        selected_code = self.cmb_collection.currentData()
        collections = (
            BIOMASS_COLLECTIONS if selected_code == "ALL" else (selected_code,)
        )

        # define temporal range
        datetime_range: str | None = None
        if self.chk_date_filter.isChecked():
            start_str = self.date_start.date().toString("yyyy-MM-dd")
            end_str = self.date_end.date().toString("yyyy-MM-dd")
            datetime_range = f"{start_str}T00:00:00Z/{end_str}T23:59:59Z"

        # update UI state (wait cursor)
        self.btn_search.setEnabled(False)
        self.lbl_search_summary.setText("<i>Querying ESA MAAP STAC catalog...</i>")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()

        try:
            result: STACSearchResult = self.stac_client.search(
                collections=collections,
                bbox=self.search_bbox,
                datetime_range=datetime_range,
                limit=20,
                start_record=start_record,
                product_type=self.cmb_product_type.currentData(),
                cycle=self.cmb_cycle.currentData(),
                frame=self.spn_frame.value() or None,
            )

            self.search_results = list(result.items)
            self.current_start_record = start_record
            self.next_start_record = result.next_start_record

            # populate results table
            self.tbl_results.setRowCount(0)
            for row_idx, item in enumerate(self.search_results):
                self.tbl_results.insertRow(row_idx)
                for column, (_, cell_text) in enumerate(RESULT_COLUMNS):
                    self.tbl_results.setItem(row_idx, column, QTableWidgetItem(cell_text(item)))
            self._fit_result_columns()

            # update summary and pagination controls
            end_record = start_record + result.number_returned - 1
            self.lbl_search_summary.setText(
                f"<b>Matched:</b> {result.number_matched} products. "
                f"<b>Showing:</b> {result.number_returned} (records {start_record}–{end_record})"
            )
            self.btn_prev_page.setEnabled(start_record > 1)
            self.btn_next_page.setEnabled(result.next_start_record is not None)

            # reset selection
            self.selected_stac_item = None
            self._fill_asset_combo(None)
            self.txt_stac_details.clear()
            self.lbl_quicklook.reset()
            if self.footprint_rubber_band:
                self.footprint_rubber_band.reset()

            # outline all products found in this page
            self._draw_result_footprints(self.search_results)

        except Exception as err:
            self.lbl_search_summary.setText(f"<b style='color: #c62828;'>Search failed: {err}</b>")
            QMessageBox.critical(
                self,
                "Search Error",
                f"Failed to query ESA MAAP STAC Catalog:\n{err}",
            )

        finally:
            QApplication.restoreOverrideCursor()
            self.btn_search.setEnabled(True)

    def _fit_result_columns(self) -> None:
        """Size the short columns to their contents and give the product ID the rest of the
        table width (long IDs end with '…'); the user can then drag any column
        """
        table = self.tbl_results
        for column in range(table.columnCount()):
            if column != ID_COLUMN:
                table.resizeColumnToContents(column)
        others = sum(table.columnWidth(c) for c in range(table.columnCount()) if c != ID_COLUMN)
        table.setColumnWidth(ID_COLUMN, max(table.viewport().width() - others, RESULTS_MIN_ID_WIDTH))

    def _on_stac_item_selected(self) -> None:
        """Helper to allow user to select a row in the results table
        """
        selected_rows = self.tbl_results.selectionModel().selectedRows()
        if not selected_rows:
            self.selected_stac_item = None
            self._fill_asset_combo(None)
            self.txt_stac_details.clear()
            self.lbl_quicklook.reset()
            if self.footprint_rubber_band:
                self.footprint_rubber_band.reset()
            return

        row = selected_rows[0].row()
        if row < 0 or row >= len(self.search_results):
            return

        item = self.search_results[row]
        self.selected_stac_item = item

        self._fill_asset_combo(item)

        # show metadata summary
        # TODO: add more useful metadata
        summary = [
            f"<b>Product ID:</b> {item.id}",
            f"<b>Collection:</b> {item.collection} | <b>Type:</b> {item.product_type}",
            f"<b>Acquisition:</b> {item.sensing_start} | <b>Cycle:</b> {item.cycle or 'N/A'}"
            f" | <b>Frame:</b> {item.frame or 'N/A'}",
            f"<b>Polarisations:</b> {', '.join(item.polarizations)} | <b>Orbit:</b> {item.orbit or 'N/A'}",
        ]
        rasters = item.raster_assets()
        if rasters:
            sizes = ", ".join(f"{a.name} {_format_size(a.file_size)}" for a in rasters)
            summary.append(f"<b>Rasters:</b> {sizes}")
        plan = item.download_plan()
        if plan:
            total, known = download_size(plan)
            size_text = _format_size(total) if known else f"at least {_format_size(total)}"
            status = " — <b style='color: #2e7d32;'>downloaded</b>" if self._is_downloaded(item) else ""
            summary.append(f"<b>Download:</b> {size_text} ({len(plan)} files){status}")
        if item.is_geocoded:
            summary.append("<b>Load:</b> stream from MAAP")
        else:
            summary.append(
                "<b>Load:</b> stream from MAAP, <i>approximate placement from GCPs "
                "(download + Warp tool for accurate georeferencing)</i>"
            )
        self.txt_stac_details.setHtml("<br>".join(summary))
        self.lbl_quicklook.show_url(item.quicklook_url)

        # draw footprint on QGIS canvas
        self._draw_footprint(item.geometry)

    def _fill_asset_combo(self, item: STACItem | None) -> None:
        """List the selected item's raster assets (with sizes) in the asset combo
        """
        self.cmb_stac_asset.clear()
        if item is not None:
            for asset in item.raster_assets():
                self.cmb_stac_asset.addItem(f"{asset.name} ({_format_size(asset.file_size)})", asset.name)
        self.cmb_stac_asset.setEnabled(self.cmb_stac_asset.count() > 1)
        self._update_load_button()


    def _update_load_button(self) -> None:
        """Enable loading only for a streamable item with a raster asset and a saved token
        """
        item = self.selected_stac_item
        has_token = bool(self.auth_manager.get_offline_token())
        can_load = item is not None and self.cmb_stac_asset.count() > 0

        self.btn_load_stac_layer.setEnabled(can_load and has_token)
        if can_load and not has_token:
            self.btn_load_stac_layer.setToolTip("Set your MAAP token in the Settings tab first.")
        else:
            self.btn_load_stac_layer.setToolTip("")

        # download: "Open" once the product is complete on disk (no token needed then)
        downloading = self.download_task is not None
        has_plan = item is not None and bool(item.download_plan())
        downloaded = has_plan and self._is_downloaded(item)
        self.btn_download_stac.setText("Open in Local Product Browser" if downloaded else "Download")
        self.btn_download_stac.setEnabled(has_plan and not downloading and (downloaded or has_token))
        if downloading:
            self.btn_download_stac.setToolTip("A download is already running.")
        elif has_plan and not downloaded and not has_token:
            self.btn_download_stac.setToolTip("Set your MAAP token in the Settings tab first.")
        elif has_plan and not downloaded:
            self.btn_download_stac.setToolTip(f"Download the product files into {download_root() / item.id}")
        else:
            self.btn_download_stac.setToolTip("")


    def _load_stac_item(self) -> None:
        """Stream the selected raster asset of the selected MAAP product to the canvas
        """
        item = self.selected_stac_item
        asset_key = self.cmb_stac_asset.currentData()
        if item is None or not asset_key:
            return

        self.btn_load_stac_layer.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            # make sure GDAL has a fresh token before opening the remote file
            self.auth_manager.get_access_token()
            layer = stream_stac_asset(item, asset_key)
            self.iface.messageBar().pushMessage(
                "BIOMASS Gateway", f"Loaded {layer.name()}", level=Qgis.MessageLevel.Success, duration=5
            )
        except MaapError as err:
            self.iface.messageBar().pushMessage(
                "BIOMASS Gateway", str(err), level=Qgis.MessageLevel.Warning, duration=10
            )
        except Exception as err:
            logger.exception("Loading %s of %s failed", asset_key, item.id)
            self.iface.messageBar().pushMessage(
                "BIOMASS Gateway", f"Could not load {asset_key}: {err}", level=Qgis.MessageLevel.Critical, duration=10
            )
        finally:
            QApplication.restoreOverrideCursor()
            self._update_load_button()


    def _is_downloaded(self, item: STACItem) -> bool:
        """True if every product file is complete in the download folder
        """
        plan = item.download_plan()
        return bool(plan) and not missing_files(plan, download_root() / item.id)


    def _download_stac_item(self) -> None:
        """Download the selected product in the background (or open it if already downloaded)
        """
        item = self.selected_stac_item
        if item is None or self.download_task is not None:
            return

        plan = item.download_plan()
        product_dir = download_root() / item.id
        missing = missing_files(plan, product_dir)
        if not missing:
            self._open_in_local_browser(product_dir)
            return

        # confirm size and destination before starting
        total, known = download_size(missing)
        size_text = _format_size(total) if known else f"at least {_format_size(total)}"
        resumed = len(plan) - len(missing)
        resume_note = f"\n{resumed} of {len(plan)} files are already downloaded." if resumed else ""
        answer = QMessageBox.question(
            self,
            "Download BIOMASS product",
            f"Download {size_text} ({len(missing)} files) of\n{item.id}\n\ninto\n{product_dir}?"
            f"{resume_note}\n\nThe download runs in the background: you can keep working in QGIS.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            token = self.auth_manager.get_access_token()
        except Exception as err:
            token = None
            logger.warning(f"Could not get a MAAP access token: {err}")
        if not token:
            self.iface.messageBar().pushMessage(
                "BIOMASS Gateway", "No valid MAAP token: check it in the Settings tab.",
                level=Qgis.MessageLevel.Warning, duration=10,
            )
            return

        task = ProductDownloadTask(item.id, plan, product_dir, token, on_finished=self._on_download_finished)
        task.progressChanged.connect(self._on_download_progress)
        self.download_task = task
        self.download_progress_bar.setValue(0)
        self.lbl_download_status.setText(f"Downloading <b>{item.id}</b>…")
        self.btn_cancel_download.setEnabled(True)
        self.download_progress_widget.setVisible(True)
        self._update_load_button()
        QgsApplication.taskManager().addTask(task)


    def _on_download_progress(self, value: float) -> None:
        """Update the progress bar (GUI thread, from QgsTask.progressChanged)
        """
        task = self.download_task
        if task is None:
            return
        self.download_progress_bar.setValue(int(value))
        progress = task.last_progress
        if progress is not None:
            self.lbl_download_status.setText(
                f"Downloading <b>{task.item_id}</b><br>"
                f"{_format_size(progress.bytes_done)} of {_format_size(progress.bytes_total)}"
                f" — file {min(progress.files_done + 1, progress.files_total)} of {progress.files_total}"
                + (f"<br><i>{progress.status}</i>" if progress.status else "")
            )


    def _cancel_download(self) -> None:
        """Ask the running download to stop
        """
        if self.download_task is not None:
            self.btn_cancel_download.setEnabled(False)
            self.lbl_download_status.setText("Canceling…")
            self.download_task.cancel()


    def _on_download_finished(self, task: ProductDownloadTask, ok: bool) -> None:
        """Report the download outcome (GUI thread)
        """
        self.download_task = None
        self.download_progress_widget.setVisible(False)
        bar = self.iface.messageBar()

        if ok:
            message = bar.createMessage("BIOMASS Gateway", f"Downloaded {task.item_id}")
            btn_open = QPushButton("Open in Local Product Browser")
            btn_open.clicked.connect(lambda: self._open_in_local_browser(task.product_dir))
            message.layout().addWidget(btn_open)
            bar.pushWidget(message, Qgis.MessageLevel.Success, 15)
        elif task.canceled_by_user:
            bar.pushMessage(
                "BIOMASS Gateway",
                f"Download of {task.item_id} canceled. Completed files are kept: downloading again resumes.",
                level=Qgis.MessageLevel.Info, duration=8,
            )
        else:
            bar.pushMessage(
                "BIOMASS Gateway",
                f"Download of {task.item_id} failed: {task.error}. Downloading again resumes where it stopped.",
                level=Qgis.MessageLevel.Warning, duration=15,
            )

        # refresh the selected product's details (e.g. "downloaded") and buttons
        if self.selected_stac_item is not None:
            self._on_stac_item_selected()
        else:
            self._update_load_button()


    def _open_in_local_browser(self, product_dir: Path) -> None:
        """Show a downloaded product in the Local Product Browser tab
        """
        self.tabs.setCurrentIndex(0)
        self.file_widget.blockSignals(True)
        self.file_widget.setFilePath(str(product_dir))
        self.file_widget.blockSignals(False)
        self._inspect_folder(product_dir)


    def _ensure_rubber_bands(self) -> None:
        """Create the canvas footprint overlays: one for all search results,
        one for the selected product (created second, so drawn on top)
        """
        canvas = self.iface.mapCanvas()
        if not self.results_rubber_band:
            self.results_rubber_band = QgsRubberBand(canvas, Qgis.GeometryType.Polygon)
            # outline only: show where products are without hiding the map
            self.results_rubber_band.setColor(QColor(255, 140, 0, 0))
            self.results_rubber_band.setStrokeColor(QColor(255, 140, 0, 160))
            self.results_rubber_band.setWidth(1)

        if not self.footprint_rubber_band:
            self.footprint_rubber_band = QgsRubberBand(canvas, Qgis.GeometryType.Polygon)
            # use orange fill with some transparency & solid orange outline
            self.footprint_rubber_band.setColor(QColor(255, 140, 0, 70))
            self.footprint_rubber_band.setStrokeColor(QColor(255, 140, 0, 230))
            self.footprint_rubber_band.setWidth(2)

        visible = self.chk_show_footprints.isChecked()
        self.results_rubber_band.setVisible(visible)
        self.footprint_rubber_band.setVisible(visible)


    def _on_show_footprints_toggled(self, checked: bool) -> None:
        """Show or hide all footprint overlays, and remember the choice
        """
        QgsSettings().setValue(SETTINGS_SHOW_FOOTPRINTS_KEY, checked)
        for band in (self.results_rubber_band, self.footprint_rubber_band):
            if band:
                band.setVisible(checked)


    def _footprint_in_canvas_crs(self, geometry_dict: dict) -> QgsGeometry | None:
        """Convert a STAC GeoJSON footprint (EPSG:4326) to a geometry in the canvas CRS
        """
        if not geometry_dict:
            return None
        try:
            geom = QgsJsonUtils.geometryFromGeoJson(json.dumps(geometry_dict))
            if not geom or geom.isEmpty():
                return None
            src_crs = QgsCoordinateReferenceSystem("EPSG:4326")
            dest_crs = self.iface.mapCanvas().mapSettings().destinationCrs()
            if src_crs != dest_crs:
                geom.transform(QgsCoordinateTransform(src_crs, dest_crs, QgsProject.instance()))
            return geom
        except Exception as err:
            logger.warning(f"Could not convert footprint to canvas CRS: {err}")
            return None


    def _draw_footprint(self, geometry_dict: dict) -> None:
        """Helper to highlight the selected STAC item footprint on the QGIS canvas
        """
        self._ensure_rubber_bands()
        self.footprint_rubber_band.reset()
        geom = self._footprint_in_canvas_crs(geometry_dict)
        if geom is not None:
            self.footprint_rubber_band.setToGeometry(geom, None)


    def _draw_result_footprints(self, items: list[STACItem]) -> None:
        """Outline the footprints of all products in the current results page
        """
        self._ensure_rubber_bands()
        self.results_rubber_band.reset()
        geoms = [g for g in (self._footprint_in_canvas_crs(item.geometry) for item in items) if g is not None]
        if geoms:
            self.results_rubber_band.setToGeometry(QgsGeometry.collectGeometry(geoms), None)


    def _create_settings_tab(self) -> QWidget:
        """Build the Setting tab UI (for MAAP credential management)."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # section header
        layout.addWidget(QLabel("<b>ESA MAAP authentication:</b>"))
        desc = QLabel("Configure your MAAP access")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # token input (configured as a password field)
        self.edit_token = QLineEdit()
        self.edit_token.setEchoMode(QLineEdit.Password)
        self.edit_token.setPlaceholderText("Paste Bearer token here")

        # pre-populate fields if a token already exists in QgsSettings
        existing_token = self.auth_manager.get_offline_token()
        if existing_token:
            self.edit_token.setText(existing_token)
        layout.addWidget(self.edit_token)

        # action buttons layout
        btn_layout = QHBoxLayout()

        # toggle buttons to hide token chars
        self.btn_toggle_token = QPushButton("Show token")
        self.btn_toggle_token.setCheckable(True)
        self.btn_toggle_token.clicked.connect(self._toggle_token_visibility)
        btn_layout.addWidget(self.btn_toggle_token)

        # save button to commit to QgsSettings and update gdal configs
        self.btn_save_token = QPushButton("Save token")
        self.btn_save_token.clicked.connect(self._save_token)
        btn_layout.addWidget(self.btn_save_token)

        # clear button (delete from QgsSettings and resets GDAL
        self.btn_clear_token = QPushButton("Clear token")
        self.btn_clear_token.clicked.connect(self._clear_token)
        btn_layout.addWidget(self.btn_clear_token)

        layout.addLayout(btn_layout)

        # test authentication button
        self.btn_test_auth = QPushButton("Test authentication")
        self.btn_test_auth.clicked.connect(self._test_auth)
        layout.addWidget(self.btn_test_auth)

        # display feedback of the authentication test
        self.lbl_auth_status = QLabel()
        self.lbl_auth_status.setWordWrap(True)
        if existing_token:
            self.lbl_auth_status.setText(
                "<i>Token loaded from QGIS settings. Click 'Test authentication' to verify.</i>"
            )
        else:
            self.lbl_auth_status.setText(
                "<i style='color: gray;'>No token configured.</i>"
            )
        layout.addWidget(self.lbl_auth_status)

        # download folder
        layout.addSpacing(12)
        layout.addWidget(QLabel("<b>Downloads:</b>"))
        download_desc = QLabel("MAAP products are downloaded here, one subfolder per product.")
        download_desc.setWordWrap(True)
        layout.addWidget(download_desc)
        self.download_dir_widget = QgsFileWidget()
        self.download_dir_widget.setStorageMode(QgsFileWidget.StorageMode.GetDirectory)
        self.download_dir_widget.setFilePath(str(download_root()))
        self.download_dir_widget.fileChanged.connect(self._on_download_dir_changed)
        layout.addWidget(self.download_dir_widget)

        # move all controls to the top of the tab
        layout.addStretch()

        return widget


    def _on_download_dir_changed(self, path: str) -> None:
        """Remember the download folder (empty resets to the default)
        """
        QgsSettings().setValue(SETTINGS_DOWNLOAD_DIR_KEY, path.strip())
        if self.selected_stac_item is not None:
            self._on_stac_item_selected()


    def _toggle_token_visibility(self):
        """Helper to toggle QLineEdit between Password (masked)
        and Normal (plain text) modes
        """
        if self.btn_toggle_token.isChecked():
            self.edit_token.setEchoMode(QLineEdit.Normal)
            self.btn_toggle_token.setText("Hide token")
        else:
            self.edit_token.setEchoMode(QLineEdit.Password)
            self.btn_toggle_token.setText("Show token")


    def _save_token(self):
        """Helper to save the token (if a valid one is provided)
        """
        token = self.edit_token.text().strip()
        if not token:
            QMessageBox.warning(
                self,
                "Empty token",
                "Please enter or paste a valid Bearer token before saving."
            )
            return

        self.auth_manager.save_offline_token(token)
        self.lbl_auth_status.setText("<b style='color: #2e7d32;'>✓ Token saved.</b>")
        self._update_load_button()


    def _clear_token(self):
        """Helper to clear the token from the settings and
        reset the input field
        """
        self.auth_manager.clear_token()
        self.edit_token.clear()
        self.lbl_auth_status.setText("<b style='color: gray;'>✓ Token cleared.</b>")
        self._update_load_button()


    def _test_auth(self):
        token = self.edit_token.text().strip()
        if not token:
            QMessageBox.warning(
                self,
                "No token provided",
                "Please enter a token to test."
            )
            return

        # disable button and display wait cursor (to prevent repeated clicks)
        self.btn_test_auth.setEnabled(False)
        self.lbl_auth_status.setText("<i>Validating token with ESA MAAP Keycloak...</i>")

        # run validation
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()

        try:
            result: AuthValidationResult = self.auth_manager.validate_token(token)
            if result.is_valid:
                self.lbl_auth_status.setText(f"<b style='color: #2e7d32;'>{result.message}</b>")
                self.auth_manager.save_offline_token(token)
            else:
                self.lbl_auth_status.setText(f"<b style='color: #c62828;'>{result.message}</b>")

        except Exception as e:
            self.lbl_auth_status.setText(f"<b style='color: #c62828;'>Error: {e}</b>")

        finally:
            QApplication.restoreOverrideCursor()
            self.btn_test_auth.setEnabled(True)
            self._update_load_button()


    def _refresh_access_token(self) -> None:
        """Refresh the MAAP access token shortly before it expires (timer slot)
        """
        if not self.auth_manager.get_offline_token():
            return
        try:
            self.auth_manager.get_access_token(min_validity_s=TOKEN_REFRESH_MARGIN_S)
        except Exception as err:
            # network hiccup or revoked token: retry on next tick
            logger.warning(f"MAAP access token refresh failed: {err}")


    def cleanup(self) -> None:
        """Release canvas overlays and stop a running download (plugin unload)
        """
        if self.download_task is not None:
            # the dock is going away: do not call back into it
            self.download_task.on_finished = None
            self.download_task.cancel()
            self.download_task = None
        self.lbl_quicklook.cancel()
        self.clear_canvas_overlays()


    def clear_canvas_overlays(self) -> None:
        """Remove footprint outlines from the map canvas
        (on close, and on plugin unload, where no close event is sent)
        """
        for band in (self.footprint_rubber_band, self.results_rubber_band):
            if band:
                band.reset()
                self.iface.mapCanvas().scene().removeItem(band)
        self.footprint_rubber_band = None
        self.results_rubber_band = None


    def closeEvent(self, event) -> None:
        """Clean up map canvas decorations when panel is closed
        """
        self.clear_canvas_overlays()
        super().closeEvent(event)
