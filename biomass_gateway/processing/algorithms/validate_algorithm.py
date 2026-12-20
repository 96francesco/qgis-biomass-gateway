"""
QGIS Processing algorithms for validation:
- Validate a BIOMASS product raster against a reference raster (e.g. L2A forest height vs a canopy height map).
- Gamma0 stability across range over a uniform target (calibration check).
"""

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeatureRequest,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterBand,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
)

from ...core.exceptions import ValidationError
from ..validation import plot, raster_io
from ..validation.runner import ValidationConfig, format_gamma_summary, run_gamma_stability, run_validation


def _aoi_wkt(alg, parameters, name, context, target_crs) -> str | None:
    """Union of the AOI features, reprojected to ``target_crs``, as WKT (None if no AOI given)."""
    source = alg.parameterAsSource(parameters, name, context)
    if source is None:
        return None
    request = QgsFeatureRequest().setDestinationCrs(target_crs, context.transformContext())
    geoms = [f.geometry() for f in source.getFeatures(request) if f.hasGeometry()]
    if not geoms:
        raise QgsProcessingException("The area of interest layer has no geometries.")
    return QgsGeometry.unaryUnion(geoms).asWkt()


def _parse_thresholds(text: str | None) -> tuple[float, ...]:
    try:
        return tuple(float(v) for v in (text or "").replace(";", ",").split(",") if v.strip())
    except ValueError as err:
        raise QgsProcessingException(f"Invalid quality thresholds '{text}': use numbers separated by commas.") from err


def _progress(feedback):
    def cb(fraction: float, message: str) -> None:
        if feedback.isCanceled():
            raise QgsProcessingException("Canceled by user.")
        feedback.setProgress(int(fraction * 100))
        if message:
            feedback.pushInfo(message)

    return cb


class ValidateProductAlgorithm(QgsProcessingAlgorithm):
    """Compare a BIOMASS product raster with a reference raster on the product grid."""

    PRODUCT = "PRODUCT"
    PRODUCT_BAND = "PRODUCT_BAND"
    QUALITY = "QUALITY"
    REFERENCE = "REFERENCE"
    REFERENCE_BAND = "REFERENCE_BAND"
    AOI = "AOI"
    RESAMPLING = "RESAMPLING"
    MIN_REFERENCE = "MIN_REFERENCE"
    MAX_QUALITY = "MAX_QUALITY"
    TOLERANCE = "TOLERANCE"
    BIN_WIDTH = "BIN_WIDTH"
    UNIT = "UNIT"
    QUALITY_SWEEP = "QUALITY_SWEEP"
    BLOCK_SIZE = "BLOCK_SIZE"
    MIN_VALID_FRACTION = "MIN_VALID_FRACTION"
    OUTPUT_DIFF = "OUTPUT_DIFF"
    OUTPUT_CSV = "OUTPUT_CSV"
    OUTPUT_SUMMARY = "OUTPUT_SUMMARY"
    OUTPUT_PLOT = "OUTPUT_PLOT"

    RESAMPLING_KEYS = list(raster_io.RESAMPLING_METHODS)
    RESAMPLING_CHOICES = ["Mean", "Median", "Maximum", "Third quartile (Q3)"]

    def createInstance(self):
        return ValidateProductAlgorithm()

    def name(self) -> str:
        return "validate_product"

    def displayName(self) -> str:
        return "Validate BIOMASS product against reference raster"

    def group(self) -> str:
        return "Validation"

    def groupId(self) -> str:
        return "validation"

    def shortHelpString(self) -> str:
        return (
            "Compares a BIOMASS product raster (e.g. L2A forest height, or a MAAP layer streamed from the dock) "
            "with a reference raster (e.g. the ETH 2020 10 m canopy height map, airborne lidar heights).\n\n"
            "The reference is aggregated onto the product grid (mean, median, max or Q3 of the reference pixels in "
            "each product cell). Cells are dropped when either value is nodata, the reference is below the minimum "
            "reference value, the cell is outside the area of interest, or the quality value is at or above the "
            "maximum quality (lower is better for the L2A FH quality layer).\n\n"
            "Block size > 1 averages product and reference over N×N product cells after filtering and before "
            "comparing. L2A forest height is posted on a ~93 m (3 arc-second) grid but defined at 4 ha (~200 m), "
            "so neighbouring cells are correlated; a block size of 2 (~185 m, ~3.4 ha) brings n closer to the number "
            "of independent cells and averages out random error in both rasters. A block is kept only if enough of "
            "its cells passed the filters (minimum valid share, default 50%).\n\n"
            "With a quality raster, a sensitivity table repeats the statistics for several maximum-quality "
            "thresholds (default 10, 20, 50, 100), to show how much the quality layer explains the error.\n\n"
            "Reports n, bias (product − reference), RMSE, relative RMSE, MAE, R² (squared Pearson), the regression slope "
            "and intercept (product on reference), a baseline RMSE (that of a constant map at the mean reference "
            "value: a product RMSE close to it means little skill in a uniform scene), the share of "
            "cells within ±tolerance of the reference, and bias/RMSE per reference bin, following the CEOS LPV "
            "biomass protocol. Defaults match ESA's forest height requirement (within 30% for stands taller than "
            "10 m, quality index below 20). For other variables (e.g. AGB in t/ha) change the thresholds and unit.\n\n"
            "Outputs: difference raster, CSV of paired cells, text summary and, if matplotlib is installed, a "
            "scatter plot."
        )

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.PRODUCT, "BIOMASS product raster"))
        self.addParameter(
            QgsProcessingParameterBand(self.PRODUCT_BAND, "Product band", defaultValue=1, parentLayerParameterName=self.PRODUCT)
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.QUALITY, "Quality raster (e.g. L2A FH quality) [optional]", optional=True)
        )
        self.addParameter(QgsProcessingParameterRasterLayer(self.REFERENCE, "Reference raster"))
        self.addParameter(
            QgsProcessingParameterBand(
                self.REFERENCE_BAND, "Reference band", defaultValue=1, parentLayerParameterName=self.REFERENCE
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.AOI, "Area of interest [optional]", [QgsProcessing.TypeVectorPolygon], optional=True
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.RESAMPLING, "Aggregation of reference pixels per product cell", options=self.RESAMPLING_CHOICES,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_REFERENCE, "Minimum reference value (cells below are excluded)",
                type=QgsProcessingParameterNumber.Double, defaultValue=10.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_QUALITY, "Maximum quality value (cells at or above are excluded)",
                type=QgsProcessingParameterNumber.Double, defaultValue=20.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.TOLERANCE, "Accuracy tolerance (% of reference)",
                type=QgsProcessingParameterNumber.Double, defaultValue=30.0, minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BLOCK_SIZE, "Block size: average N×N product cells before comparing (1 = off)",
                type=QgsProcessingParameterNumber.Integer, defaultValue=1, minValue=1,
            )
        )
        min_valid = QgsProcessingParameterNumber(
            self.MIN_VALID_FRACTION, "Minimum share of valid cells per block (%)",
            type=QgsProcessingParameterNumber.Double, defaultValue=50.0, minValue=0.0, maxValue=100.0,
        )
        min_valid.setFlags(min_valid.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(min_valid)
        bin_width = QgsProcessingParameterNumber(
            self.BIN_WIDTH, "Reference bin width", type=QgsProcessingParameterNumber.Double, defaultValue=10.0,
            minValue=0.000001,
        )
        bin_width.setFlags(bin_width.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(bin_width)
        unit = QgsProcessingParameterString(self.UNIT, "Unit label", defaultValue="m")
        unit.setFlags(unit.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(unit)
        sweep = QgsProcessingParameterString(
            self.QUALITY_SWEEP,
            "Quality thresholds for the sensitivity table (comma-separated; empty to skip)",
            defaultValue="10,20,50,100",
            optional=True,
        )
        sweep.setFlags(sweep.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(sweep)

        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_DIFF, "Difference (product − reference)"))
        self.addParameter(
            QgsProcessingParameterFileDestination(self.OUTPUT_CSV, "Paired cell values", fileFilter="CSV files (*.csv)")
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_SUMMARY, "Statistics summary", fileFilter="Text files (*.txt)", optional=True,
                createByDefault=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_PLOT, "Scatter plot (needs matplotlib)", fileFilter="PNG files (*.png)", optional=True,
                createByDefault=plot.matplotlib_available(),
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        product = self.parameterAsRasterLayer(parameters, self.PRODUCT, context)
        reference = self.parameterAsRasterLayer(parameters, self.REFERENCE, context)
        quality = self.parameterAsRasterLayer(parameters, self.QUALITY, context)
        if product is None or reference is None:
            raise QgsProcessingException("Product and reference rasters are required.")

        cfg = ValidationConfig(
            resampling=self.RESAMPLING_KEYS[self.parameterAsEnum(parameters, self.RESAMPLING, context)],
            min_reference=self.parameterAsDouble(parameters, self.MIN_REFERENCE, context),
            max_quality=self.parameterAsDouble(parameters, self.MAX_QUALITY, context),
            tolerance=self.parameterAsDouble(parameters, self.TOLERANCE, context) / 100.0,
            bin_width=self.parameterAsDouble(parameters, self.BIN_WIDTH, context),
            product_band=self.parameterAsInt(parameters, self.PRODUCT_BAND, context) or 1,
            reference_band=self.parameterAsInt(parameters, self.REFERENCE_BAND, context) or 1,
            unit=self.parameterAsString(parameters, self.UNIT, context) or "",
            quality_sweep=_parse_thresholds(self.parameterAsString(parameters, self.QUALITY_SWEEP, context)),
            block_size=self.parameterAsInt(parameters, self.BLOCK_SIZE, context) or 1,
            min_valid_fraction=self.parameterAsDouble(parameters, self.MIN_VALID_FRACTION, context) / 100.0,
        )
        aoi_wkt = _aoi_wkt(self, parameters, self.AOI, context, product.crs())

        diff_path = self.parameterAsOutputLayer(parameters, self.OUTPUT_DIFF, context)
        csv_path = self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)
        summary_path = self.parameterAsFileOutput(parameters, self.OUTPUT_SUMMARY, context) or None
        plot_path = self.parameterAsFileOutput(parameters, self.OUTPUT_PLOT, context) or None

        feedback.pushInfo(f"Product   : {product.source()}")
        feedback.pushInfo(f"Reference : {reference.source()}")
        if quality is not None:
            feedback.pushInfo(f"Quality   : {quality.source()}")
        try:
            result = run_validation(
                product.source(),
                reference.source(),
                quality_source=quality.source() if quality is not None else None,
                aoi_wkt=aoi_wkt,
                config=cfg,
                diff_path=diff_path,
                csv_path=csv_path,
                summary_path=summary_path,
                plot_path=plot_path,
                progress=_progress(feedback),
            )
        except ValidationError as err:
            raise QgsProcessingException(f"Validation failed: {err}") from err

        feedback.pushInfo("\n" + result.summary)
        if plot_path and not result.plot_written:
            feedback.reportError("matplotlib is not installed: the scatter plot was skipped.", fatalError=False)

        m = result.metrics
        outputs = {
            self.OUTPUT_DIFF: diff_path,
            self.OUTPUT_CSV: csv_path,
            "N": m.n,
            "BIAS": m.bias,
            "RMSE": m.rmse,
            "RRMSE": m.rrmse,
            "MAE": m.mae,
            "R2": m.r2,
            "SLOPE": m.slope,
            "INTERCEPT": m.intercept,
            "BASELINE_RMSE": m.baseline_rmse,
            "FRAC_WITHIN_TOLERANCE": m.frac_within_tolerance,
        }
        if summary_path:
            outputs[self.OUTPUT_SUMMARY] = summary_path
        if result.plot_written:
            outputs[self.OUTPUT_PLOT] = plot_path
        return outputs


class Gamma0StabilityAlgorithm(QgsProcessingAlgorithm):
    """Gamma0 statistics in range bins over a uniform target (e.g. intact tropical forest)."""

    INPUT = "INPUT"
    AOI = "AOI"
    N_BINS = "N_BINS"
    MIN_BIN_FRACTION = "MIN_BIN_FRACTION"
    OUTPUT_CSV = "OUTPUT_CSV"

    def createInstance(self):
        return Gamma0StabilityAlgorithm()

    def name(self) -> str:
        return "gamma0_stability"

    def displayName(self) -> str:
        return "Gamma0 stability report"

    def group(self) -> str:
        return "Validation"

    def groupId(self) -> str:
        return "validation"

    def shortHelpString(self) -> str:
        return (
            "Calibration check over a uniform distributed target. Over dense, intact tropical forest, well-calibrated "
            "gamma0 should be flat across incidence angle.\n\n"
            "Input: a gamma0 (dB) raster from 'Calibrate to Gamma0', before warping. In radar geometry range runs "
            "along the columns, so column bins stand in for incidence-angle bins. The area of interest (drawn on the "
            "map) is mapped into radar geometry through the raster's GCPs.\n\n"
            "Reports, per polarisation, the mean and standard deviation of gamma0 in each range bin (means averaged "
            "in linear power), plus the flatness: the maximum minus the minimum of the bin means. Values of about "
            "0.5 dB or less indicate a stable calibration.\n\n"
            "Bins holding fewer pixels than the minimum share of the median bin (default 50%), typically where the "
            "AOI edge only clips the swath, are listed in the CSV but left out of the flatness."
        )

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT, "Gamma0 raster (dB, radar geometry)"))
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.AOI, "Area of interest over uniform forest [optional]", [QgsProcessing.TypeVectorPolygon],
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.N_BINS, "Number of range bins", type=QgsProcessingParameterNumber.Integer, defaultValue=20,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_BIN_FRACTION,
                "Minimum pixels per bin, as % of the median bin (sparser bins are left out of the flatness)",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=50.0,
                minValue=0.0,
                maxValue=100.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(self.OUTPUT_CSV, "Range bin statistics", fileFilter="CSV files (*.csv)")
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = self.parameterAsRasterLayer(parameters, self.INPUT, context)
        if layer is None:
            raise QgsProcessingException("A gamma0 raster is required.")
        source = layer.source()
        csv_path = self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)
        n_bins = self.parameterAsInt(parameters, self.N_BINS, context)
        min_bin_fraction = self.parameterAsDouble(parameters, self.MIN_BIN_FRACTION, context) / 100.0

        try:
            aoi_wkt = None
            if parameters.get(self.AOI):
                crs = QgsCoordinateReferenceSystem.fromWkt(raster_io.raster_crs_wkt(source))
                if not crs.isValid():
                    raise QgsProcessingException("The gamma0 raster has no CRS or GCP CRS to map the AOI into.")
                aoi_wkt = _aoi_wkt(self, parameters, self.AOI, context, crs)
            results = run_gamma_stability(
                source,
                aoi_wkt,
                n_bins=n_bins,
                csv_path=csv_path,
                min_bin_fraction=min_bin_fraction,
                progress=_progress(feedback),
            )
        except ValidationError as err:
            raise QgsProcessingException(f"Gamma0 stability report failed: {err}") from err

        feedback.pushInfo("\n" + format_gamma_summary(results))
        outputs = {self.OUTPUT_CSV: csv_path}
        for name, res in results.items():
            outputs[f"FLATNESS_DB_{name}"] = res.flatness_db
            outputs[f"MEAN_DB_{name}"] = res.mean_db
        return outputs
