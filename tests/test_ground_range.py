"""
Tests for ground-range geolocation support (L1B DGM), using values from a real
BIOMASS DGM annotation (BIO_S3_DGM__1S_20261114T163351_..._F167_02_E0X197).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from biomass_gateway.georeferencing.ground_range import (
    parse_ground_range_conversion,
    resample_grid_to_columns,
)

FIRST_SAMPLE_TIME = 0.00512331023256786
LAST_SAMPLE_TIME = 0.005321268034505984
N_COLUMNS = 2236

# slantRangeTimeRGC axis of the real LUT (782 values, regular step)
LUT_RANGE_TIMES = 0.005119080383578197 + np.arange(782) * (0.005119344751393985 - 0.005119080383578197)

CONVERSION_XML = """
<coordinateConversion>
  <azimuthTime>{time}</azimuthTime>
  <t0 units="s">0.00512331023094018</t0>
  <sr0 units="m">767964.8836150521</sr0>
  <slantToGroundCoefficients count="5">2470604.3404150996 4.483258962146939e+16 -1.48086603394265e+19 1.1974821225995486e+22 -7.87730943084757e+24</slantToGroundCoefficients>
  <gr0 units="m">0.0</gr0>
  <groundToSlantCoefficients count="5">{coeffs}</groundToSlantCoefficients>
</coordinateConversion>
"""
REAL_G2S = "0.00512331023256786 3.34337505393827e-09 3.70539004112942e-15 -2.44113353928724e-21 4.38385152508612e-28"


def _annotation(projection: str = "Ground Range", conversions: str | None = None) -> ET.Element:
    if conversions is None:
        conversions = CONVERSION_XML.format(time="2026-11-14T16:33:51.105988", coeffs=REAL_G2S)
    return ET.fromstring(f"""
<product>
  <sarImage>
    <firstSampleSlantRangeTime>{FIRST_SAMPLE_TIME}</firstSampleSlantRangeTime>
    <lastSampleSlantRangeTime>{LAST_SAMPLE_TIME}</lastSampleSlantRangeTime>
    <firstLineAzimuthTime>2026-11-14T16:33:51.105988</firstLineAzimuthTime>
    <lastLineAzimuthTime>2026-11-14T16:34:11.404378</lastLineAzimuthTime>
    <rangePixelSpacing>25.0</rangePixelSpacing>
    <numberOfSamples>{N_COLUMNS}</numberOfSamples>
    <projection>{projection}</projection>
  </sarImage>
  <coordinateConversionList>{conversions}</coordinateConversionList>
</product>""")


def test_slant_range_product_needs_no_conversion() -> None:
    assert parse_ground_range_conversion(_annotation(projection="Slant Range")) is None


def test_first_and_last_sample_map_to_image_edges() -> None:
    conversion = parse_ground_range_conversion(_annotation())
    columns = conversion.columns_for_slant_times(np.array([FIRST_SAMPLE_TIME, LAST_SAMPLE_TIME]))

    assert columns[0] == pytest.approx(0.0, abs=1e-3)
    assert columns[1] == pytest.approx(N_COLUMNS - 1, abs=1e-3)


def test_lut_spans_the_whole_image_width() -> None:
    """The real LUT covers columns ~-51..2281; the old linear mapping gave ~-25..1213."""
    columns = parse_ground_range_conversion(_annotation()).columns_for_slant_times(LUT_RANGE_TIMES)

    assert columns[0] == pytest.approx(-50.7, abs=0.2)
    assert columns[-1] == pytest.approx(2280.8, abs=0.2)
    assert np.all(np.diff(columns) > 0)
    # non-linear: columns per LUT step shrink from near to far range
    steps = np.diff(columns)
    assert steps[0] > steps[-1] + 0.2


def test_round_trip_ground_to_slant() -> None:
    conversion = parse_ground_range_conversion(_annotation())
    columns = np.array([0.0, 500.0, 1117.5, 2235.0])
    times = conversion.slant_time(columns * conversion.pixel_spacing)
    np.testing.assert_allclose(conversion.columns_for_slant_times(times), columns, atol=1e-6)


def test_conversion_nearest_scene_centre_is_used() -> None:
    far_from_centre = CONVERSION_XML.format(time="2026-11-14T16:33:51.105988", coeffs="0.005 1e-09")
    at_centre = CONVERSION_XML.format(time="2026-11-14T16:34:01.2", coeffs=REAL_G2S)
    conversion = parse_ground_range_conversion(_annotation(conversions=far_from_centre + at_centre))
    assert conversion.coefficients[1] == pytest.approx(3.34337505393827e-09)


def test_missing_coefficients_raise() -> None:
    with pytest.raises(ValueError):
        parse_ground_range_conversion(_annotation(conversions=""))


def test_resample_grid_puts_values_at_true_columns() -> None:
    """A grid whose value equals its true image column must resample to the target columns."""
    lut_columns = parse_ground_range_conversion(_annotation()).columns_for_slant_times(LUT_RANGE_TIMES)
    grid = np.tile(lut_columns, (3, 1))  # 3 azimuth rows

    resampled, offset, step = resample_grid_to_columns(grid, lut_columns)

    expected_columns = offset + step * np.arange(resampled.shape[1])
    np.testing.assert_allclose(resampled, np.tile(expected_columns, (3, 1)), atol=1e-6)
    assert offset == pytest.approx(lut_columns[0])
    assert offset + step * (resampled.shape[1] - 1) == pytest.approx(lut_columns[-1])


def test_resample_rejects_non_monotonic_columns() -> None:
    with pytest.raises(ValueError):
        resample_grid_to_columns(np.zeros((2, 3)), np.array([0.0, 2.0, 1.0]))
