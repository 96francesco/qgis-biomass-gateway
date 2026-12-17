"""Tests for locating annotation XML and LUT files in BIOMASS product folders."""

from pathlib import Path

import pytest

from biomass_gateway.core.models import ProductLevel
from biomass_gateway.reader.folder_reader import _parse_product_level, read_biomass_product

ANNOT_XML = """<?xml version="1.0"?>
<mainAnnotation>
  <acquisitionInformation>
    <productType>{product_type}</productType>
    <missionPhaseID>TOMOGRAPHIC</missionPhaseID>
    <polarisationList><polarisation>HH</polarisation><polarisation>VV</polarisation></polarisationList>
  </acquisitionInformation>
</mainAnnotation>
"""


def _touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _make_product(tmp_path: Path, product_id: str, files: dict[str, str]) -> Path:
    folder = tmp_path / product_id
    for rel, text in files.items():
        _touch(folder / rel, text)
    return folder


def test_l1c_annotation_and_lut_found_in_coregistered_folder(tmp_path):
    pid = "BIO_S3_STA__1S_20261116T004455_20261116T004513_T_G01_M05_C07_T001_F064_02_ABCDEF"
    stem = "bio_s3_sta__1s_20261116t004455_20261116t004513_t_g01_m05_c07_t001_f064"
    folder = _make_product(tmp_path, pid, {
        f"annotation_primary/{stem}_annot.xml": ANNOT_XML.format(product_type="STA__1S_primary"),
        f"annotation_coregistered/{stem}_annot.xml": ANNOT_XML.format(product_type="STA__1S"),
        f"annotation_coregistered/{stem}_lut.nc": "",
        f"annotation_primary/navigation/{stem}_orb.xml": "<orbit/>",
        f"measurement/{stem}_i_abs.tiff": "",
        f"measurement/{stem}_i_phase.tiff": "",
    })

    product = read_biomass_product(folder)

    assert product.annotation_file == folder / "annotation_coregistered" / f"{stem}_annot.xml"
    assert product.lut_file == folder / "annotation_coregistered" / f"{stem}_lut.nc"
    # metadata comes from the coregistered annotation, not the primary one
    assert product.product_type == "STA__1S"
    assert product.level == ProductLevel.L1C
    assert product.mission_phase == "TOMOGRAPHIC"
    assert product.polarisations == ["HH", "VV"]


def test_l1c_falls_back_to_primary_annotation(tmp_path):
    pid = "BIO_S3_STA__1S_20261116T004455_20261116T004513_T_G01_M05_C07_T001_F064_02_ABCDEF"
    folder = _make_product(tmp_path, pid, {
        "annotation_primary/x_annot.xml": ANNOT_XML.format(product_type="STA__1S"),
        "measurement/x_i_abs.tiff": "",
    })

    product = read_biomass_product(folder)

    assert product.annotation_file == folder / "annotation_primary" / "x_annot.xml"
    assert product.lut_file is None


def test_l1b_layout_unchanged(tmp_path):
    pid = "BIO_S3_DGM__1S_20261114T163351_20261114T163411_T_G01_M05_C07_T025_F167_02_E0X197"
    folder = _make_product(tmp_path, pid, {
        "annotation/x_annot.xml": ANNOT_XML.format(product_type="DGM__1S"),
        "annotation/x_lut.nc": "",
        "measurement/x_i_abs.tiff": "",
    })

    product = read_biomass_product(folder)

    assert product.annotation_file == folder / "annotation" / "x_annot.xml"
    assert product.lut_file == folder / "annotation" / "x_lut.nc"


def test_lut_named_file_preferred_over_other_netcdf(tmp_path):
    pid = "BIO_S1_SCS__1S_20261213T202851_20261213T202916_T_G01_M06_C07_T013_F069_01_ABCDEF"
    folder = _make_product(tmp_path, pid, {
        "annotation/a_other.nc": "",
        "annotation/x_annot.xml": ANNOT_XML.format(product_type="SCS__1S"),
        "x_lut.nc": "",
    })

    product = read_biomass_product(folder)

    assert product.lut_file == folder / "x_lut.nc"


@pytest.mark.parametrize(("product_type", "folder", "level"), [
    ("STA", "BIO_S3_STA__1S_20261115T170519_20261115T170539_T_G01_M05_C07_T040_F163_02_E1A80W", ProductLevel.L1C),
    ("UNKNOWN", "BIO_S3_STA__1S_20261115T170519_20261115T170539_T_G01_M05_C07_T040_F163_02_E1A80W", ProductLevel.L1C),
    ("SCS", "BIO_S1_SCS__1S_20261213T202851_20261213T202916_T_G01_M06_C07_T013_F069_01_ABCDEF", ProductLevel.L1A),
    ("DGM", "BIO_S3_DGM__1S_20261114T163351_20261114T163411_T_G01_M05_C07_T025_F167_02_E0X197", ProductLevel.L1B),
    ("FP_FH__L2A", "BIO_FP_FH__L2A_20261111T023920_20261114T023931_T_G01_M05_C___T017_F012_02_E1BTC6", ProductLevel.L2A),
])
def test_product_level(product_type: str, folder: str, level: ProductLevel) -> None:
    assert _parse_product_level(product_type, folder) == level
