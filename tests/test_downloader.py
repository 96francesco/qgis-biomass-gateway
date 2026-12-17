"""
Tests for the MAAP product downloader and download plan, against a local HTTP server.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from biomass_gateway.core.exceptions import MaapError
from biomass_gateway.maap.client import DownloadFile, STACAsset, STACItem, download_size
from biomass_gateway.maap.downloader import (
    DownloadCanceled,
    DownloadProgress,
    download_product,
    missing_files,
)

DATA_DIR = Path(__file__).parent / "data"
TOKEN = "test-token"


def _load_item(name: str) -> STACItem:
    return STACItem.from_geojson_feature(json.loads((DATA_DIR / name).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Download plan (real items)
# ---------------------------------------------------------------------------

class TestDownloadPlan:

    def test_l1b_plan_mirrors_product_layout(self) -> None:
        plan = _load_item("l1b_dgm_item.json").download_plan()
        paths = [f.relative_path for f in plan]

        assert any(p.startswith("annotation/") and p.endswith("_annot.xml") for p in paths)
        assert any(p.startswith("annotation/") and p.endswith("_lut.nc") for p in paths)
        assert any(p.startswith("measurement/") and p.endswith("_i_abs.tiff") for p in paths)
        assert all(not p.startswith("/") and ".." not in p for p in paths)

    def test_plan_skips_zip_metadata_and_public_quicklooks(self) -> None:
        names = {f.asset.name for f in _load_item("l1b_dgm_item.json").download_plan()}
        assert not names & {"product", "metadata_iso_19139", "metadata_ogc_10_157r4", "quicklook_jpg", "thumbnail"}

    def test_l1b_plan_size(self) -> None:
        total, known = download_size(_load_item("l1b_dgm_item.json").download_plan())
        assert known
        assert total == 193246331

    def test_l1c_keeps_primary_and_coregistered_annotations(self) -> None:
        paths = [f.relative_path for f in _load_item("l1c_sta_item.json").download_plan()]
        assert any(p.startswith("annotation_primary/") for p in paths)
        assert any(p.startswith("annotation_coregistered/") for p in paths)

    def test_unsafe_paths_are_skipped(self, sample_stac_feature: dict) -> None:
        item_id = sample_stac_feature["id"]
        base = f"https://host/data/{item_id}/{item_id}/"
        feature = {**sample_stac_feature, "assets": {
            "good": {"href": base + "measurement/a.tiff"},
            "escape": {"href": base + "../../etc/passwd"},
            "drive": {"href": base + "C:/x.tiff"},
        }}
        plan = STACItem.from_geojson_feature(feature).download_plan()
        assert [f.relative_path for f in plan] == ["measurement/a.tiff"]


# ---------------------------------------------------------------------------
# Downloader (local HTTP server)
# ---------------------------------------------------------------------------

FILES = {
    "/p/annotation/x_annot.xml": b"<xml/>" * 100,
    "/p/measurement/x_i_abs.tiff": bytes(range(256)) * 20000,  # ~5 MB, several chunks
}


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    # per path, failures to inject on successive requests: "stall", "503", "truncate"
    failures: dict[str, list[str]] = {}

    def log_message(self, *args) -> None:  # keep test output quiet
        pass

    def do_GET(self) -> None:
        _Handler.requests.append({"path": self.path, "range": self.headers.get("Range")})
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.send_error(401)
            return
        body = FILES.get(self.path)
        if body is None:
            self.send_error(404)
            return
        failure = _Handler.failures.get(self.path, []).pop(0) if _Handler.failures.get(self.path) else None
        if failure == "503":
            self.send_error(503)
            return
        if failure == "stall":
            time.sleep(STALL_S)  # longer than the client's read timeout
            return
        start = 0
        if rng := self.headers.get("Range"):
            start = int(rng.removeprefix("bytes=").split("-")[0])
            if start >= len(body):
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        if failure == "truncate":
            self.wfile.write(body[start:start + (len(body) - start) // 2])
            self.close_connection = True
            return
        self.wfile.write(body[start:])


@pytest.fixture
def server():
    _Handler.requests = []
    _Handler.failures = {}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _plan(base_url: str) -> list[DownloadFile]:
    return [
        DownloadFile(STACAsset(name=path, href=base_url + path, file_size=len(body)), path.removeprefix("/p/"))
        for path, body in FILES.items()
    ]


def test_downloads_all_files_with_layout(server: str, tmp_path: Path) -> None:
    progress = []
    download_product(_plan(server), tmp_path, TOKEN, progress=progress.append)

    for path, body in FILES.items():
        assert (tmp_path / path.removeprefix("/p/")).read_bytes() == body
    assert not list(tmp_path.rglob("*.part"))
    assert progress[-1].fraction == 1.0
    assert progress[-1].bytes_done == sum(len(b) for b in FILES.values())


def test_second_download_skips_complete_files(server: str, tmp_path: Path) -> None:
    download_product(_plan(server), tmp_path, TOKEN)
    _Handler.requests.clear()

    download_product(_plan(server), tmp_path, TOKEN)

    assert _Handler.requests == []
    assert missing_files(_plan(server), tmp_path) == []


def test_resumes_leftover_part(server: str, tmp_path: Path) -> None:
    path = "/p/measurement/x_i_abs.tiff"
    target = tmp_path / "measurement/x_i_abs.tiff"
    target.parent.mkdir(parents=True)
    (target.parent / "x_i_abs.tiff.part").write_bytes(FILES[path][:1000])

    download_product(_plan(server), tmp_path, TOKEN)

    assert target.read_bytes() == FILES[path]
    assert {"path": path, "range": "bytes=1000-"} in _Handler.requests


def test_cancel_removes_part_and_raises(server: str, tmp_path: Path) -> None:
    calls = {"n": 0}

    def cancel_after_first_chunk() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    with pytest.raises(DownloadCanceled):
        download_product(_plan(server), tmp_path, TOKEN, is_canceled=cancel_after_first_chunk)

    assert not list(tmp_path.rglob("*.part"))
    assert not (tmp_path / "measurement/x_i_abs.tiff").exists()


def test_bad_token_gives_clear_error(server: str, tmp_path: Path) -> None:
    with pytest.raises(MaapError, match="401"):
        download_product(_plan(server), tmp_path, "wrong-token")


def test_wrong_size_is_reported_and_not_marked_complete(server: str, tmp_path: Path) -> None:
    path = "/p/annotation/x_annot.xml"
    plan = [DownloadFile(STACAsset(name="a", href=server + path, file_size=len(FILES[path]) + 5),
                         "annotation/x_annot.xml")]

    with pytest.raises(MaapError, match="incomplete"):
        download_product(plan, tmp_path, TOKEN)
    assert not (tmp_path / "annotation/x_annot.xml").exists()


# ---------------------------------------------------------------------------
# Retries (MAAP sometimes stalls a request that answers fine a moment later)
# ---------------------------------------------------------------------------

STALL_S = 1.0
FAST = {"timeout": 0.3, "retry_delays": (0.01, 0.01)}
ABS = "/p/measurement/x_i_abs.tiff"


def test_stalled_request_is_retried(server: str, tmp_path: Path) -> None:
    _Handler.failures[ABS] = ["stall"]
    progress: list[DownloadProgress] = []

    download_product(_plan(server), tmp_path, TOKEN, progress=progress.append, **FAST)

    assert (tmp_path / "measurement/x_i_abs.tiff").read_bytes() == FILES[ABS]
    assert any("retrying, attempt 2 of 3" in p.status for p in progress)
    assert progress[-1].status == ""


def test_server_error_is_retried(server: str, tmp_path: Path) -> None:
    _Handler.failures[ABS] = ["503", "503"]

    download_product(_plan(server), tmp_path, TOKEN, **FAST)

    assert (tmp_path / "measurement/x_i_abs.tiff").read_bytes() == FILES[ABS]


def test_dropped_connection_resumes_from_part(server: str, tmp_path: Path) -> None:
    _Handler.failures[ABS] = ["truncate"]

    download_product(_plan(server), tmp_path, TOKEN, **FAST)

    assert (tmp_path / "measurement/x_i_abs.tiff").read_bytes() == FILES[ABS]
    ranges = [r["range"] for r in _Handler.requests if r["path"] == ABS]
    assert ranges[0] is None and ranges[1] is not None and ranges[1] != "bytes=0-"


def test_gives_up_after_all_attempts_and_keeps_part(server: str, tmp_path: Path) -> None:
    _Handler.failures[ABS] = ["truncate", "503", "503"]

    with pytest.raises(MaapError, match="failed after 3 attempts"):
        download_product(_plan(server), tmp_path, TOKEN, **FAST)
    assert (tmp_path / "measurement/x_i_abs.tiff.part").is_file()
    assert not (tmp_path / "measurement/x_i_abs.tiff").exists()


def test_cancel_during_retry_wait(server: str, tmp_path: Path) -> None:
    _Handler.failures[ABS] = ["503"]
    canceled = {"now": False}

    def progress(p: DownloadProgress) -> None:
        if p.status:
            canceled["now"] = True

    with pytest.raises(DownloadCanceled):
        download_product(_plan(server), tmp_path, TOKEN, progress=progress,
                         is_canceled=lambda: canceled["now"], timeout=0.3, retry_delays=(30,))


def test_auth_error_is_not_retried(server: str, tmp_path: Path) -> None:
    with pytest.raises(MaapError):
        download_product(_plan(server), tmp_path, "wrong-token", **FAST)
    assert len(_Handler.requests) == 1
