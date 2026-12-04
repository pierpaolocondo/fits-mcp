import gzip
from contextlib import contextmanager

import numpy as np
import pytest
from astropy.io import fits

from fits_mcp import batch, data, inspection, summaries
from fits_mcp.serialization import compact_size


def test_named_hdu_requires_unique_match(tmp_path):
    path = tmp_path / "versions.fits"
    images = [fits.ImageHDU(np.array([i]), name="SCI") for i in range(4)]
    images[1].header["EXTVER"] = 2
    images[2].header["EXTVER"] = 2
    images[3].header["EXTVER"] = 3
    fits.HDUList([fits.PrimaryHDU(), *images]).writeto(path)
    with pytest.raises(ValueError, match="ambiguous"):
        inspection.inspect_hdu(path, "sci")
    with pytest.raises(ValueError, match="ambiguous at indices 2, 3"):
        inspection.read_header(path, "SCI", extver=2)
    with pytest.raises(ValueError, match="EXTVER applies to HDU names"):
        data.read_data(path, 2, extver=2)
    assert data.read_data(path, "sci", extver=1)["hdu"] == {"index": 1, "name": "SCI"}
    assert data.read_data(path, 2)["hdu"] == {"index": 2, "name": "SCI", "version": 2}
    assert data.read_data(path, "SCI", extver=3)["hdu"] == {"index": 4, "name": "SCI", "version": 3}
    assert summaries.summarize_data(path, "SCI", extver=1)["statistics"]["min"] == 0


def test_context_is_bounded_and_reads_headers_only(tmp_path, monkeypatch):
    path = tmp_path / "context.fits"
    image = fits.CompImageHDU(np.zeros((2, 3), dtype=np.int16), name="SCI")
    image.header.update({"CTYPE1": "RA---TAN", "CUNIT1": "deg", "BUNIT": "count", "PC1_1": 1.0})
    table = fits.BinTableHDU.from_columns([
        fits.Column(name=f"LONG_COLUMN_NAME_{i}", format="J", unit="count")
        for i in range(30)
    ], name="SPECTRUM")
    table.header["RESPFILE"] = "bounds.rmf"
    fits.HDUList([fits.PrimaryHDU(), image, table]).writeto(path)
    original_open = fits.open

    @contextmanager
    def check_arrays(*args, **kwargs):
        with original_open(*args, **kwargs) as hdus:
            yield hdus
            assert all(not hdu._data_loaded for hdu in hdus)

    monkeypatch.setattr(fits, "open", check_arrays)
    context = inspection.inspect_file(path)
    rough = inspection.inspect_file(path, mode="brief")
    assert context["hdus"][1]["axes"][-1] == {"CTYPE1": "RA---TAN", "CUNIT1": "deg"}
    assert context["hdus"][1]["unit"] == "count"
    assert context["hdus"][1]["wcs_matrix_present"]
    preview = context["hdus"][2]
    assert preview["column_count"] == 30
    assert len(preview["columns"]) == inspection.MAX_CONTEXT_COLUMNS
    assert preview["columns_truncated"]
    assert preview["references"] == {"RESPFILE": "bounds.rmf"}
    assert "columns" not in rough["hdus"][2]
    assert "axes" not in rough["hdus"][1]

    monkeypatch.setattr(inspection, "MAX_CONTEXT_BYTES", 512)
    limited = inspection.inspect_file(path)
    assert compact_size(limited) <= 512
    assert limited["details_truncated"]


@pytest.mark.parametrize("wrapped", [False, True])
def test_batch_uses_one_fits_open_and_preserves_stored_headers(tmp_path, monkeypatch, wrapped):
    path = tmp_path / "mixed"
    tiled = fits.CompImageHDU(np.arange(16, dtype=np.int16).reshape(4, 4), name="SCI")
    vector = fits.Column(name="VECTOR", format="PJ()", null=-9,
                         array=np.array([np.array([3, -9, 5]), np.array([4])], dtype=object))
    table = fits.BinTableHDU.from_columns([vector], name="TABLE")
    fits.HDUList([fits.PrimaryHDU(), tiled, table]).writeto(path)
    if wrapped:
        path.write_bytes(gzip.compress(path.read_bytes()))

    expected_cards = inspection.read_header(path, "SCI", keys=["ZIMAGE", "ZNAXIS1"])
    expected_image = data.read_data(path, "SCI", slices=[(1, 3), (1, 3)])
    expected_summary = summaries.summarize_data(path, "TABLE", columns=["VECTOR"])
    opens = []
    real_open = fits.open

    def count_opens(*args, **kwargs):
        opens.append(args[0])
        return real_open(*args, **kwargs)

    monkeypatch.setattr(fits, "open", count_opens)
    result = batch.read_batch(path, [
        batch.DataRequest(op="data", hdu="SCI", slices=[(1, 3), (1, 3)]),
        batch.HeaderRequest(op="header", hdu="SCI", keys=["ZIMAGE", "ZNAXIS1"]),
        batch.SummaryRequest(op="summary", hdu="TABLE", columns=["VECTOR"]),
        batch.HeaderRequest(op="header", hdu="ABSENT"),
    ])
    assert len(opens) == 1
    image, cards, statistics, missing = result["results"]
    assert [image["result"], cards["result"], statistics["result"]] == [
        expected_image, expected_cards, expected_summary,
    ]
    assert "not found" in missing["error"]


def test_batch_read_work_is_cumulative(tmp_path, monkeypatch):
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.zeros((2, 2), dtype=np.int16)).writeto(path)
    monkeypatch.setattr(data, "MAX_WORK_BYTES", 40)
    requests = [batch.DataRequest(op="data", hdu=0)] * 2 + [batch.HeaderRequest(op="header", hdu=0, keys=["BITPIX"])]
    first, second, third = batch.read_batch(path, requests)["results"]
    assert first["result"]["value_count"] == 4
    assert "read budget" in second["error"]
    assert third["result"]["cards"][0]["value"] == 16


def test_batch_response_budget_preserves_smaller_results(tmp_path, monkeypatch):
    path = tmp_path / "long-header.fits"
    image = fits.PrimaryHDU()
    image.header["OBJECT"] = "Long metadata " * 250
    image.writeto(path)
    monkeypatch.setattr(batch, "MAX_BATCH_BYTES", 4608)
    result = batch.read_batch(path, [
        batch.HeaderRequest(op="header", hdu=0, keys=["OBJECT"]),
        batch.HeaderRequest(op="header", hdu=0, keys=["BITPIX"]),
    ])
    first, second = result["results"]
    assert "response budget" in first["error"]
    assert second["result"]["cards"][0]["value"] == 8
    assert compact_size(result) <= batch.MAX_BATCH_BYTES


def test_ogip_batch_reads_response_and_arf_with_provenance(tmp_path):
    pha = tmp_path / "source.pha"
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="COUNTS", format="J", array=[5, 6]),
    ], name="SPECTRUM")
    table.header.update(HDUCLASS="OGIP", HDUCLAS1="SPECTRUM", RESPFILE="response.rmf", ANCRFILE="area.arf")
    table.writeto(pha)
    fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="J", array=[1, 2]),
    ], name="EBOUNDS").writeto(tmp_path / "response.rmf")
    fits.BinTableHDU.from_columns([
        fits.Column(name="SPECRESP", format="D", unit="cm**2", array=[110, 150]),
    ], name="SPECRESP").writeto(tmp_path / "area.arf")
    requests = [
        batch.DataRequest(op="data", hdu="SPECTRUM"),
        batch.DataRequest(op="data", hdu="EBOUNDS", source={"hdu": "SPECTRUM", "keyword": "respfile"}),
        batch.SummaryRequest(op="summary", hdu="SPECRESP", source={"hdu": "SPECTRUM", "keyword": "ANCRFILE"}),
    ]
    primary, rmf, arf = batch.read_batch(pha, requests)["results"]
    assert primary["result"] == data.read_data(pha, "SPECTRUM")
    assert rmf["result"] == data.read_data(tmp_path / "response.rmf", "EBOUNDS")
    assert arf["result"] == summaries.summarize_data(tmp_path / "area.arf", "SPECRESP")
    assert rmf["source"] == {
        "path": str((tmp_path / "response.rmf").resolve()), "hdu": {"index": 1, "name": "SPECTRUM"},
        "keyword": "RESPFILE", "value": "response.rmf",
    }


def test_non_ogip_companion_reuses_open_file(tmp_path, monkeypatch):
    primary = tmp_path / "image.fits"
    mask = tmp_path / "mask.fits"
    fits.PrimaryHDU(header=fits.Header({"MASKFILE": mask.name})).writeto(primary)
    fits.CompImageHDU(np.array([[0, 1], [1, 0]], dtype=np.int16), name="MASK").writeto(mask)
    real_open = fits.open
    opened = []

    def count_opens(*args, **kwargs):
        opened.append(args[0].name)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(fits, "open", count_opens)
    source = {"hdu": 0, "keyword": "MASKFILE"}
    header, image = batch.read_batch(primary, [
        batch.HeaderRequest(op="header", hdu="MASK", keys=["ZIMAGE"], source=source),
        batch.DataRequest(op="data", hdu="MASK", source=source),
    ])["results"]
    assert header["result"]["cards"][0]["value"] is True
    assert image["result"]["values"] == [[0, 1], [1, 0]]
    assert opened == [str(primary.resolve()), str(mask.resolve())]


@pytest.mark.parametrize("filename", ["NONE", "CALDB", "../mask.fits", "/mask.fits", "mask.fits[0]", "file://mask.fits"])
def test_companion_rejects_nonliteral_filename(tmp_path, filename):
    path = tmp_path / "source.fits"
    fits.PrimaryHDU(header=fits.Header({"MASKFILE": filename})).writeto(path)
    linked, local = batch.read_batch(path, [
        batch.HeaderRequest(op="header", hdu=0, source={"hdu": 0, "keyword": "MASKFILE"}),
        batch.HeaderRequest(op="header", hdu=0, keys=["MASKFILE"]),
    ])["results"]
    assert "filename" in linked["error"]
    assert local["result"]["cards"][0]["value"] == filename


def test_companion_rejects_symlink_escape_duplicate_and_file_limit(tmp_path):
    folder = tmp_path / "allowed"
    folder.mkdir()
    path = folder / "source.fits"
    header = fits.Header({"ESCAPE": "escape.fits", "FIRST": "a.fits", "SECOND": "b.fits", "THIRD": "c.fits"})
    header.append(("DUP", "a.fits"))
    header.append(("DUP", "b.fits"), bottom=True)
    fits.PrimaryHDU(header=header).writeto(path)
    for name in ("a.fits", "b.fits", "c.fits"):
        fits.PrimaryHDU().writeto(folder / name)
    outside = tmp_path / "outside.fits"
    fits.PrimaryHDU().writeto(outside)
    (folder / "escape.fits").symlink_to(outside)

    def request(keyword):
        return batch.HeaderRequest(op="header", hdu=0, source={"hdu": 0, "keyword": keyword})

    errors = batch.read_batch(path, [request("ESCAPE"), request("DUP")], allowed_roots=(folder.resolve(),))["results"]
    assert "outside the allowed directories" in errors[0]["error"]
    assert "ambiguous" in errors[1]["error"]
    wider_root = batch.read_batch(path, [request("ESCAPE")], allowed_roots=(tmp_path.resolve(),))["results"][0]
    assert "primary file's directory" in wider_root["error"]
    first, second, third = batch.read_batch(path, [request("FIRST"), request("SECOND"), request("THIRD")])["results"]
    assert "result" in first and "result" in second
    assert "at most 3 FITS files" in third["error"]


def test_companion_read_errors_use_the_public_message(tmp_path):
    primary = tmp_path / "source.fits"
    fits.PrimaryHDU(header=fits.Header({"MISSING": "missing.fits", "INVALID": "invalid.fits"})).writeto(primary)
    (tmp_path / "invalid.fits").write_bytes(b"not FITS")
    results = batch.read_batch(primary, [
        batch.HeaderRequest(op="header", hdu=0, source={"hdu": 0, "keyword": key})
        for key in ("MISSING", "INVALID")
    ])["results"]
    assert [entry["error"] for entry in results] == [
        "FITS file was not found.", "Could not read the file as FITS.",
    ]


def test_companion_archive_work_is_shared(tmp_path, monkeypatch):
    path = tmp_path / "source.fits"
    fits.PrimaryHDU(header=fits.Header({"FIRST": "a.gz", "SECOND": "b.gz"})).writeto(path)
    for name in ("a.gz", "b.gz"):
        (tmp_path / name).write_bytes(gzip.compress(path.read_bytes()))
    monkeypatch.setattr(data, "MAX_WORK_BYTES", 4000)
    first, second = batch.read_batch(path, [
        batch.HeaderRequest(op="header", hdu=0, source={"hdu": 0, "keyword": keyword})
        for keyword in ("FIRST", "SECOND")
    ])["results"]
    assert "result" in first
    assert "batch archive budget" in second["error"]
