import bz2
import gzip
import json
import lzma
from math import copysign
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import toon_format
from astropy.io import fits

from fits_mcp import data
from fits_mcp.data import read_data
from fits_mcp.serialization import serialize
from fits_mcp.summaries import summarize_data


@pytest.mark.parametrize("compression", ["none", "tiled", "gzip", "bzip2", "xz", "zip"])
def test_image_section(tmp_path, compression):
    pixels = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    path = tmp_path / "image"
    if compression == "tiled":
        image = fits.CompImageHDU(pixels, tile_shape=(1, 2, 2))
        fits.HDUList([fits.PrimaryHDU(), image]).writeto(path)
        index = 1
    else:
        image = fits.PrimaryHDU(pixels)
        image.header["BUNIT"] = "count"
        image.writeto(path)
        compressors = {"gzip": gzip.compress, "bzip2": bz2.compress, "xz": lzma.compress}
        if compression in compressors:
            path.write_bytes(compressors[compression](path.read_bytes()))
        elif compression == "zip":
            contents = path.read_bytes()
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("image.fits", contents)
        index = 0

    before = path.read_bytes()
    result = read_data(path, index, slices=[(1, 3), (0, 3), (2, 5)])
    selected = pixels[1:3, 0:3, 2:5]
    assert result["values"] == selected.tolist()
    assert result["shape"] == [2, 3, 3]
    assert read_data(path, index, slices=[(1, 1), (0, 3), (2, 5)])["value_count"] == 0
    summary = summarize_data(path, index, slices=[(1, 3), (0, 3), (2, 5)])
    assert summary["coverage"] == "exact"
    assert summary["statistics"]["mean"] == pytest.approx(selected.mean())
    assert summary["statistics"]["population_std"] == pytest.approx(selected.std())
    assert path.read_bytes() == before


def test_scaled_blank_nan_and_integer_precision(tmp_path):
    path = tmp_path / "numeric"
    image = fits.PrimaryHDU(np.array([2, -7, 4], dtype=np.int16))
    image.header.update({"BLANK": -7, "BSCALE": 2, "BZERO": 10, "BUNIT": "count"})
    floats = fits.ImageHDU(np.array([-0.0, np.nan, np.inf, -np.inf, 2.0]))
    large = fits.ImageHDU(np.array([0, 2**64 - 1], dtype=np.uint64))
    fits.HDUList([image, floats, large]).writeto(path)
    assert read_data(path, 0)["values"] == [14, None, 18]
    assert summarize_data(path, 0)["statistics"]["missing_count"] == 1
    assert read_data(path, 2)["values"] == [0, 2**64 - 1]

    wire = json.loads(serialize(read_data(path, 1), "json"))
    toon_values = toon_format.loads(serialize(read_data(path, 1), "toon"))["values"]
    assert [entry["value"] for entry in toon_values] == ["-0.0", "nan", "inf", "-inf", "2.0"]
    assert wire["values"][1:4] == toon_values[1:4]
    assert copysign(1, wire["values"][0]) == -1
    assert wire["values"][4] == 2.0
    assert type(wire["values"][4]) is float
    stats = summarize_data(path, 1)["statistics"]
    assert stats == {
        "count": 5, "missing_count": 0, "finite_count": 2, "nan_count": 1,
        "positive_infinity_count": 1, "negative_infinity_count": 1,
        "min": -0.0, "max": 2.0, "mean": 1.0, "median": 1.0, "population_std": 1.0,
    }


def test_table_vector_selection_and_summaries(tmp_path):
    path = tmp_path / "table"
    fixed = fits.Column(
        name="FIX", format="4I", dim="(2,2)", unit="keV", null=-99,
        array=[[[1, 2], [-99, 4]], [[5, 6], [7, 8]]],
    )
    variable = fits.Column(
        name="VAR", format="QJ()", null=-99,
        array=np.array([np.array([3, -99, 6]), np.array([4])], dtype=object),
    )
    flag = fits.Column(name="FLAG", format="L", array=[True, False])
    label = fits.Column(name="LABEL", format="6A", array=["Alpha", "beta"])
    complex_values = fits.Column(name="COMPLEX", format="M", array=[3 + 4j, 0j])
    fits.BinTableHDU.from_columns([fixed, variable, flag, label, complex_values]).writeto(path)

    result = read_data(path, 1, columns=["VAR"], elements=(1, 3), max_values=2)
    assert result["selection"] == {"rows": [0, 2], "elements": [1, 3]}
    field = result["columns"][0]
    assert field["name"] == "VAR"
    assert field["values"] == [[None, 6], []]
    assert field["cell_lengths"] == [3, 1]
    assert field["selected_lengths"] == [2, 0]
    assert summarize_data(path, 1, columns=["VAR"], elements=(1, 3))["columns"][0]["statistics"]["min"] == 6
    field = read_data(path, 1, columns=["fix"], rows=(0, 1), elements=(2, 4))["columns"][0]
    assert field["unit"] == "keV"
    assert field["source_cell_shape"] == [2, 2]
    assert field["cell_shape"] == [2]
    assert field["values"] == [[None, 4]]
    field = read_data(path, 1, columns=["FIX"], rows=(0, 1))["columns"][0]
    assert field["cell_shape"] == [2, 2]
    assert field["values"] == [[[1, 2], [None, 4]]]

    stats = {field["name"]: field["statistics"] for field in summarize_data(path, 1, max_categories=1)["columns"]}
    assert stats["FLAG"] == {"count": 2, "missing_count": 0, "true_count": 1, "false_count": 1}
    assert stats["LABEL"]["categories"] == [{"value": "Alpha", "count": 1}]
    assert stats["LABEL"]["categories_truncated"]
    assert stats["COMPLEX"]["modulus"]["max"] == 5.0
    with pytest.raises(ValueError, match="Elements must satisfy"):
        read_data(path, 1, columns=["FIX"], elements=(0, 5))


def test_limits_check_values_and_read_work(tmp_path, monkeypatch):
    path = tmp_path / "tile"
    image = fits.CompImageHDU(np.arange(16, dtype=np.int16).reshape(4, 4), tile_shape=(2, 2))
    image.writeto(path)
    with pytest.raises(ValueError, match="exceeds max_values"):
        read_data(path, 1, max_values=1)
    monkeypatch.setattr(data, "MAX_WORK_BYTES", 8)
    with pytest.raises(ValueError, match="read budget"):
        read_data(path, 1, slices=[(0, 1), (0, 1)], max_values=1)


def test_ascii_null_and_variable_logicals(tmp_path):
    path = tmp_path / "table"
    ascii_table = fits.TableHDU.from_columns([
        fits.Column(name="VAL", format="I5", ascii=True, null="-99", array=[1, -99, 3]),
    ])
    logical = fits.BinTableHDU.from_columns([
        fits.Column(name="LOGICAL", format="PL()", array=np.array([[True, False, False]])),
    ])
    fits.HDUList([fits.PrimaryHDU(), ascii_table, logical]).writeto(path)
    with fits.open(path) as hdus:
        # Astropy's writers do not emit FITS logical bytes for this ragged type.
        logical = hdus[2]
        heap_offset = logical.fileinfo()["datLoc"] + logical.header["NAXIS1"]
    with path.open("r+b") as stream:
        stream.seek(heap_offset)
        stream.write(b"TF\x00")

    assert read_data(path, 1)["columns"][0]["values"] == [1, None, 3]
    assert read_data(path, 2)["columns"][0]["values"] == [[True, False, None]]
    stats = summarize_data(path, 2)["columns"][0]["statistics"]
    assert (stats["true_count"], stats["false_count"], stats["missing_count"]) == (1, 1, 1)
