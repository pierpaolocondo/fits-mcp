import asyncio
import gzip
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from math import copysign, isfinite
from pathlib import Path

import numpy as np
import pytest
import toon_format
from astropy.io import fits
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from fits_mcp import batch, inspection
from fits_mcp.data import read_data, MAX_READ_VALUES
from fits_mcp.inspection import inspect_file
from fits_mcp.serialization import serialize
from fits_mcp.summaries import summarize_data


def test_image_overview(tmp_path):
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.zeros((2, 3), dtype=np.float32)).writeto(path)
    before = path.read_bytes()
    result = inspect_file(path)
    assert result["hdus"][0]["shape"] == [2, 3]
    assert result["hdu_count"] == 1
    assert "classification" not in result
    assert path.read_bytes() == before


def test_ogip_table_and_serialization(tmp_path):
    path = tmp_path / "source.pha"
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="J", array=[1, 2]),
        fits.Column(name="COUNTS", format="J", array=[12, 15]),
    ], name="SPECTRUM")
    table.header["HDUCLASS"] = "OGIP"
    table.header["HDUCLAS1"] = "SPECTRUM"
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    result = inspect_file(path)
    assert result["hdus"][1]["rows"] == 2
    assert result["classification"]["matches"][0]["product"] == "SPECTRUM"
    assert json.loads(serialize(result)) == result
    assert toon_format.loads(serialize(result, "toon")) == result


@pytest.mark.parametrize("wrapped", [False, True])
def test_compressed_headers_do_not_load_arrays(tmp_path, monkeypatch, wrapped):
    source = tmp_path / "tile.fits"
    image = fits.CompImageHDU(np.arange(24, dtype=np.int16).reshape(2, 3, 4), name="SCI")
    fits.HDUList([fits.PrimaryHDU(), image]).writeto(source)
    if wrapped:
        path = tmp_path / "wrapped"
        path.write_bytes(gzip.compress(source.read_bytes()))
    else:
        path = source

    original_open = fits.open

    @contextmanager
    def check_arrays(*args, **kwargs):
        with original_open(*args, **kwargs) as hdus:
            yield hdus
            assert all(not hdu._data_loaded for hdu in hdus)

    monkeypatch.setattr(fits, "open", check_arrays)
    result = inspect_file(path)
    assert result["hdu_count"] == 2
    assert result["hdus"][1]["type"] == "CompImageHDU"
    assert result["hdus"][1]["shape"] == [2, 3, 4]
    assert result["hdus"][1]["bitpix"] == 16


def test_inventory_limit_and_warnings(tmp_path, monkeypatch):
    path = tmp_path / "extensions.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(), fits.ImageHDU(name="LAST")]).writeto(path)
    monkeypatch.setattr(inspection, "MAX_HDUS", 2)
    result = inspect_file(path)
    assert result["inventory_truncated"]
    assert result["hdu_count"] is None
    assert len(result["hdus"]) == 2

    damaged = tmp_path / "damaged.fits"
    fits.PrimaryHDU(np.arange(100, dtype=np.int16)).writeto(damaged)
    damaged.write_bytes(damaged.read_bytes()[:2900])
    result = inspect_file(damaged)
    assert result["inventory_warnings"]
    assert result["hdu_count"] is None


def test_special_header_values_match_across_formats(tmp_path):
    path = tmp_path / "metadata.fits"
    header = fits.Header({"OBJECT": 1 + 2j, "TELESCOP": None, "EXPOSURE": -0.0})
    fits.PrimaryHDU(header=header).writeto(path)
    result = inspect_file(path)
    decoded = json.loads(serialize(result))
    assert decoded == _decode_toon(serialize(result, "toon"))
    assert copysign(1, decoded["metadata"]["EXPOSURE"][0]["value"]) == -1
    assert decoded["metadata"] == {
        "OBJECT": [{"hdu": 0, "value": {"type": "complex", "real": "1.0", "imag": "2.0"}}],
        "TELESCOP": [{"hdu": 0, "value": None}],
        "EXPOSURE": [{"hdu": 0, "value": -0.0}],
    }


def test_hdu_details_and_stored_cards(tmp_path):
    path = tmp_path / "extensions.fits"
    image = fits.CompImageHDU(np.zeros((2, 3), dtype=np.int16), name="SCI")
    image.header["CTYPE1"] = "RA---TAN"
    image.header["CTYPE2"] = "DEC--TAN"
    image.header["CD1_2"] = -0.02
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="VALUE", format="4I", dim="(2,2)", unit="keV", null=-999),
    ], name="TABLE")
    table.header["HDUCLASS"] = "OGIP"
    primary = fits.PrimaryHDU()
    primary.header.append(("OBJECT", None, "undefined"))
    primary.header.append(("HISTORY", "first"))
    primary.header.append(("HISTORY", "second"))
    primary.header.append(("HIERARCH ESO DET ID", "camera"))
    fits.HDUList([primary, image, table]).writeto(path)

    image_info = inspection.inspect_hdu(path, 1)
    assert image_info["shape"] == [2, 3]
    assert image_info["axes"] == [
        {"index": 0, "fits_axis": 2, "length": 2, "wcs": {"CTYPE2": "DEC--TAN"}},
        {"index": 1, "fits_axis": 1, "length": 3, "wcs": {"CTYPE1": "RA---TAN"}},
    ]
    assert image_info["wcs"] == {"CD1_2": -0.02}
    assert inspection.read_header(path, 1, keys=["ZIMAGE", "ZNAXIS1"])["cards"][0]["value"] is True
    table_info = inspection.inspect_hdu(path, 2)
    assert table_info["columns"] == [
        {"index": 0, "name": "VALUE", "format": "4I", "unit": "keV", "dim": "(2,2)", "null": -999},
    ]
    assert table_info["classification"]["matches"][0]["hdu"] == 2
    keys = ["object", "history", "hierarch eso det id", "missing"]
    first = inspection.read_header(path, 0, keys=keys, limit=2)
    second = inspection.read_header(path, 0, keys=keys, offset=first["next_offset"], limit=2)
    assert first["matched_cards"] == 4
    assert first["missing_keys"] == ["MISSING"]
    assert first["cards"][0]["value"] is None
    assert first["cards"][0]["comment"] == "undefined"
    assert second["next_offset"] is None
    cards = first["cards"] + second["cards"]
    assert [card["value"] for card in cards] == [None, "camera", "first", "second"]
    assert all("comment" not in card for card in cards if card["keyword"] == "HISTORY")
    assert [card["index"] for card in cards] == sorted(card["index"] for card in cards)


def _decode_toon(text):
    def normalize(value):
        if isinstance(value, dict):
            if value.get("type") == "float" and isfinite(number := float(value["value"])):
                return number
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value

    return normalize(toon_format.loads(text))


def test_mcp_stdio(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    outside = tmp_path / "allowed-sibling"
    outside.mkdir()
    path = allowed / "image.fits"
    other_path = extra / path.name
    outside_path = outside / path.name
    for candidate in (path, other_path, outside_path):
        fits.PrimaryHDU(np.zeros((2, 3), dtype=np.int16)).writeto(candidate)
    internal_link = allowed / "internal-link.fits"
    internal_link.symlink_to(path)
    escape_link = allowed / "escape-link.fits"
    escape_link.symlink_to(outside_path)
    invalid = allowed / "invalid.fits"
    invalid.write_bytes(b"not a FITS file")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "fits_mcp.server", "--allow-root", str(allowed), "--allow-root", str(extra)],
        env={"PYTHONPATH": str(Path(inspection.__file__).resolve().parents[1])},
    )
    startup = subprocess.run(
        [params.command, "-B", "-m", "fits_mcp.server"],
        env={**os.environ, **params.env},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert startup.returncode == 2
    assert "--allow-root" in startup.stderr

    async def check_server():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            initialization = await session.initialize()
            assert "read_batch for related reads" in initialization.instructions
            assert "Run independent reads in parallel" in initialization.instructions
            tools = (await session.list_tools()).tools
            assert [(tool.name, tool.outputSchema) for tool in tools] == [
                ("inspect_file", None), ("inspect_hdu", None), ("read_header", None),
                ("read_data", None), ("summarize_data", None), ("read_batch", None),
            ]
            assert tools[0].annotations.readOnlyHint is True
            assert tools[0].inputSchema["required"] == ["path"]
            assert tools[0].inputSchema["properties"]["mode"]["default"] == "context"
            assert all(tool.inputSchema["properties"]["output_format"]["default"] == "json" for tool in tools)
            batch_requests = tools[-1].inputSchema["properties"]["requests"]
            assert (batch_requests["minItems"], batch_requests["maxItems"]) == (1, batch.MAX_BATCH_REQUESTS)

            for candidate, options, decode in (
                (internal_link, {}, json.loads),
                (other_path, {"output_format": "toon"}, _decode_toon),
            ):
                result = await session.call_tool("inspect_file", {"path": str(candidate), **options})
                assert not result.isError
                assert "structuredContent" not in result.model_dump(by_alias=True, exclude_unset=True)
                assert len(result.content) == 1 and result.content[0].type == "text"
                assert decode(result.content[0].text) == inspect_file(candidate)

            for name, options, expected in (
                ("inspect_hdu", {}, inspection.inspect_hdu(path, 0)),
                ("read_header", {"keys": ["NAXIS1"]}, inspection.read_header(path, 0, keys=["NAXIS1"])),
                ("read_data", {}, read_data(path, 0)),
                ("summarize_data", {}, summarize_data(path, 0)),
            ):
                for format_options, decode in (({}, json.loads), ({"output_format": "toon"}, _decode_toon)):
                    result = await session.call_tool(
                        name, {"path": str(path), "hdu": 0, **options, **format_options},
                    )
                    assert not result.isError
                    assert "structuredContent" not in result.model_dump(by_alias=True, exclude_unset=True)
                    assert len(result.content) == 1 and result.content[0].type == "text"
                    assert decode(result.content[0].text) == json.loads(serialize(expected, "json"))

            requests = [{"op": "header", "hdu": "PRIMARY", "keys": ["NAXIS1"]},
                        {"op": "data", "hdu": 0, "slices": [[0, 1], [1, 3]]}]
            expected = batch.read_batch(path, [
                batch.HeaderRequest.model_validate(requests[0]), batch.DataRequest.model_validate(requests[1]),
            ])
            for options, decode in (({}, json.loads), ({"output_format": "toon"}, _decode_toon)):
                result = await session.call_tool("read_batch", {"path": str(path), "requests": requests, **options})
                assert not result.isError and len(result.content) == 1
                assert "structuredContent" not in result.model_dump(by_alias=True, exclude_unset=True)
                assert decode(result.content[0].text) == expected
            result = await session.call_tool(
                "read_batch", {"path": str(path), "requests": [{**requests[0], "path": str(outside_path)}]},
            )
            assert result.isError
            linked = allowed / "linked.fits"
            fits.PrimaryHDU(header=fits.Header({"MASKFILE": path.name})).writeto(linked)
            for options, decode in (({}, json.loads), ({"output_format": "toon"}, _decode_toon)):
                response = await session.call_tool("read_batch", {"path": str(linked), **options, "requests": [
                    {"op": "header", "hdu": "PRIMARY", "keys": ["NAXIS1"],
                     "source": {"hdu": "PRIMARY", "keyword": "MASKFILE"}},
                ]})
                assert not response.isError and len(response.content) == 1
                entry = decode(response.content[0].text)["results"][0]
                assert entry["source"]["path"] == str(path.resolve())
                assert entry["result"]["cards"][0]["value"] == 3
            result = await session.call_tool("inspect_hdu", {"path": str(path), "hdu": False})
            assert result.isError
            result = await session.call_tool(
                "read_batch", {"path": str(path), "requests": [{"op": "header", "hdu": "PRIMARY", "extver": True}]},
            )
            assert result.isError

            coordinate_path = allowed / "time.fits"
            samples = fits.PrimaryHDU(np.arange(6, dtype=np.int16))
            samples.header.update(CTYPE1="TIME", CUNIT1="s", CRPIX1=1.0, CRVAL1=10.0, CDELT1=2.0)
            samples.writeto(coordinate_path)
            selection = {"hdu": "PRIMARY", "world": {"axis": "CTYPE1", "value": 14000, "unit": "ms"}, "slices": [None]}
            for name in ("read_data", "summarize_data"):
                result = await session.call_tool(name, {"path": str(coordinate_path), **selection})
                assert not result.isError and len(result.content) == 1
                assert json.loads(result.content[0].text)["world"]["index"] == 2
            result = await session.call_tool("read_batch", {
                "path": str(coordinate_path), "requests": [{"op": "data", **selection}], "output_format": "toon",
            })
            assert not result.isError and len(result.content) == 1
            assert _decode_toon(result.content[0].text)["results"][0]["result"]["values"] == [2]

            result = await session.call_tool("read_header", {"path": str(escape_link), "hdu": 0})
            assert result.isError
            assert "outside the allowed directories" in result.content[0].text
            result = await session.call_tool(
                "read_data", {"path": str(path), "hdu": 0, "max_values": MAX_READ_VALUES + 1},
            )
            assert result.isError
            assert "max_values must be between" in result.content[0].text
            result = await session.call_tool(
                "read_data", {"path": str(path), "hdu": 0, "slices": [[False, 1], [0, 1]]},
            )
            assert result.isError

            for candidate, message in (
                (outside_path, "outside the allowed directories"),
                (escape_link, "outside the allowed directories"),
                (allowed / "absent.fits", "was not found"),
                (allowed, "regular file"),
                (invalid, "Could not read the file as FITS"),
            ):
                result = await session.call_tool("inspect_file", {"path": str(candidate)})
                assert result.isError
                assert message in result.content[0].text

    asyncio.run(asyncio.wait_for(check_server(), timeout=20))
