import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from pydantic import ValidationError

from fits_mcp import batch, data, summaries
from fits_mcp.wcs_selection import WorldPoint, resolve_point


def spectral_header(*, increment=200.0, ctype="FREQ", unit="MHz"):
    return fits.Header({
        "NAXIS": 3, "NAXIS1": 4, "NAXIS2": 3, "NAXIS3": 5, "CTYPE3": ctype,
        "CUNIT3": unit, "CRPIX3": 1.0, "CRVAL3": 1400.0, "CDELT3": increment,
    })


@pytest.mark.parametrize("matrix", ["PC", "CD"])
def test_world_read_and_summary_match_astropy(tmp_path, matrix):
    values = np.arange(60, dtype=np.int16).reshape(5, 3, 4)
    image = fits.CompImageHDU(values, name="SCI", header=spectral_header())
    if matrix == "PC":
        image.header["PC3_3"] = -0.5
    else:
        image.header.update({"CD1_1": 1.0, "CD2_2": 1.0, "CD3_3": -100.0})
    path = tmp_path / "cube.fits"
    image.writeto(path)
    point = WorldPoint(axis="ctype3", value=1.18, unit="GHz")
    slices = [None, (1, 3), (0, 3)]

    with fits.open(path, mode="readonly") as hdus:
        wcs = WCS(hdus["SCI"].header, fix=False)
        fractional = wcs.world_to_pixel_values(0, 0, (1.18 * u.GHz).to_value(u.Hz))[2]
        plane = round(float(fractional))
        expected = hdus["SCI"].section[plane:plane + 1, 1:3, 0:3].copy()
    result = data.read_data(path, "SCI", world=point, slices=slices)
    assert result["selection"]["slices"] == [[plane, plane + 1], [1, 3], [0, 3]]
    np.testing.assert_array_equal(result["values"], expected)
    assert result["world"] == {
        "ctype": "FREQ", "fits_axis": 3, "numpy_axis": 0, "fractional_pixel": pytest.approx(fractional),
        "index": plane, "value": 1.18, "unit": "GHz", "center": pytest.approx(1.2),
    }
    summary = summaries.summarize_data(path, "SCI", world=point, slices=slices)
    assert summary["world"] == result["world"]
    assert summary["statistics"]["mean"] == pytest.approx(expected.mean())
    with pytest.raises(ValueError, match="Use null"):
        data.read_data(path, "SCI", world=point, slices=[(1, 2), None, None])
    with pytest.raises(ValueError, match="max_values"):
        data.read_data(path, "SCI", world=point, slices=slices, max_values=1)


@pytest.mark.parametrize(("keys", "value", "unit", "reason"), [
    ({"CTYPE3": "FREQ-LOG"}, 1400, "MHz", "affine CTYPE"),
    ({"CTYPE3": "FREQ-TAB"}, 1400, "MHz", "affine CTYPE"),
    ({"PC3_1": 1, "PC1_3": 1, "PC3_3": 0, "PC1_1": 0}, 1400, "MHz", "coupled or permuted"),
    ({"PC2_3": 0.1}, 1400, "MHz", "coupled or permuted"),
    ({"PC003003": 1}, 1400, "MHz", "Legacy WCS"),
    ({"PC3_3": 1, "CD3_3": 200}, 1400, "MHz", "Mixed PC and CD"),
    ({"WCSAXES": 4}, 1400, "MHz", "dimensionality"),
    ({"PV3_0": 1}, 1400, "MHz", "distortion or auxiliary"),
    ({"CTYPE3": "RA---TAN"}, 1400, "MHz", "affine CTYPE"),
    ({"CRVAL3": 1e17, "CDELT3": 0.1}, 1e17, "MHz", "precision"),
    ({}, 1500, "MHz", "halfway"),
    ({}, 2600, "MHz", "outside"),
    ({}, 2, "m", "directly convertible"),
])
def test_world_selection_rejects_unsupported_cases(keys, value, unit, reason):
    header = spectral_header()
    header.update(keys)
    with pytest.raises(ValueError, match=reason):
        resolve_point(header, (5, 3, 4), WorldPoint(axis="CTYPE3", value=value, unit=unit))


def test_world_metadata_must_be_unambiguous():
    for bad_value in (True, float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            WorldPoint(axis="CTYPE3", value=bad_value, unit="MHz")
    header = spectral_header()
    header.append(("CRPIX3", 2.0), bottom=True)
    with pytest.raises(ValueError, match="Ambiguous WCS"):
        resolve_point(header, (5, 3, 4), WorldPoint(axis="CTYPE3", value=1400, unit="MHz"))


def test_world_selection_uses_each_selected_hdu_even_for_companions(tmp_path):
    base = tmp_path / "science.fits"
    peer = tmp_path / "companion.fits"
    primary = fits.PrimaryHDU(header=fits.Header({"MAPFILE": peer.name}))
    values = np.arange(60, dtype=np.int16).reshape(5, 3, 4)
    fits.HDUList([primary, fits.ImageHDU(values, name="SCI", header=spectral_header())]).writeto(base)
    fits.HDUList([
        fits.PrimaryHDU(), fits.ImageHDU(values, name="SCI", header=spectral_header(increment=400)),
        fits.ImageHDU(values, name="QUALITY"),
    ]).writeto(peer)
    position = {"axis": "CTYPE3", "value": 1800, "unit": "MHz"}
    link = {"hdu": 0, "keyword": "MAPFILE"}
    original, other, missing = batch.read_batch(base, [
        batch.DataRequest(op="data", hdu="SCI", world=position),
        batch.SummaryRequest(op="summary", hdu="SCI", source=link, world=position),
        batch.DataRequest(op="data", hdu="QUALITY", source=link, world=position),
    ])["results"]
    assert original["result"]["world"]["index"] == 2
    assert other["result"]["world"]["index"] == 1
    assert other["source"]["path"] == str(peer.resolve())
    assert "Missing WCS keyword CTYPE3" in missing["error"]
