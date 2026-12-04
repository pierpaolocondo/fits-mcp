"""Resolve one declared affine FITS coordinate using header evidence."""

from math import floor, isclose, isfinite
from re import fullmatch
from typing import Annotated

from astropy import units as u
from astropy.io import fits
from pydantic import BaseModel, ConfigDict, Field

AFFINE_TYPES = {"LINEAR", "TIME", "FREQ", "WAVE", "AWAV", "ENER", "WAVN", "VRAD", "VOPT", "VELO"}


class WorldPoint(BaseModel):
    """Physical coordinate on one declared world axis in the selected HDU."""

    model_config = ConfigDict(extra="forbid")

    axis: str = Field(description="FITS CTYPE keyword, for example CTYPE3.")
    value: Annotated[float, Field(strict=True, allow_inf_nan=False)] = Field(description="Physical coordinate.")
    unit: str = Field(description="Unit directly convertible to the declared axis unit.")


def _card(header: fits.Header, key: str, *, default: object = None) -> object:
    """Read one unambiguous WCS card or an explicit convention default."""
    if key not in header:
        if default is None:
            raise ValueError(f"Missing WCS keyword {key}.")
        return default
    if header.count(key) != 1:
        raise ValueError(f"Ambiguous WCS keyword {key}.")
    return header[key]


def _finite_number(header: fits.Header, key: str, *, default: int | None = None) -> float:
    """Read a finite numeric WCS card."""
    value = _card(header, key, default=default)
    try:
        if type(value) in (int, float) and isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"WCS keyword {key} must be a finite number.")


def resolve_point(header: fits.Header, shape: tuple[int, ...], point: WorldPoint) -> dict:
    """Resolve an explicitly declared one-axis affine WCS without invoking wcslib."""
    axis = fullmatch(r"CTYPE([1-9][0-9]?)", point.axis.upper())
    if not axis or not 1 <= int(axis[1]) <= len(shape) <= 16:
        raise ValueError("Axis must be a CTYPE keyword for an existing FITS image axis.")
    dimensions = _card(header, "WCSAXES", default=len(shape))
    if type(dimensions) is not int or dimensions != len(shape):
        raise ValueError("WCS dimensionality must match the image.")
    number = int(axis[1])
    ctype = _card(header, f"CTYPE{number}")
    if not isinstance(ctype, str) or ctype not in AFFINE_TYPES:
        raise ValueError("The selected WCS axis must have a supported affine CTYPE.")
    if any(fullmatch(r"(?:[AB]|AP|BP)_ORDER|(?:CPDIS|D2IMDIS)\d+|CROTA\d+|(?:PV|PS)\d+_\d+", key)
           for key in header):
        raise ValueError("World selection requires an affine axis without distortion or auxiliary WCS parameters.")

    matrices = set()
    for key in header:
        if fullmatch(r"(?:PC|CD)\d{6}", key):
            raise ValueError("Legacy WCS matrix notation is unsupported.")
        matrix = fullmatch(r"(PC|CD)(\d+)_(\d+)", key)
        if not matrix:
            continue
        kind, first, second = matrix.groups()
        matrices.add(kind)
        left, right = int(first), int(second)
        if max(left, right) > len(shape) or min(left, right) == 0:
            raise ValueError("The WCS matrix refers to an invalid image axis.")
        if left != right and number in (left, right) and _finite_number(header, key) != 0:
            raise ValueError("The selected WCS axis is coupled or permuted.")
    if len(matrices) > 1:
        raise ValueError("Mixed PC and CD matrix conventions are unsupported.")
    if "CD" in matrices:
        step = _finite_number(header, f"CD{number}_{number}")
    else:
        step = _finite_number(header, f"CDELT{number}") * _finite_number(header, f"PC{number}_{number}", default=1)
    if step == 0 or not isfinite(step):
        raise ValueError("The WCS axis must have a finite nonzero increment.")

    reference_pixel = _finite_number(header, f"CRPIX{number}")
    reference_value = _finite_number(header, f"CRVAL{number}")
    declared_unit = _card(header, f"CUNIT{number}")
    if not isinstance(declared_unit, str):
        raise ValueError("The WCS axis must declare a textual unit.")
    wcs_unit = u.Unit(declared_unit)
    requested_unit = u.Unit(point.unit)
    if not requested_unit.is_equivalent(wcs_unit, equivalencies=None):
        raise ValueError("The requested unit must be directly convertible to the WCS axis unit.")
    coordinate = (point.value * requested_unit).to_value(wcs_unit, equivalencies=None)
    # FITS CRPIX is one-based. Returned indices and fractional pixels are zero-based.
    pixel = reference_pixel - 1 + (coordinate - reference_value) / step
    numpy_axis = len(shape) - number
    if not isfinite(pixel) or not -0.5 < pixel < shape[numpy_axis] - 0.5:
        raise ValueError("The coordinate is outside the selected image axis.")
    if isclose(pixel - floor(pixel), 0.5, abs_tol=1e-10, rel_tol=0.0):
        raise ValueError("The coordinate is halfway between pixel centers.")
    center = floor(pixel + 0.5)
    center_value = reference_value + (center + 1 - reference_pixel) * step
    neighbors = (candidate for candidate in (center - 1, center + 1) if 0 <= candidate < shape[numpy_axis])
    if not isfinite(center_value) or any(
        center_value == reference_value + (neighbor + 1 - reference_pixel) * step for neighbor in neighbors
    ):
        raise ValueError("The WCS precision is insufficient to distinguish adjacent pixel centers.")
    actual = float((center_value * wcs_unit).to_value(requested_unit, equivalencies=None))
    if not isfinite(actual):
        raise ValueError("The selected center is not finite in the requested unit.")
    return {
        "ctype": ctype, "fits_axis": number, "numpy_axis": numpy_axis, "fractional_pixel": float(pixel),
        "index": center, "value": point.value, "unit": point.unit, "center": actual,
    }
