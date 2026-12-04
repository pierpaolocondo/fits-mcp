import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from re import compile
from stat import S_ISREG
from typing import BinaryIO, Literal

from astropy.io import fits
from astropy.io.fits.card import Undefined
from astropy.io.fits.hdu.base import _BaseHDU
from astropy.io.fits.verify import VerifyError
from astropy.utils.exceptions import AstropyWarning

from .conventions import recognize_product
from .serialization import compact_size

HDUSelector = int | str
InspectionMode = Literal["context", "brief"]
MAX_HDUS = 128
MAX_HDU_LOOKUP = 4096
MAX_COLUMNS = 128
MAX_CONTEXT_COLUMNS = 24
MAX_HEADER_CARDS = 256
MAX_CONTEXT_BYTES = 16 * 1024
WCS_KEYWORD = compile(r"(?:WCSAXES|WCSNAME|RADESYS|EQUINOX|LONPOLE|LATPOLE|(?:PC|CD|PV|PS)\d+_\d+)")
WCS_MATRIX = compile(r"(?:PC|CD)\d+_\d+")
AXIS_KEYWORDS = ("CTYPE", "CUNIT", "CRPIX", "CRVAL", "CDELT", "CROTA")
OBSERVATION_KEYS = ("OBJECT", "TELESCOP", "INSTRUME", "DATE-OBS", "EXPOSURE")
REFERENCE_KEYS = ("RESPFILE", "ANCRFILE", "BACKFILE")
FITS_READ_ERRORS = (ValueError, RuntimeError, OSError, EOFError, VerifyError)


def read_error_message(error: Exception) -> str:
    """Describe expected read failures consistently at the tool boundary."""
    if isinstance(error, FileNotFoundError):
        return "FITS file was not found."
    if isinstance(error, PermissionError):
        return "Permission denied while accessing the FITS file."
    if isinstance(error, (OSError, EOFError, VerifyError)):
        return "Could not read the file as FITS."
    return str(error)


def authorized_path(path: str | Path, roots: tuple[Path, ...]) -> Path:
    """Resolve a local path and require containment in an allowed directory."""
    resolved = Path(path).expanduser().resolve()
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError("Path is outside the allowed directories.")
    return resolved


def regular_file(path: str | Path) -> Path:
    """Resolve a local path and require a regular file."""
    path = Path(path).expanduser().resolve(strict=True)
    if not S_ISREG(path.stat().st_mode):
        raise ValueError("Path must refer to a regular file.")
    return path


@contextmanager
def open_fits(
    source: str | Path | BinaryIO, *, stored_header: bool = False, memmap: bool = True,
    raw_image: bool = False, character_as_bytes: bool = False,
) -> Iterator[fits.HDUList]:
    """Open FITS headers lazily and keep the read-only source alive."""
    if isinstance(source, (str, Path)):
        source = regular_file(source)
    with fits.open(
        source, mode="readonly", memmap=memmap, lazy_load_hdus=True,
        disable_image_compression=stored_header, do_not_scale_image_data=raw_image,
        character_as_bytes=character_as_bytes,
    ) as hdus:
        yield hdus


def resolve_hdu(
    hdus: fits.HDUList, hdu: HDUSelector, extver: int | None = None,
) -> tuple[int, _BaseHDU]:
    """Resolve an index or a unique case-insensitive name and optional EXTVER."""
    if isinstance(hdu, int) and not isinstance(hdu, bool):
        if extver is not None:
            raise ValueError("EXTVER applies to HDU names. Select an index or a name with EXTVER.")
        if hdu < 0:
            raise ValueError("HDU index must be non-negative.")
        try:
            return hdu, hdus[hdu]
        except IndexError:
            raise ValueError(f"HDU index {hdu} was not found.") from None
    if not isinstance(hdu, str) or not hdu.strip():
        raise ValueError("Provide a non-negative HDU index or a non-empty HDU name.")
    if extver is not None and (isinstance(extver, bool) or not isinstance(extver, int) or extver < 1):
        raise ValueError("EXTVER must be a positive integer.")

    name = hdu.strip().casefold()
    matches = []
    for index, candidate in enumerate(islice(hdus, MAX_HDU_LOOKUP + 1)):
        if index == MAX_HDU_LOOKUP:
            raise ValueError(f"Name search is limited to {MAX_HDU_LOOKUP} HDUs. Use an index.")
        if candidate.name.strip().casefold() == name:
            version = candidate.header.get("EXTVER", 1)
            if extver is None or version == extver:
                matches.append((index, candidate))
    selector = repr(hdu) if extver is None else f"{hdu!r} with EXTVER {extver}"
    if not matches:
        raise ValueError(f"HDU {selector} was not found.")
    if len(matches) > 1:
        indices = ", ".join(str(index) for index, _ in matches[:16])
        if len(matches) > 16:
            indices += ", …"
        raise ValueError(f"HDU {selector} is ambiguous at indices {indices}. Use an index or unique EXTVER.")
    return matches[0]


def hdu_identity(hdu: _BaseHDU, index: int) -> dict:
    """Identify a resolved HDU and retain any declared extension version."""
    identity = {"index": index, "name": hdu.name}
    if "EXTVER" in hdu.header:
        identity["version"] = hdu.header["EXTVER"]
    return identity


def inspect_hdu_structure(hdu: _BaseHDU, index: int) -> dict:
    """Describe the basic layout of an HDU from its header."""
    header = hdu.header
    result = {**hdu_identity(hdu, index), "type": type(hdu).__name__}
    if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
        result.update(rows=header.get("NAXIS2"), column_count=header.get("TFIELDS"))
    elif hdu.is_image:
        ndim = header.get("NAXIS", 0)
        # FITS numbers axes from fastest to slowest; NumPy lists them in reverse.
        result.update(shape=[header[f"NAXIS{i}"] for i in range(ndim, 0, -1)], bitpix=header.get("BITPIX"))
    return result


def _columns(hdu: fits.BinTableHDU | fits.TableHDU, limit: int, detailed: bool) -> dict:
    descriptions = []
    for index, column in enumerate(islice(hdu.columns, limit)):
        item = {"name": column.name, "format": str(column.format)}
        declared = {"unit": column.unit, "dim": column.dim}
        if detailed:
            item["index"] = index
            declared.update(scale=column.bscale, zero=column.bzero, null=column.null)
        item.update({key: value for key, value in declared.items() if value is not None})
        descriptions.append(item)
    result = {"columns": descriptions}
    if len(hdu.columns) > limit:
        result["columns_truncated"] = True
    return result


def _axes(header: fits.Header, shape: list[int], detailed: bool) -> list[dict]:
    axes = []
    for index, length in enumerate(shape):
        fits_axis = len(shape) - index
        keywords = [f"{key}{fits_axis}" for key in AXIS_KEYWORDS]
        evidence = {key: header[key] for key in keywords if key in header}
        axes.append({"index": index, "fits_axis": fits_axis, "length": length, "wcs": evidence} if detailed else evidence)
    return axes


def inspect_hdu(path: str | Path, hdu: HDUSelector, extver: int | None = None) -> dict:
    """Describe one logical HDU, including declared image axes or table columns."""
    with open_fits(path) as hdus:
        index, selected = resolve_hdu(hdus, hdu, extver)
        header = selected.header
        result = inspect_hdu_structure(selected, index)
        matches = recognize_product([header], start=index)
        if matches:
            result["classification"] = {"matches": matches}

        if isinstance(selected, (fits.BinTableHDU, fits.TableHDU)):
            result.update(_columns(selected, MAX_COLUMNS, detailed=True))
        elif selected.is_image:
            storage = {key: header[key] for key in ("BUNIT", "BSCALE", "BZERO", "BLANK") if key in header}
            if storage:
                result["storage"] = storage
            result["axes"] = _axes(header, result["shape"], detailed=True)
            wcs_keys = list(islice((key for key in header if WCS_KEYWORD.fullmatch(key)), MAX_HEADER_CARDS + 1))
            if wcs_keys:
                result["wcs"] = {key: header[key] for key in wcs_keys[:MAX_HEADER_CARDS]}
            if len(wcs_keys) > MAX_HEADER_CARDS:
                result["wcs_truncated"] = True
        return result


def header_page(
    header: fits.Header, identity: dict, keys: list[str] | None, offset: int, limit: int,
) -> dict:
    """Return original matching cards and pagination from a stored header."""
    if offset < 0 or not 1 <= limit <= MAX_HEADER_CARDS:
        raise ValueError(f"Offset must be non-negative and limit must be 1 to {MAX_HEADER_CARDS}.")
    if keys is not None and len(keys) > MAX_HEADER_CARDS:
        raise ValueError(f"Select up to {MAX_HEADER_CARDS} keywords per request.")
    requested = None if keys is None else dict.fromkeys(map(fits.Card.normalize_keyword, keys))
    page = []
    found = set()
    matched = 0
    for index, card in enumerate(header.cards):
        keyword = fits.Card.normalize_keyword(card.keyword)
        if requested is not None and keyword not in requested:
            continue
        if requested is not None:
            found.add(keyword)
        if offset <= matched < offset + limit:
            value = card.value
            entry = {
                "index": index, "keyword": card.keyword, "value": None if isinstance(value, Undefined) else value,
            }
            if card.comment:
                entry["comment"] = card.comment
            page.append(entry)
        matched += 1
    result = {
        "hdu": identity, "offset": offset, "matched_cards": matched,
        "next_offset": offset + limit if offset + limit < matched else None, "cards": page,
    }
    missing = [key for key in requested if key not in found] if requested else []
    if missing:
        result["missing_keys"] = missing
    return result


def read_header(
    path: str | Path, hdu: HDUSelector, keys: list[str] | None = None,
    offset: int = 0, limit: int = 100, extver: int | None = None,
) -> dict:
    """Page stored FITS cards in original order, with duplicate keywords retained."""
    with open_fits(path, stored_header=True) as hdus:
        index, selected = resolve_hdu(hdus, hdu, extver)
        return header_page(selected.header, hdu_identity(selected, index), keys, offset, limit)


def _context(hdu: _BaseHDU, entry: dict) -> dict:
    header = hdu.header
    detail = {}
    if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
        detail.update(_columns(hdu, MAX_CONTEXT_COLUMNS, detailed=False))
    elif entry.get("shape"):
        axes = _axes(header, entry["shape"], detailed=False)
        if any(axes):
            detail["axes"] = axes
        if "BUNIT" in header:
            detail["unit"] = header["BUNIT"]
        if any(WCS_MATRIX.fullmatch(key) for key in header):
            detail["wcs_matrix_present"] = True
    references = {key: header[key] for key in REFERENCE_KEYS if key in header}
    if references:
        detail["references"] = references
    return detail


def inspect_file(path: str | Path, mode: InspectionMode = "context") -> dict:
    """Return a bounded FITS inventory, with header-derived context by default."""
    if mode not in ("context", "brief"):
        raise ValueError("Inspection mode must be context or brief.")
    path = regular_file(path)
    result = {"file": {"name": path.name, "size_bytes": path.stat().st_size}, "hdu_count": None, "hdus": []}
    # Leave space for the count, warnings about truncation, and JSON key delimiters.
    remaining = MAX_CONTEXT_BYTES - compact_size(result) - 128
    details_truncated = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", AstropyWarning)
        with open_fits(path) as hdus:
            # The HDU limit bounds inventory and header processing, not archive decompression.
            inventory = list(islice(hdus, MAX_HDUS + 1))
            inventory_truncated = len(inventory) > MAX_HDUS
            for index, hdu in enumerate(inventory[:MAX_HDUS]):
                entry = inspect_hdu_structure(hdu, index)
                size = compact_size(entry) + 1
                if size > remaining:
                    inventory_truncated = True
                    break
                result["hdus"].append(entry)
                remaining -= size

            shown = inventory[:len(result["hdus"])]
            headers = [hdu.header for hdu in shown]
            metadata = {}
            matches = []
            for key in OBSERVATION_KEYS:
                entries = [{"hdu": i, "value": header[key]} for i, header in enumerate(headers) if key in header]
                if entries:
                    size = compact_size({key: entries}) + 1
                    if size <= remaining:
                        metadata[key] = entries
                        remaining -= size
                    else:
                        details_truncated = True
            for match in recognize_product(headers):
                size = compact_size(match) + 1
                if size <= remaining:
                    matches.append(match)
                    remaining -= size
                else:
                    details_truncated = True
            if metadata:
                result["metadata"] = metadata
            if matches:
                result["classification"] = {"matches": matches}

            if mode == "context":
                for hdu, entry in zip(shown, result["hdus"]):
                    detail = _context(hdu, entry)
                    if detail:
                        size = compact_size(detail)
                        if size <= remaining:
                            entry.update(detail)
                            remaining -= size
                        else:
                            details_truncated = True

    inventory_warnings = []
    messages = dict.fromkeys(str(warning.message) for warning in caught)
    for message in messages:
        size = compact_size(message) + 1
        if size <= remaining:
            inventory_warnings.append(message)
            remaining -= size
        else:
            details_truncated = True
    if not inventory_truncated and not messages:
        result["hdu_count"] = len(inventory)
    if inventory_truncated:
        result["inventory_truncated"] = True
    if inventory_warnings:
        result["inventory_warnings"] = inventory_warnings
    if details_truncated:
        result["details_truncated"] = True
    return result
