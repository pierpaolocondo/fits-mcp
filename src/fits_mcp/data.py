"""Bounded access to logical FITS image and table values."""

import bz2
import gzip
import lzma
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from math import prod
from os import fstat
from pathlib import Path
from re import fullmatch
from typing import BinaryIO
from zipfile import BadZipFile, ZIP_BZIP2, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from astropy.io import fits
from pydantic import StrictInt

from .inspection import HDUSelector, MAX_COLUMNS, hdu_identity, open_fits, regular_file, resolve_hdu
from .wcs_selection import WorldPoint, resolve_point

Range = tuple[StrictInt, StrictInt]
ImageSlices = list[Range | None]
MAX_READ_VALUES = 10_000
MAX_SUMMARY_VALUES = 100_000
MAX_WORK_BYTES = 32 * 1024**2
MAX_TEXT_BYTES = 64 * 1024
IMAGE_DTYPES = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}
TABLE_DTYPES = {
    "A": "S1", "L": "S1", "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8",
    "E": ">f4", "D": ">f8", "C": ">c8", "M": ">c16",
}


@dataclass
class ReadBudget:
    """Track cumulative data work in bytes across selections."""

    remaining: int = MAX_WORK_BYTES

    def charge(self, size: int) -> None:
        if size > self.remaining:
            raise ValueError("Selection exceeds the remaining read budget. Request a smaller selection.")
        self.remaining -= size


@contextmanager
def _data_source(path: Path, archive_budget: ReadBudget | None) -> Iterator[tuple[BinaryIO, int, bool]]:
    """Provide random access, bounding whole-file compression before FITS parsing."""
    formats = ((b"PK\x03\x04", ZipFile), (b"\x1f\x8b", gzip.open),
               (b"BZh", bz2.open), (b"\xfd7zXZ\x00", lzma.open))
    with path.open("rb") as file:
        magic = file.read(6)
        opener = next((decompress for prefix, decompress in formats if magic.startswith(prefix)), None)
        file.seek(0)
        size = fstat(file.fileno()).st_size
        if opener is None:
            yield file, size, True
            return

        limit = MAX_WORK_BYTES
        if size > limit:
            raise ValueError("Compressed FITS input exceeds the 32 MiB read budget. Use a decompressed copy.")
        if archive_budget is not None:
            if size >= archive_budget.remaining:
                raise ValueError("Compressed FITS input exceeds the remaining batch archive budget.")
            limit = archive_budget.remaining - size
            # Reserve the limit during decompression. Refund unused bytes on success.
            archive_budget.remaining = 0

        try:
            if opener is ZipFile:
                with ZipFile(file) as archive:
                    members = [entry for entry in archive.infolist() if not entry.is_dir()]
                    if len(members) != 1:
                        raise ValueError("A FITS archive must contain one file.")
                    if members[0].compress_type not in (ZIP_STORED, ZIP_DEFLATED, ZIP_BZIP2):
                        raise ValueError("Use a decompressed copy for this ZIP compression method.")
                    with archive.open(members[0]) as stream:
                        content = stream.read(limit + 1)
            elif opener is lzma.open:
                remaining = file.read()
                content = bytearray()
                while remaining:
                    decompressor = lzma.LZMADecompressor(memlimit=MAX_WORK_BYTES)
                    content.extend(decompressor.decompress(remaining, max_length=limit + 1 - len(content)))
                    if len(content) > limit:
                        break
                    if not decompressor.eof:
                        raise OSError("Truncated XZ stream.")
                    remaining = decompressor.unused_data.lstrip(b"\x00")
                    if (len(decompressor.unused_data) - len(remaining)) % 4:
                        raise OSError("Invalid XZ stream padding.")
            else:
                with opener(file, "rb") as stream:
                    content = stream.read(limit + 1)
        except (BadZipFile, lzma.LZMAError) as error:
            raise OSError("Could not decompress the FITS file.") from error
    if len(content) > limit:
        scope = "remaining batch archive" if archive_budget is not None else "32 MiB read"
        raise ValueError(f"Expanded FITS input exceeds the {scope} budget. Use a decompressed copy.")
    if archive_budget is not None:
        archive_budget.remaining = limit - len(content)
    with BytesIO(content) as stream:
        yield stream, len(content), False


@contextmanager
def open_data(
    path: str | Path, archive_budget: ReadBudget | None = None,
) -> Iterator[tuple[fits.HDUList, BinaryIO, int]]:
    """Share one data-capable FITS opening and its raw byte stream."""
    with _data_source(regular_file(path), archive_budget) as (stream, size, memmap):
        with open_fits(stream, memmap=memmap, raw_image=True, character_as_bytes=True) as hdus:
            yield hdus, stream, size


def _range(value: Range | None, length: int, name: str) -> Range:
    """Validate a zero-based half-open range against the declared extent."""
    start, stop = (0, length) if value is None else value
    if not 0 <= start <= stop <= length:
        raise ValueError(f"{name} must satisfy 0 <= start <= stop <= {length}.")
    return start, stop


def _check_values(count: int, limit: int) -> None:
    if count > limit:
        raise ValueError(f"Selection exceeds max_values ({limit}). Request a smaller selection.")


def _integer_scaling(scale: int | float, zero: int | float) -> tuple[int, int] | None:
    """Keep integral FITS scaling exact, including the unsigned 64-bit convention."""
    if all(isinstance(value, int) or value.is_integer() for value in (scale, zero)):
        return int(scale), int(zero)
    return None


def _image(
    hdu: fits.PrimaryHDU | fits.ImageHDU | fits.CompImageHDU, slices: ImageSlices | None, limit: int,
    budget: ReadBudget,
    world: WorldPoint | None,
) -> dict:
    header = hdu.header
    source_shape = tuple(hdu.shape)
    if slices is not None and len(slices) != len(source_shape):
        raise ValueError("Provide one slice per image axis in NumPy order.")
    bounds = [
        _range(interval, length, f"Slice for axis {axis}")
        for axis, (interval, length) in enumerate(zip(slices or [None] * len(source_shape), source_shape))
    ]
    world_selection = None
    if world is not None:
        world_selection = resolve_point(header, source_shape, world)
        axis = world_selection["numpy_axis"]
        if slices is not None and slices[axis] is not None:
            raise ValueError("Use null for the image axis selected by world coordinates.")
        plane = world_selection["index"]
        bounds[axis] = (plane, plane + 1)
    shape = [stop - start for start, stop in bounds]
    count = prod(shape) if shape else 0
    _check_values(count, limit)
    # Empty trailing axes can still generate many list containers.
    prefix_size = 1
    for length in shape:
        prefix_size *= length
        _check_values(prefix_size, limit)

    bitpix = header["BITPIX"]
    dtype = np.dtype(IMAGE_DTYPES[bitpix])
    scale = header.get("BSCALE", 1)
    zero = header.get("BZERO", 0)
    blank = header.get("BLANK") if bitpix > 0 else None
    if count:
        if isinstance(hdu, fits.CompImageHDU):
            tile_shape = map(int, hdu.tile_shape)
            expanded = prod(
                ((stop - 1) // tile - start // tile + 1) * tile
                for (start, stop), tile in zip(bounds, tile_shape)
            )
            budget.charge(expanded * max(dtype.itemsize, 8))
        else:
            budget.charge(count * max(dtype.itemsize, 8))
        stored = hdu.section[tuple(slice(start, stop) for start, stop in bounds)]
        if scale == 1 and zero == 0 and blank is None:
            values = stored.tolist()
        else:
            valid = np.ones(shape, dtype=bool) if blank is None else stored != blank
            physical = np.empty(shape, dtype=object)
            integer_scaling = _integer_scaling(scale, zero) if bitpix > 0 else None
            factor, offset = integer_scaling or (scale, zero)
            physical.flat[:] = [
                (value * factor + offset if offset else value * factor) if present else None
                for value, present in zip(stored.ravel().tolist(), valid.ravel())
            ]
            values = physical.tolist()
    else:
        values = np.empty(shape, dtype=dtype).tolist() if shape else []

    result = {
        "kind": "image", "selection": {"slices": [list(interval) for interval in bounds]},
        "source_shape": list(source_shape), "shape": shape, "bitpix": bitpix,
        "value_kind": "numeric", "value_count": count, "values": values,
    }
    if world_selection is not None:
        result["world"] = world_selection
    for output, keyword in (("unit", "BUNIT"), ("scale", "BSCALE"), ("zero", "BZERO"), ("blank", "BLANK")):
        if keyword in header:
            result[output] = header[keyword]
    return result


def _native(value: object) -> object:
    """Convert NumPy scalars and arrays to native values, preserving invalid ASCII bytes."""
    if isinstance(value, (np.ndarray, np.generic)):
        return _native(value.tolist())
    if isinstance(value, list):
        return [_native(item) for item in value]
    if isinstance(value, bytes) and value.isascii():
        text = value.decode("ascii")
        return text if text.isprintable() else value
    return value


def _logical(storage: np.ndarray | np.generic, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode FITS logical bytes and distinguish undefined from invalid storage."""
    codes = np.asarray(storage).view(np.uint8)
    if not np.all(np.isin(codes, [0, ord("T"), ord("F")])):
        raise ValueError(f"Invalid logical FITS value in column {name!r}.")
    return codes == ord("T"), codes == 0


def _heap_values(
    stream: BinaryIO, position: int, count: int, dtype: np.dtype,
) -> np.ndarray:
    """Read the stored values needed to interpret a variable-length cell."""
    if not count:
        return np.empty(0, dtype=dtype)
    previous = stream.tell()
    try:
        stream.seek(position)
        raw = stream.read(count * dtype.itemsize)
    finally:
        stream.seek(previous)
    return np.frombuffer(raw, dtype=dtype, count=count)


def _table(
    hdu: fits.BinTableHDU | fits.TableHDU, stream: BinaryIO,
    columns: list[str] | None, rows: Range | None, elements: Range | None, limit: int, budget: ReadBudget,
) -> dict:
    header = hdu.header
    row_size, source_rows = header["NAXIS1"], header["NAXIS2"]
    start, stop = _range(rows, source_rows, "Rows")
    nrows = stop - start
    names = hdu.columns.names
    requested = names if columns is None else columns
    if not 1 <= len(requested) <= MAX_COLUMNS:
        raise ValueError(f"Select between 1 and {MAX_COLUMNS} table columns.")
    indexes = []
    for name in requested:
        matches = [i for i, candidate in enumerate(names) if name == candidate]
        if not matches:
            matches = [i for i, candidate in enumerate(names) if name.casefold() == candidate.casefold()]
        if len(matches) != 1 or matches[0] in indexes:
            raise ValueError(f"Column {name!r} must identify one distinct table column.")
        indexes.append(matches[0])

    if elements is not None and (len(indexes) != 1 or not 0 <= elements[0] <= elements[1]):
        raise ValueError("Elements requires one vector column and 0 <= start <= stop.")
    _check_values(nrows * len(indexes), limit)
    budget.charge(nrows * row_size)
    selected_rows = hdu.data[start:stop]
    raw_rows = np.asarray(selected_rows)
    ascii_table = isinstance(hdu, fits.TableHDU)
    heap_start = header.get("THEAP", row_size * source_rows)
    heap_size = row_size * source_rows + header.get("PCOUNT", 0) - heap_start
    file_heap = hdu.fileinfo()["datLoc"] + heap_start
    result_columns = []
    value_count = 0

    for index in indexes:
        column = hdu.columns[index]
        layout = str(column.format)
        raw = raw_rows[column.name]
        if ascii_table:
            code, variable = layout[0], False
            cell_shape = []
        else:
            match = fullmatch(r"(\d*)([A-Z])([A-Z]?)(?:\(\d*\))?", layout)
            if match is None:
                raise ValueError(f"Unsupported FITS column format {layout!r}.")
            repeat, storage_code, element_code = match.groups()
            variable = storage_code in ("P", "Q")
            code = element_code if variable else storage_code
            cell_shape = [int(repeat or 1)] if code == "X" else list(raw.shape[1:])

        value_kind = (
            "string" if code == "A" else "boolean" if code in ("L", "X") else
            "complex" if code in ("C", "M") else "numeric"
        )
        if variable:
            if code not in TABLE_DTYPES or raw.ndim != 2 or raw.shape[1] != 2 or int(repeat or 1) != 1:
                raise ValueError(f"Unsupported variable-length FITS column format {layout!r}.")
            dtype = np.dtype(TABLE_DTYPES[code])
            cells = [(int(length), int(offset)) for length, offset in raw]
            for length, offset in cells:
                if length < 0 or (length and (offset < 0 or offset + length * dtype.itemsize > heap_size)):
                    raise ValueError(f"Invalid heap descriptor in column {column.name!r}.")
            lengths = [length for length, _ in cells]
            column_work = sum(lengths) * max(dtype.itemsize, 8)
        else:
            if elements is not None:
                _range(elements, prod(cell_shape), "Elements")
                if not cell_shape:
                    raise ValueError("Elements requires a vector column.")
            lengths = [prod(cell_shape)] * nrows
            column_work = nrows * prod(cell_shape) * max(raw.dtype.itemsize, 8)

        # Ragged cells are intersected with the requested element interval independently.
        selected_lengths = lengths if elements is None else [
            max(0, min(length, elements[1]) - elements[0]) for length in lengths
        ]
        value_count += sum(selected_lengths)
        _check_values(value_count, limit)
        budget.charge(column_work)

        integral = None
        scale = column.bscale if column.bscale is not None else 1
        zero = column.bzero if column.bzero is not None else 0
        if not ascii_table and code in ("B", "I", "J", "K") and (scale != 1 or zero != 0):
            integral = _integer_scaling(scale, zero)
        if integral is not None and not variable:
            factor, offset = integral
            physical = raw.astype(object) * factor + offset
        else:
            physical = selected_rows.field(index)
        values = []
        for row, value in enumerate(physical):
            storage = raw[row]
            mask = None
            if variable and (column.null is not None or code == "L" or integral is not None):
                length, offset = cells[row]
                storage = _heap_values(stream, file_heap + offset, length, dtype).reshape(value.shape)
                if code == "L":
                    value, mask = _logical(storage, column.name)
                elif code in ("B", "I", "J", "K"):
                    if column.null is not None:
                        mask = storage == column.null
                    if integral is not None:
                        factor, zero_point = integral
                        value = storage.astype(object) * factor + zero_point
            elif ascii_table:
                text = storage.strip()
                null = None if column.null is None else str(column.null).strip().encode("ascii")
                if text == null or (code != "A" and text == b""):
                    value = None
            elif code == "L":
                value, mask = _logical(storage, column.name)
            elif column.null is not None and code in ("B", "I", "J", "K") and not variable:
                mask = storage == column.null
            if mask is not None and np.any(mask):
                if np.ndim(value) == 0:
                    value = None
                else:
                    value = np.asarray(value, dtype=object)
                    value[np.asarray(mask).reshape(value.shape)] = None
            if elements is not None:
                value = np.asarray(value).ravel()[slice(*elements)]
            values.append(_native(value))

        field = {"name": column.name, "format": layout, "value_kind": value_kind,
                 "value_count": sum(selected_lengths), "values": values}
        declared = {"unit": column.unit, "scale": column.bscale, "zero": column.bzero, "null": column.null}
        field.update({key: value for key, value in declared.items() if value is not None})
        if column.dim is not None:
            field["dim"] = column.dim
        if variable:
            field["variable_length"] = True
            field["cell_lengths"] = lengths
            if elements is not None:
                field["selected_lengths"] = selected_lengths
        else:
            field["cell_shape"] = cell_shape
            if elements is not None:
                field["source_cell_shape"] = cell_shape
                field["cell_shape"] = [elements[1] - elements[0]]
        result_columns.append(field)

    selection = {"rows": [start, stop]}
    if elements is not None:
        selection["elements"] = list(elements)
    return {"kind": "table", "source_rows": source_rows, "value_count": value_count,
            "selection": selection, "columns": result_columns}


def select_data(
    selected: fits.PrimaryHDU | fits.ImageHDU | fits.CompImageHDU | fits.BinTableHDU | fits.TableHDU,
    index: int, stream: BinaryIO, size: int, columns: list[str] | None, rows: Range | None,
    slices: ImageSlices | None, elements: Range | None, max_values: int, budget: ReadBudget,
    world: WorldPoint | None = None,
) -> dict:
    """Use one open HDU for a bounded logical image or table selection."""
    info = selected.fileinfo()
    if info is not None and info["datLoc"] + info["datSpan"] > size:
        raise ValueError("The FITS data unit is truncated.")
    if isinstance(selected, (fits.BinTableHDU, fits.TableHDU)):
        if slices is not None or world is not None:
            raise ValueError("Use rows, columns and elements for tables.")
        result = _table(selected, stream, columns, rows, elements, max_values, budget)
    elif isinstance(selected, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) and not isinstance(
        selected, fits.GroupsHDU,
    ):
        if any(option is not None for option in (rows, columns, elements)):
            raise ValueError("Use slices for images.")
        result = _image(selected, slices, max_values, budget, world)
    else:
        raise ValueError("Data access supports image and table HDUs.")
    return {"hdu": hdu_identity(selected, index), **result}


def _read_selection(
    path: str | Path, hdu: HDUSelector, columns: list[str] | None, rows: Range | None,
    slices: ImageSlices | None, elements: Range | None, max_values: int, max_allowed: int,
    extver: int | None, world: WorldPoint | None,
) -> dict:
    if not 1 <= max_values <= max_allowed:
        raise ValueError(f"max_values must be between 1 and {max_allowed}.")
    with open_data(path) as (hdus, stream, size):
        index, selected = resolve_hdu(hdus, hdu, extver)
        return select_data(
            selected, index, stream, size, columns, rows, slices, elements, max_values, ReadBudget(MAX_WORK_BYTES),
            world,
        )


def _text_bytes(value: object) -> int:
    if isinstance(value, list):
        return sum(_text_bytes(item) for item in value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, bytes):
        return 2 * len(value)
    return 0


def read_data(
    path: str | Path, hdu: HDUSelector, columns: list[str] | None = None, rows: Range | None = None,
    slices: ImageSlices | None = None, elements: Range | None = None, max_values: int = 1000,
    extver: int | None = None, world: WorldPoint | None = None,
) -> dict:
    """Read the complete selection as logical FITS values.

    Args:
        path: Local FITS file path.
        hdu: Zero-based HDU index or extension name.
        extver: Optional extension version for a named HDU.
        columns: Table column names, or all columns when omitted.
        rows: Half-open table row range, or all rows when omitted.
        slices: Half-open image ranges in NumPy axis order.
        world: Optional physical coordinate selecting one affine axis of the image.
        elements: Half-open range in one flattened vector column.
        max_values: Maximum scalar values the selection may contain.

    Returns:
        Values, units, storage conventions, and selection metadata.
    """
    result = _read_selection(path, hdu, columns, rows, slices, elements, max_values, MAX_READ_VALUES, extver, world)
    check_text_budget(result)
    return result


def check_text_budget(result: dict) -> None:
    """Bound text returned from one data selection before encoding."""
    fields = result["columns"] if result["kind"] == "table" else [result]
    if sum(_text_bytes(field["values"]) for field in fields) > MAX_TEXT_BYTES:
        raise ValueError("Selected strings exceed the 64 KiB text budget. Request a smaller selection.")
