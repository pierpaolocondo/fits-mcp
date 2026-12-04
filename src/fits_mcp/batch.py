"""Run bounded selections against a FITS file and explicitly named companions."""

from contextlib import ExitStack
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from astropy.io.fits import Card, Header, HDUList
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from . import data, inspection, summaries
from .serialization import compact_size
from .wcs_selection import WorldPoint

MAX_BATCH_REQUESTS = 4
MAX_BATCH_FILES = 3
MAX_BATCH_BYTES = 64 * 1024


class HDURequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hdu: StrictInt | str
    extver: StrictInt | None = None


class HeaderLink(HDURequest):
    keyword: str


class BatchTarget(HDURequest):
    source: HeaderLink | None = None


class HeaderRequest(BatchTarget):
    op: Literal["header"]
    keys: list[str] | None = None
    offset: StrictInt = 0
    limit: StrictInt = 100


class SelectionRequest(BatchTarget):
    columns: list[str] | None = None
    rows: data.Range | None = None
    slices: data.ImageSlices | None = None
    world: WorldPoint | None = None
    elements: data.Range | None = None
    max_values: StrictInt | None = None


class DataRequest(SelectionRequest):
    op: Literal["data"]


class SummaryRequest(SelectionRequest):
    op: Literal["summary"]
    max_categories: StrictInt = Field(default=10, ge=1, le=summaries.MAX_CATEGORIES)


BatchRequest = Annotated[HeaderRequest | DataRequest | SummaryRequest, Field(discriminator="op")]


def _stored_header(stream: BinaryIO, offset: int) -> Header:
    """Read the on-disk cards at Astropy's header offset, including tiling cards."""
    cursor = stream.tell()
    try:
        stream.seek(offset)
        return Header.fromfile(stream)
    finally:
        stream.seek(cursor)


def _companion(
    primary: Path, hdus: HDUList, stream: BinaryIO, link: HeaderLink, roots: tuple[Path, ...],
) -> tuple[Path, dict]:
    """Resolve a unique stored header card to an authorized sibling file."""
    index, hdu = inspection.resolve_hdu(hdus, link.hdu, link.extver)
    header = _stored_header(stream, hdu.fileinfo()["hdrLoc"])
    keyword = Card.normalize_keyword(link.keyword)
    if keyword not in header:
        raise ValueError(f"Companion keyword {keyword!r} was not found.")
    if header.count(keyword) != 1:
        raise ValueError(f"Companion keyword {keyword!r} is ambiguous.")
    value = header[keyword]
    if value is None or isinstance(value, str) and value.strip().casefold() in {"", "none", "caldb", "null"}:
        raise ValueError(f"Companion keyword {keyword!r} has no local filename.")
    if (
        not isinstance(value, str) or value in {".", ".."} or
        any(character in value for character in "/\\:[]{}()") or
        not value.isprintable()
    ):
        raise ValueError(f"Companion keyword {keyword!r} must contain a literal sibling filename.")

    path = inspection.authorized_path(primary.parent / value, roots)
    if path.parent != primary.parent:
        raise ValueError("The companion must resolve to a file in the primary file's directory.")
    if path == primary:
        raise ValueError("The companion must be distinct from the primary FITS file.")
    path = inspection.regular_file(path)
    return path, {
        "path": str(path), "hdu": inspection.hdu_identity(hdu, index), "keyword": keyword, "value": value,
    }


def read_batch(
    path: str | Path, requests: list[BatchRequest], *, allowed_roots: tuple[Path, ...] | None = None,
) -> dict:
    """Run up to four ordered requests on a FITS file and up to two companions.

    Individual errors appear alongside successful results. The batch shares
    its read-work, card, scalar-value and compact JSON response budgets.
    """
    if not 1 <= len(requests) <= MAX_BATCH_REQUESTS:
        raise ValueError(f"Provide 1 to {MAX_BATCH_REQUESTS} batch requests.")

    if allowed_roots is not None:
        path = inspection.authorized_path(path, allowed_roots)
    primary = inspection.regular_file(path)
    roots = (primary.parent,) if allowed_roots is None else allowed_roots
    results = []
    read_budget = data.ReadBudget(data.MAX_WORK_BYTES)
    archive_budget = data.ReadBudget(data.MAX_WORK_BYTES)
    cards_left = inspection.MAX_HEADER_CARDS
    scanned_left = data.MAX_SUMMARY_VALUES
    values_left = data.MAX_READ_VALUES
    # Reserve room for the envelope and errors, even after the result budget is spent.
    bytes_left = MAX_BATCH_BYTES - 4096
    with ExitStack() as stack:
        primary_hdus, primary_stream, primary_size = stack.enter_context(data.open_data(primary, archive_budget))
        opened = {primary: (primary_hdus, primary_stream, primary_size)}
        admitted = {primary}
        for request in requests:
            provenance = None
            try:
                target = primary
                if request.source is not None:
                    target, provenance = _companion(primary, primary_hdus, primary_stream, request.source, roots)
                    if target not in admitted and len(admitted) >= MAX_BATCH_FILES:
                        raise ValueError(f"A batch may open at most {MAX_BATCH_FILES} FITS files.")
                    admitted.add(target)
                    if target not in opened:
                        opened[target] = stack.enter_context(data.open_data(target, archive_budget))
                hdus, stream, size = opened[target]
                index, hdu = inspection.resolve_hdu(hdus, request.hdu, request.extver)
                if isinstance(request, HeaderRequest):
                    if cards_left <= 0:
                        raise ValueError("The batch header-card budget is exhausted.")
                    header = _stored_header(stream, hdu.fileinfo()["hdrLoc"])
                    result = inspection.header_page(
                        header, inspection.hdu_identity(hdu, index), request.keys, request.offset, request.limit,
                    )
                    count = len(result["cards"])
                    if count > cards_left:
                        raise ValueError("The header page exceeds the remaining batch card budget.")
                    cards_left -= count
                else:
                    summary = isinstance(request, SummaryRequest)
                    cap = data.MAX_SUMMARY_VALUES if summary else data.MAX_READ_VALUES
                    requested = request.max_values if request.max_values is not None else (10_000 if summary else 1000)
                    if not 1 <= requested <= cap:
                        raise ValueError(f"max_values must be between 1 and {cap}.")
                    limit = min(requested, scanned_left, data.MAX_SUMMARY_VALUES if summary else values_left)
                    if limit <= 0:
                        raise ValueError("The batch scalar-value budget is exhausted.")
                    result = data.select_data(
                        hdu, index, stream, size, request.columns, request.rows,
                        request.slices, request.elements, limit, read_budget, request.world,
                    )
                    count = result["value_count"]
                    scanned_left -= count
                    if summary:
                        result = summaries.summarize_selection(result, request.max_categories)
                    else:
                        data.check_text_budget(result)
                        values_left -= count

                entry = {"op": request.op, "result": result}
                if provenance is not None:
                    entry["source"] = provenance
                encoded = compact_size(entry) + 1
                if encoded > bytes_left:
                    raise ValueError("This result exceeds the remaining batch response budget.")
                bytes_left -= encoded
                results.append(entry)
            except inspection.FITS_READ_ERRORS as error:
                message = inspection.read_error_message(error)
                if compact_size(message) > 512:
                    message = message[:64] + "…"
                results.append({"op": request.op, "error": message})
    return {"results": results}
