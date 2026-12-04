"""Descriptive statistics over a complete bounded FITS selection."""

from collections import Counter
from collections.abc import Iterator
from math import hypot, isfinite, isnan
from pathlib import Path
from statistics import mean, pstdev

from .data import MAX_SUMMARY_VALUES, ImageSlices, Range, _read_selection, _text_bytes
from .inspection import HDUSelector
from .wcs_selection import WorldPoint

MAX_CATEGORIES = 100
MAX_CATEGORY_BYTES = 64 * 1024


def _leaves(values: list) -> Iterator:
    """Yield scalar values in selection order, including missing values."""
    for value in values:
        if isinstance(value, list):
            yield from _leaves(value)
        else:
            yield value


def _finite(value: int | float) -> bool:
    return isinstance(value, int) or isfinite(value)


def _numeric(values: list[int | float]) -> dict:
    """Summarize finite numbers with counts of each non-finite value."""
    finite = sorted(value for value in values if _finite(value))
    rest = [value for value in values if not _finite(value)]
    result = {
        "finite_count": len(finite), "nan_count": sum(isnan(value) for value in rest),
        "positive_infinity_count": rest.count(float("inf")), "negative_infinity_count": rest.count(float("-inf")),
        "min": None, "max": None, "mean": None, "median": None, "population_std": None,
    }
    if finite:
        middle = len(finite) // 2
        median = finite[middle] if len(finite) % 2 else mean(finite[middle - 1:middle + 1])
        result.update(
            min=finite[0], max=finite[-1], mean=mean(finite), median=median,
            population_std=pstdev(finite),
        )
    return result


def _field(field: dict, max_categories: int, category_budget: int) -> int:
    """Replace values with descriptive statistics and return the used text budget."""
    values = list(_leaves(field.pop("values")))
    present = [value for value in values if value is not None]
    statistics = {"count": len(values), "missing_count": len(values) - len(present)}
    kind = field["value_kind"]
    category_bytes = 0
    if kind == "numeric":
        statistics.update(_numeric(present))
    elif kind == "boolean":
        true_count = sum(present)
        statistics.update(true_count=int(true_count), false_count=len(present) - int(true_count))
    elif kind == "complex":
        finite_count = sum(isfinite(value.real) and isfinite(value.imag) for value in present)
        statistics.update(
            finite_count=finite_count, nonfinite_count=len(present) - finite_count,
            real=_numeric([value.real for value in present]),
            imaginary=_numeric([value.imag for value in present]),
            modulus=_numeric([hypot(value.real, value.imag) for value in present]),
        )
    else:
        frequencies = Counter(present)
        categories = []
        for value, count in frequencies.most_common(max_categories):
            size = _text_bytes(value)
            if category_bytes + size > category_budget:
                break
            category_bytes += size
            categories.append({"value": value, "count": count})
        statistics.update(
            lengths=_numeric([len(value) for value in present]), distinct_count=len(frequencies),
            categories=categories, categories_truncated=len(categories) < len(frequencies),
        )

    for name in ("cell_lengths", "selected_lengths"):
        if name in field:
            statistics[name] = _numeric(field.pop(name))
    field["statistics"] = statistics
    return category_bytes


def summarize_data(
    path: str | Path, hdu: HDUSelector, columns: list[str] | None = None, rows: Range | None = None,
    slices: ImageSlices | None = None, elements: Range | None = None,
    max_values: int = 10000, max_categories: int = 10, extver: int | None = None, world: WorldPoint | None = None,
) -> dict:
    """Compute statistics over every value in a bounded FITS selection.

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
        max_categories: Maximum string categories to report per column.

    Returns:
        Type-aware statistics, units, and selection coverage.
    """
    if not 1 <= max_categories <= MAX_CATEGORIES:
        raise ValueError(f"max_categories must be between 1 and {MAX_CATEGORIES}.")
    result = _read_selection(path, hdu, columns, rows, slices, elements, max_values, MAX_SUMMARY_VALUES, extver, world)
    return summarize_selection(result, max_categories)


def summarize_selection(result: dict, max_categories: int) -> dict:
    """Replace a bounded data selection's values with exact-coverage statistics."""
    fields = result["columns"] if result["kind"] == "table" else [result]
    remaining = MAX_CATEGORY_BYTES
    for field in fields:
        remaining -= _field(field, max_categories, remaining)
    return {**result, "coverage": "exact"}
