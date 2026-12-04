from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field, StrictInt

from . import batch, data, inspection, summaries
from .serialization import DEFAULT_OUTPUT_FORMAT, OutputFormat, serialize
from .wcs_selection import WorldPoint


def create_server(allowed_roots: tuple[Path, ...]) -> FastMCP:
    """Create the stdio server with resolved directories for local reads."""
    mcp = FastMCP(
        "fits-mcp",
        instructions=(
            "Use inspect_file for unknown layouts and read_batch for related reads. "
            "Run independent reads in parallel when their inputs are known. "
            "Select HDUs by zero-based index or name with optional extver. "
            "Use half-open [start, stop] ranges and NumPy axis order."
        ),
    )
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

    def run(operation: Callable[..., dict], path: str, output_format: OutputFormat, **options) -> str:
        """Authorize and serialize one read-only operation."""
        try:
            if not path:
                raise ValueError("Provide a local FITS file path.")
            resolved_path = inspection.authorized_path(path, allowed_roots)
            result = operation(resolved_path, **options)
        except inspection.FITS_READ_ERRORS as error:
            raise ToolError(inspection.read_error_message(error)) from None
        return serialize(result, output_format)

    @mcp.tool(structured_output=False, annotations=read_only)
    def inspect_file(
        path: str, mode: inspection.InspectionMode = "context",
        output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT,
    ) -> str:
        """Inventory HDUs and header evidence. Default context adds axes, units and column previews."""
        return run(inspection.inspect_file, path, output_format, mode=mode)

    @mcp.tool(structured_output=False, annotations=read_only)
    def inspect_hdu(
        path: str, hdu: StrictInt | str, output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT,
        extver: StrictInt | None = None,
    ) -> str:
        """Describe one logical HDU's image axes and WCS or table column formats, units and null markers."""
        return run(inspection.inspect_hdu, path, output_format, hdu=hdu, extver=extver)

    @mcp.tool(structured_output=False, annotations=read_only)
    def read_header(
        path: str, hdu: StrictInt | str, keys: list[str] | None = None,
        offset: StrictInt = 0, limit: StrictInt = 100, output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT,
        extver: StrictInt | None = None,
    ) -> str:
        """Page stored FITS cards in order, preserving duplicates. Offset applies after keyword filtering."""
        return run(
            inspection.read_header, path, output_format, hdu=hdu, extver=extver, keys=keys, offset=offset, limit=limit,
        )

    @mcp.tool(structured_output=False, annotations=read_only)
    def read_data(
        path: str, hdu: StrictInt | str, columns: list[str] | None = None, rows: data.Range | None = None,
        slices: data.ImageSlices | None = None, elements: data.Range | None = None,
        max_values: StrictInt = 1000, output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT, extver: StrictInt | None = None,
        world: WorldPoint | None = None,
    ) -> str:
        """Read a complete bounded image section or table selection.

        Args:
            slices: One range or null per image axis. Use null on the world-selected axis.
            world: Select the nearest pixel center on one independent linear WCS axis.
            elements: Range within one flattened vector column.
        """
        return run(
            data.read_data, path, output_format, hdu=hdu, extver=extver, columns=columns, rows=rows,
            slices=slices, elements=elements, max_values=max_values, world=world,
        )

    @mcp.tool(structured_output=False, annotations=read_only)
    def summarize_data(
        path: str, hdu: StrictInt | str, columns: list[str] | None = None, rows: data.Range | None = None,
        slices: data.ImageSlices | None = None, elements: data.Range | None = None,
        max_values: StrictInt = 10000, max_categories: StrictInt = 10, output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT,
        extver: StrictInt | None = None, world: WorldPoint | None = None,
    ) -> str:
        """Compute exact descriptive statistics over a bounded selection using the read_data selectors."""
        return run(
            summaries.summarize_data, path, output_format, hdu=hdu, extver=extver, columns=columns, rows=rows,
            slices=slices, elements=elements, max_values=max_values, max_categories=max_categories, world=world,
        )

    @mcp.tool(structured_output=False, annotations=read_only)
    def read_batch(
        path: str, requests: Annotated[list[batch.BatchRequest], Field(min_length=1, max_length=batch.MAX_BATCH_REQUESTS)],
        output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT,
    ) -> str:
        """Batch header, data or summary reads. Set source.hdu and source.keyword to follow a sibling reference."""
        return run(batch.read_batch, path, output_format, requests=requests, allowed_roots=allowed_roots)

    return mcp


def main() -> None:
    """Validate the configured directories and run the MCP server over stdio."""
    parser = ArgumentParser(description="Run the FITS inspection MCP server over stdio.")
    parser.add_argument(
        "--allow-root", required=True, action="append", type=Path,
        help="Directory the server may read. Repeat to allow additional directories.",
    )
    args = parser.parse_args()
    roots = []
    for path in args.allow_root:
        try:
            root = path.expanduser().resolve(strict=True)
            if not root.is_dir():
                parser.error(f"--allow-root must be a directory: {path}")
        except (OSError, RuntimeError, ValueError):
            parser.error(f"Cannot resolve --allow-root: {path}")
        roots.append(root)

    create_server(tuple(roots)).run(transport="stdio")


if __name__ == "__main__":
    main()
