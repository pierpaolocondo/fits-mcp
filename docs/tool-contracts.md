# Tool contracts

All tools take `path` and return one text payload. Use absolute paths to regular FITS files inside directories supplied with `--allow-root`. The server checks resolved paths, including symlinks. Set `output_format="toon"` to use TOON. Compact JSON is the default.

Tools that select an HDU take `hdu`, a zero-based JSON integer or a case-insensitive extension name. For repeated names, supply a unique `extver` or use the index. An absent FITS `EXTVER` matches `extver=1`. Responses report the resolved index, name, and any declared version. Name lookup checks at most 4,096 HDUs.

| Tool | Selectors and result |
|---|---|
| `inspect_file` | `mode="context"` inventories HDUs and previews columns, units, and image axes. `mode="brief"` gives the inventory and file-level evidence. |
| `inspect_hdu` | `hdu` and optional `extver` select detailed logical image storage and WCS evidence or table columns, formats, units, dimensions, and null conventions. |
| `read_header` | `hdu`, optional `extver`, `keys`, `offset`, and `limit` page stored FITS cards. |
| `read_data` | HDU and data selectors return bounded logical values, actual ranges, units, and storage metadata. |
| `summarize_data` | Uses the same selection as `read_data` and optional `max_categories`. Returns descriptive statistics over the entire selection. |
| `read_batch` | `requests` combines one to four header, data, or summary reads. |

## Inventory and headers

Both inventory modes use headers alone. They list up to 128 HDUs under a 16 KiB compact JSON budget. Context shows up to 24 columns per table and aligns image axis entries with the reported NumPy shape. Detailed HDU inspection shows up to 128 columns. Truncation flags identify incomplete inventories, column lists, and omitted details. `hdu_count` is null when the count is uncertain. Whole-file compression can require decompression to reach later headers.

`read_header` preserves card order, duplicate keywords, original card indices, and populated comments. It returns the stored compression-table header for a tiled-compressed image. Match exact keywords case-insensitively with `keys`. Offsets apply after filtering. The default page limit is 100 cards, capped at 256. Follow `next_offset` until it is null.

## Values and summaries

- Images use one half-open `[start, stop]` range per axis in NumPy order. A null selects an entire axis.
- Tables use `rows` and `columns`. Use `elements` to slice one flattened vector column. Ragged cells report original lengths and, when sliced, selected lengths. Variable-length packed-bit fields (`PX` and `QX`) are unsupported.
- Omitted selectors cover the full applicable extent. `max_values` defaults to 1,000 for reads and 10,000 for summaries, with ceilings of 10,000 and 100,000 respectively. Oversized selections return errors. A 32 MiB work budget covers selected rows, cells, or intersecting image tiles. Whole-file compression has a separate 32 MiB budget for compressed and expanded bytes. `read_data` also limits selected text to 64 KiB before encoding.
- Values include declared units and apply FITS scaling (`physical = stored * BSCALE + BZERO` for images). FITS nulls and undefined cards appear as null. Both encodings tag non-finite floats, complex values, and raw bytes. TOON also tags integral floats to preserve their type and signed zero.
- Summaries report `coverage="exact"`. Numeric statistics use finite values, with separate missing and non-finite counts and population standard deviation. Booleans have true and false counts. Complex summaries describe both components and the modulus. String summaries report lengths and category counts, with 10 categories per column by default and a maximum of 100.

### World coordinates

Use `world={"axis":"CTYPE3","value":500,"unit":"nm"}` with `slices=[null,[10,20],[30,40]]` to select the nearest wavelength plane in a cube while restricting its spatial axes. The world-selected entry must be null when supplying `slices`. The result includes the zero-based discrete and fractional pixel positions and the selected center in the requested unit.

World selection uses the target HDU's own primary WCS, on its native grid and in its declared reference frame. Supported independent linear axes are `LINEAR`, `TIME`, `FREQ`, `WAVE`, `AWAV`, `ENER`, `WAVN`, `VRAD`, `VOPT`, and `VELO`. Units must be directly convertible. Time refers to a numeric offset in the declared WCS. Nonlinear, coupled, distorted, or ambiguous WCS, out-of-bounds coordinates, and ties return errors.

## Batch reads and companions

Set each item's `op` to `header`, `data`, or `summary` and use the corresponding tool's selectors. A batch reuses successfully opened files. Results follow request order and report a result or error per item. Invalid request schemas and unreadable primary files produce a tool error. Shared limits include 256 returned cards, 10,000 returned scalar values, 100,000 selected scalar values, 32 MiB each for data work and archive bytes, and 64 KiB of compact JSON.

An item's optional `source` selects a stored header card from the primary file using `hdu`, optional `extver`, and `keyword`. The card must contain a literal sibling filename within the allowed roots. The item's own `hdu` selects the companion extension. References are one hop, with a cap of two companion files per batch. Missing or duplicate cards, sentinel values such as `CALDB`, URLs, and extended filename expressions produce per-item errors. Successful links report the source HDU, keyword, stored value, and resolved path.

```json
{
  "path": "/absolute/path/to/source.pha",
  "requests": [
    {"op": "data", "hdu": "SPECTRUM", "columns": ["CHANNEL", "COUNTS"], "rows": [0,20]},
    {"op": "data", "hdu": "EBOUNDS", "columns": ["CHANNEL", "E_MIN", "E_MAX"], "rows": [0,20],
     "source": {"hdu": "SPECTRUM", "keyword": "RESPFILE"}}
  ]
}
```
