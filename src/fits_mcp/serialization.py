import json
import math
from typing import Literal

import toon_format

OutputFormat = Literal["json", "toon"]
DEFAULT_OUTPUT_FORMAT: OutputFormat = "json"


def _wire_value(value: object, toon: bool) -> object:
    """Preserve FITS scalars outside the target format's number model."""
    if isinstance(value, dict):
        return {key: _wire_value(item, toon) for key, item in value.items()}
    if isinstance(value, list):
        return [_wire_value(item, toon) for item in value]
    if isinstance(value, bytes):
        return {"type": "bytes", "hex": value.hex()}
    if isinstance(value, complex):
        return {"type": "complex", "real": repr(value.real), "imag": repr(value.imag)}
    if isinstance(value, float) and (not math.isfinite(value) or (toon and value.is_integer())):
        # TOON can encode integral floats as integers, losing type and signed zero.
        return {"type": "float", "value": repr(value)}
    return value


def serialize(data: dict, output_format: OutputFormat = DEFAULT_OUTPUT_FORMAT) -> str:
    """Serialize inspection results as text.

    Args:
        data: Native inspection result.
        output_format: Compact JSON or TOON.

    Returns:
        Serialized text without duplicate structured output.
    """
    if output_format == "toon":
        return toon_format.dumps(_wire_value(data, toon=True))
    if output_format == "json":
        return _compact_json(data)
    raise ValueError(f"Unsupported format: {output_format}")


def _compact_json(value: object) -> str:
    return json.dumps(_wire_value(value, toon=False), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def compact_size(value: object) -> int:
    """Return UTF-8 bytes under the compact JSON response encoding."""
    return len(_compact_json(value).encode("utf-8"))
