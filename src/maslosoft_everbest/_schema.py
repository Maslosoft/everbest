"""Common strict JSON boundary for versioned EverBest metadata."""

import json
from typing import Any, Never

from .errors import MetadataError, UnsupportedSchemaError


def check_version(version: object, supported: int) -> None:
    if type(version) is not int:
        raise MetadataError("schema_version must be an integer")
    if version != supported:
        raise UnsupportedSchemaError(f"Unsupported schema version {version}")


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise MetadataError(f"Duplicate JSON member {name!r}")
        result[name] = value
    return result


def _reject_constant(token: str) -> Never:
    raise MetadataError(f"Invalid JSON constant {token!r}")


def decode_versioned_object(text: str, supported: int) -> dict[str, Any]:
    """Decode JSON syntax and version before interpreting schema-specific fields."""
    try:
        raw = json.loads(text, object_pairs_hook=_unique_members, parse_constant=_reject_constant)
        if not isinstance(raw, dict):
            raise MetadataError("Expected a versioned metadata object")
        check_version(raw["schema_version"], supported)
        return raw
    except MetadataError:
        raise
    except (TypeError, KeyError, ValueError, RecursionError) as exc:
        raise MetadataError(f"Invalid versioned JSON object: {exc}") from exc
