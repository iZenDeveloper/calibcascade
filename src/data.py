"""Load calibration data from JSONL or CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from .schemas import CalibrationRecord, Ticket

Row = TypeVar("Row", CalibrationRecord, Ticket)


class DatasetError(ValueError):
    """The dataset cannot be used for calibration as it stands."""


def load_records(path: str | Path) -> list[CalibrationRecord]:
    return _load(path, CalibrationRecord)


def load_tickets(path: str | Path) -> list[Ticket]:
    return _load(path, Ticket)


def _load(path: str | Path, schema: type[Row]) -> list[Row]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".jsonl", ".csv"}:
        raise DatasetError(f"unsupported file type {suffix!r}: use .jsonl or .csv")

    records: list[Row] = []
    first_seen: dict[str, int] = {}
    # utf-8-sig also reads plain UTF-8, and drops the BOM Excel adds to CSVs.
    with path.open(encoding="utf-8-sig", newline="") as f:
        for line, row in _rows(f, suffix):
            try:
                record = schema.model_validate(row)
            except ValidationError as exc:
                err = exc.errors()[0]
                field = ".".join(map(str, err["loc"])) or "row"
                raise DatasetError(f"{path.name} line {line}: {field}: {err['msg']}") from exc
            if record.id in first_seen:
                # Duplicates inflate n and make the bound look tighter than it is.
                raise DatasetError(
                    f"{path.name} line {line}: duplicate id {record.id!r} "
                    f"(first on line {first_seen[record.id]})"
                )
            first_seen[record.id] = line
            records.append(record)
    if not records:
        raise DatasetError(f"{path.name} has no records")
    return records


def _rows(f, suffix: str):
    if suffix == ".csv":
        reader = csv.DictReader(f)
        for row in reader:
            # Empty cells count as missing, so optional fields use their defaults.
            yield reader.line_num, {k: v for k, v in row.items() if k and v not in (None, "")}
        return
    for line, raw in enumerate(f, start=1):
        if raw.strip():
            try:
                yield line, json.loads(raw)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"line {line}: invalid JSON: {exc.msg}") from exc
