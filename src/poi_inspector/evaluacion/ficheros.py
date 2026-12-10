"""The files of an evaluation: photos, ``labels.csv`` and the results CSV."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

RESULT_FIELDS = ["file", "poi", "expected", "got", "quality", "checks"]


def labels_sha256(dataset: Path) -> str:
    return hashlib.sha256((dataset / "labels.csv").read_bytes()).hexdigest()


def read_labels(dataset: Path) -> list[dict[str, str]]:
    with (dataset / "labels.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_photo(path: Path) -> bytes:
    return path.read_bytes()


def write_photo(path: Path, data: bytes) -> None:
    path.write_bytes(data)


def write_labels(out: Path, rows: list[tuple[str, str, str]]) -> None:
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "poi", "expected"])
        writer.writerows(rows)


def write_results(path: Path, detail: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in RESULT_FIELDS} for r in detail)
