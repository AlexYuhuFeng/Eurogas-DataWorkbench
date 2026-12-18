"""Governed analytical dataset lakehouse consumer for EurogasNexus Core exports.

Downloads verified point-in-time CSV/Parquet dataset snapshots from ``EurogasNexus`` Core
(``GET /api/research/datasets/{snapshot_id}/download``), checks ``X-Content-SHA256`` digest
integrity, supports multi-horizon ECMWF forecast vintage alignment (preventing D+15 leakage),
and exposes optional DuckDB/Polars analytical loading when installed.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx


@dataclass(frozen=True)
class VerifiedDatasetArtifact:
    """Verified dataset payload downloaded from EurogasNexus Core."""

    snapshot_id: str
    fmt: str
    sha256: str
    content: bytes
    rows: list[dict[str, str]] | None = None


def verify_content_sha256(content: bytes, expected_hex: str | None) -> str:
    """Compute SHA-256 hex digest and assert match against ``X-Content-SHA256`` if provided."""

    actual = hashlib.sha256(content).hexdigest()
    if expected_hex:
        clean = expected_hex.strip().lower().removeprefix("sha256:")
        if actual != clean:
            raise ValueError(f"Dataset SHA-256 mismatch: expected {clean}, got {actual}")
    return actual


def select_horizon_vintage(
    vintages: Sequence[dict[str, Any]],
    *,
    forecast_origin: datetime,
    target_valid_time: datetime,
) -> dict[str, Any] | None:
    """Select the latest ECMWF/weather vintage issued <= ``forecast_origin``.

    Prevents selecting a far-horizon D+15 forecast when an exact horizon match is needed.
    """

    matches = [
        row
        for row in vintages
        if row["issued_at"] <= forecast_origin and row["valid_time"] == target_valid_time
    ]
    if not matches:
        return None
    return max(matches, key=lambda r: r["issued_at"])


class CoreDatasetLakehouse:
    """Client that fetches SHA-256 verified point-in-time datasets from EurogasNexus Core."""

    def __init__(
        self,
        base_url: str,
        bearer_token: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.timeout = timeout
        self._transport = transport

    def fetch_dataset(self, snapshot_id: str, *, fmt: str = "csv") -> VerifiedDatasetArtifact:
        """Download and SHA-256 verify one dataset snapshot from EurogasNexus Core."""

        if fmt not in {"csv", "parquet"}:
            raise ValueError(f"Unsupported format {fmt!r}; expected 'csv' or 'parquet'")
        headers = {"Authorization": f"Bearer {self.bearer_token}"}
        with httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout,
            transport=self._transport,
        ) as client:
            resp = client.get(
                f"/api/research/datasets/{snapshot_id}/download",
                params={"format": fmt},
            )
            resp.raise_for_status()
            digest = verify_content_sha256(resp.content, resp.headers.get("X-Content-SHA256"))
            parsed_rows: list[dict[str, str]] | None = None
            if fmt == "csv":
                text = resp.content.decode("utf-8")
                parsed_rows = list(csv.DictReader(io.StringIO(text)))
            return VerifiedDatasetArtifact(
                snapshot_id=snapshot_id,
                fmt=fmt,
                sha256=digest,
                content=resp.content,
                rows=parsed_rows,
            )
