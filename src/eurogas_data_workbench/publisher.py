"""HTTP bridge between the Data Workbench and EurogasNexus Core: dataset download, forecast push."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from eurogas_data_workbench.demand_model import DemandForecastPoint


class CoreForecastClient:
    """Client pulling point-in-time datasets and publishing P10/P50/P90 forecasts to Core."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> CoreForecastClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def download_dataset(self, snapshot_id: str, *, fmt: str = "parquet") -> bytes:
        resp = self._client.get(
            f"/api/research/datasets/{snapshot_id}/download",
            params={"format": fmt},
        )
        resp.raise_for_status()
        return resp.content

    def publish_demand_forecasts(
        self,
        *,
        series_id: str,
        entity_id: str,
        unit: str,
        model_version: str,
        forecasts: Sequence[DemandForecastPoint],
        issued_at_utc: datetime | None = None,
        model_provider: str = "eurogas-data-workbench",
        dataset_snapshot_id: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        issued = issued_at_utc or datetime.now(UTC)
        if issued.tzinfo is None:
            issued = issued.replace(tzinfo=UTC)
        points: list[dict[str, Any]] = []
        for idx, fc in enumerate(forecasts, start=1):
            start_utc = datetime(
                fc.gas_day.year, fc.gas_day.month, fc.gas_day.day, 5, 0, tzinfo=UTC
            )
            end_utc = start_utc + timedelta(days=1)
            points.append(
                {
                    "series_id": series_id,
                    "entity_id": entity_id,
                    "forecast_issued_at": issued.isoformat(),
                    "forecast_valid_start": start_utc.isoformat(),
                    "forecast_valid_end": end_utc.isoformat(),
                    "horizon": f"D+{idx}",
                    "p10": round(fc.p10, 4),
                    "p50": round(fc.p50, 4),
                    "p90": round(fc.p90, 4),
                    "unit": unit,
                    "provenance": dict(metrics or {}),
                }
            )
        payload: dict[str, Any] = {
            "model_provider": model_provider,
            "model_version": model_version,
            "points": points,
        }
        if dataset_snapshot_id is not None:
            payload["dataset_snapshot_id"] = dataset_snapshot_id
        resp = self._client.post("/api/research/forecasts/external", json=payload)
        resp.raise_for_status()
        body = resp.json()
        return body.get("data", body)
