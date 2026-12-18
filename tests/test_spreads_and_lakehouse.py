"""Tests for leakage-free spread backtesting and SHA-256 dataset lakehouse consumer."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import httpx
import pytest

from eurogas_data_workbench.lakehouse import (
    CoreDatasetLakehouse,
    select_horizon_vintage,
    verify_content_sha256,
)
from eurogas_data_workbench.spreads import (
    SpreadLegSpec,
    dynamic_bid_ask_cost,
    estimate_ar1_half_life,
    run_walk_forward_spread_backtest,
    weighted_carry_cost,
)


def test_weighted_carry_and_dynamic_bid_ask() -> None:
    legs = [
        SpreadLegSpec("TTF_WIN", weight=1.0, holding_days=60, daily_carry_rate=0.02),
        SpreadLegSpec("TTF_SUM", weight=-0.5, holding_days=30, daily_carry_rate=0.01),
    ]
    assert weighted_carry_cost(legs) == pytest.approx(1.0 * 60 * 0.02 + 0.5 * 30 * 0.01)
    assert dynamic_bid_ask_cost(0.10, rolling_vol=3.0, reference_vol=1.0) == pytest.approx(0.30)
    assert dynamic_bid_ask_cost(0.10, rolling_vol=0.5, reference_vol=1.0) == pytest.approx(0.10)


def test_in_sample_ar1_half_life_and_walk_forward_backtest() -> None:
    # Mean-reverting Ornstein-Uhlenbeck-like oscillating spread series.
    series = []
    x = 0.0
    for i in range(120):
        shock = 1.8 if (i % 6 == 0) else (-1.8 if (i % 6 == 3) else 0.2)
        x = 0.65 * x + shock
        series.append(x)
    hl = estimate_ar1_half_life(series[:40])
    assert hl is not None and 0.5 < hl < 15.0

    res = run_walk_forward_spread_backtest(
        series,
        legs=[SpreadLegSpec("TTF-NBP", weight=1.0, holding_days=30, daily_carry_rate=0.005)],
        lookback=20,
        entry_z=1.1,
        exit_z=0.2,
        base_half_spread=0.05,
        reference_vol=1.0,
    )
    assert res.observations == 99
    assert res.trades > 0
    assert res.transaction_cost_per_mwh > 0.0
    assert res.median_in_sample_half_life_days is not None
    assert res.net_pnl_per_mwh == pytest.approx(
        res.gross_pnl_per_mwh - res.transaction_cost_per_mwh - res.carry_cost_per_mwh
    )


def test_lakehouse_sha256_verification_and_horizon_vintage_selection() -> None:
    payload = b"forecast_origin,feature_id,value\n2026-12-01T06:00:00Z,ttf_da,34.5\n"
    digest = hashlib.sha256(payload).hexdigest()
    assert verify_content_sha256(payload, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_content_sha256(payload, "0" * 64)

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, headers={"X-Content-SHA256": digest})

    client = CoreDatasetLakehouse(
        "http://nexus.local",
        "nexus_key_secret",
        transport=httpx.MockTransport(_handler),
    )
    artifact = client.fetch_dataset("snap-1", fmt="csv")
    assert artifact.sha256 == digest
    assert artifact.rows is not None and len(artifact.rows) == 1
    assert artifact.rows[0]["feature_id"] == "ttf_da"

    t0 = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)
    vintages = [
        {
            "issued_at": datetime(2026, 11, 30, 0, 0, tzinfo=UTC),
            "valid_time": datetime(2026, 12, 2, 6, 0, tzinfo=UTC),
            "val": 1.0,
        },
        {
            "issued_at": datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
            "valid_time": datetime(2026, 12, 2, 6, 0, tzinfo=UTC),
            "val": 2.0,
        },
        {
            "issued_at": datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
            "valid_time": datetime(2026, 12, 2, 6, 0, tzinfo=UTC),
            "val": 9.9,
        },
        {
            "issued_at": datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
            "valid_time": datetime(2026, 12, 15, 6, 0, tzinfo=UTC),
            "val": 99.0,
        },
    ]
    chosen = select_horizon_vintage(
        vintages, forecast_origin=t0, target_valid_time=datetime(2026, 12, 2, 6, 0, tzinfo=UTC)
    )
    assert chosen is not None and chosen["val"] == 2.0
