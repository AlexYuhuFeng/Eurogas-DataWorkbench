"""End-to-end tests: workbench features, probabilistic scoring, demand model and Core client."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from eurogas_data_workbench import (
    CoreForecastClient,
    SplineQuantileDemandModel,
    WeatherPowerRow,
    composite_weather_variable,
    crps_from_quantiles,
    heating_cooling_splines,
    pinball_loss,
    purged_walk_forward_splits,
    winkler_interval_score,
)


def test_cwv_and_splines_capture_thermal_inertia_and_freeze_kink() -> None:
    cwv = composite_weather_variable([10.0, 4.0, -2.0], [2.0, 8.0, 10.0])
    # Cold snap lags due to building thermal inertia, then gets wind-chill penalty.
    assert cwv[0] == pytest.approx(10.0)
    assert cwv[2] < cwv[1] < cwv[0]

    hdd, cold, freeze, cdd = heating_cooling_splines(-3.0)
    assert (hdd, cold, freeze, cdd) == (21.0, 8.0, 3.0, 0.0)


def test_proper_scoring_rules_and_purged_splits() -> None:
    assert pinball_loss(100.0, 100.0, 0.5) == 0.0
    assert pinball_loss(110.0, 100.0, 0.9) == pytest.approx(9.0)
    crps = crps_from_quantiles(105.0, [(0.1, 90.0), (0.5, 100.0), (0.9, 115.0)])
    assert crps > 0.0
    assert winkler_interval_score(105.0, 90.0, 115.0, alpha=0.2) == pytest.approx(25.0)
    assert winkler_interval_score(120.0, 90.0, 115.0, alpha=0.2) == pytest.approx(75.0)

    splits = purged_walk_forward_splits(30, min_train_size=15, test_size=5, embargo=2)
    assert splits == [(range(0, 15), range(17, 22)), (range(0, 20), range(22, 27))]


def test_spline_quantile_demand_model_fits_and_publishes_to_core() -> None:
    start = date(2026, 1, 1)
    rows: list[WeatherPowerRow] = []
    actuals: list[float] = []
    for i in range(90):
        day = start + timedelta(days=i)
        temp = 2.0 + 0.15 * i + (i % 5) - 2.0
        wind = 6.0 if i % 3 == 0 else 2.0
        row = WeatherPowerRow(
            gas_day=day,
            temp_c=temp,
            wind_mps=wind,
            power_load_mw=55_000.0,
            wind_gen_mw=12_000.0 if i % 2 == 0 else 4_000.0,
            solar_gen_mw=3_000.0,
            nuclear_gen_mw=10_000.0,
            fuel_switch_spread_eur_mwh=5.0,
        )
        rows.append(row)
        hdd = max(0.0, 18.0 - temp)
        res_gw = (55_000.0 - row.wind_gen_mw - 13_000.0) / 1000.0
        actuals.append(120.0 + 14.0 * hdd + 2.5 * res_gw + ((i % 3) - 1) * 3.0)

    model = SplineQuantileDemandModel(ridge_alpha=0.5)
    model.fit(rows[:75], actuals[:75])
    preds = model.predict(rows[75:82])
    assert len(preds) == 7
    assert all(p.p10 <= p.p50 <= p.p90 for p in preds)
    mae = sum(abs(p.p50 - y) for p, y in zip(preds, actuals[75:82], strict=True)) / len(preds)
    assert mae < 25.0

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer nexus_key_secret"
        if request.url.path == "/api/research/forecasts/external":
            import json

            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"data": {"inserted": len(preds), "updated": 0}})
        if request.url.path == "/api/research/datasets/snap-1/download":
            return httpx.Response(200, content=b"col1,col2\n1,2\n")
        return httpx.Response(404)

    with CoreForecastClient(
        "http://core.local",
        api_key="nexus_key_secret",
        transport=httpx.MockTransport(handler),
    ) as client:
        raw = client.download_dataset("snap-1", fmt="csv")
        assert b"col1" in raw
        res = client.publish_demand_forecasts(
            series_id="demand.nwe.gas",
            entity_id="ent:market_area:NWE",
            unit="GWh/d",
            model_version="spline-v1",
            forecasts=preds,
            issued_at_utc=datetime(2026, 3, 17, 6, 0, tzinfo=UTC),
            dataset_snapshot_id="snap-1",
            metrics={"mae": round(mae, 2)},
        )
        assert res["inserted"] == 7
        assert len(captured["body"]["points"]) == 7
