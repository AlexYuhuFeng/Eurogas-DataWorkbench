"""European gas demand & power-coupling feature engineering.

Captures physical non-linearities absent from naive linear HDD models:
- **Composite Weather Variable (CWV)** / building thermal inertia (effective temperature
  blending today's temperature with 1- and 2-day lagged temperatures plus wind-chill penalty).
- **Piecewise-linear heating & cooling splines** (knots at 18°C, 5°C, 0°C, 22°C) capturing
  steep residential boiler ramp-up below freezing.
- **Gas-for-power coupling**: wind & solar residual load plus clean spark vs. clean dark
  fuel-switching indicator.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class WeatherPowerRow:
    """One gas-day fundamental input row for demand forecasting."""

    gas_day: date
    temp_c: float
    wind_mps: float = 0.0
    power_load_mw: float = 0.0
    wind_gen_mw: float = 0.0
    solar_gen_mw: float = 0.0
    nuclear_gen_mw: float = 0.0
    fuel_switch_spread_eur_mwh: float = 0.0  # CSS - CDS (positive favors gas burn)
    is_holiday: bool = False


def composite_weather_variable(
    temps_c: Sequence[float],
    winds_mps: Sequence[float] | None = None,
    *,
    lag1_weight: float = 0.30,
    lag2_weight: float = 0.15,
    wind_chill_coeff: float = 0.12,
    wind_threshold_mps: float = 4.0,
) -> list[float]:
    """Compute effective temperature with building thermal inertia and wind-chill adjustment.

    Mirrors the UK National Gas CWV / Continental effective-temperature convention where
    cold snaps carry 2–3 days of building-envelope lag and strong winter winds increase
    heat loss when temperatures are below 15°C.
    """

    if not temps_c:
        return []
    w_now = 1.0 - lag1_weight - lag2_weight
    winds = list(winds_mps) if winds_mps is not None else [0.0] * len(temps_c)
    out: list[float] = []
    for idx, t_now in enumerate(temps_c):
        t_lag1 = temps_c[idx - 1] if idx >= 1 else t_now
        t_lag2 = temps_c[idx - 2] if idx >= 2 else t_lag1
        eff = w_now * t_now + lag1_weight * t_lag1 + lag2_weight * t_lag2
        wind = winds[idx] if idx < len(winds) else 0.0
        if eff < 15.0 and wind > wind_threshold_mps:
            eff -= wind_chill_coeff * (wind - wind_threshold_mps) * (15.0 - eff) / 15.0
        out.append(eff)
    return out


def heating_cooling_splines(effective_temp_c: float) -> tuple[float, float, float, float]:
    """Piecewise-linear heating/cooling hinge bases: ``(hdd_18, cold_5, freeze_0, cdd_22)``."""

    hdd_18 = max(0.0, 18.0 - effective_temp_c)
    cold_5 = max(0.0, 5.0 - effective_temp_c)
    freeze_0 = max(0.0, 0.0 - effective_temp_c)
    cdd_22 = max(0.0, effective_temp_c - 22.0)
    return hdd_18, cold_5, freeze_0, cdd_22


def extract_demand_features(rows: Sequence[WeatherPowerRow]) -> list[list[float]]:
    """Build dense numeric feature vectors for each gas day (pure Python, zero-leakage)."""

    cwv = composite_weather_variable(
        [r.temp_c for r in rows],
        [r.wind_mps for r in rows],
    )
    features: list[list[float]] = []
    for row, eff_t in zip(rows, cwv, strict=True):
        hdd_18, cold_5, freeze_0, cdd_22 = heating_cooling_splines(eff_t)
        residual_load_gw = max(
            0.0,
            (row.power_load_mw - row.wind_gen_mw - row.solar_gen_mw - row.nuclear_gen_mw)
            / 1000.0,
        )
        doy = row.gas_day.timetuple().tm_yday
        angle = 2.0 * math.pi * doy / 365.25
        is_weekend = 1.0 if row.gas_day.weekday() >= 5 else 0.0
        is_holiday = 1.0 if row.is_holiday else 0.0
        features.append(
            [
                1.0,  # intercept
                hdd_18,
                cold_5,
                freeze_0,
                cdd_22,
                residual_load_gw,
                row.fuel_switch_spread_eur_mwh,
                is_weekend,
                is_holiday,
                math.sin(angle),
                math.cos(angle),
            ]
        )
    return features
