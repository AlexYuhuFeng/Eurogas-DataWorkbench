"""Heteroscedastic nonlinear-spline demand forecaster (pure-Python reference model).

Designed to run cleanly with zero heavy compiled dependencies for CI/edge usage while
exposing the exact same P10/P50/P90 probabilistic interface used by LightGBM/CatBoost
production pipelines in customer quant workbenches.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from eurogas_data_workbench.features import WeatherPowerRow, extract_demand_features


@dataclass(frozen=True)
class DemandForecastPoint:
    gas_day: date
    p10: float
    p50: float
    p90: float


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (pure Python for small k x k ridge systems)."""

    n = len(b)
    mat = [list(row) + [rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            continue
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class SplineQuantileDemandModel:
    """Ridge spline + residual-load demand model with seasonal heteroscedastic P10/P90 bands."""

    def __init__(self, *, ridge_alpha: float = 1.0) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.weights: list[float] = []
        self._winter_q10: float = 0.0
        self._winter_q90: float = 0.0
        self._summer_q10: float = 0.0
        self._summer_q90: float = 0.0

    @staticmethod
    def _is_winter(day: date) -> bool:
        return day.month in (10, 11, 12, 1, 2, 3)

    def fit(self, rows: Sequence[WeatherPowerRow], actuals: Sequence[float]) -> None:
        if len(rows) != len(actuals) or len(rows) < 12:
            raise ValueError("Need at least 12 aligned rows and actuals to fit demand model")
        x_mat = extract_demand_features(rows)
        k = len(x_mat[0])
        xtx = [[0.0] * k for _ in range(k)]
        xty = [0.0] * k
        for x_row, y in zip(x_mat, actuals, strict=True):
            for i in range(k):
                xi = x_row[i]
                xty[i] += xi * y
                for j in range(k):
                    xtx[i][j] += xi * x_row[j]
        # Regularize all non-intercept coefficients.
        for i in range(1, k):
            xtx[i][i] += self.ridge_alpha
        self.weights = _solve_linear_system(xtx, xty)

        winter_res: list[float] = []
        summer_res: list[float] = []
        for row, x_row, y in zip(rows, x_mat, actuals, strict=True):
            pred = sum(w * x for w, x in zip(self.weights, x_row, strict=True))
            resid = y - pred
            if self._is_winter(row.gas_day):
                winter_res.append(resid)
            else:
                summer_res.append(resid)
        all_res = winter_res + summer_res
        w_pool = winter_res or all_res
        s_pool = summer_res or all_res
        self._winter_q10 = _quantile(w_pool, 0.10)
        self._winter_q90 = _quantile(w_pool, 0.90)
        self._summer_q10 = _quantile(s_pool, 0.10)
        self._summer_q90 = _quantile(s_pool, 0.90)

    def predict(self, rows: Sequence[WeatherPowerRow]) -> list[DemandForecastPoint]:
        if not self.weights:
            raise RuntimeError("Model must be fit() before predict()")
        x_mat = extract_demand_features(rows)
        out: list[DemandForecastPoint] = []
        for row, x_row in zip(rows, x_mat, strict=True):
            p50 = max(0.0, sum(w * x for w, x in zip(self.weights, x_row, strict=True)))
            if self._is_winter(row.gas_day):
                q10, q90 = self._winter_q10, self._winter_q90
            else:
                q10, q90 = self._summer_q10, self._summer_q90
            p10 = max(0.0, p50 + q10)
            p90 = max(p50, p50 + q90)
            out.append(DemandForecastPoint(gas_day=row.gas_day, p10=p10, p50=p50, p90=p90))
        return out
