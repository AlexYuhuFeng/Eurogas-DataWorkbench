"""Leakage-free European gas spread backtesting: rolling AR(1) half-life & vol-scaled bid-ask.

Fixes three classic quantitative backtest pitfalls identified in industrial desk audits:
1. **Cross-period carry weighting**: each leg's financing/storage cost is weighted by its own
   ``abs(weight) * holding_days`` rather than applying the longest leg's duration uniformly.
2. **Strict in-sample AR(1) half-life & z-score**: at bar ``t``, mean, standard deviation, and
   Ornstein-Uhlenbeck half-life are estimated strictly from ``spread[t-window : t]`` (never
   the full sample), preventing out-of-sample look-ahead bias.
3. **Volatility-scaled dynamic bid-ask transaction costs**: scales execution half-spread with
   current realized volatility ``base_spread * max(1.0, rolling_vol / ref_vol)`` so stress
   regimes (e.g. 2022 TTF/NBP blowouts) carry realistic liquidity costs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SpreadLegSpec:
    """One leg of a multi-leg gas spread (e.g., TTF Win-27 - Sum-27, or NBP - TTF)."""

    name: str
    weight: float  # +1.0 long, -1.0 short, etc.
    holding_days: int = 30
    daily_carry_rate: float = 0.0  # per MWh per day (storage/financing/transport)


@dataclass(frozen=True)
class SpreadBacktestResult:
    """Walk-forward net-of-cost backtest summary for a gas spread strategy."""

    observations: int
    trades: int
    gross_pnl_per_mwh: float
    transaction_cost_per_mwh: float
    carry_cost_per_mwh: float
    net_pnl_per_mwh: float
    sharpe_annualized: float
    max_drawdown_per_mwh: float
    median_in_sample_half_life_days: float | None
    final_position: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "observations": self.observations,
            "trades": self.trades,
            "gross_pnl_per_mwh": round(self.gross_pnl_per_mwh, 4),
            "transaction_cost_per_mwh": round(self.transaction_cost_per_mwh, 4),
            "carry_cost_per_mwh": round(self.carry_cost_per_mwh, 4),
            "net_pnl_per_mwh": round(self.net_pnl_per_mwh, 4),
            "sharpe_annualized": round(self.sharpe_annualized, 4),
            "max_drawdown_per_mwh": round(self.max_drawdown_per_mwh, 4),
            "median_in_sample_half_life_days": (
                None
                if self.median_in_sample_half_life_days is None
                else round(self.median_in_sample_half_life_days, 2)
            ),
            "final_position": self.final_position,
        }


def weighted_carry_cost(legs: Sequence[SpreadLegSpec]) -> float:
    """Compute exact leg-weighted carry cost: ``sum(|w_i| * days_i * rate_i)``."""

    return sum(abs(leg.weight) * max(0, leg.holding_days) * leg.daily_carry_rate for leg in legs)


def estimate_ar1_half_life(window_values: Sequence[float]) -> float | None:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life (days) strictly on ``window_values``.

    Fits ``dx_t = a + b * x_{t-1} + eps_t`` via OLS; returns ``-ln(2) / ln(1 + b)`` when
    ``-1 < b < 0`` (stationary mean reversion), else ``None``.
    """

    n = len(window_values)
    if n < 5:
        return None
    xs = [float(window_values[i]) for i in range(n - 1)]
    dxs = [float(window_values[i + 1]) - float(window_values[i]) for i in range(n - 1)]
    mean_x = sum(xs) / len(xs)
    mean_dx = sum(dxs) / len(dxs)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x <= 1e-12:
        return None
    cov = sum((x - mean_x) * (dx - mean_dx) for x, dx in zip(xs, dxs, strict=True))
    beta = cov / var_x
    if beta >= -1e-6 or beta <= -1.0:
        return None
    phi = 1.0 + beta
    if phi <= 0.0 or phi >= 1.0:
        return None
    return float(-math.log(2.0) / math.log(phi))


def dynamic_bid_ask_cost(
    base_half_spread: float,
    rolling_vol: float,
    reference_vol: float,
    *,
    max_multiplier: float = 10.0,
) -> float:
    """Scale execution half-spread dynamically with current volatility regime."""

    if base_half_spread <= 0.0:
        return 0.0
    ref = max(reference_vol, 1e-6)
    mult = min(max_multiplier, max(1.0, rolling_vol / ref))
    return float(base_half_spread * mult)


def run_walk_forward_spread_backtest(
    spread_series: Sequence[float],
    *,
    legs: Sequence[SpreadLegSpec] = (),
    lookback: int = 30,
    entry_z: float = 1.5,
    exit_z: float = 0.25,
    base_half_spread: float = 0.10,
    reference_vol: float = 1.0,
    max_half_life_days: float | None = 30.0,
) -> SpreadBacktestResult:
    """Execute a strictly causal, leakage-free walk-forward mean-reversion spread backtest.

    Signal at bar ``t`` uses ONLY ``spread_series[t - lookback : t]`` and executes at ``t``,
    earning ``pos * (spread[t+1] - spread[t])`` on the next bar.
    """

    vals = [float(v) for v in spread_series]
    n = len(vals)
    if n <= lookback + 1:
        raise ValueError(f"spread_series length ({n}) must exceed lookback + 1 ({lookback + 1})")

    pos = 0  # -1 short spread, 0 flat, +1 long spread
    trades = 0
    gross_pnl = 0.0
    tx_cost = 0.0
    carry_cost = 0.0
    daily_carry = sum(abs(leg.weight) * leg.daily_carry_rate for leg in legs) if legs else 0.0
    daily_net_pnls: list[float] = []
    half_lives: list[float] = []

    equity = 0.0
    peak = 0.0
    max_dd = 0.0

    for t in range(lookback, n - 1):
        hist = vals[t - lookback : t]
        mean = sum(hist) / lookback
        var = sum((x - mean) ** 2 for x in hist) / max(1, lookback - 1)
        std = math.sqrt(max(var, 0.0))
        diffs = [hist[i + 1] - hist[i] for i in range(lookback - 1)]
        d_mean = sum(diffs) / len(diffs)
        d_vol = math.sqrt(sum((d - d_mean) ** 2 for d in diffs) / max(1, len(diffs) - 1))
        hl = estimate_ar1_half_life(hist)
        if hl is not None:
            half_lives.append(hl)

        z = (vals[t] - mean) / std if std > 1e-9 else 0.0
        target_pos = pos
        hl_ok = max_half_life_days is None or (hl is not None and hl <= max_half_life_days)

        if pos == 0 and hl_ok:
            if z <= -entry_z:
                target_pos = 1
            elif z >= entry_z:
                target_pos = -1
        elif pos != 0:
            if (pos == 1 and z >= -exit_z) or (pos == -1 and z <= exit_z):
                target_pos = 0

        delta_pos = abs(target_pos - pos)
        step_tx = 0.0
        if delta_pos > 0:
            trades += 1
            step_tx = delta_pos * dynamic_bid_ask_cost(base_half_spread, d_vol, reference_vol)
            tx_cost += step_tx
        pos = target_pos

        step_gross = pos * (vals[t + 1] - vals[t])
        step_carry = abs(pos) * daily_carry
        gross_pnl += step_gross
        carry_cost += step_carry

        step_net = step_gross - step_tx - step_carry
        daily_net_pnls.append(step_net)
        equity += step_net
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    mean_ret = sum(daily_net_pnls) / len(daily_net_pnls)
    var_ret = sum((r - mean_ret) ** 2 for r in daily_net_pnls) / max(1, len(daily_net_pnls) - 1)
    std_ret = math.sqrt(max(var_ret, 0.0))
    sharpe = (mean_ret / std_ret) * math.sqrt(252.0) if std_ret > 1e-12 else 0.0

    median_hl: float | None = None
    if half_lives:
        sh = sorted(half_lives)
        mid = len(sh) // 2
        median_hl = sh[mid] if len(sh) % 2 == 1 else 0.5 * (sh[mid - 1] + sh[mid])

    return SpreadBacktestResult(
        observations=len(daily_net_pnls),
        trades=trades,
        gross_pnl_per_mwh=gross_pnl,
        transaction_cost_per_mwh=tx_cost,
        carry_cost_per_mwh=carry_cost,
        net_pnl_per_mwh=gross_pnl - tx_cost - carry_cost,
        sharpe_annualized=sharpe,
        max_drawdown_per_mwh=max_dd,
        median_in_sample_half_life_days=median_hl,
        final_position=pos,
    )
