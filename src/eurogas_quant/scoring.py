"""Proper probabilistic scoring rules & purged walk-forward cross-validation."""

from __future__ import annotations

from collections.abc import Sequence


def pinball_loss(actual: float, forecast: float, quantile: float) -> float:
    """Exact quantile (pinball) loss for ``quantile`` in ``(0, 1)``."""

    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    diff = actual - forecast
    return max(quantile * diff, (quantile - 1.0) * diff)


def crps_from_quantiles(
    actual: float,
    quantile_forecasts: Sequence[tuple[float, float]],
) -> float:
    """Approximate Continuous Ranked Probability Score (CRPS) via weighted Pinball integral.

    ``quantile_forecasts`` is a sequence of ``(q, forecast_value)`` pairs (e.g. P10/P50/P90).
    Uses ``2 * mean(pinball_loss(actual, f, q))`` which converges to exact CRPS as the
    quantile grid refines.
    """

    if not quantile_forecasts:
        raise ValueError("quantile_forecasts must not be empty")
    losses = [pinball_loss(actual, val, q) for q, val in quantile_forecasts]
    return 2.0 * sum(losses) / len(losses)


def winkler_interval_score(
    actual: float,
    lower: float,
    upper: float,
    *,
    alpha: float = 0.20,
) -> float:
    """Winkler interval score for a ``(1 - alpha)`` central prediction interval (e.g. P10..P90)."""

    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if upper < lower:
        raise ValueError("upper bound must be >= lower bound")
    width = upper - lower
    if actual < lower:
        return width + (2.0 / alpha) * (lower - actual)
    if actual > upper:
        return width + (2.0 / alpha) * (actual - upper)
    return width


def purged_walk_forward_splits(
    n_samples: int,
    *,
    min_train_size: int,
    test_size: int,
    step_size: int | None = None,
    embargo: int = 0,
) -> list[tuple[range, range]]:
    """Generate expanding walk-forward ``(train_indices, test_indices)`` with an embargo gap."""

    if min_train_size < 1 or test_size < 1 or embargo < 0:
        raise ValueError("min_train_size >= 1, test_size >= 1, embargo >= 0 required")
    step = step_size or test_size
    splits: list[tuple[range, range]] = []
    train_end = min_train_size
    while train_end + embargo + test_size <= n_samples:
        test_start = train_end + embargo
        test_end = test_start + test_size
        splits.append((range(0, train_end), range(test_start, test_end)))
        train_end += step
    return splits
