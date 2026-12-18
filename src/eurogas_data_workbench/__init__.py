"""Eurogas Data Workbench — decoupled probabilistic gas forecasting & research workbench."""

from eurogas_data_workbench.demand_model import DemandForecastPoint, SplineQuantileDemandModel
from eurogas_data_workbench.features import (
    WeatherPowerRow,
    composite_weather_variable,
    extract_demand_features,
    heating_cooling_splines,
)
from eurogas_data_workbench.publisher import CoreForecastClient
from eurogas_data_workbench.scoring import (
    crps_from_quantiles,
    pinball_loss,
    purged_walk_forward_splits,
    winkler_interval_score,
)

__all__ = [
    "CoreForecastClient",
    "DemandForecastPoint",
    "SplineQuantileDemandModel",
    "WeatherPowerRow",
    "composite_weather_variable",
    "crps_from_quantiles",
    "extract_demand_features",
    "heating_cooling_splines",
    "pinball_loss",
    "purged_walk_forward_splits",
    "winkler_interval_score",
]
