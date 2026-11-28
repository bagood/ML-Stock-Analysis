from datetime import date
from typing import Literal

ForecastType = Literal["5dd", "10dd"]


def _validate_iso_date(value: str) -> str:
    """
    (Internal Helper) Check that the date string represents a valid calendar date.

    Args:
        value (str): Date string matching the ISODate field's YYYY-MM-DD pattern.

    Returns:
        str: The original date string.
    """
    date.fromisoformat(value)
    return value


def _metadata_sources(forecast_type: ForecastType) -> tuple[tuple[str, str], ...]:
    """
    (Internal Helper) List the model metadata sources required for the forecast horizon.

    Args:
        forecast_type (ForecastType): Forecast horizon, either 5dd or 10dd.

    Returns:
        tuple[tuple[str, str], ...]: The model label and window pairs in read order. The 10dd
            horizon includes the 5dd sources.
    """
    if forecast_type not in ("5dd", "10dd"):
        raise ValueError("Unsupported forecast type")
    windows = ("5dd",) if forecast_type == "5dd" else ("5dd", "10dd")
    return tuple(
        (label, window)
        for window in windows
        for label in ("median_loss", "median_gain")
    )
