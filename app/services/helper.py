import re
import math
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
from numbers import Integral, Real
from pydantic import ValidationError
from datetime import date, datetime, timedelta
from typing import SupportsFloat, SupportsIndex

from app.schemas.technical import OHLCVSeries
from app.errors.technical import InvalidModelMetadata, InvalidTechnicalData


MARKET_TIMEZONE = ZoneInfo("Asia/Jakarta")
OHLCV_HEADERS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Volume": "volume",
}


def _market_clock() -> datetime:
    """
    (Internal Helper) Read the current time in the Jakarta market timezone.

    Args:
        None.

    Returns:
        datetime: The current timezone-aware time.
    """
    return datetime.now(MARKET_TIMEZONE)


def _validate_ticker(ticker: str) -> str:
    """
    (Internal Helper) Validate the ticker format and normalize it to uppercase.

    Args:
        ticker (str): IDX ticker symbol as four ASCII letters.

    Returns:
        str: The uppercase ticker.
    """
    if not re.fullmatch(r"[A-Za-z]{4}", ticker):
        raise ValueError("Ticker must be four ASCII letters")
    return ticker.upper()


def _selected_features(metadata: object) -> set[str]:
    """
    (Internal Helper) Read and validate the selected feature names in decoded model metadata.

    Args:
        metadata (object): Decoded JSON value expected to contain a selected_features list.

    Returns:
        set[str]: The distinct feature names from selected_features.
    """
    features = metadata.get("selected_features") if isinstance(metadata, dict) else None
    if (
        not isinstance(features, list)
        or not features
        or any(
            not isinstance(name, str) or not name or name != name.strip()
            for name in features
        )
        or len(features) != len(set(features))
    ):
        raise InvalidModelMetadata()
    return set(features)


def _validate_technical(df: pd.DataFrame) -> pd.DataFrame:
    """
    (Internal Helper) Validate technical headers, parse session dates, and coerce observations
    to numbers.

    Args:
        df (pd.DataFrame): Technical CSV data with a YYYY-MM-DD Date column and numeric
            observations.

    Returns:
        pd.DataFrame: A copy sorted by session date.
    """
    headers = list(df.columns)
    if (
        df.empty
        or "Date" not in headers
        or len(headers) != len(set(headers))
        or any(
            not isinstance(name, str) or not name or name != name.strip()
            for name in headers
        )
    ):
        raise InvalidTechnicalData()
    validated = df.copy()
    try:
        # The pipeline publishes date-only ISO strings. Reject timestamps,
        # ambiguous dates, nulls and repeated normalized session dates.
        raw_dates = validated["Date"].tolist()
        if any(
            not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
            for value in raw_dates
        ):
            raise ValueError("Invalid ISO session dates")
        validated["Date"] = [date.fromisoformat(value) for value in raw_dates]
        if validated["Date"].duplicated().any():
            raise ValueError("Duplicate session dates")
        for name in headers:
            if name == "Date":
                continue
            # Validate all source columns, including those outside the union.
            if pd.api.types.is_bool_dtype(validated[name]) or (
                pd.api.types.is_object_dtype(validated[name])
                and any(
                    isinstance(value, (bool, np.bool_)) for value in validated[name]
                )
            ):
                raise ValueError("Boolean text is not a numeric observation")
            validated[name] = pd.to_numeric(validated[name], errors="raise")
    except (ValueError, TypeError, OverflowError) as exc:
        raise InvalidTechnicalData() from exc
    return validated.sort_values("Date")


def _json_number(value: object) -> int | float | None:
    """
    (Internal Helper) Convert an observation to a native number suitable for JSON.

    Args:
        value (object): Numeric or missing scalar from a technical CSV column.

    Returns:
        int | float | None: An integer or float, or None for missing or nonfinite values.
    """
    if isinstance(value, bool):
        raise InvalidTechnicalData()
    if pd.isna(value):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    raise InvalidTechnicalData()


def _ohlcv(window: pd.DataFrame) -> OHLCVSeries:
    """
    (Internal Helper) Convert the selected window to OHLCV series and validate prices and
    volume.

    Args:
        window (pd.DataFrame): Three selected session rows with all five OHLCV columns.

    Returns:
        OHLCVSeries: The validated open, high, low, close, and volume series.
    """
    observations = {
        key: [_json_number(value) for value in window[header].tolist()]
        for header, key in OHLCV_HEADERS.items()
    }
    for index, value in enumerate(observations["volume"]):
        if value is not None:
            if value < 0 or value != int(value):
                raise InvalidTechnicalData()
            observations["volume"][index] = int(value)
    try:
        return OHLCVSeries.model_validate(observations)
    except ValidationError as exc:
        raise InvalidTechnicalData() from exc


def _get_latest_market_date() -> str:
    """
    (Internal Helper) Select a score date from the current local weekday using the
    recommendation schedule.

    Args:
        None.

    Returns:
        str: The selected date formatted as YYYY-MM-DD.
    """
    today = date.today()

    if today.weekday() == 0:
        selected_date = today - timedelta(days=3)
    elif 1 <= today.weekday() <= 5:
        selected_date = today - timedelta(days=1)
    else:
        selected_date = today - timedelta(days=2)

    return selected_date.strftime("%Y-%m-%d")


def _clean_float(value: str | SupportsFloat | SupportsIndex | None) -> float:
    """
    (Internal Helper) Normalize a recommendation value for the numeric response fields.

    Args:
        value (str | SupportsFloat | SupportsIndex | None): Numeric scalar, numeric string, or
            None when the field is missing.

    Returns:
        float: The converted value, or 0.0 for NaN or a failed conversion.
    """
    try:
        result = float(value)
        return 0.0 if math.isnan(result) else result
    except (ValueError, TypeError):
        return 0.0
