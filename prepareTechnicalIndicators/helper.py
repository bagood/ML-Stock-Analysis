from __future__ import annotations

import pathlib
import tempfile
import numpy as np
import pandas as pd
from typing import TYPE_CHECKING
from collections.abc import Iterable

if TYPE_CHECKING:
    from stock_indicators import Quote


FLOW_WINDOWS = (5, 10, 20, 60)
NON_REGULAR_WINDOWS = (5, 20, 60)


def _identify_historical_trends(
    data: pd.DataFrame,
    column: str,
    rolling_window: int,
    make_bool_up: bool | None = None,
    make_bool_down: bool | None = None,
) -> np.ndarray:
    """
    (Internal Helper) Fit a slope over the rows preceding each observation and
    optionally flag its direction.

    Args:
        data (pd.DataFrame): Observations in the order they should be analyzed.
        column (str): Numeric column to analyze.
        rolling_window (int): Number of preceding rows used to fit each slope.
        make_bool_up (bool | None): Flag positive slopes when true. Defaults to None and
            takes precedence over make_bool_down.
        make_bool_down (bool | None): Flag negative slopes when true. Defaults to None.

    Returns:
        np.ndarray: One slope or direction flag per row, with NaN during warmup.
    """
    linreg_gradients = np.array(
        [
            np.nan
            if i < rolling_window
            else _retrieve_linreg_gradients(data[column].values[i - rolling_window : i])
            for i in range(len(data))
        ]
    )

    if make_bool_up:
        return np.array(
            [np.nan if np.isnan(val) else float(val > 0) for val in linreg_gradients]
        )
    elif make_bool_down:
        return np.array(
            [np.nan if np.isnan(val) else float(val < 0) for val in linreg_gradients]
        )
    return linreg_gradients


def _retrieve_linreg_gradients(target_data: np.ndarray) -> float:
    """
    (Internal Helper) Drop missing values, scale to the unit interval, and fit a least-
    squares slope.

    Args:
        target_data (np.ndarray): Numeric observations that may contain NaN values.

    Returns:
        float: The slope, or zero when fewer than two valid points remain or all values
            match.
    """
    target_data = target_data[~np.isnan(target_data)]

    n = len(target_data)
    if n <= 1:
        return 0

    d_min = target_data.min()
    d_max = target_data.max()
    if d_max == d_min:
        return 0
    y = (target_data - d_min) / (d_max - d_min)

    x = np.linspace(0, n, n)

    x_mean = x.mean()
    y_mean = y.mean()
    x_centered = x - x_mean
    slope = np.dot(x_centered, y - y_mean) / np.dot(x_centered, x_centered)

    return slope


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """
    (Internal Helper) Divide aligned numeric series while treating zero denominators as
    missing.

    Args:
        numerator (pd.Series): Numeric series to divide.
        denominator (pd.Series): Numeric divisor series aligned by index.

    Returns:
        pd.Series: The aligned quotient with undefined or infinite values represented by
            NaN.
    """
    denominator = denominator.replace(0, np.nan)
    result = numerator / denominator
    return result.replace([np.inf, -np.inf], np.nan)


def _rolling_zscore(
    series: pd.Series,
    window: int,
    min_periods: int | None = None,
) -> pd.Series:
    """
    (Internal Helper) Standardize values using a rolling mean and population standard
    deviation.

    Args:
        series (pd.Series): Numeric observations in ascending trading-date order.
        window (int): Number of observations in the trailing window, including the
            current row.
        min_periods (int | None): Minimum valid observations. Defaults to the window
            size when None or zero.

    Returns:
        pd.Series: The rolling z-score aligned to the input index.
    """
    min_periods = min_periods or window
    rolling_mean = series.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = series.rolling(window=window, min_periods=min_periods).std(ddof=0)
    return _safe_divide(series - rolling_mean, rolling_std)


def _write_technical_indicator_features(feature_columns: Iterable[str]) -> None:
    """
    (Internal Helper) Sort feature names and atomically replace the manifest using a
    temporary file.

    Args:
        feature_columns (Iterable[str]): Names of the generated indicator columns.

    Returns:
        None: The manifest is written to the configured feature path.
    """
    from utils import paths

    output_path = paths.get_technical_indicator_features_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=output_path.parent,
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
        for feature_column in sorted(feature_columns):
            tmp_file.write(f"{feature_column}\n")
        tmp_path = tmp_file.name

    pathlib.Path(tmp_path).replace(output_path)


def _get_all_technical_indicators() -> list[str]:
    """
    (Internal Helper) Read the saved technical feature manifest.

    Args:
        None.

    Returns:
        list[str]: The feature names in manifest order.
    """
    from utils import paths

    feature_file = paths.get_technical_indicator_features_path()
    with open(feature_file, "r") as file:
        feature_columns = [line.strip() for line in file]

    return feature_columns


def _normalize_input_frame(
    data: pd.DataFrame,
    required_columns: Iterable[str],
    frame_name: str,
) -> pd.DataFrame:
    """
    (Internal Helper) Check required columns, parse dates, and reject duplicate dates.

    Args:
        data (pd.DataFrame): A frame with a Date column parseable by pandas.
        required_columns (Iterable[str]): Column names that must be present.
        frame_name (str): Input name to include in validation errors.

    Returns:
        pd.DataFrame: A copy sorted by unique datetime values with a fresh row index.
    """
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(
            f"{frame_name} is missing required columns: {', '.join(missing_columns)}"
        )

    normalized = data.copy()
    normalized['Date'] = pd.to_datetime(normalized['Date'], errors='raise')
    if normalized['Date'].duplicated().any():
        duplicate_dates = normalized.loc[
            normalized['Date'].duplicated(),
            'Date',
        ].dt.strftime('%Y-%m-%d').tolist()
        raise ValueError(
            f"{frame_name} contains duplicate dates: {', '.join(duplicate_dates[:5])}"
        )

    return normalized.sort_values('Date').reset_index(drop=True)


def _prepare_data_for_generating_stock_indicators(data: pd.DataFrame) -> list[Quote]:
    """
    (Internal Helper) Convert OHLCV rows to quotes for the stock indicator library.

    Args:
        data (pd.DataFrame): Rows in ascending date order with datetime Date values and
            OHLCV columns.

    Returns:
        list[Quote]: OHLCV quotes in input row order.
    """
    from stock_indicators import Quote

    return [
        Quote(date, open_price, high, low, close, volume)
        for date, open_price, high, low, close, volume in zip(
            data['Date'],
            data['Open'],
            data['High'],
            data['Low'],
            data['Close'],
            data['Volume'],
        )
    ]


def _require_columns(data: pd.DataFrame, required_columns: Iterable[str]) -> None:
    """
    (Internal Helper) Raise an error listing any missing foreign-flow columns.

    Args:
        data (pd.DataFrame): The foreign-flow frame to validate.
        required_columns (Iterable[str]): Column names that must be present.

    Returns:
        None: The input has all required columns if validation succeeds.
    """
    missing = sorted(set(required_columns) - set(data.columns))
    if missing:
        raise ValueError(
            "Foreign-flow data is missing required columns: " + ", ".join(missing)
        )


def _calculate_foreign_flow_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    (Internal Helper) Calculate foreign participation and net flow using one-sided
    matched market volume.

    Args:
        data (pd.DataFrame): Date-indexed OHLCV rows with Foreign Buy and Foreign Sell
            volumes.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    _require_columns(
        data,
        ('Open', 'High', 'Low', 'Close', 'Volume', 'Foreign Buy', 'Foreign Sell'),
    )

    close = data['Close'].astype(float)
    total_volume = data['Volume'].astype(float)
    foreign_buy = data['Foreign Buy'].astype(float)
    foreign_sell = data['Foreign Sell'].astype(float)
    net_foreign = foreign_buy - foreign_sell
    foreign_turnover = foreign_buy + foreign_sell
    typical_price = data[['High', 'Low', 'Close']].astype(float).mean(axis=1)
    log_return = np.log(close.where(close > 0)).diff()

    result = pd.DataFrame(index=data.index)
    result['Foreign Net Intensity 1D'] = _safe_divide(net_foreign, total_volume)
    result['Foreign Buy Share 1D'] = _safe_divide(foreign_buy, total_volume)
    result['Foreign Sell Share 1D'] = _safe_divide(foreign_sell, total_volume)
    result['Foreign Participation 1D'] = _safe_divide(
        foreign_turnover,
        2 * total_volume,
    )
    result['Foreign Net Flow Signed Log'] = (
        np.sign(net_foreign) * np.log1p(net_foreign.abs())
    )

    for window in FLOW_WINDOWS:
        rolling_volume = total_volume.rolling(window, min_periods=window).sum()
        rolling_buy = foreign_buy.rolling(window, min_periods=window).sum()
        rolling_sell = foreign_sell.rolling(window, min_periods=window).sum()
        rolling_net = net_foreign.rolling(window, min_periods=window).sum()
        rolling_turnover = foreign_turnover.rolling(
            window,
            min_periods=window,
        ).sum()

        result[f'Foreign Net Intensity {window}D'] = _safe_divide(
            rolling_net,
            rolling_volume,
        )
        result[f'Foreign Buy Share {window}D'] = _safe_divide(
            rolling_buy,
            rolling_volume,
        )
        result[f'Foreign Sell Share {window}D'] = _safe_divide(
            rolling_sell,
            rolling_volume,
        )
        result[f'Foreign Participation {window}D'] = _safe_divide(
            rolling_turnover,
            2 * rolling_volume,
        )
        result[f'Foreign Net Flow ZScore {window}D'] = _rolling_zscore(
            net_foreign,
            window,
        )
        result[f'Foreign Accumulation Day Share {window}D'] = (
            (net_foreign > 0)
            .astype(float)
            .rolling(window, min_periods=window)
            .mean()
        )

        rolling_net_value = (typical_price * net_foreign).rolling(
            window,
            min_periods=window,
        ).sum()
        rolling_market_value = (typical_price * total_volume).rolling(
            window,
            min_periods=window,
        ).sum()
        result[f'Foreign Net Value Intensity {window}D'] = _safe_divide(
            rolling_net_value,
            rolling_market_value,
        )

    net_intensity = result['Foreign Net Intensity 1D']
    net_ema5 = net_intensity.ewm(span=5, adjust=False, min_periods=5).mean()
    net_ema20 = net_intensity.ewm(span=20, adjust=False, min_periods=20).mean()
    result['Foreign Net Intensity EMA 5D Minus 20D'] = net_ema5 - net_ema20
    result['Foreign Net Intensity Acceleration 5D'] = (
        net_intensity.diff(5) - net_intensity.diff(5).shift(5)
    )

    for window in (20, 60):
        result[f'Foreign Flow Return Correlation {window}D'] = (
            net_intensity.rolling(window, min_periods=window).corr(log_return)
        )
        result[f'Foreign Flow Price Divergence {window}D'] = (
            _rolling_zscore(net_intensity, window)
            - _rolling_zscore(log_return, window)
        )

    return result


def _calculate_non_regular_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    (Internal Helper) Calculate non-regular trade shares, sizes, and rolling activity
    measures.

    Args:
        data (pd.DataFrame): Date-indexed OHLCV rows with non-regular volume, value, and
            frequency.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    required = (
        'Non Regular Volume',
        'Non Regular Value',
        'Non Regular Frequency',
    )
    _require_columns(data, required)

    result = pd.DataFrame(index=data.index)
    total_volume = data['Volume'].astype(float)
    typical_price = data[['High', 'Low', 'Close']].astype(float).mean(axis=1)
    market_value_proxy = typical_price * total_volume
    non_regular_volume = data['Non Regular Volume'].astype(float)
    non_regular_value = data['Non Regular Value'].astype(float)
    non_regular_frequency = data['Non Regular Frequency'].astype(float)

    result['Non Regular Volume Share 1D'] = _safe_divide(
        non_regular_volume,
        total_volume,
    )
    result['Non Regular Value Share 1D'] = _safe_divide(
        non_regular_value,
        market_value_proxy,
    )
    result['Non Regular Average Trade Value 1D'] = _safe_divide(
        non_regular_value,
        non_regular_frequency,
    )
    result['Non Regular Average Trade Volume 1D'] = _safe_divide(
        non_regular_volume,
        non_regular_frequency,
    )

    for window in NON_REGULAR_WINDOWS:
        rolling_market_volume = total_volume.rolling(
            window,
            min_periods=window,
        ).sum()
        rolling_market_value = market_value_proxy.rolling(
            window,
            min_periods=window,
        ).sum()
        rolling_non_regular_volume = non_regular_volume.rolling(
            window,
            min_periods=window,
        ).sum()
        rolling_non_regular_value = non_regular_value.rolling(
            window,
            min_periods=window,
        ).sum()

        result[f'Non Regular Volume Share {window}D'] = _safe_divide(
            rolling_non_regular_volume,
            rolling_market_volume,
        )
        result[f'Non Regular Value Share {window}D'] = _safe_divide(
            rolling_non_regular_value,
            rolling_market_value,
        )
        result[f'Non Regular Volume ZScore {window}D'] = _rolling_zscore(
            non_regular_volume,
            window,
        )
        result[f'Non Regular Value ZScore {window}D'] = _rolling_zscore(
            non_regular_value,
            window,
        )
        result[f'Non Regular Frequency ZScore {window}D'] = _rolling_zscore(
            non_regular_frequency,
            window,
        )

    result['Non Regular Block Activity'] = (
        result['Non Regular Volume ZScore 20D'] > 2
    ).astype(int)
    return result


def _generate_all_technical_indicators(
    data: pd.DataFrame,
    additional_data: pd.DataFrame,
    prepared_data: Iterable[Quote],
    technical_indicator: str,
) -> list[pd.DataFrame]:
    """
    (Internal Helper) Calculate the features for one indicator category.

    Import the indicator modules here because they also use the shared helpers.

    Args:
        data (pd.DataFrame): OHLCV observations indexed by trading date in the same
            order as the quotes.
        additional_data (pd.DataFrame): Date-indexed OHLCV, foreign-flow, and non-
            regular observations.
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.
        technical_indicator (str): Category name from the supported indicator groups.

    Returns:
        list[pd.DataFrame]: Date-indexed feature frames in the category’s calculation
            order.
    """
    from prepareTechnicalIndicators.momentum import calculate_price_momentum
    from prepareTechnicalIndicators.market_regime import calculate_market_regime
    from prepareTechnicalIndicators.price_characteristics import (
        calculate_price_characteristics,
    )
    from prepareTechnicalIndicators.price_transformations import (
        calculate_ehler_fisher_transform,
    )
    from prepareTechnicalIndicators.additional_technical_indicators import (
        calculate_additional_technical_indicators,
    )
    from prepareTechnicalIndicators.price_channels import (
        calculate_bollinger_bands,
        calculate_donchian,
        calculate_keltner,
    )
    from prepareTechnicalIndicators.oscillators import (
        calculate_multi_timeframe_rsi,
        calculate_relative_strength_index,
        calculate_stochastic_oscillator,
    )
    from prepareTechnicalIndicators.volume_based import (
        calculate_accumulation_distribution_line,
        calculate_chaikin_money_flow,
        calculate_money_flow_index,
        calculate_on_balance_volume,
        calculate_percentage_volume_oscillator,
    )
    from prepareTechnicalIndicators.price_trends import (
        calculate_aroon,
        calculate_atr_trailing_stop,
        calculate_average_directional_index,
        calculate_elder_ray_index,
        calculate_moving_average_convergence_divergence,
        calculate_supertrend,
        calculate_vortex,
    )

    if technical_indicator == 'price_trends':
        technical_indicator_data = [
            calculate_atr_trailing_stop(data, prepared_data),
            calculate_aroon(prepared_data),
            calculate_average_directional_index(prepared_data),
            calculate_elder_ray_index(data, prepared_data),
            calculate_moving_average_convergence_divergence(prepared_data),
            calculate_supertrend(prepared_data),
            calculate_vortex(prepared_data),
        ]

    elif technical_indicator == 'price_channels':
        technical_indicator_data = [
            calculate_keltner(data, prepared_data),
            calculate_donchian(data, prepared_data),
            calculate_bollinger_bands(data, prepared_data)
        ]

    elif technical_indicator == 'oscillators':
        technical_indicator_data = [
            calculate_relative_strength_index(prepared_data),
            calculate_stochastic_oscillator(prepared_data),
            calculate_multi_timeframe_rsi(prepared_data)
        ]

    elif technical_indicator == 'volume_based':
        technical_indicator_data = [
            calculate_on_balance_volume(prepared_data),
            calculate_money_flow_index(prepared_data),
            calculate_chaikin_money_flow(prepared_data),
            calculate_accumulation_distribution_line(prepared_data),
            calculate_percentage_volume_oscillator(prepared_data),
        ]

    elif technical_indicator == 'price_transformations':
        technical_indicator_data = [
            calculate_ehler_fisher_transform(prepared_data),
        ]

    elif technical_indicator == 'additional_technical_indicators':
        technical_indicator_data = [
            calculate_additional_technical_indicators(additional_data)
        ]

    elif technical_indicator == 'momentum':
        technical_indicator_data = [
            calculate_price_momentum(data)
        ]

    elif technical_indicator == 'price_characteristics':
        technical_indicator_data = [
            calculate_price_characteristics(data)
        ]

    elif technical_indicator == 'market_regime':
        technical_indicator_data = [
            calculate_market_regime(prepared_data)
        ]

    return technical_indicator_data


# Preserve the existing names used by callers of this module.
identify_historical_trends = _identify_historical_trends
safe_divide = _safe_divide
rolling_zscore = _rolling_zscore
write_technical_indicator_features = _write_technical_indicator_features
get_all_technical_indicators = _get_all_technical_indicators
