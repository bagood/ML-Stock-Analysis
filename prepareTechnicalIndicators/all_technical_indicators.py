import numpy as np
import pandas as pd

from prepareTechnicalIndicators.helper import (
    _normalize_input_frame,
    _prepare_data_for_generating_stock_indicators,
    _generate_all_technical_indicators,
)


OHLCV_COLUMNS = ('Open', 'High', 'Low', 'Close', 'Volume')
# ADX(14) has the longest documented convergence recommendation currently used:
# 2 * 14 + 250 observations.
MINIMUM_WARMUP_PERIODS = 278


def generate_all_technical_indicators(
    data: pd.DataFrame,
    additional_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate both inputs, calculate feature groups, and join them by trading date.

    Args:
        data (pd.DataFrame): Rows containing Date, Open, High, Low, Close, and Volume.
        additional_data (pd.DataFrame): Rows with Date, OHLCV, Foreign Buy, Foreign
            Sell, and non-regular volume, value, and frequency.

    Returns:
        pd.DataFrame: The OHLCV data and generated features indexed by date after
            warmup.
    """
    data = _normalize_input_frame(
        data,
        ('Date', *OHLCV_COLUMNS),
        'OHLCV data',
    )
    additional_data = _normalize_input_frame(
        additional_data,
        (
            'Date',
            *OHLCV_COLUMNS,
            'Foreign Buy',
            'Foreign Sell',
            'Non Regular Volume',
            'Non Regular Value',
            'Non Regular Frequency',
        ),
        'Foreign-flow data',
    )

    if len(data) <= MINIMUM_WARMUP_PERIODS:
        raise ValueError(
            f"At least {MINIMUM_WARMUP_PERIODS + 1} OHLCV rows are required; "
            f"received {len(data)}"
        )

    prepared_data = _prepare_data_for_generating_stock_indicators(data)
    data = data.copy()
    data.set_index('Date', inplace=True)

    additional_data = additional_data.copy()
    additional_data.set_index('Date', inplace=True)

    original_columns = set(data.columns)

    all_stock_indicators_data = data.copy()

    selected_technical_indicators = [
        'price_trends',
        'price_channels',
        'oscillators',
        'volume_based',
        'price_transformations',
        'additional_technical_indicators',
        'momentum',
        'price_characteristics',
        'market_regime',
    ]

    for technical_indicator in selected_technical_indicators:
        technical_indicator_data = _generate_all_technical_indicators(
            data,
            additional_data,
            prepared_data,
            technical_indicator,
        )
        for d in technical_indicator_data:
            cleaned_d = d.reset_index().drop_duplicates('Date').set_index('Date')
            overlapping_columns = set(all_stock_indicators_data.columns) & set(
                cleaned_d.columns
            )
            if overlapping_columns:
                raise ValueError(
                    "Duplicate technical feature names: "
                    + ", ".join(sorted(overlapping_columns))
                )
            all_stock_indicators_data = all_stock_indicators_data.join(
                cleaned_d,
                how='left',
            )

    all_stock_indicators_data.replace([np.inf, -np.inf], np.nan, inplace=True)
    all_stock_indicators_data = all_stock_indicators_data.iloc[
        MINIMUM_WARMUP_PERIODS:
    ].copy()

    feature_columns = sorted(set(all_stock_indicators_data.columns) - original_columns)
    if not feature_columns:
        raise ValueError("Technical indicator generation produced no feature columns")

    return all_stock_indicators_data
