import numpy as np
import pandas as pd
from collections.abc import Iterable
from stock_indicators import Quote, indicators

from prepareTechnicalIndicators.helper import _identify_historical_trends


def calculate_bollinger_bands(
    data: pd.DataFrame,
    prepared_data: Iterable[Quote],
) -> pd.DataFrame:
    """
    Calculate Bollinger Band position, boundary flags, and width trends.

    Args:
        data (pd.DataFrame): OHLCV observations indexed by trading date in ascending
            order.
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_bollinger_bands(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Upper Band': [val.upper_band for val in result],
        'Lower Band': [val.lower_band for val in result],
        'Width': [val.width for val in result]
    })

    band_range = result_df['Upper Band'] - result_df['Lower Band']
    distance_from_lower_band = pd.Series(data['Close'].values) - result_df['Lower Band']
    result_df['Bollinger Percent B'] = distance_from_lower_band / band_range.replace(
        0,
        np.nan,
    )

    result_df['Bollinger Overbought'] = (
        np.array(result_df['Upper Band'].values <= data['Close'].values).astype(int)
    )
    result_df['Bollinger Oversold'] = (
        np.array(result_df['Lower Band'].values >= data['Close'].values).astype(int)
    )
    result_df['Width Bollinger Increasing'] = _identify_historical_trends(
        result_df,
        'Width',
        5,
        make_bool_up=True,
    )
    result_df['Width Bollinger Decreasing'] = _identify_historical_trends(
        result_df,
        'Width',
        5,
        make_bool_down=True,
    )

    result_df['Bollinger Width'] = result_df['Width']
    result_df.drop(columns=['Upper Band', 'Lower Band', 'Width'], inplace=True)

    return result_df.set_index('Date')


def calculate_keltner(
    data: pd.DataFrame,
    prepared_data: Iterable[Quote],
) -> pd.DataFrame:
    """
    Calculate Keltner Channel position, boundary flags, and width trends.

    Args:
        data (pd.DataFrame): OHLCV observations indexed by trading date in ascending
            order.
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_keltner(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Upper Band': [val.upper_band for val in result],
        'Lower Band': [val.lower_band for val in result],
        'Width': [val.width for val in result]
    })

    band_range = result_df['Upper Band'] - result_df['Lower Band']
    distance_from_lower_band = pd.Series(data['Close'].values) - result_df['Lower Band']
    result_df['Keltner Percent B'] = distance_from_lower_band / band_range.replace(
        0,
        np.nan,
    )

    result_df['Keltner Overbought'] = (
        np.array(result_df['Upper Band'].values <= data['Close'].values).astype(int)
    )
    result_df['Keltner Oversold'] = (
        np.array(result_df['Lower Band'].values >= data['Close'].values).astype(int)
    )
    result_df['Width Keltner Increasing'] = _identify_historical_trends(
        result_df,
        'Width',
        5,
        make_bool_up=True,
    )
    result_df['Width Keltner Decreasing'] = _identify_historical_trends(
        result_df,
        'Width',
        5,
        make_bool_down=True,
    )

    result_df['Keltner Width'] = result_df['Width']
    result_df.drop(columns=['Upper Band', 'Lower Band', 'Width'], inplace=True)

    return result_df.set_index('Date')


def calculate_donchian(
    data: pd.DataFrame,
    prepared_data: Iterable[Quote],
) -> pd.DataFrame:
    """
    Calculate Donchian Channel position, boundary flags, and width trends.

    Args:
        data (pd.DataFrame): OHLCV observations indexed by trading date in ascending
            order.
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_donchian(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Upper Band': np.array(
            [np.nan if val.upper_band is None else val.upper_band for val in result],
        ).astype(float),
        'Lower Band': np.array(
            [np.nan if val.lower_band is None else val.lower_band for val in result],
        ).astype(float),
        'Width': np.array(
            [np.nan if val.width is None else val.width for val in result],
        ).astype(float),
    })

    band_range = result_df['Upper Band'] - result_df['Lower Band']
    distance_from_lower_band = pd.Series(data['Close'].values) - result_df['Lower Band']
    result_df['Donchian Percent B'] = distance_from_lower_band / band_range.replace(
        0,
        np.nan,
    )

    result_df['Donchian Overbought'] = (
        np.array(result_df['Upper Band'].values <= data['Close'].values).astype(int)
    )
    result_df['Donchian Oversold'] = (
        np.array(result_df['Lower Band'].values >= data['Close'].values).astype(int)
    )
    result_df['Width Donchian Increasing'] = _identify_historical_trends(
        result_df,
        'Width',
        5,
        make_bool_up=True,
    )
    result_df['Width Donchian Decreasing'] = _identify_historical_trends(
        result_df,
        'Width',
        5,
        make_bool_down=True,
    )

    result_df['Donchian Width'] = result_df['Width']
    result_df.drop(columns=['Upper Band', 'Lower Band', 'Width'], inplace=True)

    return result_df.set_index('Date')
