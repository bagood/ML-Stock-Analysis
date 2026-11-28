import numpy as np
import pandas as pd
from collections.abc import Iterable
from stock_indicators import Quote, indicators

from prepareTechnicalIndicators.helper import _identify_historical_trends, _safe_divide


def calculate_on_balance_volume(prepared_data: Iterable[Quote]) -> pd.DataFrame:
    """
    Calculate on-balance volume trends, a moving-average ratio, and normalized change.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_obv(prepared_data, 10)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'On Balance Volume': [val.obv for val in result],
    })

    result_df['On Balance Volume Increasing'] = _identify_historical_trends(
        result_df,
        'On Balance Volume',
        5,
        make_bool_up=True,
    )
    result_df['On Balance Volume Decreasing'] = _identify_historical_trends(
        result_df,
        'On Balance Volume',
        5,
        make_bool_down=True,
    )

    obv_ma20 = result_df['On Balance Volume'].rolling(window=20).mean()
    obv_scale20 = result_df['On Balance Volume'].abs().rolling(window=20).mean()
    result_df['OBV to MA20 Ratio'] = _safe_divide(
        result_df['On Balance Volume'],
        obv_ma20,
    )
    result_df['OBV Change 5D Normalized'] = _safe_divide(
        result_df['On Balance Volume'].diff(5),
        obv_scale20,
    )

    result_df.drop(columns=['On Balance Volume'], inplace=True)

    return result_df.set_index('Date')


def calculate_accumulation_distribution_line(
    prepared_data: Iterable[Quote],
) -> pd.DataFrame:
    """
    Calculate accumulation/distribution trends and normalized five-period change.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_adl(prepared_data, 10)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Accumulation Distribution Line': np.array([val.adl for val in result]).astype(float),
    })

    result_df['Accumulation Distribution Line Increasing'] = _identify_historical_trends(
        result_df,
        'Accumulation Distribution Line',
        5,
        make_bool_up=True,
    )
    result_df['Accumulation Distribution Line Decreasing'] = _identify_historical_trends(
        result_df,
        'Accumulation Distribution Line',
        5,
        make_bool_down=True,
    )
    adl_scale20 = result_df['Accumulation Distribution Line'].abs().rolling(20).mean()
    result_df['ADL Change 5D Normalized'] = _safe_divide(
        result_df['Accumulation Distribution Line'].diff(5),
        adl_scale20,
    )

    result_df.drop(columns=['Accumulation Distribution Line'], inplace=True)

    return result_df.set_index('Date')


def calculate_chaikin_money_flow(prepared_data: Iterable[Quote]) -> pd.DataFrame:
    """
    Calculate Chaikin Money Flow, changes, strength flags, and zero crossings.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_cmf(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Chaikin Money Flow': [val.cmf for val in result]
    })

    result_df['CMF Value'] = result_df['Chaikin Money Flow']
    result_df['CMF Change 5D'] = result_df['Chaikin Money Flow'].diff(5)
    result_df['Positive CMF'] = (result_df['Chaikin Money Flow'] > 0).astype(int)
    result_df['Strong Positive CMF'] = (result_df['Chaikin Money Flow'] >= 0.25).astype(
        int,
    )
    result_df['Negative CMF'] = (result_df['Chaikin Money Flow'] <= 0).astype(int)
    result_df['Strong Negative CMF'] = (
        (result_df['Chaikin Money Flow'] <= -0.25).astype(int)
    )
    cmf_values = result_df['Chaikin Money Flow'].values
    crossovers = cmf_values[:-1] * cmf_values[1:] <= 0
    result_df['Crossover CMF'] = [np.nan] + crossovers.astype(int).tolist()

    result_df.drop(columns=['Chaikin Money Flow'], inplace=True)

    return result_df.set_index('Date')


def calculate_money_flow_index(prepared_data: Iterable[Quote]) -> pd.DataFrame:
    """
    Calculate Money Flow Index, direction flags, and overbought and oversold conditions.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_mfi(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Money Flow Index': [val.mfi for val in result]
    })

    result_df['MFI Value'] = result_df['Money Flow Index']

    result_df['MFI Overbought'] = (result_df['Money Flow Index'] >= 80).astype(int)
    result_df['MFI Oversold'] = (result_df['Money Flow Index'] <= 20).astype(int)
    result_df['MFI Increasing'] = _identify_historical_trends(
        result_df,
        'Money Flow Index',
        5,
        make_bool_up=True,
    )
    result_df['MFI Decreasing'] = _identify_historical_trends(
        result_df,
        'Money Flow Index',
        5,
        make_bool_down=True,
    )

    result_df.drop(columns=['Money Flow Index'], inplace=True)

    return result_df.set_index('Date')


def calculate_percentage_volume_oscillator(
    prepared_data: Iterable[Quote],
) -> pd.DataFrame:
    """
    Calculate continuous percentage-volume momentum features.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_pvo(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'PVO Value': [val.pvo for val in result],
        'PVO Signal': [val.signal for val in result],
        'PVO Histogram': [val.histogram for val in result],
    })
    result_df['PVO Histogram Change 5D'] = result_df['PVO Histogram'].diff(5)
    result_df['PVO Positive'] = (result_df['PVO Value'] > 0).astype(int)
    return result_df.set_index('Date')
