import pandas as pd
from collections.abc import Iterable
from stock_indicators import Quote, indicators


def calculate_relative_strength_index(prepared_data: Iterable[Quote]) -> pd.DataFrame:
    """
    Calculate RSI, trend flags, and changes over five and ten observations.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_rsi(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Relative Strength Index': [val.rsi for val in result]
    })

    result_df['RSI Value'] = result_df['Relative Strength Index']

    result_df['RSI Up Trend'] = (result_df['Relative Strength Index'] >= 65).astype(int)
    result_df['RSI Down Trend'] = (result_df['Relative Strength Index'] <= 35).astype(
        int,
    )

    result_df['RSI Rate of Change 5'] = (
        result_df['Relative Strength Index']
        - result_df['Relative Strength Index'].shift(5)
    )
    result_df['RSI Rate of Change 10'] = (
        result_df['Relative Strength Index']
        - result_df['Relative Strength Index'].shift(10)
    )

    result_df.drop(columns=['Relative Strength Index'], inplace=True)

    return result_df.set_index('Date')


def calculate_multi_timeframe_rsi(prepared_data: Iterable[Quote]) -> pd.DataFrame:
    """
    Calculate seven- and 21-period RSI and their difference.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    rsi_periods = [7, 21]
    result_dfs = []

    for period in rsi_periods:
        result = indicators.get_rsi(prepared_data, lookback_periods=period)
        rsi_df = pd.DataFrame({
            'Date': [val.date for val in result],
            f'RSI {period}': [val.rsi for val in result]
        })
        rsi_df = rsi_df.set_index('Date')
        result_dfs.append(rsi_df)

    combined = result_dfs[0].join(result_dfs[1], how='outer')
    combined['RSI 7 Minus 21'] = combined['RSI 7'] - combined['RSI 21']

    return combined


def calculate_stochastic_oscillator(prepared_data: Iterable[Quote]) -> pd.DataFrame:
    """
    Calculate stochastic K, D, and J, the K–D spread, and overbought and oversold flags.

    Args:
        prepared_data (Iterable[Quote]): OHLCV quotes in ascending trading-date order.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    result = indicators.get_stoch(prepared_data)
    result_df = pd.DataFrame({
        'Date': [val.date for val in result],
        'Stochastic Oscillator': [val.oscillator for val in result],
        'Stochastic Signal': [val.signal for val in result],
        'Stochastic J': [val.percent_j for val in result],
    })

    result_df['Stochastic K Value'] = result_df['Stochastic Oscillator']
    result_df['Stochastic D Value'] = result_df['Stochastic Signal']
    result_df['Stochastic K Minus D'] = (
        result_df['Stochastic Oscillator'] - result_df['Stochastic Signal']
    )

    result_df['Stochastic Oscillator Overbought'] = (
        (result_df['Stochastic Oscillator'] >= 80).astype(float)
    )
    result_df['Stochastic Oscillator Oversold'] = (
        (result_df['Stochastic Oscillator'] <= 20).astype(float)
    )

    result_df.drop(columns=['Stochastic Oscillator', 'Stochastic Signal'], inplace=True)

    return result_df.set_index('Date')
