import numpy as np
import pandas as pd

from utils import paths
from prepareTechnicalIndicators.all_technical_indicators import (
    generate_all_technical_indicators,
)


def process_single_ticker(args_tuple: tuple[str]) -> tuple[str, bool, str, int]:
    """
    Read one ticker’s input CSVs, generate technical indicators, and write the feature
    CSV.

    Args:
        args_tuple (tuple[str]): A one-element tuple containing the ticker symbol.

    Returns:
        tuple[str, bool, str, int]: The ticker, success flag, status message, and number
            of rows written.
    """
    (ticker,) = args_tuple

    try:
        ohlcv_path = paths.get_ohlcv_path(ticker)
        foreign_flow_non_regular_path = paths.get_foreign_flow_non_regular_path(ticker)
        technical_path = paths.get_technical_path(ticker)

        if not ohlcv_path.is_file():
            return (
                ticker,
                False,
                f"OHLCV data not found for {ticker}",
                0,
            )

        ohlcv_df = pd.read_csv(ohlcv_path)
        if ohlcv_df.empty:
            return (
                ticker,
                False,
                f"OHLCV data is empty for {ticker}",
                0,
            )

        if not foreign_flow_non_regular_path.is_file():
            return (
                ticker,
                False,
                f"Foreign flow and non-regular data not found for {ticker}",
                0,
            )

        foreign_flow_non_regular_df = pd.read_csv(foreign_flow_non_regular_path)
        if foreign_flow_non_regular_df.empty:
            return (
                ticker,
                False,
                f"Foreign flow and non-regular data is empty for {ticker}",
                0,
            )

        foreign_flow_non_regular_df = pd.merge(
            ohlcv_df,
            foreign_flow_non_regular_df,
            on='Date',
            how='inner',
        )

        close_variance = np.var(ohlcv_df["Close"].values)
        if close_variance < 1e-10:
            return (
                ticker,
                False,
                f"{ticker} - No price variation "
                f"(likely suspended/delisted, variance={close_variance:.2e})",
                0,
            )

        ohlcv_df["Date"] = pd.to_datetime(ohlcv_df["Date"]).dt.strftime("%Y-%m-%d")
        foreign_flow_non_regular_df["Date"] = pd.to_datetime(
            foreign_flow_non_regular_df["Date"],
        ).dt.strftime("%Y-%m-%d")

        technical_df = generate_all_technical_indicators(
            ohlcv_df,
            foreign_flow_non_regular_df,
        )
        technical_df.reset_index(inplace=True)
        technical_df["Date"] = pd.to_datetime(technical_df["Date"]).dt.strftime(
            "%Y-%m-%d",
        )

        technical_df.to_csv(technical_path, index=False)
        num_rows = len(technical_df)
        return (
            ticker,
            True,
            f"Generated {num_rows} rows of technical indicators for {ticker}",
            num_rows,
        )

    except Exception as e:
        return (
            ticker,
            False,
            f"Error processing {ticker}: {str(e)}",
            0,
        )
