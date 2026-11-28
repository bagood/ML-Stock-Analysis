import pandas as pd
from datetime import datetime

from utils import paths
from fetchForeignFlowAndNonRegularData.helper import (
    _initialize_driver,
    _release_driver,
    _select_year_month_on_web,
    _select_and_download_specific_date_on_web,
    _clean_downloaded_data,
)


def fetch_foreign_flow_and_non_regular_ticker_data(
    active_market_dates: list[str],
    with_docker: bool,
) -> list[tuple[str, bool, str]]:
    """
    Download and clean IDX foreign flow and non-regular trading data by date.

    Args:
        active_market_dates (list[str]): Market dates in YYYY-MM-DD format.
        with_docker (bool): Whether to use the Docker browser defaults.

    Returns:
        list[tuple[str, bool, str]]: The date, processing status, and status
            message for each requested date.
    """
    results = []

    driver = _initialize_driver(with_docker)

    try:
        for active_market_date in active_market_dates:
            try:
                market_date = datetime.strptime(active_market_date, "%Y-%m-%d")
                _select_year_month_on_web(driver, market_date.year, market_date.month)

                process_data_bool = _select_and_download_specific_date_on_web(driver, active_market_date)

                if process_data_bool:
                    _clean_downloaded_data(active_market_date)

                results.append(
                    (active_market_date, True, f"Succesfully fetch data on {active_market_date}.")
                )

            except Exception as e:
                results.append((active_market_date, False, f"No data found on {active_market_date}: {e}"))
    finally:
        _release_driver(driver)

    return results


def process_foreign_flow_and_non_regular_ticker_data(
    args_tuple: tuple[str, pd.DataFrame],
) -> None:
    """
    Prepare and save the chronological foreign flow and non-regular data for one ticker.

    Args:
        args_tuple (tuple[str, pd.DataFrame]): Stock ticker and the combined
            IDX data containing that ticker's rows.

    Returns:
        None: Writes the ticker's cleaned data to its output CSV.
    """
    ticker, combined_df = args_tuple

    ticker_df = (
        combined_df.loc[combined_df["Stock Code"] == ticker]
        .sort_values("Last Trading Date", ascending=True)
        .rename(columns={"Last Trading Date": "Date"})
        .drop(columns=["Stock Code"])
        .drop_duplicates("Date")
        .reset_index(drop=True)
    )

    save_path = paths.get_foreign_flow_non_regular_path(ticker)
    ticker_df.to_csv(save_path, index=False)
