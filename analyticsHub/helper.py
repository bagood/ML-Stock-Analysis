import numpy as np
import pandas as pd
from numbers import Real

from utils import paths


def _window_sort_key(window: str) -> tuple[int, str]:
    """
    (Internal Helper) Sort numeric score windows before other window names.

    Args:
        window (str): Window name, typically a day count such as '20dd'.

    Returns:
        tuple[int, str]: Numeric sort key and the original name for ties.
    """
    numeric_part = window.removesuffix('dd')
    return (
        int(numeric_part) if numeric_part.isdigit() else np.iinfo(np.int32).max,
        window,
    )


def _get_available_score_windows(
    require_simulation: bool = False,
    require_split: bool = False,
) -> list[str]:
    """
    (Internal Helper) Discover score windows with the required artifacts.

    Args:
        require_simulation (bool): Require a simulation file. Defaults to False.
        require_split (bool): Require a split dates file. Defaults to False.

    Returns:
        list[str]: Sorted window names with score CSVs and any required files.
    """
    score_dir = paths.get_score_dir()
    if not score_dir.is_dir():
        return []

    windows = []
    for window_dir in score_dir.iterdir():
        window = window_dir.name
        if not window_dir.is_dir() or not window.endswith('dd'):
            continue
        if not any(window_dir.glob('*.csv')):
            continue
        if require_simulation and not paths.get_trading_simulation_path(window).is_file():
            continue
        if require_split and not paths.get_split_dates_path(window).is_file():
            continue
        windows.append(window)
    return sorted(windows, key=_window_sort_key)


def _get_chosen_performance_df(
    all_df: pd.DataFrame,
    chosen_model_versions: list[str],
    chosen_model_label_types: list[str],
    chosed_model_windows: list[str],
) -> tuple[list[str], list[pd.DataFrame]]:
    """
    (Internal Helper) Select model performance summaries matching the filters.

    Args:
        all_df (pd.DataFrame): Model performance overview with one row per model.
        chosen_model_versions (list[str]): Selected model version names.
        chosen_model_label_types (list[str]): Selected label types.
        chosed_model_windows (list[str]): Selected score window names.

    Returns:
        tuple[list[str], list[pd.DataFrame]]: Matching model identifiers and
            their performance summaries in the same order.
    """
    filter_bool = np.all(
        (
            all_df['model_version'].isin(chosen_model_versions),
            all_df['label_type'].isin(chosen_model_label_types),
            all_df['window'].isin(chosed_model_windows),
        ),
        axis=0,
    )

    selected_model_identifier = all_df.loc[filter_bool, 'model_identifier'].values.tolist()
    selected_performance_df = all_df.loc[filter_bool, 'performance_df'].values.tolist()

    return selected_model_identifier, selected_performance_df


def _apply_bin_scores(val: Real | None) -> int | float:
    """
    (Internal Helper) Assign a score to the first bin whose upper bound includes it.

    Args:
        val (Real | None): Numeric score or missing value.

    Returns:
        int | float: Zero-based bin index, or NaN for a missing score.
    """
    if pd.isna(val):
        return np.nan

    bin_scores = [0.2, 0.4, 0.6, 0.8, 1]
    for i, upper in enumerate(bin_scores):
        if val <= upper:
            return i
    return len(bin_scores)


def _generate_score_data(
    rolling_window: str,
    market_date: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    (Internal Helper) Load and bin ticker scores for a recommendation date.

    Args:
        rolling_window (str): Score window name, such as '20dd'.
        market_date (str | None): Date as stored in the score CSVs, typically
            YYYY-MM-DD. Defaults to None, which selects the latest available date.

    Returns:
        tuple[pd.DataFrame, str]: Ticker-indexed scores and bins, and the score date.
    """
    score_paths = sorted(paths.get_score_window_dir(rolling_window).glob('*.csv'))
    if not score_paths:
        raise FileNotFoundError(
            f"No score files found for the {rolling_window} window"
        )
    all_ticker = [file.stem for file in score_paths]

    score_df = pd.DataFrame()
    for ticker, file in zip(all_ticker, score_paths):
        temp_score_df = pd.read_csv(
            file,
            usecols=['Date', f'Score {rolling_window}'],
        )
        temp_score_df['Date'] = temp_score_df['Date'].astype(str)
        if market_date is not None:
            temp_score_df = temp_score_df.loc[
                temp_score_df['Date'] == market_date
            ]
        else:
            temp_score_df = temp_score_df.tail(1)
        if temp_score_df.empty:
            continue
        temp_score_df = temp_score_df.tail(1).copy()
        temp_score_df['Ticker'] = ticker
        score_df = pd.concat((score_df, temp_score_df), ignore_index=True)

    if score_df.empty:
        requested_date = market_date or "the latest available date"
        raise ValueError(
            f"No score data found for {requested_date} in the {rolling_window} window"
        )

    score_date = market_date or score_df['Date'].max()
    score_df = score_df[score_df['Date'] == score_date]
    score_df.set_index('Ticker', inplace=True)
    score_df.drop(columns=['Date'], inplace=True)

    score_df[f'Score {rolling_window} Bin'] = score_df[
        f'Score {rolling_window}'
    ].apply(_apply_bin_scores)

    return score_df, score_date


def _generate_close_data(as_of_date: str | None = None) -> pd.DataFrame:
    """
    (Internal Helper) Load close prices from the ticker label files.

    Args:
        as_of_date (str | None): Date as stored in the label CSVs, typically
            YYYY-MM-DD. Defaults to None, which uses the last row per ticker.

    Returns:
        pd.DataFrame: Ticker symbols and their closing prices.
    """
    label_paths = sorted(paths.get_label_dir().glob('*.csv'))
    if not label_paths:
        raise FileNotFoundError("No label files found for recommendation prices")
    all_tickers = [file.stem for file in label_paths]

    all_close_df = pd.DataFrame()
    for ticker, file in zip(all_tickers, label_paths):
        close_df = pd.read_csv(file, usecols=['Date', 'Close'])
        if as_of_date is not None:
            close_df = close_df[
                close_df['Date'].astype(str) == str(as_of_date)
            ]
        close_df = close_df.tail(1)
        if close_df.empty:
            continue
        close_df['Ticker'] = ticker
        all_close_df = pd.concat((all_close_df, close_df), ignore_index=True)

    if all_close_df.empty:
        raise ValueError(
            f"No close prices are available for {as_of_date}"
        )

    all_close_df.drop(columns=['Date'], inplace=True)
    all_close_df.reset_index(drop=True, inplace=True)

    return all_close_df


def _generate_buy_sell_percentage_data(
    rolling_window: str,
) -> tuple[dict[int | float, float], dict[int | float, float]]:
    """
    (Internal Helper) Calculate loss and profit quantiles for each score bin.

    Args:
        rolling_window (str): Simulation score window name, such as '20dd'.

    Returns:
        tuple[dict[int | float, float], dict[int | float, float]]: Buy and sell
            percentages by score bin, using the 25th loss and 50th profit percentiles.
    """
    simulation_df = pd.read_csv(paths.get_trading_simulation_path(rolling_window))
    score_bin_column = f'Score {rolling_window} Bin'
    simulation_df[score_bin_column] = simulation_df[
        f'Score {rolling_window}'
    ].apply(_apply_bin_scores)

    grouped_simulation = simulation_df.groupby(score_bin_column)
    buy_percentage = grouped_simulation['Loss'].quantile(0.25).to_dict()
    sell_percentage = grouped_simulation['Profit'].quantile(0.50).to_dict()

    return buy_percentage, sell_percentage


def _nearest_bin_value(
    mapping: dict[int | float, float],
    score_bin: int | float,
) -> float:
    """
    (Internal Helper) Look up a percentage using the nearest available score bin.

    Args:
        mapping (dict[int | float, float]): Percentages keyed by score bin.
        score_bin (int | float): Requested bin index or NaN.

    Returns:
        float: The percentage for the closest bin, or NaN if the bin is
            missing or the mapping is empty.
    """
    if pd.isna(score_bin) or not mapping:
        return np.nan
    if score_bin in mapping:
        return mapping[score_bin]

    nearest_bin = min(mapping, key=lambda candidate: abs(candidate - score_bin))
    return mapping[nearest_bin]


def _generate_recommendation_data(
    score_df: pd.DataFrame,
    all_close_df: pd.DataFrame,
    buy_percentage: dict[int | float, float],
    sell_percentage: dict[int | float, float],
    rolling_window: str,
) -> pd.DataFrame:
    """
    (Internal Helper) Combine ticker scores and closing prices into target prices.

    Args:
        score_df (pd.DataFrame): Ticker-indexed scores and score bins.
        all_close_df (pd.DataFrame): Ticker symbols and closing prices.
        buy_percentage (dict[int | float, float]): Buy percentages by score bin.
        sell_percentage (dict[int | float, float]): Sell percentages by score bin.
        rolling_window (str): Score window name, such as '20dd'.

    Returns:
        pd.DataFrame: Matching tickers with scores, prices, percentages, and
            rounded buy and sell targets.
    """
    recommendation_df = pd.merge(
        score_df,
        all_close_df,
        on='Ticker',
        how='inner',
    )

    recommendation_df['Buy Percentage'] = recommendation_df[
        f'Score {rolling_window} Bin'
    ].apply(lambda value: _nearest_bin_value(buy_percentage, value))
    recommendation_df['Sell Percentage'] = recommendation_df[
        f'Score {rolling_window} Bin'
    ].apply(lambda value: _nearest_bin_value(sell_percentage, value))

    recommendation_df['Target Buy Price'] = recommendation_df.apply(
        lambda row: np.floor(
            row['Close'] * (100 - np.abs(row['Buy Percentage'])) / 100
        ),
        axis=1,
    )
    recommendation_df['Target Sell Price'] = recommendation_df.apply(
        lambda row: np.ceil(
            row['Close'] * (100 + np.abs(row['Sell Percentage'])) / 100
        ),
        axis=1,
    )

    return recommendation_df
