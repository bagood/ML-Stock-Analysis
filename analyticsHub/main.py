import numpy as np
import pandas as pd
import case_conversion
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils import paths
from analyticsHub.helper import (
    _generate_score_data,
    _generate_close_data,
    _generate_buy_sell_percentage_data,
    _generate_recommendation_data,
)


@st.cache_data
def get_all_performances() -> pd.DataFrame:
    """
    Summarize model performance CSVs beneath each label-type directory.

    Discovery excludes root-level artifacts such as failures.csv.

    Args:
        None.

    Returns:
        pd.DataFrame: Model identifiers and their metric summaries.
    """
    model_version_mapping = {
        1: 'Specific Ticker Model',
        2: 'Specific Industry Model',
        3: 'IHSG Model',
        4: 'Ensemble of Specific Ticker, Specific Industry, and IHSG Model',
    }
    records = []
    for model_version, display_name in model_version_mapping.items():
        performance_dir = paths.get_model_performance_base_dir(model_version)
        if not performance_dir.is_dir():
            continue

        for performance_path in sorted(performance_dir.glob("*/*.csv")):
            performance = pd.read_csv(performance_path)
            if performance.empty:
                continue
            numeric_performance = performance.select_dtypes(include=[np.number])
            summary = (
                numeric_performance.describe()
                if not numeric_performance.empty
                else performance.describe(include="all")
            )
            label_type = case_conversion.separate_words(
                performance_path.parent.name
            ).title()
            window = performance_path.stem
            records.append(
                {
                    'model_version': display_name,
                    'label_type': label_type,
                    'window': window,
                    'performance_df': summary,
                    'model_identifier': ' - '.join(
                        (display_name, label_type, window)
                    ),
                }
            )

    return pd.DataFrame.from_records(
        records,
        columns=[
            'model_version',
            'label_type',
            'window',
            'performance_df',
            'model_identifier',
        ],
    )


@st.cache_data
def get_daily_recommendations(
    rolling_window: str,
    market_date: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Build daily recommendations from scores, closing prices, and simulation data.

    Args:
        rolling_window (str): Score window name, such as '20dd'.
        market_date (str | None): Date as stored in the score CSVs, typically
            YYYY-MM-DD. Defaults to None, which selects the latest available date.

    Returns:
        tuple[pd.DataFrame, str]: Ticker-indexed scores and target prices
            sorted by descending score, and the forecast date.
    """
    score_df, score_date = _generate_score_data(rolling_window, market_date)
    all_close_df = _generate_close_data(as_of_date=score_date)
    buy_percentage, sell_percentage = _generate_buy_sell_percentage_data(rolling_window)
    recommendation_df = _generate_recommendation_data(
        score_df,
        all_close_df,
        buy_percentage,
        sell_percentage,
        rolling_window,
    )

    score_column = f'Score {rolling_window}'
    selected_columns = ['Ticker', score_column, 'Target Buy Price', 'Target Sell Price']
    selected_recommendation_df = (
        recommendation_df.loc[:, selected_columns]
        .set_index('Ticker')
        .sort_values(score_column, ascending=False)
    )

    return selected_recommendation_df, score_date


@st.cache_data
def visualize_performance_metric_distribution_for_each_forecast_threshold(
    trading_simulation_df: pd.DataFrame,
    rolling_window: str,
    performance_metric: str,
) -> go.Figure:
    """
    Plot the distribution of a trading metric within each score interval.

    Args:
        trading_simulation_df (pd.DataFrame): Simulation rows with scores and metrics.
        rolling_window (str): Window name used in the score column, such as '20dd'.
        performance_metric (str): Metric column to plot, such as 'Profit'.

    Returns:
        go.Figure: Box plots grouped by forecast score interval.
    """
    boxplot_df = pd.DataFrame()
    all_score_thresholds = [0.0, 0.2, 0.4, 0.6, 0.8, 1]

    threshold_pairs = list(
        zip(all_score_thresholds[:-1], all_score_thresholds[1:])
    )
    for index, (lower_score_thres, upper_score_thres) in enumerate(threshold_pairs):
        upper_bound = (
            trading_simulation_df[f'Score {rolling_window}'] <= upper_score_thres
            if index == len(threshold_pairs) - 1
            else trading_simulation_df[f'Score {rolling_window}'] < upper_score_thres
        )
        thres_bool = (
            trading_simulation_df[f'Score {rolling_window}'] >= lower_score_thres
        ) & upper_bound

        temp_boxplot_df = trading_simulation_df.loc[thres_bool, [performance_metric]]
        temp_boxplot_df['Score Threshold'] = (
            f'{lower_score_thres} <= x < {upper_score_thres}'
        )

        boxplot_df = pd.concat((boxplot_df, temp_boxplot_df))

    fig = px.box(
        boxplot_df,
        y="Score Threshold",
        x=performance_metric,
        title=f"{performance_metric}'s Distribution for Each Score Threshold",
        points=False,
    )

    fig.update_layout(
        xaxis=dict(
            title="Percentage (%)",
            gridcolor='lightgrey',
        ),
        width=1000,
        height=500,
    )

    fig.add_vrect(
        x0=boxplot_df[performance_metric].min() - 0.1,
        x1=0,
        fillcolor="red",
        opacity=0.1,
        line_width=0,
    )
    fig.add_vrect(
        x0=0,
        x1=boxplot_df[performance_metric].max() + 0.1,
        fillcolor="green",
        opacity=0.1,
        line_width=0,
    )

    return fig


@st.cache_data
def visualize_impact_of_threshold_on_performance_metric(
    trading_simulation_df: pd.DataFrame,
    rolling_window: str,
    performance_metric: str,
) -> go.Figure:
    """
    Plot summary statistics for trades at or above each forecast score threshold.

    Args:
        trading_simulation_df (pd.DataFrame): Simulation rows with scores and metrics.
        rolling_window (str): Window name used in the score column, such as '20dd'.
        performance_metric (str): Metric column to plot, such as 'Profit'.

    Returns:
        go.Figure: Line chart of the mean, extrema, and quartiles by threshold.
    """
    forecast_threshold = np.arange(0, 1, 0.00075)

    score_column = f'Score {rolling_window}'
    performance_by_statistic: dict[str, list[float]] = {
        'Average': [],
        'Max': [],
        'Min': [],
        'Quantile 0.75': [],
        'Quantile 0.5': [],
        'Quantile 0.25': [],
    }
    for threshold in forecast_threshold:
        performance = trading_simulation_df.loc[
            trading_simulation_df[score_column] >= threshold,
            performance_metric,
        ]
        performance_by_statistic['Average'].append(performance.mean())
        performance_by_statistic['Max'].append(performance.max())
        performance_by_statistic['Min'].append(performance.min())
        performance_by_statistic['Quantile 0.75'].append(performance.quantile(0.75))
        performance_by_statistic['Quantile 0.5'].append(performance.quantile(0.5))
        performance_by_statistic['Quantile 0.25'].append(performance.quantile(0.25))

    fig = go.Figure()

    fig.update_layout(
        title=f"{performance_metric}'s Statistic on Different Score Threshold",
        xaxis=dict(
            title="Score Threshold",
            gridcolor='lightgrey',
        ),
        yaxis=dict(
            title="Percentage (%)",
            zerolinecolor='black',
        ),
        width=1500,
        height=700,
        template="plotly_white",
    )

    for statistic, values in performance_by_statistic.items():
        fig.add_trace(
            go.Scatter(
                x=forecast_threshold,
                y=values,
                name=f'{statistic} {performance_metric}',
                mode='lines',
            )
        )

    fig.add_hrect(
        y0=performance_by_statistic['Min'][0] - 10,
        y1=0,
        fillcolor="red",
        opacity=0.1,
        line_width=0,
    )
    fig.add_hrect(
        y0=0,
        y1=performance_by_statistic['Max'][0] + 10,
        fillcolor="green",
        opacity=0.1,
        line_width=0,
    )

    return fig
