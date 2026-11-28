import numpy as np
import pandas as pd

from prepareTechnicalIndicators.helper import (
    _calculate_foreign_flow_features,
    _calculate_non_regular_features,
)


FLOW_PUBLICATION_LAG = 1


def calculate_additional_technical_indicators(
    data: pd.DataFrame,
    publication_lag: int = FLOW_PUBLICATION_LAG,
) -> pd.DataFrame:
    """
    Generate stable foreign-flow and non-regular-market features.

    The complete result is shifted by the configured publication lag so a row never uses
    transaction data that was unavailable at prediction time.

    Args:
        data (pd.DataFrame): Date-indexed OHLCV, foreign-flow, and non-regular
            observations in ascending date order.
        publication_lag (int): Number of rows to shift features. Defaults to one trading
            observation.

    Returns:
        pd.DataFrame: The calculated feature columns indexed by trading date.
    """
    foreign_flow = _calculate_foreign_flow_features(data)
    non_regular = _calculate_non_regular_features(data)
    result = foreign_flow.join(non_regular, how='left')
    result = result.replace([np.inf, -np.inf], np.nan)
    return result.shift(publication_lag)
