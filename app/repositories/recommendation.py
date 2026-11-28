import pandas as pd
from typing import Tuple

from analyticsHub.main import get_daily_recommendations


class RecommendationRepository:
    """
    Acts as a repository to fetch data from the analyticsHub logic.
    """

    def get_daily_recommendations(
        self: "RecommendationRepository",
        rolling_window: str,
        market_date: str,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Read scored recommendations for the requested market date.

        Args:
            self (RecommendationRepository): The instance handling the operation.
            rolling_window (str): Score window identifier, such as 10dd.
            market_date (str): Requested score date in YYYY-MM-DD format.

        Returns:
            Tuple[pd.DataFrame, str]: The ticker-indexed recommendation rows and their score
                date.
        """
        return get_daily_recommendations(rolling_window, market_date)
