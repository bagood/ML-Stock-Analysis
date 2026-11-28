from app.repositories.recommendation import RecommendationRepository
from app.services.helper import _clean_float, _get_latest_market_date
from app.schemas.recommendation import DailyRecommendationResponse, RecommendationItem


class RecommendationService:
    """
    Handles business logic and data transformations.
    """

    def __init__(
        self: "RecommendationService", repository: RecommendationRepository
    ) -> None:
        """
        Store the repository used to fetch scored recommendations.

        Args:
            self (RecommendationService): The instance handling the operation.
            repository (RecommendationRepository): Recommendation data source.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self.repository = repository

    def get_daily_recommendations(
        self: "RecommendationService", rolling_window: str
    ) -> DailyRecommendationResponse:
        """
        Fetch the expected market date and normalize the recommendation rows for the API.

        Args:
            self (RecommendationService): The instance handling the operation.
            rolling_window (str): Score window identifier, such as 10dd.

        Returns:
            DailyRecommendationResponse: The score date, rolling window, and ranked
                recommendations.
        """
        selected_date = _get_latest_market_date()
        df, score_date = self.repository.get_daily_recommendations(
            rolling_window,
            selected_date,
        )

        if str(score_date) != selected_date:
            raise ValueError(
                f"Expected recommendations for {selected_date}, got {score_date}"
            )

        df = df.reset_index()
        records = df.to_dict("records")

        score_col = f"Score {rolling_window}"
        recommendations = []

        for row in records:
            recommendations.append(
                RecommendationItem(
                    ticker=str(row.get("Ticker", "")),
                    score=_clean_float(row.get(score_col, 0.0)),
                    target_buy_price=_clean_float(row.get("Target Buy Price", 0.0)),
                    target_sell_price=_clean_float(row.get("Target Sell Price", 0.0)),
                )
            )

        return DailyRecommendationResponse(
            score_date=str(score_date),
            rolling_window=rolling_window,
            recommendations=recommendations,
        )
