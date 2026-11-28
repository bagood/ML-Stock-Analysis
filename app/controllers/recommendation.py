import traceback
from fastapi import HTTPException

from app.services.recommendation import RecommendationService
from app.schemas.recommendation import DailyRecommendationResponse


class RecommendationController:
    """
    Handles HTTP layer for recommendations.
    """

    def __init__(
        self: "RecommendationController", service: RecommendationService
    ) -> None:
        """
        Store the service used to process recommendation requests.

        Args:
            self (RecommendationController): The instance handling the operation.
            service (RecommendationService): Service that builds daily recommendations.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self.service = service

    def get_daily_recommendations(
        self: "RecommendationController", rolling_window: str
    ) -> DailyRecommendationResponse:
        """
        Fetch daily recommendations and translate failures into HTTP 500 responses.

        Args:
            self (RecommendationController): The instance handling the operation.
            rolling_window (str): Score window identifier, such as 10dd.

        Returns:
            DailyRecommendationResponse: The score date, rolling window, and ranked
                recommendations.
        """
        try:
            return self.service.get_daily_recommendations(rolling_window)
        except Exception:
            trace = traceback.format_exc()
            print(trace)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to fetch daily recommendations. Traceback: {trace}",
            )
