from fastapi import APIRouter, Depends

from app.services.recommendation import RecommendationService
from app.schemas.recommendation import DailyRecommendationResponse
from app.controllers.recommendation import RecommendationController
from app.repositories.recommendation import RecommendationRepository

router = APIRouter(prefix="/analytics", tags=["analytics"])


def get_recommendation_repository() -> RecommendationRepository:
    """
    Provide the recommendation repository for FastAPI dependency injection.

    Args:
        None.

    Returns:
        RecommendationRepository: A new repository instance.
    """
    return RecommendationRepository()


def get_recommendation_service(
    repo: RecommendationRepository = Depends(get_recommendation_repository),
) -> RecommendationService:
    """
    Build the recommendation service using the injected repository.

    Args:
        repo (RecommendationRepository): Repository supplied by the default FastAPI dependency.

    Returns:
        RecommendationService: A service instance for the request.
    """
    return RecommendationService(repo)


def get_recommendation_controller(
    service: RecommendationService = Depends(get_recommendation_service),
) -> RecommendationController:
    """
    Build the recommendation controller using the injected service.

    Args:
        service (RecommendationService): Service supplied by the default FastAPI dependency.

    Returns:
        RecommendationController: A controller instance for the request.
    """
    return RecommendationController(service)


@router.get("/daily_recommendations", response_model=DailyRecommendationResponse)
def get_daily_recommendations(
    rolling_window: str = "10dd",
    controller: RecommendationController = Depends(get_recommendation_controller),
) -> DailyRecommendationResponse:
    """
    Get the daily recommendations for a given rolling window (e.g., '10dd').

    \f

    Args:
        rolling_window (str): Score window identifier, such as 10dd. Defaults to 10dd.
        controller (RecommendationController): Controller supplied by the default FastAPI
            dependency.

    Returns:
        DailyRecommendationResponse: The score date, rolling window, and ranked recommendations.
    """
    return controller.get_daily_recommendations(rolling_window)
