import logging
from fastapi import HTTPException
from typing import Callable, TypeVar

from app.errors.technical import TechnicalError
from app.schemas.technical import ForecastType, TechnicalAvailability, TechnicalResponse

logger = logging.getLogger(__name__)
TechnicalResult = TypeVar("TechnicalResult", TechnicalResponse, TechnicalAvailability)


def _call_technical(
    method: Callable[[str, ForecastType], TechnicalResult],
    ticker: str,
    forecast_type: ForecastType,
) -> TechnicalResult:
    """
    (Internal Helper) Call a technical service method and translate failures into HTTP errors.

    Args:
        method (Callable[[str, ForecastType], TechnicalResult]): Technical retrieval or
            readiness method.
        ticker (str): IDX ticker symbol as four ASCII letters.
        forecast_type (ForecastType): Forecast horizon, either 5dd or 10dd.

    Returns:
        TechnicalResult: The result of the supplied service method.
    """
    try:
        return method(ticker, forecast_type)
    except TechnicalError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "code": exc.code,
                "message": exc.message,
                "ticker": ticker,
                "forecast_type": forecast_type,
            },
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unexpected technical API failure ticker=%s forecast_type=%s",
            ticker,
            forecast_type,
        )
        raise HTTPException(
            status_code=500,
            detail={
                "code": "internal_error",
                "message": "Technical indicators could not be loaded.",
                "ticker": ticker,
                "forecast_type": forecast_type,
            },
        ) from exc
