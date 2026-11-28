from app.controllers.helper import _call_technical
from app.services.technical import TechnicalService
from app.schemas.technical import ForecastType, TechnicalAvailability, TechnicalResponse


class TechnicalController:
    def __init__(self: "TechnicalController", service: TechnicalService) -> None:
        """
        Store the service used to process technical data requests.

        Args:
            self (TechnicalController): The instance handling the operation.
            service (TechnicalService): Service that retrieves and checks technical data.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self.service = service

    def get_technical_indicators(
        self: "TechnicalController", ticker: str, forecast_type: ForecastType
    ) -> TechnicalResponse:
        """
        Fetch historical technical data and map service errors to HTTP errors.

        Args:
            self (TechnicalController): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.
            forecast_type (ForecastType): Forecast horizon, either 5dd or 10dd.

        Returns:
            TechnicalResponse: The validated three-session OHLCV and indicator response.
        """
        return _call_technical(
            self.service.get_technical_indicators, ticker, forecast_type
        )

    def check_availability(
        self: "TechnicalController", ticker: str, forecast_type: ForecastType
    ) -> TechnicalAvailability:
        """
        Check technical data readiness and map unexpected failures to HTTP errors.

        Args:
            self (TechnicalController): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.
            forecast_type (ForecastType): Forecast horizon, either 5dd or 10dd.

        Returns:
            TechnicalAvailability: Readiness details or the reason the data is unavailable.
        """
        return _call_technical(self.service.check_availability, ticker, forecast_type)
