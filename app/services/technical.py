"""Historical OHLCV and selected model features over one three-session window."""

import logging
from typing import Callable
from datetime import datetime

from app.schemas.helper import _metadata_sources
from app.repositories.technical import TechnicalRepository
from app.schemas.technical import (
    ForecastType,
    TechnicalAvailability,
    TechnicalResponse,
)
from app.errors.technical import (
    InsufficientSessions,
    NoEligibleIndicators,
    NoEligibleSessions,
    OHLCVDataMissing,
    TechnicalError,
)
from app.services.helper import (
    MARKET_TIMEZONE,
    OHLCV_HEADERS,
    _json_number,
    _market_clock,
    _ohlcv,
    _selected_features,
    _validate_technical,
    _validate_ticker,
)

# These names are also used by the technical API audit script.
market_clock = _market_clock

logger = logging.getLogger(__name__)
# Persisted CSVs contain no unit or adjustment provenance. Yahoo .JK source
# alone is not evidence for the units/basis of every existing artifact.
OHLCV_METADATA = {
    "source": "technical_csv",
    "price_currency": "unknown",
    "volume_unit": "unknown",
    "price_adjustment": "unknown",
}


class TechnicalService:
    def __init__(
        self: "TechnicalService",
        repository: TechnicalRepository,
        clock: Callable[[], datetime] = _market_clock,
    ) -> None:
        """
        Store the technical repository and clock used to select historical sessions.

        Args:
            self (TechnicalService): The instance handling the operation.
            repository (TechnicalRepository): Source of indicator CSVs and model metadata.
            clock (Callable[[], datetime]): Callable returning a timezone-aware datetime.
                Defaults to the current time in Asia/Jakarta.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self.repository = repository
        self.clock = clock

    # Keep the existing helper access used by the audit script and tests.
    _json_number = staticmethod(_json_number)
    _ohlcv = staticmethod(_ohlcv)
    _validate_technical = staticmethod(_validate_technical)

    def get_technical_indicators(
        self: "TechnicalService", ticker: str, forecast_type: ForecastType
    ) -> TechnicalResponse:
        """
        Select three historical sessions and filter indicators against model metadata.

        Args:
            self (TechnicalService): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.
            forecast_type (ForecastType): Forecast horizon, either 5dd or 10dd.

        Returns:
            TechnicalResponse: The validated three-session OHLCV and indicator response.
        """
        ticker = _validate_ticker(ticker)
        sources = _metadata_sources(forecast_type)
        now = self.clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Technical service clock must be timezone-aware")

        request_date = now.astimezone(MARKET_TIMEZONE).date()

        try:
            validated = _validate_technical(
                self.repository.get_technical_indicators(ticker)
            )
            if not set(OHLCV_HEADERS).issubset(validated.columns):
                raise OHLCVDataMissing()

            eligible = validated.loc[validated["Date"] < request_date]
            if eligible.empty:
                raise NoEligibleSessions()
            if len(eligible) < 3:
                raise InsufficientSessions()
            window = eligible.tail(3)
            ohlcv = _ohlcv(window)

            selected = set()
            with self.repository.metadata_snapshot(ticker, sources):
                for label, source_window in sources:
                    source_features = _selected_features(
                        self.repository.get_model_metadata(ticker, label, source_window)
                    )
                    logger.debug(
                        "technical_selection ticker=%s label=%s window=%s selected=%s",
                        ticker,
                        label,
                        source_window,
                        sorted(source_features),
                    )
                    selected.update(source_features)

            csv_columns = [name for name in validated.columns if name != "Date"]
            included = [name for name in csv_columns if name in selected]
            if not included:
                raise NoEligibleIndicators()
            indicators = {
                name: [_json_number(value) for value in window[name].tolist()]
                for name in included
            }
            dates = [value.isoformat() for value in window["Date"]]
            null_counts = [
                sum(series[index] is None for series in indicators.values())
                for index in range(3)
            ]
            unavailable = sorted(selected - set(csv_columns))
            excluded = [name for name in csv_columns if name not in selected]

            response = TechnicalResponse.model_validate(
                {
                    "ticker": ticker,
                    "forecast_type": forecast_type,
                    "dates": dates,
                    "data_as_of": dates[-1],
                    "ohlcv": ohlcv,
                    "ohlcv_metadata": OHLCV_METADATA,
                    "quality": {
                        "request_date": request_date.isoformat(),
                        "data_age_calendar_days": (
                            request_date - window["Date"].iloc[-1]
                        ).days,
                        "null_counts_by_session": null_counts,
                        "ohlcv_null_counts_by_session": [
                            sum(
                                values[index] is None
                                for values in ohlcv.model_dump().values()
                            )
                            for index in range(3)
                        ],
                    },
                    "feature_filter": {
                        "sources": [
                            {
                                "label_type": (
                                    "medianLoss"
                                    if label == "median_loss"
                                    else "medianGain"
                                ),
                                "window": source_window,
                            }
                            for label, source_window in sources
                        ],
                        "selected_union_count": len(selected),
                        "included_count": len(included),
                        "selected_unavailable_count": len(unavailable),
                        "excluded_not_selected_count": len(excluded),
                    },
                    "indicators": indicators,
                },
                context={"selected_features": selected, "csv_columns": csv_columns},
            )
            logger.info(
                "technical_result ticker=%s forecast_type=%s dates=%s union=%s included=%s "
                "unavailable=%s excluded=%s null_counts=%s ohlcv_null_counts=%s age_days=%s outcome=ready",
                ticker,
                forecast_type,
                dates,
                len(selected),
                len(included),
                len(unavailable),
                len(excluded),
                null_counts,
                response.quality.ohlcv_null_counts_by_session,
                response.quality.data_age_calendar_days,
            )
            return response
        except TechnicalError as exc:
            logger.warning(
                "technical_result ticker=%s forecast_type=%s outcome=%s",
                ticker,
                forecast_type,
                exc.code,
            )
            raise

    def check_availability(
        self: "TechnicalService", ticker: str, forecast_type: ForecastType
    ) -> TechnicalAvailability:
        """
        Run retrieval checks and report whether the technical data can be served.

        Args:
            self (TechnicalService): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.
            forecast_type (ForecastType): Forecast horizon, either 5dd or 10dd.

        Returns:
            TechnicalAvailability: Readiness details or the reason the data is unavailable.
        """
        ticker = _validate_ticker(ticker)
        try:
            response = self.get_technical_indicators(ticker, forecast_type)
        except TechnicalError as exc:
            return TechnicalAvailability(
                ticker=ticker,
                forecast_type=forecast_type,
                available=False,
                reason_code=exc.code,
                failure_status_code=exc.status_code,
            )
        return TechnicalAvailability(
            ticker=ticker,
            forecast_type=forecast_type,
            available=True,
            reason_code="ready",
            data_as_of=response.data_as_of,
            quality=response.quality,
        )
