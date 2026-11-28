"""Read technical CSVs and metadata, without selecting features or sessions."""

import io
import csv
import json
import hashlib
import logging
import pandas as pd
from contextlib import contextmanager
from collections.abc import Iterator, Sequence

from utils import paths
from app.repositories.helper import (
    _metadata_path,
    _reject_json_constant,
    _revision,
    _unique_json_object,
)
from app.errors.technical import (
    FeatureFilterUnavailable,
    InvalidModelMetadata,
    InvalidTechnicalData,
    TechnicalDataMissing,
)

logger = logging.getLogger(__name__)


class TechnicalRepository:
    def get_technical_indicators(
        self: "TechnicalRepository", ticker: str
    ) -> pd.DataFrame:
        """
        Read a technical CSV and verify its headers and row widths.

        Args:
            self (TechnicalRepository): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.

        Returns:
            pd.DataFrame: The parsed CSV with pandas-inferred column types.
        """
        path = paths.get_technical_path(ticker)
        try:
            content = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise TechnicalDataMissing() from exc
        except (OSError, UnicodeError) as exc:
            raise InvalidTechnicalData() from exc
        try:
            # pandas mangles duplicate headers and can tolerate short rows.
            # Validate the actual CSV before letting pandas infer numeric types.
            rows = csv.reader(io.StringIO(content), strict=True)
            headers = next(rows)
            if (
                not headers
                or len(headers) != len(set(headers))
                or "Date" not in headers
                or any(not name or name != name.strip() for name in headers)
            ):
                raise ValueError("Invalid technical headers")
            row_count = 0
            for row in rows:
                if len(row) != len(headers):
                    raise ValueError("Malformed technical row")
                row_count += 1
            if not row_count:
                raise ValueError("Empty technical CSV")
            return pd.read_csv(io.StringIO(content), float_precision="round_trip")
        except (StopIteration, ValueError, csv.Error, pd.errors.ParserError) as exc:
            logger.warning("invalid_technical_data ticker=%s path=%s", ticker, path)
            raise InvalidTechnicalData() from exc

    @contextmanager
    def metadata_snapshot(
        self: "TechnicalRepository", ticker: str, sources: Sequence[tuple[str, str]]
    ) -> Iterator[None]:
        """
        Reject a bundle changed while reading; no persistent metadata cache.

        Publishers must quiesce serving for multi-file refreshes. File stats
        cannot identify a partially published bundle that predates the request.

        Args:
            self (TechnicalRepository): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.
            sources (Sequence[tuple[str, str]]): Ordered model label and window pairs required
                for the read.

        Returns:
            Iterator[None]: An iterator used by the context manager to yield control while the
                bundle is read.
        """
        source_paths = [
            _metadata_path(ticker, label, window) for label, window in sources
        ]
        before = [_revision(path) for path in source_paths]
        yield
        if before != [_revision(path) for path in source_paths]:
            raise FeatureFilterUnavailable()

    def get_model_metadata(
        self: "TechnicalRepository", ticker: str, label_type: str, window: str
    ) -> object:
        """
        Read a metadata artifact and parse it as strict JSON.

        Args:
            self (TechnicalRepository): The instance handling the operation.
            ticker (str): IDX ticker symbol as four ASCII letters.
            label_type (str): Model label such as median_loss or median_gain.
            window (str): Training window identifier, such as 5dd.

        Returns:
            object: The decoded JSON value, or None for JSON null.
        """
        path = _metadata_path(ticker, label_type, window)
        try:
            payload = path.read_bytes()
        except FileNotFoundError as exc:
            raise FeatureFilterUnavailable() from exc
        except OSError as exc:
            raise InvalidModelMetadata() from exc
        logger.info(
            "technical_metadata ticker=%s source=%s sha256=%s revision=%s",
            ticker,
            path,
            hashlib.sha256(payload).hexdigest(),
            _revision(path),
        )
        try:
            return json.loads(
                payload,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_json_object,
            )
        except (ValueError, UnicodeError) as exc:
            raise InvalidModelMetadata() from exc
