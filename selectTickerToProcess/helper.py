import time
import random
import threading
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from curl_cffi import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

from selectTickerToProcess.config import SelectionConfig


FUNDAMENTAL_FIELDS = [
    "trailingPE",
    "forwardPE",
    "pegRatio",
    "priceToBook",
    "returnOnEquity",
    "returnOnAssets",
    "profitMargins",
    "operatingMargins",
    "debtToEquity",
    "currentRatio",
    "quickRatio",
    "freeCashflow",
    "operatingCashflow",
    "revenueGrowth",
    "earningsGrowth",
    "averageVolume",
    "volume",
    "marketCap",
    "regularMarketPrice",
]

FUNDAMENTAL_COLUMNS = [
    "trailingPE",
    "forwardPE",
    "pegRatio",
    "priceToBook",
    "returnOnEquity",
    "returnOnAssets",
    "profitMargins",
    "operatingMargins",
    "debtToEquity",
    "currentRatio",
    "quickRatio",
    "freeCashflow",
    "operatingCashflow",
    "revenueGrowth",
    "earningsGrowth",
    "marketCap",
]


TECHNICAL_FACTORS = {
    "technical_trend_score": {
        "distance_from_ma50": True,
        "distance_from_ma200": True,
        "ma200_slope_63": True,
    },
    "technical_momentum_score": {
        "momentum_6m_ex_1m": True,
        "momentum_12m_ex_1m": True,
    },
    "technical_persistence_score": {"trend_persistence_252": True},
    "technical_risk_score": {
        "downside_volatility_252": False,
        "max_drawdown_252": True,
    },
    "technical_volume_score": {"volume_confirmation_20_to_252": True},
}

_thread_state = threading.local()


def _load_fundamental_snapshot(path: Path) -> pd.DataFrame:
    """
    (Internal Helper) Load a CSV snapshot and keep the latest row for each ticker.

    Args:
        path (Path): CSV path with a Ticker column and optional fetched_at timestamps.

    Returns:
        pd.DataFrame: A snapshot with one row per ticker.
    """
    snapshot = pd.read_csv(path)
    if "Ticker" not in snapshot:
        raise ValueError(f"Fundamental snapshot {path} has no Ticker column")
    if "fetched_at" in snapshot:
        snapshot["_fetched_at"] = pd.to_datetime(
            snapshot["fetched_at"], errors="coerce", utc=True
        )
        snapshot = snapshot.sort_values("_fetched_at").drop_duplicates(
            "Ticker", keep="last"
        )
        snapshot = snapshot.drop(columns="_fetched_at")
    else:
        snapshot = snapshot.drop_duplicates("Ticker", keep="last")
    return snapshot


def _get_session() -> requests.Session:
    """
    (Internal Helper) Get the Yahoo Finance HTTP session for the current thread.

    Args:
        None.

    Returns:
        requests.Session: The thread-local session.
    """
    if not hasattr(_thread_state, "session"):
        _thread_state.session = requests.Session(impersonate="chrome123")
    return _thread_state.session


def _fetch_one_fundamental(ticker: str) -> dict[str, object]:
    """
    (Internal Helper) Fetch one ticker's fundamentals, retrying up to three attempts.

    Args:
        ticker (str): IDX ticker symbol, with or without the .JK suffix.

    Returns:
        dict[str, object]: Provider metrics and fetch status, with missing metrics on failure.
    """
    ticker_symbol = f"{ticker}.JK" if not ticker.endswith(".JK") else ticker
    error = ""
    for attempt in range(3):
        try:
            ticker_yf = yf.Ticker(ticker_symbol, session=_get_session())
            info = ticker_yf.info
            record = {"Ticker": ticker}
            record.update({field: info.get(field) for field in FUNDAMENTAL_FIELDS})
            available = sum(pd.notna(record[field]) for field in FUNDAMENTAL_FIELDS)
            if available == 0:
                raise ValueError("provider returned no fundamental fields")
            record.update(
                {
                    "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
                    "fetch_status": "success",
                    "fetch_error": "",
                }
            )
            return record
        except Exception as exc:
            error = str(exc)
            if attempt < 2:
                time.sleep((2**attempt) + random.uniform(0, 1))

    return {
        "Ticker": ticker,
        "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "fetch_status": "failed",
        "fetch_error": error,
        **{field: np.nan for field in FUNDAMENTAL_FIELDS},
    }


def _load_fundamental_history(cache_path: Path | None) -> pd.DataFrame:
    """
    (Internal Helper) Read the CSV history when a valid cache exists.

    Args:
        cache_path (Path | None): History CSV path, or None to skip reading.

    Returns:
        pd.DataFrame: Cached records, or an empty frame if the cache is unavailable or invalid.
    """
    if cache_path is None or not cache_path.is_file():
        return pd.DataFrame()
    try:
        history = pd.read_csv(cache_path)
        if "Ticker" not in history or "fetched_at" not in history:
            return pd.DataFrame()
        return history
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame()


def _latest_successful_fundamentals(history: pd.DataFrame) -> pd.DataFrame:
    """
    (Internal Helper) Keep the latest successful record for each ticker.

    Args:
        history (pd.DataFrame): Fetch records with ticker, timestamp, and optional status.

    Returns:
        pd.DataFrame: The latest successful records by ticker.
    """
    if history.empty:
        return history
    successful = history[
        history.get("fetch_status", pd.Series("success", index=history.index)).eq("success")
    ].copy()
    if successful.empty:
        return successful
    successful["_fetched_at"] = pd.to_datetime(
        successful["fetched_at"], errors="coerce", utc=True
    )
    return (
        successful.sort_values("_fetched_at")
        .drop_duplicates("Ticker", keep="last")
        .drop(columns="_fetched_at")
    )


def _fetch_fundamentals(
    tickers: list[str],
    cache_path: str | Path | None = None,
    ttl_days: int = 30,
    max_workers: int = 4,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    (Internal Helper) Fetch fundamentals and reuse recent successful records from the cache.

    Args:
        tickers (list[str]): IDX ticker symbols, with or without the .JK suffix.
        cache_path (str | Path | None): CSV cache path. Defaults to None.
        ttl_days (int): Cache freshness window in days. Defaults to 30.
        max_workers (int): Maximum concurrent fetches. Defaults to 4.
        force_refresh (bool): Fetch every requested ticker when True. Defaults to False.

    Returns:
        pd.DataFrame: Latest successful records with a flag for stale cached data.
    """
    requested = list(dict.fromkeys(tickers))
    cache = Path(cache_path) if cache_path is not None else None
    history = _load_fundamental_history(cache)
    latest = _latest_successful_fundamentals(history)
    latest_by_ticker = latest.set_index("Ticker") if not latest.empty else pd.DataFrame()

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=ttl_days)
    to_fetch = []
    for ticker in requested:
        if force_refresh or latest_by_ticker.empty or ticker not in latest_by_ticker.index:
            to_fetch.append(ticker)
            continue
        fetched_at = pd.to_datetime(
            latest_by_ticker.loc[ticker, "fetched_at"], errors="coerce", utc=True
        )
        if pd.isna(fetched_at) or fetched_at < cutoff:
            to_fetch.append(ticker)

    fetched_records = []
    if to_fetch:
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(to_fetch)))) as pool:
            futures = {
                pool.submit(_fetch_one_fundamental, ticker): ticker for ticker in to_fetch
            }
            for future in as_completed(futures):
                fetched_records.append(future.result())

    if fetched_records:
        fetched = pd.DataFrame(fetched_records)
        history = pd.concat([history, fetched], ignore_index=True, sort=False)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = cache.with_suffix(cache.suffix + ".tmp")
            history.to_csv(temporary_path, index=False)
            temporary_path.replace(cache)

    latest = _latest_successful_fundamentals(history)
    if latest.empty:
        return pd.DataFrame(columns=["Ticker", *FUNDAMENTAL_FIELDS])
    result = latest[latest["Ticker"].isin(requested)].copy()
    result["fundamental_cache_stale"] = (
        pd.to_datetime(result["fetched_at"], errors="coerce", utc=True) < cutoff
    )
    return result.reset_index(drop=True)


def _num(df: pd.DataFrame, col: str, fallback: float = 0) -> pd.Series:
    """
    (Internal Helper) Coerce a fundamental metric to numeric values.

    Args:
        df (pd.DataFrame): Frame containing the requested metric.
        col (str): Metric column name.
        fallback (float): Fill value for missing or nonnumeric data. Defaults to 0.

    Returns:
        pd.Series: Numeric values with missing entries filled.
    """
    return pd.to_numeric(df[col], errors='coerce').fillna(fallback)


def _calc_profitability_score(df: pd.DataFrame) -> pd.Series:
    """
    (Internal Helper) Calculates the profitability score based on Return on Equity (ROE), Return
    on Assets (ROA),
    Profit Margin, and Operating Margin. Higher values for these metrics result in a higher
    score.

    Args:
        df (pd.DataFrame): DataFrame containing fundamental metrics.

    Returns:
        pd.Series: A series containing the computed profitability score.
    """
    roe = _num(df, 'returnOnEquity', -1)
    roa = _num(df, 'returnOnAssets', -1)
    profit_margin = _num(df, 'profitMargins', -1)
    operating_margin = _num(df, 'operatingMargins', -1)

    prof_score = (
        (roe * 100).clip(lower=-50, upper=80)
        + (roa * 100).clip(lower=-50, upper=80)
        + (profit_margin * 100).clip(lower=-50, upper=70)
        + (operating_margin * 100).clip(lower=-50, upper=70)
    )
    return prof_score


def _calc_growth_score(df: pd.DataFrame) -> pd.Series:
    """
    (Internal Helper) Calculates the growth score based on Revenue Growth and Earnings Growth.
    Companies with higher year-over-year growth metrics receive a higher score.

    Args:
        df (pd.DataFrame): DataFrame containing fundamental metrics.

    Returns:
        pd.Series: A series containing the computed growth score.
    """
    rev_growth = _num(df, 'revenueGrowth', -1)
    earn_growth = _num(df, 'earningsGrowth', -1)

    growth_score = (
        (rev_growth * 100).clip(lower=-50, upper=150)
        + (earn_growth * 100).clip(lower=-50, upper=150)
    )
    return growth_score


def _calc_valuation_score(df: pd.DataFrame) -> pd.Series:
    """
    (Internal Helper) Calculates the valuation score inversely correlated with traditional
    valuation multiples.
    Lower PEG, Forward PE, Trailing PE, and Price-to-Book ratios yield higher scores, indicating
    better value.

    Args:
        df (pd.DataFrame): DataFrame containing fundamental metrics.

    Returns:
        pd.Series: A series containing the computed valuation score.
    """
    peg = _num(df, 'pegRatio', np.nan).where(lambda value: value > 0)
    fwd_pe = _num(df, 'forwardPE', np.nan).where(lambda value: value > 0)
    trailing_pe = _num(df, 'trailingPE', np.nan).where(lambda value: value > 0)
    pb = _num(df, 'priceToBook', np.nan).where(lambda value: value > 0)

    val_score = (
        (50 / peg).clip(upper=100).fillna(0)
        + (200 / fwd_pe).clip(upper=75).fillna(0)
        + (200 / trailing_pe).clip(upper=75).fillna(0)
        + (25 / pb).clip(upper=50).fillna(0)
    )
    return val_score


def _calc_health_score(df: pd.DataFrame) -> pd.Series:
    """
    (Internal Helper) Calculates the financial health score by evaluating short-term liquidity
    and leverage.
    Higher Current Ratio and Quick Ratio enhance the score, while a higher Debt-to-Equity ratio
    penalizes it.

    Args:
        df (pd.DataFrame): DataFrame containing fundamental metrics.

    Returns:
        pd.Series: A series containing the computed financial health score.
    """
    current_ratio = _num(df, 'currentRatio', 0)
    quick_ratio = _num(df, 'quickRatio', 0)
    debt_to_equity = _num(df, 'debtToEquity', 999)

    health_score = (
        (current_ratio * 20).clip(upper=50)
        + (quick_ratio * 25).clip(upper=50)
        + (200 - debt_to_equity).clip(lower=-50, upper=100)
    )
    return health_score


def _calc_cashflow_score(df: pd.DataFrame) -> pd.Series:
    """
    (Internal Helper) Calculates the cash flow quality score based on Free Cash Flow Yield and
    Operating Cash Flow Yield.
    Yields are computed by comparing the cash flows against the company's Market Cap.

    Args:
        df (pd.DataFrame): DataFrame containing fundamental metrics.

    Returns:
        pd.Series: A series containing the computed cash flow score.
    """
    fcf = _num(df, 'freeCashflow', 0)
    ocf = _num(df, 'operatingCashflow', 0)
    market_cap = _num(df, 'marketCap', 0)

    safe_mcap = market_cap.where(market_cap > 0, np.nan)
    fcf_yield = (fcf / safe_mcap * 100).fillna(-50)
    ocf_yield = (ocf / safe_mcap * 100).fillna(-50)

    cashflow_score = (
        (fcf_yield * 10).clip(lower=-50, upper=100)
        + (ocf_yield * 10).clip(lower=-50, upper=100)
    )
    return cashflow_score


def _calc_liquidity_score(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    (Internal Helper) Calculates the liquidity score using a graduated logarithmic scale based
    on the average daily value traded.
    Also issues a severe penalty gate if the traded value falls below the 5 Billion IDR
    threshold.

    Args:
        df (pd.DataFrame): DataFrame containing fundamental metrics.

    Returns:
        tuple[pd.Series, pd.Series, pd.Series]: The liquidity score, the liquidity
            penalty, and the raw average value traded.
    """
    avg_vol = _num(df, 'averageVolume', 0)
    price = _num(df, 'regularMarketPrice', 0)

    avg_value_traded = avg_vol * price
    safe_value = avg_value_traded.clip(lower=1)

    threshold = 5 * 1e9

    liquidity_score = ((np.log10(safe_value) - np.log10(threshold)) * 50).clip(
        lower=-100,
        upper=200,
    )
    liquidity_gate = (avg_value_traded < threshold).astype(int) * -10000

    return liquidity_score, liquidity_gate, avg_value_traded


def _calculate_fundamental_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    (Internal Helper) Calculates a comprehensive fundamental score to rank tickers.

    Combines six factor categories — profitability, growth, valuation, financial health,
    cash flow quality, and liquidity — to identify stocks with strong upside potential
    that are also liquid and actively traded.

    Score budget (approximate max per category):
        1. Profitability  : +300  (ROE, ROA, Profit Margin, Operating Margin)
        2. Growth         : +300  (Revenue Growth, Earnings Growth)
        3. Valuation      : +300  (PEG, Forward PE, Trailing PE, P/B)
        4. Financial Health: +200  (Current Ratio, Quick Ratio, Debt-to-Equity)
        5. Cash Flow      : +200  (FCF Yield, OCF Yield)
        6. Liquidity      : +200  (graduated, based on avg daily value traded)
        Hard gate         : -10000 if avg daily value traded < 5B IDR

    Args:
        df (pd.DataFrame): DataFrame with fundamental metrics.

    Returns:
        pd.DataFrame: DataFrame with a new 'fundamental_score' column.
    """
    scored_df = df.copy()

    prof_score = _calc_profitability_score(scored_df)
    growth_score = _calc_growth_score(scored_df)
    val_score = _calc_valuation_score(scored_df)
    health_score = _calc_health_score(scored_df)
    cashflow_score = _calc_cashflow_score(scored_df)
    liquidity_score, liquidity_gate, avg_value_traded = _calc_liquidity_score(scored_df)

    scored_df['avg_value_traded'] = avg_value_traded

    scored_df['fundamental_score'] = (
        prof_score
        + growth_score
        + val_score
        + health_score
        + cashflow_score
        + liquidity_score
        + liquidity_gate
    )

    return scored_df


def _safe_ratio(numerator: float, denominator: float) -> float:
    """
    (Internal Helper) Divide only when both inputs are present and the denominator is positive.

    Args:
        numerator (float): Value to divide.
        denominator (float): Divisor.

    Returns:
        float: The ratio, or NaN for a missing input or nonpositive divisor.
    """
    if pd.isna(numerator) or pd.isna(denominator) or denominator <= 0:
        return np.nan
    return numerator / denominator


def _read_auxiliary_overlap(
    auxiliary_path: Path | None,
    recent_dates: pd.Series,
) -> tuple[bool, float]:
    """
    (Internal Helper) Measure the overlap between recent OHLCV dates and auxiliary data.

    Args:
        auxiliary_path (Path | None): CSV path with a Date column, or None when unavailable.
        recent_dates (pd.Series): Recent OHLCV dates as parsed timestamps.

    Returns:
        tuple[bool, float]: Whether the dates can be compared and the fraction that overlap.
    """
    if auxiliary_path is None or not auxiliary_path.is_file():
        return False, 0.0

    try:
        auxiliary_dates = pd.read_csv(auxiliary_path, usecols=["Date"])
        if auxiliary_dates.empty:
            return False, 0.0
        auxiliary_date_set = set(
            pd.to_datetime(auxiliary_dates["Date"], errors="coerce").dropna()
        )
        valid_recent_dates = set(recent_dates.dropna())
        if not valid_recent_dates:
            return False, 0.0
        return True, len(valid_recent_dates & auxiliary_date_set) / len(valid_recent_dates)
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return False, 0.0


def _calculate_ohlcv_features(
    ticker: str,
    ohlcv_path: Path,
    auxiliary_path: Path | None = None,
) -> dict[str, object]:
    """
    (Internal Helper) Calculate model-readiness and technical features for one ticker.

    Args:
        ticker (str): Ticker symbol used in the audit.
        ohlcv_path (Path): CSV path with Date, Open, High, Low, Close, and Volume columns.
        auxiliary_path (Path | None): CSV path with auxiliary dates. Defaults to None.

    Returns:
        dict[str, object]: Features and read status, or an error record for unreadable or empty
            data.
    """
    base = {
        "Ticker": ticker,
        "ohlcv_readable": False,
        "ohlcv_error": "",
    }

    try:
        data = pd.read_csv(
            ohlcv_path,
            usecols=["Date", "Open", "High", "Low", "Close", "Volume"],
        )
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        base["ohlcv_error"] = str(exc)
        return base

    if data.empty:
        base["ohlcv_error"] = "empty_ohlcv"
        return base

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["Date"]).sort_values("Date")

    duplicate_dates = int(data["Date"].duplicated().sum())
    data = data.drop_duplicates(subset=["Date"], keep="last")
    close = data["Close"]
    volume = data["Volume"]
    returns = close.pct_change(fill_method=None)
    value_traded = close * volume

    recent_252 = data.tail(252)
    recent_returns_60 = returns.tail(60).dropna()
    valid_ohlcv = (
        data[["Open", "High", "Low", "Close", "Volume"]]
        .replace([np.inf, -np.inf], np.nan)
        .notna()
        .all(axis=1)
    )
    invalid_price_rows = int(
        ((data[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)).sum()
    )
    invalid_volume_rows = int((data["Volume"] < 0).sum())
    bar_max = data[["Open", "Close", "High"]].abs().max(axis=1).clip(lower=1)
    bar_tolerance = bar_max * 1e-8
    invalid_bar_rows = int(
        (
            (data["High"] + bar_tolerance < data["Low"])
            | (
                data["High"] + bar_tolerance
                < data[["Open", "Close"]].max(axis=1)
            )
            | (
                data["Low"] - bar_tolerance
                > data[["Open", "Close"]].min(axis=1)
            )
        ).sum()
    )

    ma50 = close.rolling(50, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=200).mean()
    last_close = close.iloc[-1] if len(close) else np.nan
    last_ma50 = ma50.iloc[-1] if len(ma50) else np.nan
    last_ma200 = ma200.iloc[-1] if len(ma200) else np.nan
    previous_ma200 = ma200.iloc[-64] if len(ma200) >= 64 else np.nan

    momentum_6m_ex_1m = (
        _safe_ratio(close.iloc[-21], close.iloc[-127]) - 1
        if len(close) >= 127
        else np.nan
    )
    momentum_12m_ex_1m = (
        _safe_ratio(close.iloc[-21], close.iloc[-253]) - 1
        if len(close) >= 253
        else np.nan
    )
    downside_returns = returns.tail(252)
    downside_returns = downside_returns[downside_returns < 0]
    downside_volatility = downside_returns.std() * np.sqrt(252)
    trailing_close = close.tail(252)
    max_drawdown = (trailing_close / trailing_close.cummax() - 1).min()

    above_ma200 = (close > ma200).tail(252)
    valid_ma200 = ma200.tail(252).notna()
    trend_persistence = (
        above_ma200[valid_ma200].mean() if valid_ma200.any() else np.nan
    )

    adv20 = value_traded.tail(20).median()
    adv60 = value_traded.tail(60).median()
    adv252 = value_traded.tail(252).median()
    volume_confirmation = _safe_ratio(adv20, adv252)
    auxiliary_exists, auxiliary_overlap = _read_auxiliary_overlap(
        auxiliary_path,
        recent_252["Date"],
    )

    base.update(
        {
            "ohlcv_readable": True,
            "ohlcv_rows": int(len(data)),
            "ohlcv_start_date": data["Date"].min(),
            "ohlcv_end_date": data["Date"].max(),
            "duplicate_date_rows": duplicate_dates,
            "invalid_ohlcv_rows": int((~valid_ohlcv).sum()),
            "invalid_price_rows": invalid_price_rows,
            "invalid_volume_rows": invalid_volume_rows,
            "invalid_bar_rows": invalid_bar_rows,
            "invalid_bar_ratio": invalid_bar_rows / len(data),
            "traded_days_252": int((recent_252["Volume"] > 0).sum()),
            "zero_volume_ratio_252": float((recent_252["Volume"] <= 0).mean()),
            "unchanged_close_ratio_60": float(
                (recent_returns_60 == 0).mean() if len(recent_returns_60) else 1.0
            ),
            "median_value_traded_20": adv20,
            "median_value_traded_60": adv60,
            "median_value_traded_252": adv252,
            "last_close": last_close,
            "distance_from_ma50": _safe_ratio(last_close, last_ma50) - 1,
            "distance_from_ma200": _safe_ratio(last_close, last_ma200) - 1,
            "ma200_slope_63": _safe_ratio(last_ma200, previous_ma200) - 1,
            "momentum_6m_ex_1m": momentum_6m_ex_1m,
            "momentum_12m_ex_1m": momentum_12m_ex_1m,
            "trend_persistence_252": trend_persistence,
            "downside_volatility_252": downside_volatility,
            "max_drawdown_252": max_drawdown,
            "volume_confirmation_20_to_252": volume_confirmation,
            "auxiliary_data_exists": auxiliary_exists,
            "auxiliary_overlap_ratio_252": auxiliary_overlap,
        }
    )
    return base


def _add_ohlcv_eligibility(
    features: pd.DataFrame,
    config: SelectionConfig,
) -> pd.DataFrame:
    """
    (Internal Helper) Apply data-quality and liquidity gates to the OHLCV features.

    Args:
        features (pd.DataFrame): Per-ticker features and read status.
        config (SelectionConfig): Data-quality, liquidity, and auxiliary-data thresholds.

    Returns:
        pd.DataFrame: Features with eligibility flags and rejection reasons.
    """
    result = features.copy()
    valid_end_dates = pd.to_datetime(result["ohlcv_end_date"], errors="coerce")
    market_latest_date = (
        valid_end_dates.value_counts().idxmax() if valid_end_dates.notna().any() else pd.NaT
    )
    result["stale_calendar_days"] = (market_latest_date - valid_end_dates).dt.days

    reason_masks = [
        ("unreadable_ohlcv", ~result["ohlcv_readable"].fillna(False)),
        ("insufficient_history", result["ohlcv_rows"].fillna(0) < config.min_history_rows),
        (
            "stale_ohlcv",
            result["stale_calendar_days"].fillna(np.inf)
            > config.max_stale_calendar_days,
        ),
        ("duplicate_dates", result["duplicate_date_rows"].fillna(0) > 0),
        ("invalid_ohlcv", result["invalid_ohlcv_rows"].fillna(1) > 0),
        ("invalid_prices", result["invalid_price_rows"].fillna(1) > 0),
        ("invalid_volume", result["invalid_volume_rows"].fillna(1) > 0),
        (
            "invalid_price_bars",
            result["invalid_bar_ratio"].fillna(1) > config.max_invalid_bar_ratio,
        ),
        (
            "insufficient_traded_days",
            result["traded_days_252"].fillna(0) < config.min_traded_days_252,
        ),
        (
            "excess_zero_volume",
            result["zero_volume_ratio_252"].fillna(1)
            > config.max_zero_volume_ratio_252,
        ),
        (
            "excess_unchanged_close",
            result["unchanged_close_ratio_60"].fillna(1)
            > config.max_unchanged_close_ratio_60,
        ),
        (
            "insufficient_traded_value",
            result["median_value_traded_60"].fillna(0)
            < config.min_median_value_traded_60,
        ),
    ]

    if config.require_auxiliary_data:
        reason_masks.extend(
            [
                (
                    "missing_auxiliary_data",
                    ~result["auxiliary_data_exists"].fillna(False),
                ),
                (
                    "insufficient_auxiliary_overlap",
                    result["auxiliary_overlap_ratio_252"].fillna(0)
                    < config.min_auxiliary_overlap_ratio,
                ),
            ]
        )

    reasons = [[] for _ in range(len(result))]
    for reason, mask in reason_masks:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool)):
            reasons[position].append(reason)

    result["ohlcv_eligibility_reasons"] = [";".join(items) for items in reasons]
    result["ohlcv_eligible"] = result["ohlcv_eligibility_reasons"].eq("")
    return result


def _build_ohlcv_universe(
    ohlcv_dir: Path,
    auxiliary_dir: Path | None,
    config: SelectionConfig,
) -> pd.DataFrame:
    """
    (Internal Helper) Read per-ticker OHLCV CSVs and determine eligibility.

    Args:
        ohlcv_dir (Path): Directory of OHLCV CSVs named by ticker.
        auxiliary_dir (Path | None): Directory of matching auxiliary CSVs, or None when
            unavailable.
        config (SelectionConfig): Eligibility thresholds.

    Returns:
        pd.DataFrame: Per-ticker features and eligibility, or an empty frame when no CSVs exist.
    """
    records = []
    for ohlcv_path in sorted(ohlcv_dir.glob("*.csv")):
        auxiliary_path = (
            auxiliary_dir / ohlcv_path.name if auxiliary_dir is not None else None
        )
        records.append(
            _calculate_ohlcv_features(
                ticker=ohlcv_path.stem,
                ohlcv_path=ohlcv_path,
                auxiliary_path=auxiliary_path,
            )
        )

    if not records:
        return pd.DataFrame()
    return _add_ohlcv_eligibility(pd.DataFrame(records), config)


def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    """
    (Internal Helper) Coerce a ranking metric to finite numeric values.

    Args:
        data (pd.DataFrame): Frame that may contain the metric.
        column (str): Metric column name.

    Returns:
        pd.Series: Numeric values, with absent, invalid, or infinite values represented by NaN.
    """
    if column not in data:
        return pd.Series(np.nan, index=data.index, dtype=float)
    return pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _winsorized_rank(
    values: pd.Series,
    higher_is_better: bool,
    groups: pd.Series | None = None,
) -> pd.Series:
    """
    (Internal Helper) Rank clipped values within groups and fall back to the global rank.

    Args:
        values (pd.Series): Metric values to rank.
        higher_is_better (bool): Whether larger values should score higher.
        groups (pd.Series | None): Aligned group labels. Defaults to None for global ranking.

    Returns:
        pd.Series: Percentile scores from 0 to 1, with 0.5 for unavailable ranks.
    """
    values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)

    def _rank_group(group_values: pd.Series) -> pd.Series:
        """
        (Internal Helper) Clip a group to its 5th and 95th percentiles and rank its values.

        Args:
            group_values (pd.Series): Values to rank for one group or the full universe.

        Returns:
            pd.Series: Direction-adjusted percentile ranks, with NaN for groups under three
                valid values.
        """
        valid = group_values.dropna()
        if len(valid) < 3:
            return pd.Series(np.nan, index=group_values.index, dtype=float)
        lower = valid.quantile(0.05)
        upper = valid.quantile(0.95)
        clipped = group_values.clip(lower=lower, upper=upper)
        ranked = clipped.rank(method="average", pct=True)
        return ranked if higher_is_better else 1 - ranked + (1 / len(valid))

    global_rank = _rank_group(values)
    if groups is None:
        score = global_rank
    else:
        score = values.groupby(groups, group_keys=False).apply(_rank_group)
        score = score.reindex(values.index).fillna(global_rank)
    return score.clip(0, 1).fillna(0.5)


def _valid_positive(values: pd.Series) -> pd.Series:
    """
    (Internal Helper) Mask nonpositive metric values.

    Args:
        values (pd.Series): Numeric metric values.

    Returns:
        pd.Series: Values with zero and negative entries replaced by NaN.
    """
    return values.where(values > 0)


def _add_ranked_factor(
    result: pd.DataFrame,
    factor_name: str,
    metrics: dict[str, tuple[pd.Series, bool]],
    groups: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    (Internal Helper) Add ranked metric columns and their mean factor score.

    Args:
        result (pd.DataFrame): Frame updated with the new score columns.
        factor_name (str): Name of the factor score column.
        metrics (dict[str, tuple[pd.Series, bool]]): Metric values and ranking directions by
            name.
        groups (pd.Series): Aligned group labels used for relative ranking.

    Returns:
        tuple[pd.DataFrame, pd.Series]: Updated frame and per-ticker metric coverage.
    """
    score_columns = []
    valid_columns = []
    for metric_name, (values, higher_is_better) in metrics.items():
        score_column = f"{metric_name}_score"
        result[score_column] = _winsorized_rank(values, higher_is_better, groups)
        score_columns.append(score_column)
        valid_columns.append(values.notna().rename(metric_name))

    result[factor_name] = result[score_columns].mean(axis=1)
    coverage = pd.concat(valid_columns, axis=1).mean(axis=1)
    return result, coverage


def _calculate_fundamental_scores(
    data: pd.DataFrame,
    config: SelectionConfig,
) -> pd.DataFrame:
    """
    (Internal Helper) Calculate industry-relative fundamental scores and penalize missing
    metrics.

    Args:
        data (pd.DataFrame): Per-ticker fundamental metrics and optional industry labels.
        config (SelectionConfig): Settings for the missing-metric penalty.

    Returns:
        pd.DataFrame: Input data with metric ranks, factor scores, coverage, and fundamental
            scores.
    """
    result = data.copy()
    groups = result.get("Industry", pd.Series("Unknown", index=result.index)).fillna("Unknown")

    market_cap = _numeric(result, "marketCap").where(lambda value: value > 0)
    free_cashflow_yield = _numeric(result, "freeCashflow") / market_cap
    operating_cashflow_yield = _numeric(result, "operatingCashflow") / market_cap

    factors = {
        "fundamental_profitability_score": {
            "returnOnEquity": (_numeric(result, "returnOnEquity"), True),
            "returnOnAssets": (_numeric(result, "returnOnAssets"), True),
            "profitMargins": (_numeric(result, "profitMargins"), True),
            "operatingMargins": (_numeric(result, "operatingMargins"), True),
        },
        "fundamental_growth_score": {
            "revenueGrowth": (_numeric(result, "revenueGrowth"), True),
            "earningsGrowth": (_numeric(result, "earningsGrowth"), True),
        },
        "fundamental_valuation_score": {
            "trailingPE": (_valid_positive(_numeric(result, "trailingPE")), False),
            "forwardPE": (_valid_positive(_numeric(result, "forwardPE")), False),
            "pegRatio": (_valid_positive(_numeric(result, "pegRatio")), False),
            "priceToBook": (_valid_positive(_numeric(result, "priceToBook")), False),
        },
        "fundamental_health_score": {
            "currentRatio": (
                _numeric(result, "currentRatio").where(lambda value: value >= 0),
                True,
            ),
            "quickRatio": (
                _numeric(result, "quickRatio").where(lambda value: value >= 0),
                True,
            ),
            "debtToEquity": (
                _numeric(result, "debtToEquity").where(lambda value: value >= 0),
                False,
            ),
        },
        "fundamental_cashflow_score": {
            "freeCashflowYield": (free_cashflow_yield, True),
            "operatingCashflowYield": (operating_cashflow_yield, True),
        },
    }

    coverage_parts = []
    for factor_name, metrics in factors.items():
        result, coverage = _add_ranked_factor(
            result,
            factor_name,
            metrics,
            groups,
        )
        coverage_parts.append(coverage.rename(factor_name))

    factor_columns = list(factors)
    general_score = result[factor_columns].mean(axis=1)
    financial_mask = groups.str.casefold().eq("financials")
    financial_columns = [
        "fundamental_profitability_score",
        "fundamental_growth_score",
        "fundamental_valuation_score",
    ]
    raw_score = general_score.where(
        ~financial_mask,
        result[financial_columns].mean(axis=1),
    )

    metric_coverage = pd.concat(coverage_parts, axis=1)
    general_coverage = metric_coverage.mean(axis=1)
    financial_coverage = metric_coverage[financial_columns].mean(axis=1)
    result["fundamental_coverage"] = general_coverage.where(
        ~financial_mask,
        financial_coverage,
    )
    result["fundamental_score_before_coverage_penalty"] = raw_score
    result["fundamental_score"] = (
        raw_score
        - config.missing_fundamental_penalty
        * (1 - result["fundamental_coverage"])
    ).clip(0, 1)
    return result


def _calculate_technical_scores(data: pd.DataFrame) -> pd.DataFrame:
    """
    (Internal Helper) Calculate cross-sectional technical ranks and weighted factor scores.

    Args:
        data (pd.DataFrame): Per-ticker OHLCV features.

    Returns:
        pd.DataFrame: Input data with technical ranks, factor scores, and the weighted score.
    """
    result = data.copy()
    for factor_name, metrics in TECHNICAL_FACTORS.items():
        score_columns = []
        for metric_name, higher_is_better in metrics.items():
            column_name = f"{metric_name}_technical_rank"
            result[column_name] = _winsorized_rank(
                _numeric(result, metric_name),
                higher_is_better,
            )
            score_columns.append(column_name)
        result[factor_name] = result[score_columns].mean(axis=1)

    weights = {
        "technical_trend_score": 0.35,
        "technical_momentum_score": 0.30,
        "technical_persistence_score": 0.15,
        "technical_risk_score": 0.10,
        "technical_volume_score": 0.10,
    }
    result["technical_score"] = sum(
        result[column] * weight for column, weight in weights.items()
    )
    return result


def _combine_scores(
    data: pd.DataFrame,
    config: SelectionConfig,
    incumbent_tickers: set[str] | None = None,
) -> pd.DataFrame:
    """
    (Internal Helper) Blend fundamental and technical scores and apply the incumbent bonus.

    Args:
        data (pd.DataFrame): Ticker symbols and their fundamental and technical scores.
        config (SelectionConfig): Score weights and incumbent bonus.
        incumbent_tickers (set[str] | None): Previously selected symbols. Defaults to None.

    Returns:
        pd.DataFrame: Input data with incumbent flags, combined scores, and selection
            priorities.
    """
    result = data.copy()
    incumbent_tickers = incumbent_tickers or set()
    result["incumbent"] = result["Ticker"].isin(incumbent_tickers)
    result["combined_score"] = (
        config.fundamental_weight * result["fundamental_score"]
        + config.technical_weight * result["technical_score"]
    )
    result["selection_priority"] = (
        result["combined_score"]
        + result["incumbent"].astype(float) * config.incumbent_bonus
    )
    return result


def _select_with_sector_controls(
    candidates: pd.DataFrame,
    config: SelectionConfig,
) -> list[str]:
    """
    (Internal Helper) Select tickers by priority with sector floors and caps.

    Args:
        candidates (pd.DataFrame): Eligible tickers with Industry and selection_priority
            columns.
        config (SelectionConfig): Target count and sector limits.

    Returns:
        list[str]: Selected ticker symbols in selection order.
    """
    if candidates.empty:
        return []

    ordered = candidates.sort_values(
        ["selection_priority", "Ticker"],
        ascending=[False, True],
    )
    sector_cap = max(
        config.min_sector_count,
        int(np.ceil(config.top_n * config.max_sector_share)),
    )
    selected: list[str] = []
    selected_set: set[str] = set()
    sector_counts: dict[str, int] = {}

    for _, sector_rows in ordered.groupby("Industry", sort=True):
        for row in sector_rows.head(config.min_sector_count).itertuples():
            if len(selected) >= config.top_n:
                break
            selected.append(row.Ticker)
            selected_set.add(row.Ticker)
            sector = row.Industry
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

    for row in ordered.itertuples():
        if len(selected) >= config.top_n:
            break
        if row.Ticker in selected_set:
            continue
        sector = row.Industry
        if sector_counts.get(sector, 0) >= sector_cap:
            continue
        selected.append(row.Ticker)
        selected_set.add(row.Ticker)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1

    return selected
