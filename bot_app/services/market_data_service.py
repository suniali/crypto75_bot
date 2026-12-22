import logging
from datetime import datetime, timezone as dt_tz
from decimal import Decimal

from django.utils import timezone

from bot_app.models import MarketCandle
from bot_app.services.mt5_service import get_rates_data

logger = logging.getLogger(__name__)

# UNSPECIFIED_IN_FILES: نگاشت دقیق تایم‌فریم‌ها به دقیقه در فایل‌های پیوست نیامده بود.
TF_MINUTES: dict[str, int] = {
    "10S": 1,
    "30S": 1,
    "10SECONDS": 1,
    "30SECONDS": 1,
    "1MIN": 1,
    "M1": 1,
    "M5": 5,
    "M10": 10,
    "M15": 15,
    "M30": 30,
    "30MIN": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

# UNSPECIFIED_IN_FILES: نقشه تایم‌فریم‌های روند بالاتر برای هر تایم‌فریم در فایل‌های پیوست نیامده بود.
TREND_TFS_FOR: dict[str, list[str]] = {
    "1MIN": ["M30"],
    # "30SECONDS": ["M30"],
    # "10SECONDS": ["M30"],
    # "M1": ["M30"],
    # "M5": ["H1"],
    # "M15": ["H1"],
    # "M30": ["H4"],
}


def norm_tf(tf: str) -> str:
    s = str(tf).strip()
    if len(s) > 1 and s[0].upper() in "MHD" and s[1:].isdigit():
        return s[0].upper() + s[1:]
    return s.upper()


def _timeframe_seconds(tf: str) -> int:
    """طول دقیق هر کندل بر حسب ثانیه."""
    tf_key = norm_tf(tf)
    seconds_tfs = {
        "10S": 10,
        "30S": 30,
        "10SECONDS": 10,
        "30SECONDS": 30,
    }
    if tf_key in seconds_tfs:
        return seconds_tfs[tf_key]
    return max(1, TF_MINUTES.get(tf_key, 1)) * 60


def _rate_volume(rate) -> object:
    names = getattr(getattr(rate, "dtype", None), "names", None) or ()
    return rate["tick_volume"] if "tick_volume" in names else rate["volume"]


def _fetch_and_save(symbol: str, tf: str, limit: int) -> bool:
    """دریافت از MT5 و ذخیره/تازه‌سازی فقط کندل‌هایی که زمان بسته‌شدنشان گذشته است."""
    rates_data, msg = get_rates_data(symbol=symbol, timeframe=tf, limit=limit)
    if rates_data is None or rates_data is False:
        logger.error("Error updating %s candles from MT5 -> %s", tf, msg)
        return False

    if len(rates_data) == 0:
        logger.warning("Empty rates_data for %s [%s]", symbol, tf)
        return True

    # ترتیب خروجی MT5 را فرض نمی‌کنیم؛ همیشه بر اساس timestamp صعودی مرتب می‌کنیم.
    ordered_rates = sorted(rates_data, key=lambda rate: int(rate["time"]))
    timeframe_seconds = _timeframe_seconds(tf)
    now_ts = int(datetime.now(dt_tz.utc).timestamp())

    # ردیفی که زمان شروع آن + طول تایم‌فریم گذشته باشد، بسته‌شده محسوب می‌شود.
    # این روش از حذف کورکورانه‌ی آخرین ردیف جلوگیری می‌کند؛ آخرین ردیف ممکن است
    # خودش یک کندل بسته‌شده باشد (مثلاً وقتی داده‌ی MT5 با تأخیر می‌رسد).
    closed_rates = [
        rate
        for rate in ordered_rates
        if int(rate["time"]) + timeframe_seconds <= now_ts
    ]

    latest_rate_open = datetime.fromtimestamp(int(ordered_rates[-1]["time"]), tz=dt_tz.utc)
    latest_rate_close_ts = int(ordered_rates[-1]["time"]) + timeframe_seconds
    data_lag_seconds = max(0, now_ts - latest_rate_close_ts)
    stale_threshold = max(timeframe_seconds, 300)
    if data_lag_seconds > stale_threshold:
        logger.warning(
            "⚠️ MT5 data may be stale for %s [%s]: latest_bar_open=%s, "
            "latest_bar_close=%s, now_utc=%s, lag_minutes=%.1f. "
            "Check MT5 connection/server feed and symbol session.",
            symbol,
            tf,
            latest_rate_open.isoformat(),
            datetime.fromtimestamp(latest_rate_close_ts, tz=dt_tz.utc).isoformat(),
            datetime.fromtimestamp(now_ts, tz=dt_tz.utc).isoformat(),
            data_lag_seconds / 60.0,
        )

    if not closed_rates:
        logger.info(
            "⏳ No fully closed candle available for %s [%s] "
            "(latest_mt5_bar_open=%s, now_utc=%s).",
            symbol,
            tf,
            latest_rate_open.isoformat(),
            datetime.fromtimestamp(now_ts, tz=dt_tz.utc).isoformat(),
        )
        return True

    last_closed_dt = datetime.fromtimestamp(int(closed_rates[-1]["time"]), tz=dt_tz.utc)
    candidate_times = [
        datetime.fromtimestamp(int(rate["time"]), tz=dt_tz.utc)
        for rate in closed_rates
    ]
    rates_by_time = {
        datetime.fromtimestamp(int(rate["time"]), tz=dt_tz.utc): rate
        for rate in closed_rates
    }

    last_db_candle = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=tf)
        .order_by("-open_time")
        .first()
    )
    last_db_time = last_db_candle.open_time if last_db_candle else None
    if last_db_time and timezone.is_naive(last_db_time):
        last_db_time = timezone.make_aware(last_db_time, dt_tz.utc)

    existing_rows = list(
        MarketCandle.objects.filter(
            symbol=symbol, timeframe=tf, open_time__in=candidate_times
        )
    )
    existing_by_time = {}
    for row in existing_rows:
        row_time = row.open_time
        if timezone.is_naive(row_time):
            row_time = timezone.make_aware(row_time, dt_tz.utc)
        existing_by_time[row_time] = row
    existing_times = set(existing_by_time)

    candles_to_create: list[MarketCandle] = []
    for rate, open_time in zip(closed_rates, candidate_times):
        if open_time not in existing_times:
            vol_raw = _rate_volume(rate)
            candles_to_create.append(
                MarketCandle(
                    symbol=symbol,
                    timeframe=tf,
                    open_time=open_time,
                    open_price=Decimal(str(rate["open"])),
                    high_price=Decimal(str(rate["high"])),
                    low_price=Decimal(str(rate["low"])),
                    close_price=Decimal(str(rate["close"])),
                    volume=Decimal(str(vol_raw)),
                )
            )

    # اگر نسخه‌ی قبلی کد کندل آخر را ناقص ذخیره کرده باشد، همان رکورد آخر
    # با OHLCV نسخه‌ی بسته‌شده‌ی MT5 اصلاح می‌شود.
    refreshed_count = 0
    if last_db_time and last_db_time in rates_by_time:
        existing_last = existing_by_time.get(last_db_time)
        if existing_last is not None:
            rate = rates_by_time[last_db_time]
            existing_last.open_price = Decimal(str(rate["open"]))
            existing_last.high_price = Decimal(str(rate["high"]))
            existing_last.low_price = Decimal(str(rate["low"]))
            existing_last.close_price = Decimal(str(rate["close"]))
            existing_last.volume = Decimal(str(_rate_volume(rate)))
            existing_last.save(
                update_fields=[
                    "open_price",
                    "high_price",
                    "low_price",
                    "close_price",
                    "volume",
                ]
            )
            refreshed_count = 1

    if candles_to_create:
        MarketCandle.objects.bulk_create(candles_to_create, ignore_conflicts=True)
        logger.info(
            "✅ Saved %d new candles for %s [%s] (latest_closed=%s, db_previous=%s).",
            len(candles_to_create),
            symbol,
            tf,
            last_closed_dt.isoformat(),
            last_db_time.isoformat() if last_db_time else "None",
        )
    elif refreshed_count:
        logger.info(
            "🔄 Refreshed latest closed candle for %s [%s] (latest_closed=%s).",
            symbol,
            tf,
            last_closed_dt.isoformat(),
        )
    else:
        logger.info(
            "⏳ No new closed candle for %s [%s] (mt5_last_closed=%s, db_last=%s).",
            symbol,
            tf,
            last_closed_dt.isoformat(),
            last_db_time.isoformat() if last_db_time else "None",
        )
    return True


def _needed_limit(
    symbol: str, tf: str, full_limit: int, default_min: int = 50, max_limit: int | None = None
) -> int:
    """Required broker fetch count; optionally capped only when caller requests it."""
    tf_key = str(tf).strip().upper()
    tf_mins = TF_MINUTES.get(tf_key, 1)

    last = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=tf)
        .order_by("-open_time")
        .first()
    )
    if not last or not last.open_time:
        return full_limit

    now = timezone.now()
    last_time = last.open_time
    if timezone.is_naive(last_time):
        last_time = timezone.make_aware(last_time, dt_tz.utc)

    gap_minutes = max(0.0, (now - last_time).total_seconds() / 60.0)
    needed = int(gap_minutes // max(tf_mins, 1)) + default_min
    required = max(needed, default_min)
    return min(required, max_limit) if max_limit is not None else required


def prepare_and_update_candles(
    symbol: str,
    time_frame: str,
    full_limit: int = 10000,
    short_limit: int = 300,
    trend_full_limit: int = 10000,
) -> bool:
    """آپدیت کندل‌های تایم‌فریم ورود و تایم‌فریم روند مرتبط با جبران خاموشی."""
    ltf = norm_tf(time_frame)
    ltf_limit = _needed_limit(symbol, ltf, full_limit=full_limit, default_min=short_limit, max_limit=None)
    logger.info("📊 LTF (%s): درخواست %d کندل برای جبران/آپدیت", ltf, ltf_limit)
    if not _fetch_and_save(symbol, ltf, ltf_limit):
        return False

    for tf in TREND_TFS_FOR.get(ltf, []):
        trend_limit = _needed_limit(
            symbol, tf, full_limit=trend_full_limit, default_min=50, max_limit=None
        )
        logger.info("📊 Trend TF (%s): درخواست %d کندل", tf, trend_limit)
        if not _fetch_and_save(symbol, tf, trend_limit):
            return False

    return True