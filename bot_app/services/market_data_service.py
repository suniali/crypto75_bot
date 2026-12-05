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
    "30SECONDS": ["M30"],
    "10SECONDS": ["M30"],
    "M1": ["M30"],
    "M5": ["H1"],
    "M15": ["H1"],
    "M30": ["H4"],
}


def norm_tf(tf: str) -> str:
    s = str(tf).strip()
    if len(s) > 1 and s[0].upper() in "MHD" and s[1:].isdigit():
        return s[0].upper() + s[1:]
    return s.upper()


def _fetch_and_save(symbol: str, tf: str, limit: int) -> bool:
    """دریافت از بروکر با get_rates_data و ذخیره‌ی کندل‌های بسته‌شده در MarketCandle."""
    rates_data, msg = get_rates_data(symbol=symbol, timeframe=tf, limit=limit)
    if rates_data is None or rates_data is False:
        logger.error("Error updating %s candles from MT5 -> %s", tf, msg)
        return False

    if len(rates_data) == 0:
        logger.warning("Empty rates_data for %s [%s]", symbol, tf)
        return True

    # حذف کندل در حال شکل‌گیری (آخرین کندل)
    closed_rates = rates_data[:-1] if len(rates_data) > 1 else rates_data
    last_closed_dt = datetime.fromtimestamp(int(closed_rates[-1]["time"]), tz=dt_tz.utc)

    last_db_candle = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=tf)
        .order_by("-open_time")
        .first()
    )
    last_db_time = last_db_candle.open_time if last_db_candle else None
    if last_db_time and timezone.is_naive(last_db_time):
        last_db_time = timezone.make_aware(last_db_time, dt_tz.utc)

    candidate_times = [
        datetime.fromtimestamp(int(r["time"]), tz=dt_tz.utc) for r in closed_rates
    ]
    existing_times = set(
        MarketCandle.objects.filter(
            symbol=symbol, timeframe=tf, open_time__in=candidate_times
        ).values_list("open_time", flat=True)
    )

    candles_to_create: list[MarketCandle] = []
    for rate, open_time in zip(closed_rates, candidate_times):
        if open_time not in existing_times:
            vol_raw = rate["tick_volume"] if "tick_volume" in rate.dtype.names else rate["volume"]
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

    if candles_to_create:
        MarketCandle.objects.bulk_create(candles_to_create, ignore_conflicts=True)
        logger.info(
            "✅ Saved %d new candles for %s [%s] (latest_closed=%s).",
            len(candles_to_create),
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


def _needed_limit(symbol: str, tf: str, full_limit: int, default_min: int = 50, max_limit: int = 10000) -> int:
    """تعداد کندل لازم بر اساس فاصله‌ی زمانی از آخرین کندل دیتابیس (برای جبران خاموشی ربات)."""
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
    return min(max(needed, default_min), max_limit)


def prepare_and_update_candles(symbol: str, time_frame: str, full_limit: int = 1500, short_limit: int = 50) -> bool:
    """آپدیت کندل‌های تایم‌فریم ورود و تایم‌فریم روند مرتبط با جبران خاموشی."""
    ltf = norm_tf(time_frame)
    ltf_limit = _needed_limit(symbol, ltf, full_limit=full_limit, default_min=short_limit, max_limit=10000)
    logger.info("📊 LTF (%s): درخواست %d کندل برای جبران/آپدیت", ltf, ltf_limit)
    if not _fetch_and_save(symbol, ltf, ltf_limit):
        return False

    for tf in TREND_TFS_FOR.get(ltf, []):
        trend_limit = _needed_limit(symbol, tf, full_limit=800, default_min=50, max_limit=5000)
        logger.info("📊 Trend TF (%s): درخواست %d کندل", tf, trend_limit)
        if not _fetch_and_save(symbol, tf, trend_limit):
            return False

    return True