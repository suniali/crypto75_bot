import logging
from datetime import datetime, timezone as dt_tz
from decimal import Decimal
from bot_app.services.mt5_service import get_rates_data
from bot_app.models import MarketCandle
from nds_bot.nds_core import TF_MINUTES, TREND_TFS_FOR, HTF_FOR  # HTF_FOR: سازگاری عقب‌رو (پایین‌ترین تایم روند)

logger = logging.getLogger(__name__)


def norm_tf(tf: str) -> str:
    s = str(tf).strip()
    if len(s) > 1 and s[0].upper() in "MHD" and s[1:].isdigit():
        return s[0].upper() + s[1:]
    return s.upper()


def _fetch_and_save(symbol, tf, limit):
    """دریافت از بروکر با get_rates_data (همان‌طور که هست: symbol / timeframe / limit) و ذخیره‌ی کندل‌های بسته."""
    rates_data, msg = get_rates_data(symbol=symbol, timeframe=tf, limit=limit)
    if rates_data is None or rates_data is False:
        logger.error(f'Error updating {tf} candles from MT5 -> {msg}')
        return False

    existing_times = set(
        MarketCandle.objects.filter(symbol=symbol, timeframe=tf).values_list('open_time', flat=True)
    )

    candles_to_create = []
    rates_data = rates_data[:-1]  # حذف کندل در حال شکل‌گیری

    for rate in rates_data:
        open_time = datetime.fromtimestamp(int(rate['time']), tz=dt_tz.utc)
        if open_time not in existing_times:
            candles_to_create.append(
                MarketCandle(
                    symbol=symbol, timeframe=tf, open_time=open_time,
                    open_price=Decimal(str(rate['open'])), high_price=Decimal(str(rate['high'])),
                    low_price=Decimal(str(rate['low'])), close_price=Decimal(str(rate['close'])),
                    volume=Decimal(str(rate['tick_volume'])),
                )
            )

    if candles_to_create:
        MarketCandle.objects.bulk_create(candles_to_create, ignore_conflicts=True)
        logger.info(f'✅ Saved {len(candles_to_create)} new candles for {symbol} [{tf}].')
    return True


def _needed_limit(symbol, tf, full_limit, default_min=50, max_limit=5000):
    """تعداد کندل لازم بر اساس فاصله‌ی زمانی از آخرین کندل دیتابیس (برای جبران خاموشی ربات)."""
    from django.utils import timezone
    last = MarketCandle.objects.filter(symbol=symbol, timeframe=tf).order_by('-open_time').first()
    if not last:
        return full_limit
    gap_minutes = (timezone.now() - last.open_time).total_seconds() / 60
    needed = int(gap_minutes / TF_MINUTES[tf]) + default_min
    return min(max(needed, default_min), max_limit)


def prepare_and_update_candles(symbol, time_frame, full_limit=1500, short_limit=50):
    """آپدیت کندل‌های LTF و همه‌ی تایم‌فریم‌های روند (مثلاً M1 → H4 و M30)."""
    ltf = norm_tf(time_frame)
    if ltf not in TREND_TFS_FOR:
        logger.error(f'تایم‌فریم {ltf} در نقشه NDS تعریف نشده است.')
        return False

    logger.info(f"📊 LTF ({ltf}): آپدیت کندل‌ها")
    if not _fetch_and_save(symbol, ltf, _needed_limit(symbol, ltf, full_limit, short_limit)):
        return False
    for tf in TREND_TFS_FOR[ltf]:
        # برای H4/M30 حداقل ۸۰۰ کندل اولیه لازم است (تشخیص نود)
        if not _fetch_and_save(symbol, tf, _needed_limit(symbol, tf, 800, 50)):
            return False
    return True
