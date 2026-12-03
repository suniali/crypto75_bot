from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_DOWN
import logging
import threading
import time
from typing import Optional

from django.db import OperationalError, close_old_connections, transaction
from django.utils import timezone

from bot_app.models import BotProfile, MarketCandle, TradeDecisionLog, VirtualTrade
from nds_bot.scalp_engine import Direction, ScalpSignal

logger = logging.getLogger(__name__)

_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="nds_sim_worker")
_SYMBOL_LOCKS_GUARD = threading.Lock()
_SYMBOL_LOCKS: dict[str, threading.Lock] = {}
_ACTIVE_TRADE_THREADS: set[int] = set()
_ACTIVE_THREADS_GUARD = threading.Lock()


def _get_symbol_lock(symbol: str) -> threading.Lock:
    key = symbol.upper()
    with _SYMBOL_LOCKS_GUARD:
        if key not in _SYMBOL_LOCKS:
            _SYMBOL_LOCKS[key] = threading.Lock()
        return _SYMBOL_LOCKS[key]


def _run_with_db_retry(fn, max_retries: int = 5, base_delay: float = 0.08):
    for attempt in range(max_retries):
        try:
            return fn()
        except OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < max_retries - 1:
                time.sleep(base_delay * (attempt + 1))
                close_old_connections()
                continue
            raise


def _apply_pnl_to_profile(profile: BotProfile, pnl_delta: Decimal) -> None:
    profile.realized_pnl = (profile.realized_pnl or Decimal("0.00")) + pnl_delta
    profile.balance = (profile.balance or Decimal("0.00")) + pnl_delta
    if profile.balance > (profile.peak_balance or Decimal("0.00")):
        profile.peak_balance = profile.balance
    if profile.peak_balance and profile.peak_balance > Decimal("0.00"):
        dd = float((profile.peak_balance - profile.balance) / profile.peak_balance)
        profile.current_drawdown_pct = max(0.0, dd)
    profile.save(update_fields=["realized_pnl", "balance", "peak_balance", "current_drawdown_pct", "updated_at"])


def _calc_leg_pnl(side: str, entry_price: Decimal, exit_price: Decimal, volume: Decimal, point_val: Decimal) -> Decimal:
    price_diff = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
    return (price_diff * volume * point_val).quantize(Decimal("0.01"))


def _get_or_create_bot_profile(sig: ScalpSignal) -> BotProfile:
    def _op():
        with transaction.atomic():
            profile, _ = BotProfile.objects.select_for_update().get_or_create(
                name="NDS_SUPER_SCALP_BOT",
                defaults={
                    "initial_balance": Decimal(str(getattr(sig.math_metrics, "get", lambda *_: 100.0)("dva_account_balance", 100.0) if isinstance(sig.math_metrics, dict) else 100.0)),
                    "balance": Decimal("100.00"),
                    "peak_balance": Decimal("100.00"),
                },
            )
            return profile

    return _run_with_db_retry(_op)


def open_virtual_trade_from_signal(
    sig: ScalpSignal,
    decision_log: Optional[TradeDecisionLog] = None,
) -> VirtualTrade:
    """ثبت ورود مجازی در دیتابیس بدون ارسال هیچ دستوری به متاتریدر."""
    side = "BUY" if sig.direction == Direction.LONG else "SELL"
    entry_d = Decimal(str(sig.entry_price))
    sl_d = Decimal(str(sig.stop_loss))
    tp_d = Decimal(str(sig.take_profit_z))

    tp1_raw = None
    if isinstance(sig.chart_annotations, dict) and isinstance(sig.chart_annotations.get("tp1"), dict):
        tp1_raw = sig.chart_annotations["tp1"].get("price")
    if tp1_raw is None and isinstance(sig.math_metrics, dict):
        tp1_raw = sig.math_metrics.get("level_864")
    tp1_d = Decimal(str(tp1_raw)) if tp1_raw is not None else None

    vol_d = Decimal(str(max(float(sig.lot_size or 0.01), 0.01))).quantize(Decimal("0.0001"))
    profile_id = _get_or_create_bot_profile(sig).id
    sym_lock = _get_symbol_lock(sig.symbol)

    def _create_op():
        with sym_lock:
            with transaction.atomic():
                profile = BotProfile.objects.select_for_update().get(id=profile_id)
                vt = VirtualTrade.objects.create(
                    profile=profile,
                    decision_log=decision_log,
                    symbol=sig.symbol,
                    timeframe=sig.timeframe,
                    side=side,
                    entry_price=entry_d,
                    stop_loss=sl_d,
                    tp1_price=tp1_d,
                    take_profit=tp_d,
                    initial_volume=vol_d,
                    remaining_volume=vol_d,
                    tp1_hit=False,
                    realized_pnl=Decimal("0.00"),
                    status="OPEN",
                )
                return vt

    return _run_with_db_retry(_create_op)


def _fetch_latest_market_price(symbol: str, timeframe: str) -> Optional[tuple[Decimal, Decimal]]:
    """بازگرداندن (high_price, low_price) آخرین کندل ذخیره‌شده در دیتابیس."""
    candle = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=timeframe)
        .order_by("-open_time")
        .first()
    )
    if candle is None:
        candle = MarketCandle.objects.filter(symbol=symbol).order_by("-open_time").first()
    if candle is None:
        return None
    return Decimal(str(candle.high_price)), Decimal(str(candle.low_price))


def process_virtual_trade_tick(trade_id: int, high_p: Decimal, low_p: Decimal) -> str:
    """
    پایش یک معامله مجازی:
    - اگر به TP1 برسد: 1/3 حجم را می‌بندد، سود آن را به پروفایل اضافه می‌کند و SL را روی entry_price (بریک‌ایون) می‌آورد.
    - اگر به SL/BE یا TP نهایی برسد: حجم باقیمانده را می‌بندد و سود/زیان را روی پروفایل ثبت می‌کند.
    """
    def _tick_op():
        with transaction.atomic():
            vt = VirtualTrade.objects.select_for_update().select_related("profile", "decision_log").filter(id=trade_id).first()
            if vt is None or vt.status in ("TP_HIT", "SL_HIT", "BE_HIT", "CLOSED"):
                return "DONE"

            profile = BotProfile.objects.select_for_update().get(id=vt.profile_id)
            point_val = profile.point_value_per_lot or Decimal("1.0000")
            is_buy = vt.side == "BUY"
            
            # 1) بررسی رسیدن به TP1 و اجرای بریک‌ایون + خروج 1/2 حجم
            if (not vt.tp1_hit) and (vt.tp1_price is not None) and (vt.remaining_volume > Decimal("0")):
                reached_tp1 = (high_p >= vt.tp1_price) if is_buy else (low_p <= vt.tp1_price)
                if reached_tp1:
                    partial_vol = (vt.initial_volume / Decimal("2")).quantize(Decimal("0.0001"), rounding=ROUND_DOWN)
                    if partial_vol <= Decimal("0"):
                        partial_vol = vt.remaining_volume
                    partial_vol = min(partial_vol, vt.remaining_volume)

                    leg_pnl = _calc_leg_pnl(vt.side, vt.entry_price, vt.tp1_price, partial_vol, point_val)
                    vt.remaining_volume = max(Decimal("0.0000"), vt.remaining_volume - partial_vol)
                    vt.realized_pnl = (vt.realized_pnl or Decimal("0.00")) + leg_pnl
                    vt.stop_loss = vt.entry_price  # انتقال حد ضرر به نقطه ورود (Break-Even)
                    vt.tp1_hit = True
                    vt.status = "PARTIAL_TP1" if vt.remaining_volume > Decimal("0") else "TP_HIT"
                    if vt.remaining_volume <= Decimal("0"):
                        vt.closed_at = timezone.now()
                    vt.save()
                    _apply_pnl_to_profile(profile, leg_pnl)

            if vt.remaining_volume <= Decimal("0"):
                if vt.decision_log:
                    vt.decision_log.result_status = "WIN" if vt.realized_pnl >= 0 else "LOSS"
                    vt.decision_log.net_profit = vt.realized_pnl
                    vt.decision_log.save(update_fields=["result_status", "net_profit"])
                return "DONE"

            # 2) بررسی حد ضرر (که پس از TP1 روی entry_price یعنی BE قرار دارد)
            hit_sl = (low_p <= vt.stop_loss) if is_buy else (high_p >= vt.stop_loss)
            if hit_sl:
                leg_pnl = _calc_leg_pnl(vt.side, vt.entry_price, vt.stop_loss, vt.remaining_volume, point_val)
                vt.realized_pnl = (vt.realized_pnl or Decimal("0.00")) + leg_pnl
                vt.remaining_volume = Decimal("0.0000")
                vt.closed_at = timezone.now()
                is_be = abs(vt.stop_loss - vt.entry_price) <= Decimal("1e-8")
                vt.status = "BE_HIT" if is_be else "SL_HIT"
                vt.save()
                _apply_pnl_to_profile(profile, leg_pnl)

                if vt.decision_log:
                    vt.decision_log.result_status = "BE" if is_be else "LOSS"
                    vt.decision_log.net_profit = vt.realized_pnl
                    vt.decision_log.save(update_fields=["result_status", "net_profit"])
                return "DONE"

            # 3) بررسی تارگت نهایی
            hit_tp = (high_p >= vt.take_profit) if is_buy else (low_p <= vt.take_profit)
            if hit_tp:
                leg_pnl = _calc_leg_pnl(vt.side, vt.entry_price, vt.take_profit, vt.remaining_volume, point_val)
                vt.realized_pnl = (vt.realized_pnl or Decimal("0.00")) + leg_pnl
                vt.remaining_volume = Decimal("0.0000")
                vt.closed_at = timezone.now()
                vt.status = "TP_HIT"
                vt.save()
                _apply_pnl_to_profile(profile, leg_pnl)

                if vt.decision_log:
                    vt.decision_log.result_status = "WIN" if vt.realized_pnl >= 0 else "LOSS"
                    vt.decision_log.net_profit = vt.realized_pnl
                    vt.decision_log.save(update_fields=["result_status", "net_profit"])
                return "DONE"

            return "OPEN"

    return _run_with_db_retry(_tick_op)


def _monitor_virtual_trade_thread(trade_id: int, symbol: str, timeframe: str, poll_seconds: float = 2.0, max_cycles: int = 1800) -> None:
    close_old_connections()
    sym_lock = _get_symbol_lock(symbol)
    try:
        for _ in range(max_cycles):
            prices = _fetch_latest_market_price(symbol, timeframe)
            if prices is not None:
                with sym_lock:
                    state = process_virtual_trade_tick(trade_id, prices[0], prices[1])
                if state == "DONE":
                    break
            time.sleep(poll_seconds)
    except Exception as exc:
        logger.exception("Error in virtual trade thread #%s (%s): %s", trade_id, symbol, exc)
    finally:
        with _ACTIVE_THREADS_GUARD:
            _ACTIVE_TRADE_THREADS.discard(trade_id)
        close_old_connections()


def dispatch_signal_to_virtual_thread(
    sig: ScalpSignal,
    decision_log: Optional[TradeDecisionLog] = None,
    poll_seconds: float = 2.0,
) -> VirtualTrade:
    """
    هر سیگنال را به صورت مجازی در دیتابیس ثبت می‌کند و مدیریت آن را به یک Thread مجزا می‌سپارد.
    هیچ دستوری به متاتریدر ارسال نمی‌شود.
    """
    vt = open_virtual_trade_from_signal(sig=sig, decision_log=decision_log)
    with _ACTIVE_THREADS_GUARD:
        if vt.id not in _ACTIVE_TRADE_THREADS:
            _ACTIVE_TRADE_THREADS.add(vt.id)
            _EXECUTOR.submit(_monitor_virtual_trade_thread, vt.id, vt.symbol, vt.timeframe, poll_seconds)
    return vt

def _get_current_close_price(vt: VirtualTrade) -> Decimal:
    prices = _fetch_latest_market_price(vt.symbol, vt.timeframe)
    if prices is not None:
        high_p, low_p = prices
        if high_p > Decimal("0") and low_p > Decimal("0"):
            return (high_p + low_p) / Decimal("2")
        if high_p > Decimal("0"):
            return high_p
        if low_p > Decimal("0"):
            return low_p
    return vt.entry_price


def close_all_virtual_trades(reason: str = "MANUAL_FORCE_CLOSE") -> dict:
    """بستن قطعی و فوری تمام پوزیشن‌های مجازی باز (OPEN و PARTIAL_TP1)."""
    def _close_all_op():
        closed_count = 0
        total_closed_pnl = Decimal("0.00")

        with transaction.atomic():
            open_trades = list(
                VirtualTrade.objects.select_for_update()
                .select_related("profile", "decision_log")
                .filter(status__in=["OPEN", "PARTIAL_TP1"])
            )

            for vt in open_trades:
                profile = vt.profile
                if profile is None and vt.profile_id:
                    profile = BotProfile.objects.select_for_update().filter(id=vt.profile_id).first()
                if profile is None:
                    profile = BotProfile.objects.select_for_update().order_by("-id").first()

                point_val = Decimal(str(getattr(profile, "point_value_per_lot", None) or "1.0000"))
                exit_p = _get_current_close_price(vt)

                rem_vol = vt.remaining_volume or Decimal("0.0000")
                if rem_vol > Decimal("0.0000"):
                    leg_pnl = _calc_leg_pnl(vt.side, vt.entry_price, exit_p, rem_vol, point_val)
                    vt.realized_pnl = (vt.realized_pnl or Decimal("0.00")) + leg_pnl
                    total_closed_pnl += leg_pnl
                    if profile is not None:
                        _apply_pnl_to_profile(profile, leg_pnl)

                vt.remaining_volume = Decimal("0.0000")
                vt.status = "CLOSED"
                vt.closed_at = timezone.now()
                vt.save(update_fields=["remaining_volume", "realized_pnl", "status", "closed_at"])

                if vt.decision_log:
                    vt.decision_log.result_status = "WIN" if vt.realized_pnl >= 0 else "LOSS"
                    vt.decision_log.net_profit = vt.realized_pnl
                    vt.decision_log.save(update_fields=["result_status", "net_profit"])

                closed_count += 1

        return {
            "closed_count": closed_count,
            "total_closed_pnl": float(total_closed_pnl.quantize(Decimal("0.01"))),
            "reason": reason,
        }

    return _run_with_db_retry(_close_all_op)