from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import logging
import threading
import time
from typing import Optional

from django.db import OperationalError, close_old_connections, transaction
from django.utils import timezone

from bot_app.models import BotProfile, MarketCandle, TradeDecisionLog, VirtualTrade
from bot_app.services.mt5_service import (
    calculate_position_floating_pnl,
    get_symbol_pricing_specs,
)
from nds_bot.scalp_engine import Direction, ScalpSignal

logger = logging.getLogger(__name__)

_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="nds_sim_worker")
_SYMBOL_LOCKS_GUARD = threading.Lock()
_SYMBOL_LOCKS: dict[str, threading.Lock] = {}
_ACTIVE_TRADE_THREADS: set[int] = set()
_ACTIVE_THREADS_GUARD = threading.Lock()

TWO_DECIMALS = Decimal("0.01")
FOUR_DECIMALS = Decimal("0.0001")
ZERO = Decimal("0.0000")
MONEY_ZERO = Decimal("0.00")


def _get_symbol_lock(symbol: str) -> threading.Lock:
    key = (symbol or "DEFAULT").upper()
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


def _to_decimal(val, default: Decimal = MONEY_ZERO) -> Decimal:
    if val is None or val == "":
        return default
    try:
        d = Decimal(str(val))
        if d.is_nan() or d.is_infinite():
            return default
        return d
    except Exception:
        return default


def _apply_pnl_to_profile(profile: BotProfile, pnl_delta: Decimal) -> None:
    delta = (pnl_delta or MONEY_ZERO).quantize(TWO_DECIMALS, rounding=ROUND_HALF_UP)
    profile.realized_pnl = ((profile.realized_pnl or MONEY_ZERO) + delta).quantize(
        TWO_DECIMALS, rounding=ROUND_HALF_UP
    )
    profile.balance = ((profile.balance or MONEY_ZERO) + delta).quantize(
        TWO_DECIMALS, rounding=ROUND_HALF_UP
    )

    peak = _to_decimal(profile.peak_balance, MONEY_ZERO)
    if profile.balance > peak:
        profile.peak_balance = profile.balance
        peak = profile.balance

    if peak > MONEY_ZERO:
        dd = float((peak - profile.balance) / peak)
        profile.current_drawdown_pct = max(0.0, dd)
    else:
        profile.current_drawdown_pct = 0.0

    profile.save(
        update_fields=[
            "realized_pnl",
            "balance",
            "peak_balance",
            "current_drawdown_pct",
            "updated_at",
        ]
    )


def _get_explicit_point_value(vt: Optional[VirtualTrade], profile: Optional[BotProfile]) -> Optional[Decimal]:
    """در صورت وجود نرخ صریح ارزش هر واحد قیمت برای هر لات، آن را برمی‌گرداند."""
    if vt is not None:
        direct_val = getattr(vt, "point_value_per_lot", None)
        if direct_val is not None and _to_decimal(direct_val) > MONEY_ZERO:
            return _to_decimal(direct_val)

        snap = (
            vt.decision_log.features_snapshot
            if (vt.decision_log and isinstance(vt.decision_log.features_snapshot, dict))
            else {}
        )
        dva_risk = snap.get("dva_risk") if isinstance(snap.get("dva_risk"), dict) else {}
        snap_val = dva_risk.get("point_value_per_lot")
        if snap_val is not None and _to_decimal(snap_val) > MONEY_ZERO:
            return _to_decimal(snap_val)

    if profile is not None:
        prof_val = getattr(profile, "point_value_per_lot", None)
        if prof_val is not None and _to_decimal(prof_val) > MONEY_ZERO:
            p_dec = _to_decimal(prof_val)
            if p_dec != Decimal("1.0000"):
                return p_dec

    return None


def _calc_leg_pnl(
    side: str,
    entry_price: Decimal,
    exit_price: Decimal,
    volume: Decimal,
    point_val: Decimal,
    symbol: Optional[str] = None,
    vt: Optional[VirtualTrade] = None,
    profile: Optional[BotProfile] = None,
) -> Decimal:
    vol = _to_decimal(volume, ZERO)
    entry = _to_decimal(entry_price, ZERO)
    exit_p = _to_decimal(exit_price, ZERO)
    if vol <= ZERO or entry <= ZERO or exit_p <= ZERO:
        return MONEY_ZERO

    explicit_pv = _get_explicit_point_value(vt, profile)
    if explicit_pv is not None:
        price_diff = (exit_p - entry) if (side or "").upper() in ("BUY", "LONG") else (entry - exit_p)
        return (price_diff * vol * explicit_pv).quantize(TWO_DECIMALS, rounding=ROUND_HALF_UP)

    sym = symbol or (vt.symbol if vt is not None else "")
    if sym:
        try:
            pnl = calculate_position_floating_pnl(
                symbol=sym,
                side=side,
                volume=float(vol),
                entry_price=float(entry),
                current_price=float(exit_p),
                mt5_reported_profit=None,
            )
            if pnl is not None:
                return _to_decimal(pnl, MONEY_ZERO).quantize(TWO_DECIMALS, rounding=ROUND_HALF_UP)
        except Exception:
            pass

    pv = point_val
    if vt is not None and getattr(vt, "point_value_per_lot", None):
        pv = _to_decimal(vt.point_value_per_lot, point_val)
    elif profile is not None and getattr(profile, "point_value_per_lot", None):
        p_dec = _to_decimal(profile.point_value_per_lot, point_val)
        if p_dec != Decimal("1.0000"):
            pv = p_dec

    price_diff = (exit_p - entry) if (side or "").upper() in ("BUY", "LONG") else (entry - exit_p)
    return (price_diff * vol * pv).quantize(TWO_DECIMALS, rounding=ROUND_HALF_UP)


def _get_or_create_bot_profile(sig: ScalpSignal) -> BotProfile:
    """انتخاب پروفایل فعال یا ساخت پروفایل پیش‌فرض هماهنگ با موجودی اولیه."""
    initial_bal = MONEY_ZERO
    if isinstance(sig.math_metrics, dict):
        initial_bal = _to_decimal(sig.math_metrics.get("dva_account_balance"), Decimal("100.00"))
    if initial_bal <= MONEY_ZERO:
        initial_bal = Decimal("100.00")

    def _op():
        with transaction.atomic():
            profile = (
                BotProfile.objects.select_for_update()
                .filter(is_active=True)
                .order_by("-updated_at", "-id")
                .first()
            )
            if profile is None:
                profile = BotProfile.objects.select_for_update().order_by("-id").first()

            if profile is None:
                profile = BotProfile.objects.create(
                    name="NDS_SUPER_SCALP_BOT",
                    initial_balance=initial_bal,
                    balance=initial_bal,
                    peak_balance=initial_bal,
                    is_active=True,
                )
            return profile

    return _run_with_db_retry(_op)


def open_virtual_trade_from_signal(
    sig: ScalpSignal,
    decision_log: Optional[TradeDecisionLog] = None,
) -> VirtualTrade:
    """ثبت ورود مجازی در دیتابیس بدون ارسال هیچ دستوری به متاتریدر."""
    side = "BUY" if sig.direction == Direction.LONG else "SELL"
    entry_d = _to_decimal(sig.entry_price, ZERO)
    sl_d = _to_decimal(sig.stop_loss, ZERO)
    tp_d = _to_decimal(sig.take_profit_z, ZERO)

    tp1_raw = None
    if isinstance(sig.chart_annotations, dict) and isinstance(sig.chart_annotations.get("tp1"), dict):
        tp1_raw = sig.chart_annotations["tp1"].get("price")
    if tp1_raw is None and isinstance(sig.math_metrics, dict):
        tp1_raw = sig.math_metrics.get("level_864")
    tp1_d = _to_decimal(tp1_raw) if tp1_raw is not None else None
    if tp1_d is not None and tp1_d <= ZERO:
        tp1_d = None

    raw_vol = max(float(sig.lot_size or 0.01), 0.01)
    vol_d = _to_decimal(raw_vol, Decimal("0.0100")).quantize(FOUR_DECIMALS, rounding=ROUND_HALF_UP)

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
                    realized_pnl=MONEY_ZERO,
                    status="OPEN",
                )
                return vt

    return _run_with_db_retry(_create_op)


def _fetch_latest_market_price(symbol: str, timeframe: str, side: str = "BUY"):
    """بازگرداندن (high_price, low_price, exit_price) بر اساس جهت معامله و آخرین کندل."""
    is_buy = (side or "").upper() in ("BUY", "LONG")
    live_price = None
    try:
        specs = get_symbol_pricing_specs(symbol) or {}
        bid = _to_decimal(specs.get("bid"), ZERO)
        ask = _to_decimal(specs.get("ask"), ZERO)
        chosen = bid if is_buy else ask
        if chosen > ZERO:
            live_price = chosen
        elif (ask if is_buy else bid) > ZERO:
            live_price = ask if is_buy else bid
    except Exception:
        live_price = None

    candle = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=timeframe)
        .order_by("-open_time", "-id")
        .first()
    )
    if candle is None:
        candle = MarketCandle.objects.filter(symbol=symbol).order_by("-open_time", "-id").first()

    if candle is None:
        if live_price is not None:
            return live_price, live_price, live_price
        return None

    high_p = _to_decimal(candle.high_price, ZERO)
    low_p = _to_decimal(candle.low_price, ZERO)
    close_p = _to_decimal(candle.close_price, ZERO) if candle.close_price is not None else None
    exit_price = live_price if live_price is not None else close_p
    return high_p, low_p, exit_price


def _calc_partial_tp1_volume(initial_vol: Decimal, remaining_vol: Decimal) -> Decimal:
    """محاسبه حجم خروج در TP1 بدون باقی ماندن خُرده‌حجم ناخواسته."""
    rem = _to_decimal(remaining_vol, ZERO)
    init = _to_decimal(initial_vol, ZERO)
    if rem <= ZERO:
        return ZERO
    if init <= Decimal("0.01"):
        return rem

    half_vol = (init / Decimal("2")).quantize(FOUR_DECIMALS, rounding=ROUND_DOWN)
    if half_vol <= ZERO:
        return rem

    leftover = rem - half_vol
    if ZERO < leftover < Decimal("0.01"):
        return rem
    return min(half_vol, rem)


def process_virtual_trade_tick(trade_id: int, high_p: Decimal, low_p: Decimal) -> str:
    """
    پایش یک معامله مجازی:
    - اگر به TP1 برسد: نیمی از حجم را می‌بندد، سود آن را به پروفایل اضافه می‌کند و SL را روی entry_price (بریک‌ایون) می‌آورد.
    - در تیک‌های بعدی اگر به SL/BE یا TP نهایی برسد، حجم باقیمانده را می‌بندد و سود/زیان را روی پروفایل ثبت می‌کند.
    """
    def _tick_op():
        with transaction.atomic():
            vt = (
                VirtualTrade.objects.select_for_update()
                .select_related("profile", "decision_log")
                .filter(id=trade_id)
                .first()
            )
            if vt is None or vt.status in ("TP_HIT", "SL_HIT", "BE_HIT", "CLOSED"):
                return "DONE"

            profile = BotProfile.objects.select_for_update().get(id=vt.profile_id)
            point_val = _to_decimal(profile.point_value_per_lot, Decimal("1.0000"))
            is_buy = (vt.side or "").upper() in ("BUY", "LONG")
            rem_vol = _to_decimal(vt.remaining_volume, ZERO)

            if rem_vol <= ZERO:
                vt.remaining_volume = ZERO
                vt.status = "CLOSED"
                vt.closed_at = vt.closed_at or timezone.now()
                vt.save(update_fields=["remaining_volume", "status", "closed_at"])
                return "DONE"

            # 1) بررسی رسیدن به TP1 و اجرای بریک‌ایون + خروج جزئی
            if (not vt.tp1_hit) and (vt.tp1_price is not None) and (_to_decimal(vt.tp1_price) > ZERO):
                tp1_d = _to_decimal(vt.tp1_price)
                reached_tp1 = (high_p >= tp1_d) if is_buy else (low_p <= tp1_d)
                if reached_tp1:
                    partial_vol = _calc_partial_tp1_volume(_to_decimal(vt.initial_volume), rem_vol)
                    leg_pnl = _calc_leg_pnl(
                        side=vt.side,
                        entry_price=_to_decimal(vt.entry_price),
                        exit_price=tp1_d,
                        volume=partial_vol,
                        point_val=point_val,
                        symbol=vt.symbol,
                        vt=vt,
                        profile=profile,
                    )
                    new_rem = max(ZERO, (rem_vol - partial_vol).quantize(FOUR_DECIMALS, rounding=ROUND_HALF_UP))
                    vt.remaining_volume = new_rem
                    vt.realized_pnl = ((vt.realized_pnl or MONEY_ZERO) + leg_pnl).quantize(
                        TWO_DECIMALS, rounding=ROUND_HALF_UP
                    )
                    vt.stop_loss = vt.entry_price
                    vt.tp1_hit = True

                    if new_rem <= ZERO:
                        vt.remaining_volume = ZERO
                        vt.status = "TP_HIT"
                        vt.closed_at = timezone.now()
                        vt.save()
                        _apply_pnl_to_profile(profile, leg_pnl)

                        if vt.decision_log:
                            vt.decision_log.result_status = "WIN" if vt.realized_pnl >= MONEY_ZERO else "LOSS"
                            vt.decision_log.net_profit = vt.realized_pnl
                            vt.decision_log.save(update_fields=["result_status", "net_profit"])
                        return "DONE"

                    vt.status = "PARTIAL_TP1"
                    vt.save()
                    _apply_pnl_to_profile(profile, leg_pnl)
                    return "OPEN"

            # 2) بررسی حد ضرر (که پس از TP1 روی entry_price یعنی BE قرار دارد)
            sl_d = _to_decimal(vt.stop_loss, ZERO)
            if sl_d > ZERO:
                hit_sl = (low_p <= sl_d) if is_buy else (high_p >= sl_d)
                if hit_sl:
                    leg_pnl = _calc_leg_pnl(
                        side=vt.side,
                        entry_price=_to_decimal(vt.entry_price),
                        exit_price=sl_d,
                        volume=rem_vol,
                        point_val=point_val,
                        symbol=vt.symbol,
                        vt=vt,
                        profile=profile,
                    )
                    vt.realized_pnl = ((vt.realized_pnl or MONEY_ZERO) + leg_pnl).quantize(
                        TWO_DECIMALS, rounding=ROUND_HALF_UP
                    )
                    vt.remaining_volume = ZERO
                    vt.closed_at = timezone.now()
                    is_be = abs(sl_d - _to_decimal(vt.entry_price)) <= Decimal("1e-8")
                    vt.status = "BE_HIT" if is_be else "SL_HIT"
                    vt.save()
                    _apply_pnl_to_profile(profile, leg_pnl)

                    if vt.decision_log:
                        vt.decision_log.result_status = "BE" if is_be else "LOSS"
                        vt.decision_log.net_profit = vt.realized_pnl
                        vt.decision_log.save(update_fields=["result_status", "net_profit"])
                    return "DONE"

            # 3) بررسی تارگت نهایی
            tp_d = _to_decimal(vt.take_profit, ZERO)
            if tp_d > ZERO:
                hit_tp = (high_p >= tp_d) if is_buy else (low_p <= tp_d)
                if hit_tp:
                    leg_pnl = _calc_leg_pnl(
                        side=vt.side,
                        entry_price=_to_decimal(vt.entry_price),
                        exit_price=tp_d,
                        volume=rem_vol,
                        point_val=point_val,
                        symbol=vt.symbol,
                        vt=vt,
                        profile=profile,
                    )
                    vt.realized_pnl = ((vt.realized_pnl or MONEY_ZERO) + leg_pnl).quantize(
                        TWO_DECIMALS, rounding=ROUND_HALF_UP
                    )
                    vt.remaining_volume = ZERO
                    vt.closed_at = timezone.now()
                    vt.status = "TP_HIT"
                    vt.save()
                    _apply_pnl_to_profile(profile, leg_pnl)

                    if vt.decision_log:
                        vt.decision_log.result_status = "WIN" if vt.realized_pnl >= MONEY_ZERO else "LOSS"
                        vt.decision_log.net_profit = vt.realized_pnl
                        vt.decision_log.save(update_fields=["result_status", "net_profit"])
                    return "DONE"

            return "OPEN"

    return _run_with_db_retry(_tick_op)


def _monitor_virtual_trade_thread(
    trade_id: int,
    symbol: str,
    timeframe: str,
    side: str = "BUY",
    poll_seconds: float = 2.0,
    max_cycles: int = 1800,
) -> None:
    close_old_connections()
    sym_lock = _get_symbol_lock(symbol)
    try:
        for _ in range(max_cycles):
            prices = _fetch_latest_market_price(symbol, timeframe, side=side)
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
            _EXECUTOR.submit(
                _monitor_virtual_trade_thread,
                vt.id,
                vt.symbol,
                vt.timeframe,
                vt.side,
                poll_seconds,
            )
    return vt


def _get_current_close_price(vt: VirtualTrade) -> Decimal:
    prices = _fetch_latest_market_price(vt.symbol, vt.timeframe, side=vt.side)
    if prices is not None:
        high_p, low_p, exit_price = prices
        if exit_price is not None and exit_price > Decimal("0"):
            return exit_price
        if high_p > Decimal("0") and low_p > Decimal("0"):
            return (high_p + low_p) / Decimal("2")
        if high_p > Decimal("0"):
            return high_p
        if low_p > Decimal("0"):
            return low_p
    return _to_decimal(vt.entry_price, ZERO)


def close_all_virtual_trades(reason: str = "MANUAL_FORCE_CLOSE") -> dict:
    """بستن قطعی و فوری تمام پوزیشن‌های مجازی باز (OPEN و PARTIAL_TP1)."""
    def _close_all_op():
        closed_count = 0
        total_closed_pnl = MONEY_ZERO

        with transaction.atomic():
            open_trades = list(
                VirtualTrade.objects.select_for_update()
                .select_related("profile", "decision_log")
                .filter(status__in=["OPEN", "PARTIAL_TP1"])
            )

            for vt in open_trades:
                profile = None
                if vt.profile_id:
                    profile = BotProfile.objects.select_for_update().filter(id=vt.profile_id).first()
                if profile is None:
                    profile = (
                        BotProfile.objects.select_for_update()
                        .filter(is_active=True)
                        .order_by("-updated_at", "-id")
                        .first()
                        or BotProfile.objects.select_for_update().order_by("-id").first()
                    )

                point_val = _to_decimal(getattr(profile, "point_value_per_lot", None), Decimal("1.0000"))
                exit_p = _get_current_close_price(vt)

                rem_vol = _to_decimal(vt.remaining_volume, ZERO)
                if rem_vol > ZERO:
                    leg_pnl = _calc_leg_pnl(
                        side=vt.side,
                        entry_price=_to_decimal(vt.entry_price),
                        exit_price=exit_p,
                        volume=rem_vol,
                        point_val=point_val,
                        symbol=vt.symbol,
                        vt=vt,
                        profile=profile,
                    )
                    vt.realized_pnl = ((vt.realized_pnl or MONEY_ZERO) + leg_pnl).quantize(
                        TWO_DECIMALS, rounding=ROUND_HALF_UP
                    )
                    total_closed_pnl = (total_closed_pnl + leg_pnl).quantize(
                        TWO_DECIMALS, rounding=ROUND_HALF_UP
                    )
                    if profile is not None:
                        _apply_pnl_to_profile(profile, leg_pnl)

                vt.remaining_volume = ZERO
                vt.status = "CLOSED"
                vt.closed_at = timezone.now()
                vt.save(update_fields=["remaining_volume", "realized_pnl", "status", "closed_at"])

                if vt.decision_log:
                    vt.decision_log.result_status = "WIN" if vt.realized_pnl >= MONEY_ZERO else "LOSS"
                    vt.decision_log.net_profit = vt.realized_pnl
                    vt.decision_log.save(update_fields=["result_status", "net_profit"])

                closed_count += 1

        return {
            "closed_count": closed_count,
            "total_closed_pnl": float(total_closed_pnl.quantize(TWO_DECIMALS, rounding=ROUND_HALF_UP)),
            "reason": reason,
        }

    return _run_with_db_retry(_close_all_op)