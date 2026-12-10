import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, Optional, TypeVar
from collections import defaultdict

import MetaTrader5 as mt5
import numpy as np
from decouple import config

from bot_app.models import MarketType, TelegramUser, TradeJournal
from bot_app.utils.time_frame_helper import TIMEFRAME_TO_MT5_TIMEFRAME

logger = logging.getLogger(__name__)
CURENCY_UNIT = config("CURENCY_UNIT", default="$")
MT5_PATH = config("MT5_PATH", default=None)

T = TypeVar("T")

ERROR_CANNOT_CONNECT_TO_METATRADER = (
    "🚨 **خطا در اتصال به MetaTrader 5!**\n\n"
    "❌ امکان برقراری ارتباط با نرم‌افزار متاتریدر وجود ندارد.\n"
    "لطفاً مطمئن شوید MT5 باز و به حساب متصل است."
)


class NetworkAndMT5Guard:
    """
    لایه حفاظت و مدیریت خطای شبکه و اتصال متاتریدر ۵:
    - Retry با تاخیر نمایی (Exponential Backoff + Jitter)
    - Circuit Breaker برای جلوگیری از ارسال درخواست‌های پیاپی هنگام قطعی
    - بررسی سلامت اتصال MT5 و بازیابی خودکار نشست (Auto-Reconnect)
    """

    def __init__(
        self,
        max_retries: int = 4,
        base_backoff: float = 1.5,
        max_backoff: float = 30.0,
        circuit_failure_threshold: int = 5,
        circuit_reset_seconds: float = 60.0,
    ) -> None:
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.max_backoff = max_backoff
        self.circuit_failure_threshold = circuit_failure_threshold
        self.circuit_reset_seconds = circuit_reset_seconds

        self.consecutive_failures: int = 0
        self.circuit_open_until: float = 0.0

    def _check_circuit(self) -> None:
        now = time.time()
        if self.consecutive_failures >= self.circuit_failure_threshold:
            if now < self.circuit_open_until:
                wait_left = round(self.circuit_open_until - now, 1)
                raise ConnectionError(
                    f"Circuit Breaker باز است؛ تلاش مجدد تا {wait_left} ثانیه دیگر مسدود است."
                )
            logger.info("Circuit Breaker وارد حالت Half-Open شد؛ تست اتصال مجدد...")

    def _record_success(self) -> None:
        if self.consecutive_failures > 0:
            logger.info("اتصال MT5/شبکه بازیابی شد؛ شمارنده خطا صفر شد.")
        self.consecutive_failures = 0
        self.circuit_open_until = 0.0

    def _record_failure(self, err: Exception) -> None:
        self.consecutive_failures += 1
        logger.warning(
            f"خطای اتصال/MT5 ({self.consecutive_failures}/{self.circuit_failure_threshold}): {err}"
        )
        if self.consecutive_failures >= self.circuit_failure_threshold:
            self.circuit_open_until = time.time() + self.circuit_reset_seconds
            logger.error(
                f"Circuit Breaker باز شد! توقف موقت به مدت {self.circuit_reset_seconds} ثانیه."
            )

    def execute_with_retry(self, func: Callable[[], T], operation_name: str = "mt5_op") -> T:
        self._check_circuit()
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                res = func()
                self._record_success()
                return res
            except Exception as exc:
                last_exc = exc
                self._record_failure(exc)
                if attempt == self.max_retries:
                    break
                delay = min(self.base_backoff * (2 ** (attempt - 1)), self.max_backoff)
                jitter = float(np.random.uniform(0.1, 0.5))
                sleep_time = round(delay + jitter, 2)
                logger.warning(
                    f"[{operation_name}] تلاش {attempt}/{self.max_retries} ناموفق؛ انتظار {sleep_time}s..."
                )
                time.sleep(sleep_time)

        raise ConnectionError(
            f"عملیات [{operation_name}] پس از {self.max_retries} تلاش ناموفق ماند."
        ) from last_exc

    def ensure_mt5_connected(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
    ) -> bool:
        def _connect() -> bool:
            term_info = mt5.terminal_info()
            if term_info is None or not getattr(term_info, "connected", False):
                mt5.shutdown()
                init_kwargs = {"path": MT5_PATH} if MT5_PATH else {}
                if not mt5.initialize(**init_kwargs):
                    raise ConnectionError(f"عدم موفقیت در initialize متاتریدر: {mt5.last_error()}")
                if login and password and server:
                    if not mt5.login(login=login, password=password, server=server):
                        raise ConnectionError(f"عدم موفقیت در لاگین MT5: {mt5.last_error()}")
                term_info = mt5.terminal_info()
                if term_info is None or not getattr(term_info, "connected", False):
                    raise ConnectionError("ترمینال MT5 به سرور متصل نیست.")
            return True

        return self.execute_with_retry(_connect, operation_name="MT5_Connection_HealthCheck")


GLOBAL_NETWORK_GUARD = NetworkAndMT5Guard()

_mt5_lock = threading.Lock()
_mt5_connected = False


def start_mt5_connection() -> bool:
    """فراخوانی تک‌باره هنگام بالا آمدن ربات/برنامه"""
    global _mt5_connected
    with _mt5_lock:
        init_kwargs = {"path": MT5_PATH} if MT5_PATH else {}
        if not mt5.initialize(**init_kwargs):
            logger.critical("Failed to initialize MT5 on startup. Error: %s", mt5.last_error())
            _mt5_connected = False
            return False

        _mt5_connected = True
        logger.info("MT5 connection established successfully at startup.")

        sync_thread = threading.Thread(target=_broker_sync_worker, daemon=True)
        sync_thread.start()
        logger.info("🚀 Broker sync thread spawned in background.")
        return True


def stop_mt5_connection():
    """فراخوانی هنگام shutdown برنامه"""
    global _mt5_connected
    with _mt5_lock:
        mt5.shutdown()
        _mt5_connected = False
        logger.info("MT5 connection closed (application shutdown).")


def _ensure_connected() -> bool:
    """بررسی و بازیابی خودکار اتصال متاتریدر با گارد"""
    global _mt5_connected
    try:
        ok = GLOBAL_NETWORK_GUARD.ensure_mt5_connected()
        _mt5_connected = bool(ok)
        return bool(ok)
    except Exception as exc:
        logger.error("MT5 reconnect attempt failed via guard: %s", exc)
        _mt5_connected = False
        return False


class mt5_session:
    def __enter__(self):
        _mt5_lock.acquire()
        return _ensure_connected()

    def __exit__(self, exc_type, exc_val, exc_tb):
        _mt5_lock.release()
        return False


def fetch_mt5_rates_guarded(
    symbol: str,
    timeframe: int | str,
    count: int = 2500,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
):
    """دریافت کندل‌های OHLCV از MT5 همراه با گارد Retry/CircuitBreaker و تبدیل به DataFrame."""
    import pandas as pd

    if isinstance(timeframe, str):
        tf_code = TIMEFRAME_TO_MT5_TIMEFRAME.get(timeframe, mt5.TIMEFRAME_M1)
    else:
        tf_code = timeframe

    with mt5_session() as ok:
        if not ok:
            raise ConnectionError(ERROR_CANNOT_CONNECT_TO_METATRADER)

        def _pull():
            if login and password and server:
                GLOBAL_NETWORK_GUARD.ensure_mt5_connected(login=login, password=password, server=server)
            if not mt5.symbol_select(symbol, True):
                raise ConnectionError(f"نماد {symbol} در MT5 انتخاب نشد: {mt5.last_error()}")
            rates = mt5.copy_rates_from_pos(symbol, tf_code, 0, count)
            if rates is None or len(rates) == 0:
                raise ConnectionError(f"دیتایی برای {symbol} دریافت نشد: {mt5.last_error()}")
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s")
            df.set_index("time", inplace=True)
            df.rename(columns={"tick_volume": "volume"}, inplace=True)
            if "volume" not in df.columns:
                df["volume"] = 0.0
            return df[["open", "high", "low", "close", "volume"]].copy()

        return GLOBAL_NETWORK_GUARD.execute_with_retry(_pull, operation_name=f"MT5_Fetch_{symbol}_{count}")


def _broker_sync_worker():
    with mt5_session() as ok:
        if not ok:
            logger.error(ERROR_CANNOT_CONNECT_TO_METATRADER + " For Sync Worker!!!")
            return None
        try:
            utc_from = datetime(2015, 1, 1, tzinfo=timezone.utc)
            utc_to = datetime.now(timezone.utc) + timedelta(days=2)

            deals = mt5.history_deals_get(utc_from, utc_to)
            if deals is None:
                logger.warning(f"⚠️ No history deals found or error: {mt5.last_error()}")
                return None

            user = TelegramUser.objects.filter(is_blocked=False).first()
            if not user:
                logger.error("❌ No TelegramUser found in database to assign trades!")
                return None

            pending_trades = TradeJournal.objects.filter(result="PENDING")
            synced_count = 0

            closing_deals = defaultdict(list)
            opening_deals = defaultdict(list)
            for deal in deals:
                if deal.type not in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
                    continue
                if deal.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY, mt5.DEAL_ENTRY_INOUT):
                    closing_deals[deal.position_id].append(deal)
                elif deal.entry == mt5.DEAL_ENTRY_IN:
                    opening_deals[deal.position_id].append(deal)

            def _wavg(ds):
                vol = sum((Decimal(str(d.volume)) for d in ds), Decimal("0"))
                if vol <= 0:
                    return Decimal(str(ds[-1].price))
                return sum((Decimal(str(d.price)) * Decimal(str(d.volume)) for d in ds), Decimal("0")) / vol

            for ticket, pos_deals in closing_deals.items():
                if TradeJournal.objects.filter(position_id=ticket).exists() and (
                    not pending_trades.filter(position_id=ticket).exists()
                ):
                    continue

                # اگر بخشی از پوزیشن هنوز باز است، رد شو
                if mt5.positions_get(ticket=ticket):
                    continue

                in_deals = opening_deals.get(ticket, [])
                all_deals = pos_deals + in_deals
                last_deal = max(pos_deals, key=lambda d: d.time)

                total_volume = sum((Decimal(str(d.volume)) for d in pos_deals), Decimal("0"))
                gross_profit = sum((Decimal(str(d.profit)) for d in all_deals), Decimal("0"))
                commission = sum((Decimal(str(d.commission)) for d in all_deals), Decimal("0"))
                swap = sum((Decimal(str(d.swap)) for d in all_deals), Decimal("0"))

                exit_price = _wavg(pos_deals)
                exit_time = datetime.fromtimestamp(last_deal.time, tz=timezone.utc)

                if in_deals:
                    first_in = min(in_deals, key=lambda d: d.time)
                    entry_price = _wavg(in_deals)
                    entry_time = datetime.fromtimestamp(first_in.time, tz=timezone.utc)
                    trade_type = "BUY" if first_in.type == mt5.DEAL_TYPE_BUY else "SELL"
                else:
                    # دیل ورود پیدا نشد: دیل بستن خلاف جهت پوزیشن است
                    entry_price, entry_time = exit_price, exit_time
                    trade_type = "SELL" if last_deal.type == mt5.DEAL_TYPE_BUY else "BUY"

                if gross_profit > 0:
                    result = "WIN"
                elif gross_profit < 0:
                    result = "LOSS"
                else:
                    result = "BE"

                TradeJournal.objects.update_or_create(
                    position_id=ticket,
                    defaults=dict(
                        user=user,
                        symbol=last_deal.symbol,
                        market_type=MarketType.FOREX,
                        trade_type=trade_type,
                        volume=total_volume,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        profit=gross_profit,          # ناخالص؛ کمیسیون و سواپ جدا در net_profit لحاظ می‌شود
                        commission=commission,
                        swap=swap,
                        result=result,
                        notes="همگام‌سازی ساده از متاتریدر",
                        entry_time=entry_time,
                        exit_time=exit_time,
                        is_active=True,
                    ),
                )
                synced_count += 1

            logger.info(f"🎉 Broker background sync completed. {synced_count} new trades added.")
        except Exception as e:
            logger.exception(f"❌ Error in broker background sync worker: {e}")


def get_forex_price(symbol: str) -> float | None:
    """دریافت قیمت لحظه‌ای Bid از متاتریدر ۵"""
    with mt5_session() as ok:
        if not ok:
            logger.error("Failed to get forex price for %s, error code: %s", symbol, mt5.last_error())
            return None

        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.warning("Symbol %s not found in MetaTrader 5", symbol)
            return None

        if not symbol_info.select:
            if not mt5.symbol_select(symbol, True):
                logger.error("Failed to select symbol %s in Market Watch", symbol)
                return None

        tick = mt5.symbol_info_tick(symbol)
        if tick is None or tick.bid == 0:
            logger.warning("Failed to get tick for %s, error code: %s", symbol, mt5.last_error())
            return None

        return float(tick.bid)

_broker_spread_cache: dict[str, float] = {}

def clear_broker_spread_cache(symbol: str | None = None) -> None:
    """پاک‌سازی کش اسپرد نماد خاص یا کل کش در صورت نیاز."""
    if symbol:
        _broker_spread_cache.pop(symbol.strip().upper(), None)
    else:
        _broker_spread_cache.clear()


def _get_broker_spread_price(symbol: str) -> float:
    """دریافت اسپرد لحظه‌ای نماد از MT5 به واحد قیمت و کش کردن آن تا فقط یک بار دریافت شود."""
    sym_key = symbol
    if sym_key in _broker_spread_cache:
        return _broker_spread_cache[sym_key]

    spread_price = 0.0
    with mt5_session() as ok:
        if not ok:
            return 0.0

        resolved_symbol = get_or_find_symbol(symbol)
        symbol_info = mt5.symbol_info(resolved_symbol)
        if symbol_info is None:
            return 0.0

        if not symbol_info.visible and not mt5.symbol_select(resolved_symbol, True):
            return 0.0

        tick = mt5.symbol_info_tick(resolved_symbol)
        point = float(getattr(symbol_info, "point", 0.0) or 0.0)
        spread_points = getattr(symbol_info, "spread", None)

        if tick is not None and getattr(tick, "ask", 0.0) and getattr(tick, "bid", 0.0):
            diff = float(tick.ask) - float(tick.bid)
            if diff > 0:
                spread_price = diff
        elif spread_points is not None and point > 0:
            spread_price = max(float(spread_points) * point, 0.0)

    _broker_spread_cache[sym_key] = spread_price
    return spread_price

def get_or_find_symbol(target_symbol):
    """پیدا کردن نام صحیح نماد با استفاده از مارکت واچ"""
    target_symbol_upper = target_symbol.strip().upper()
    symbol_info = mt5.symbol_info(target_symbol) or mt5.symbol_info(target_symbol_upper)
    if symbol_info is not None:
        actual_name = symbol_info.name
        if not symbol_info.visible:
            mt5.symbol_select(actual_name, True)
        return actual_name
    return target_symbol


def get_rates_data(symbol: str, timeframe: str, limit: int = 2500):
    """دریافت کندل‌های اخیر نماد با گارد شبکه/اتصال"""
    logger.info("Fetching Data rates for Symbol: %s, Timeframe: %s, Limit: %s", symbol, timeframe, limit)
    with mt5_session() as ok:
        if not ok:
            logger.error("Failed to fetch data rates for %s, error code: %s", symbol, mt5.last_error())
            return False, ERROR_CANNOT_CONNECT_TO_METATRADER

        def _fetch():
            interval = TIMEFRAME_TO_MT5_TIMEFRAME.get(timeframe, mt5.TIMEFRAME_M30)
            rates = mt5.copy_rates_from_pos(symbol, interval, 0, limit)
            if rates is None or len(rates) == 0:
                raise ConnectionError(f"No candle data returned for {symbol} ({timeframe})")
            return rates

        try:
            rates = GLOBAL_NETWORK_GUARD.execute_with_retry(
                _fetch, operation_name=f"get_rates_data_{symbol}_{timeframe}"
            )
            logger.info("Successfully fetched %s candles for %s", len(rates), symbol)
            return rates, "✅ **داده‌های کندل‌ها با موفقیت دریافت شد.**"
        except Exception as e:
            logger.exception("Exception during get_rates_data (%s): %s", symbol, e)
            return False, f"🚨 **خطا در دریافت داده‌ها:**\n`{e}`"


def execute_trade(
    symbol: str,
    action: str,
    lot: float = 0.01,
    entry_price="MARKET",
    sl_price: float = 0.0,
    tp_price: float = 0.0,
    telegram_id: int | None = None,
    username: str | None = None,
):
    """اجرا یا ثبت سفارش معاملاتی (Market / Pending) همراه با ثبت مشخصات کاربر تلگرام"""
    logger.info(
        "Initiating trade - User: %s (%s), Symbol: %s, Action: %s, Lot: %s, Price: %s, SL: %s, TP: %s",
        telegram_id,
        username,
        symbol,
        action,
        lot,
        entry_price,
        sl_price,
        tp_price,
    )

    if lot > 10.0:
        return False, "❌ حجم معامله بیش از حد مجاز است (حداکثر ۱۰ لات).", None

    with mt5_session() as ok:
        if not ok:
            return False, ERROR_CANNOT_CONNECT_TO_METATRADER, None

        try:
            if not mt5.symbol_select(symbol, True):
                return False, f"⚠️ **نماد `{symbol}` در لیست Market Watch فعال نیست.**", None

            tick = mt5.symbol_info_tick(symbol)
            symbol_info = mt5.symbol_info(symbol)

            if tick is None or symbol_info is None:
                return False, f"⚠️ **خطا در دریافت قیمت لحظه‌ای نماد `{symbol}`!**", None

            is_buy = action.upper() == "BUY"

            if entry_price == "MARKET":
                trade_action_type = mt5.TRADE_ACTION_DEAL
                trade_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
                execution_price = tick.ask if is_buy else tick.bid
            else:
                trade_action_type = mt5.TRADE_ACTION_PENDING
                execution_price = float(entry_price)
                current_market_price = tick.ask if is_buy else tick.bid

                if is_buy:
                    trade_type = (
                        mt5.ORDER_TYPE_BUY_LIMIT
                        if execution_price < current_market_price
                        else mt5.ORDER_TYPE_BUY_STOP
                    )
                else:
                    trade_type = (
                        mt5.ORDER_TYPE_SELL_LIMIT
                        if execution_price > current_market_price
                        else mt5.ORDER_TYPE_SELL_STOP
                    )

            rr_ratio = None
            if sl_price > 0 and tp_price > 0:
                risk = abs(execution_price - sl_price)
                reward = abs(tp_price - execution_price)
                if risk > 0:
                    rr_ratio = reward / risk

            trade_comment = f"TG:{telegram_id}" if telegram_id else "TG Bot Trade"

            request = {
                "action": trade_action_type,
                "symbol": symbol,
                "volume": float(lot),
                "type": trade_type,
                "price": round(execution_price, symbol_info.digits),
                "sl": round(sl_price, symbol_info.digits) if sl_price > 0 else 0.0,
                "tp": round(tp_price, symbol_info.digits) if tp_price > 0 else 0.0,
                "deviation": 20,
                "magic": telegram_id if telegram_id else 100000,
                "comment": trade_comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_FOK,
            }

            result = mt5.order_send(request)

            if result is None:
                return False, "🚨 **خطای غیرمنتظره:** هیچ پاسخی از سرور متاتریدر دریافت نشد.", rr_ratio

            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(
                    "Trade failed for %s (User %s). Retcode: %s, Comment: %s",
                    symbol,
                    telegram_id,
                    result.retcode,
                    result.comment,
                )
                return (
                    False,
                    f"🚨 **خطا در ثبت معامله در بروکر!**\n\n❌ **علت:** `{result.comment}`\n🔢 **کد خطا:** `{result.retcode}`",
                    rr_ratio,
                )

            action_icon = "🟢" if is_buy else "🔴"
            rr_text = f"`1:{rr_ratio:.2f}`" if rr_ratio else "`نامشخص`"

            return (
                True,
                f"🎯 **سفارش با موفقیت ثبت شد**\n\n"
                f"📌 **نماد:** `{symbol}`\n"
                f"📊 **نوع:** {action_icon} `{action.upper()}`\n"
                f"📦 **حجم:** `{lot}`\n"
                f"💵 **قیمت اجرا:** `{round(execution_price, symbol_info.digits)}`\n"
                f"🛑 **حد زیان (SL):** `{sl_price if sl_price > 0 else 'تعیین نشده'}`\n"
                f"🎯 **حد سود (TP):** `{tp_price if tp_price > 0 else 'تعیین نشده'}`\n"
                f"⚖️ **نسبت R/R:** {rr_text}",
                rr_ratio,
            )

        except Exception as e:
            logger.exception("Unexpected error during trade execution for user %s: %s", telegram_id, e)
            return False, f"🚨 **خطایی در فرآیند اجرای معامله رخ داد:**\n`{e}`", None


def close_all_positions():
    """بستن یکجای تمام پوزیشن‌های باز"""
    logger.info("Request received to close ALL open positions.")
    with mt5_session() as ok:
        if not ok:
            return ERROR_CANNOT_CONNECT_TO_METATRADER

        positions = mt5.positions_get()
        if not positions:
            return "📭 <b>هیچ پوزیشن بازی جهت بستن یافت نشد.</b>"

        total_positions = len(positions)
        closed_count = 0
        total_closed_profit = 0.0
        details = []

        for pos in positions:
            pos_profit = getattr(pos, "profit", 0.0)
            action = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            tick = mt5.symbol_info_tick(pos.symbol)
            symbol_info = mt5.symbol_info(pos.symbol)

            if not tick or not symbol_info:
                details.append(f"❌ <code>{pos.ticket}</code> ({pos.symbol}): عدم دریافت قیمت لحظه‌ای")
                continue

            price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "position": pos.ticket,
                "symbol": pos.symbol,
                "volume": pos.volume,
                "type": action,
                "price": price,
                "deviation": 20,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_FOK,
            }
            res = mt5.order_send(req)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                closed_count += 1
                total_closed_profit += pos_profit
                p_icon = "🟢" if pos_profit >= 0 else "🔴"
                details.append(
                    f"✅ <code>{pos.ticket}</code> ({pos.symbol}) | {p_icon} <code>{pos_profit:.2f}{CURENCY_UNIT}</code>"
                )
            else:
                comment = res.comment if res else "پاسخی دریافت نشد"
                details.append(f"❌ <code>{pos.ticket}</code> ({pos.symbol}): {comment}")

        status_icon = "🎉" if closed_count == total_positions else ("⚠️" if closed_count > 0 else "❌")
        profit_summary_icon = "🟢" if total_closed_profit >= 0 else "🔴"

        output = (
            f"{status_icon} <b>نتیجه عملیات بستن تمامی پوزیشن‌ها:</b>\n"
            f"───────────────────\n"
            f"📊 <b>موفقیت:</b> <code>{closed_count}</code> از <code>{total_positions}</code> پوزیشن\n"
            f"{profit_summary_icon} <b>مجموع سود/زیان بسته‌شده:</b> <code>{CURENCY_UNIT}{total_closed_profit:,.2f}</code>\n"
            f"───────────────────\n"
            f"📝 <b>جزئیات پوزیشن‌ها:</b>\n"
        )
        output += "\n".join(details)
        return output


def close_position(ticket: int, volume_to_close: float = None):
    """بستن کامل یا جزئی (Partial Close) یک پوزیشن"""
    with mt5_session() as ok:
        if not ok:
            return False, ERROR_CANNOT_CONNECT_TO_METATRADER

        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            return False, f"❌ پوزیشن با تیکت `{ticket}` یافت نشد."

        pos = positions[0]
        symbol = pos.symbol
        symbol_info = mt5.symbol_info(symbol)
        total_volume = pos.volume

        close_vol = volume_to_close if volume_to_close else total_volume
        if close_vol > total_volume:
            return False, "❌ حجم درخواستی برای خروج بیشتر از حجم کل پوزیشن است."

        order_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        tick_info = mt5.symbol_info_tick(symbol)

        if not tick_info or not symbol_info:
            return False, f"❌ امکان دریافت قیمت لحظه‌ای برای نماد `{symbol}` وجود ندارد."

        price = tick_info.bid if order_type == mt5.ORDER_TYPE_SELL else tick_info.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": close_vol,
            "type": order_type,
            "position": ticket,
            "price": price,
            "deviation": 20,
            "comment": "Closed via Telegram Bot",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }

        result = mt5.order_send(request)
        if result is None:
            return False, "🚨 **خطای غیرمنتظره:** هیچ پاسخی از سرور متاتریدر دریافت نشد."

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return False, f"❌ خطا در بستن پوزیشن: `{result.comment}`"

        return True, f"✅ مقدار `{close_vol}` لات از پوزیشن `{ticket}` با موفقیت بسته شد."


def close_position_by_ticket(ticket: int):
    return close_position(ticket, volume_to_close=None)


def set_break_even(ticket: int):
    """انتقال حد ضرر (SL) به نقطه ورود پوزیشن (Break-Even)"""
    with mt5_session() as ok:
        if not ok:
            return False, ERROR_CANNOT_CONNECT_TO_METATRADER

        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            return False, f"❌ پوزیشن با تیکت `{ticket}` یافت نشد."

        pos = positions[0]
        entry_price = pos.price_open

        if pos.sl == entry_price:
            return True, "ℹ️ حد ضرر از قبل روی نقطه ورود (Break-Even) تنظیم شده است."

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": pos.symbol,
            "sl": entry_price,
            "tp": pos.tp,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            comment = result.comment if result else "پاسخی دریافت نشد"
            return False, f"❌ خطا در فری‌ریسک کردن: `{comment}`"

        return True, f"🛡 **پوزیشن فری‌ریسک شد!**\nحد ضرر جدید: `{entry_price}`"


def update_position_sltp(ticket: int, sl: float, tp: float):
    """بروزرسانی SL و TP یک پوزیشن باز"""
    with mt5_session() as ok:
        if not ok:
            return False, ERROR_CANNOT_CONNECT_TO_METATRADER

        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            return False, f"❌ پوزیشن با تیکت `{ticket}` در متاتریدر یافت نشد."

        pos = positions[0]
        final_sl = sl if sl != 0 else pos.sl
        final_tp = tp if tp != 0 else pos.tp

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": pos.symbol,
            "sl": final_sl,
            "tp": final_tp,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            comment = result.comment if result else "پاسخی دریافت نشد"
            return False, f"❌ خطا در ویرایش SL/TP: `{comment}`"

        return True, f"✅ **حد ضرر و حد سود با موفقیت بروزرسانی شد.**\n\n🛑 **SL:** `{final_sl}`\n🎯 **TP:** `{final_tp}`"


def get_market_watch_symbols():
    """دریافت لیست نمادهای موجود در مارکت واچ"""
    with mt5_session() as ok:
        if not ok:
            return []

        symbols = mt5.symbols_get()
        if not symbols:
            return []

        watch_symbols = [s.name for s in symbols if s.visible]
        return watch_symbols if watch_symbols else [s.name for s in symbols[:8]]


def check_symbol_info(symbol: str):
    """بررسی و فعال‌سازی نماد در مارکت واچ"""
    with mt5_session() as ok:
        if not ok:
            return False
        try:
            if not mt5.symbol_select(symbol, True):
                symbols = mt5.symbols_get()
                return [s.name for s in symbols[:3]] if symbols else False
            return True
        except Exception:
            return False


def get_open_positions():
    """دریافت لیست تمام پوزیشن‌های باز"""
    with mt5_session() as ok:
        if not ok:
            return False, "ERROR_CANNOT_CONNECT_TO_METATRADER"

        try:
            positions = mt5.positions_get()
            if positions is None:
                return False, "ERROR_FETCH"

            positions_list = [
                {
                    "ticket": pos.ticket,
                    "position_id": pos.ticket,
                    "symbol": pos.symbol,
                    "type": "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                    "volume": pos.volume,
                    "price_open": pos.price_open,
                    "price_current": pos.price_current,
                    "sl": pos.sl,
                    "tp": pos.tp,
                    "profit": pos.profit,
                    "time": pos.time,
                }
                for pos in positions
            ]
            return True, positions_list
        except Exception as e:
            return False, str(e)


def get_trades_history(days: int):
    """دریافت هیستوری معاملات بسته شده"""
    with mt5_session() as ok:
        if not ok:
            return None, ERROR_CANNOT_CONNECT_TO_METATRADER

        from_date = datetime.now(timezone.utc) - timedelta(days=days)
        to_date = datetime.now(timezone.utc)

        history = mt5.history_deals_get(from_date, to_date)
        if not history:
            return [], "هیچ معامله‌ای در این بازه پیدا نشد."

        trades = [
            {
                "ticket": deal.ticket,
                "symbol": deal.symbol,
                "type": "BUY" if deal.type == mt5.DEAL_TYPE_BUY else "SELL",
                "volume": deal.volume,
                "profit": deal.profit + deal.swap + deal.commission,
                "time": datetime.fromtimestamp(deal.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            }
            for deal in history
            if deal.entry == mt5.DEAL_ENTRY_OUT and deal.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL)
        ]
        return trades, None


def check_recent_closed_positions(hours_back=12):
    """دریافت پوزیشن‌های بسته‌شده به همراه محاسبه سود خالص، قیمت ورود و زمان خروج دقیق"""
    with mt5_session() as ok:
        if not ok:
            return []

        now_utc = datetime.now(timezone.utc)
        from_date = now_utc - timedelta(hours=hours_back)
        to_date = now_utc + timedelta(hours=12)

        deals = mt5.history_deals_get(from_date, to_date)
        if not deals:
            return []

        closed_alerts = []

        for deal in deals:
            if deal.entry in (1, 2, mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT):
                comment = str(deal.comment).lower()
                reason = deal.reason

                exit_type = None
                if reason == mt5.DEAL_REASON_TP or reason == 5 or "tp" in comment:
                    exit_type = "🎯 TP (حد سود)"
                elif reason == mt5.DEAL_REASON_SL or reason == 4 or "sl" in comment:
                    exit_type = "🛑 SL (حد ضرر)"
                elif reason == mt5.DEAL_REASON_SO or reason == 6:
                    exit_type = "💥 Stop Out (کال مارجین)"
                elif reason in (3, mt5.DEAL_REASON_CLIENT):
                    exit_type = "✋ بسته‌شدن دستی / کلوز پوزیشن"

                if exit_type:
                    pos_id = deal.position_id
                    pos_deals = mt5.history_deals_get(position=pos_id)

                    total_commission = 0.0
                    total_swap = 0.0
                    gross_profit = 0.0
                    entry_price = 0.0

                    if pos_deals:
                        for pd in pos_deals:
                            total_commission += pd.commission
                            total_swap += pd.swap
                            gross_profit += pd.profit
                            if pd.entry == mt5.DEAL_ENTRY_IN:
                                entry_price = pd.price
                    else:
                        total_commission = deal.commission
                        total_swap = deal.swap
                        gross_profit = deal.profit

                    if entry_price == 0.0:
                        entry_price = deal.price

                    net_profit = gross_profit + total_swap + total_commission

                    closed_alerts.append(
                        {
                            "deal_id": deal.ticket,
                            "position_id": pos_id,
                            "symbol": deal.symbol,
                            "entry_price": entry_price,
                            "exit_price": deal.price,
                            "profit": net_profit,
                            "gross_profit": gross_profit,
                            "commission": total_commission,
                            "swap": total_swap,
                            "volume": deal.volume,
                            "exit_type": exit_type,
                            "time": deal.time,
                        }
                    )

        return closed_alerts


def get_broker_contract_size(symbol: str):
    """دریافت اندازه قرارداد، Point و Digits یک نماد مستقیماً از MT5"""
    with mt5_session() as ok:
        if not ok:
            return None, None, None

        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.error(f"❌ نماد {symbol} در پلتفرم یافت نشد.")
            return None, None, None

        if not symbol_info.visible:
            if not mt5.symbol_select(symbol, True):
                logger.warning(f"⚠️ نماد {symbol} در لیست مارکت واچ فعال نشد.")
                return None, None, None

        contract_size = float(symbol_info.trade_contract_size)
        point = symbol_info.point
        digits = symbol_info.digits
        return contract_size, point, digits

def get_broker_account_snapshot() -> dict | None:
    """دریافت بالانس، اکوییتی، سود شناور و ارز واقعی حساب از MT5."""
    with mt5_session() as ok:
        if not ok:
            return None
        acc = mt5.account_info()
        if acc is None:
            return None
        return {
            "balance": float(getattr(acc, "balance", 0.0) or 0.0),
            "equity": float(getattr(acc, "equity", 0.0) or 0.0),
            "floating_pnl": float(getattr(acc, "profit", 0.0) or 0.0),
            "margin": float(getattr(acc, "margin", 0.0) or 0.0),
            "margin_free": float(getattr(acc, "margin_free", 0.0) or 0.0),
            "currency": str(getattr(acc, "currency", "") or "").strip(),
            "login": getattr(acc, "login", None),
            "server": getattr(acc, "server", None),
        }


def get_symbol_pricing_specs(symbol: str) -> dict:
    """دریافت مشخصات قراردادی و تیک یک نماد از MT5 برای محاسبه دقیق PnL."""
    resolved = get_or_find_symbol(symbol)
    specs = {
        "symbol": resolved,
        "contract_size": 1.0,
        "tick_value": None,
        "tick_size": None,
        "point": 0.01,
        "digits": 2,
        "bid": None,
        "ask": None,
    }
    with mt5_session() as ok:
        if not ok:
            return specs

        info = mt5.symbol_info(resolved)
        if info is None:
            return specs

        if not info.visible:
            mt5.symbol_select(resolved, True)
            info = mt5.symbol_info(resolved) or info

        contract_size = float(getattr(info, "trade_contract_size", 1.0) or 1.0)
        tick_value = float(getattr(info, "trade_tick_value", 0.0) or 0.0)
        tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
        point = float(getattr(info, "point", 0.0) or 0.0)
        digits = int(getattr(info, "digits", 2) or 2)

        tick = mt5.symbol_info_tick(resolved)
        bid = float(tick.bid) if tick and getattr(tick, "bid", 0.0) else None
        ask = float(tick.ask) if tick and getattr(tick, "ask", 0.0) else None

        specs.update({
            "contract_size": contract_size if contract_size > 0 else 1.0,
            "tick_value": tick_value if tick_value > 0 else None,
            "tick_size": tick_size if tick_size > 0 else (point if point > 0 else None),
            "point": point if point > 0 else 0.01,
            "digits": digits,
            "bid": bid,
            "ask": ask,
        })
        return specs


def calculate_position_floating_pnl(
    symbol: str,
    side: str,
    volume: float,
    entry_price: float,
    current_price: float,
    mt5_reported_profit: float | None = None,
) -> float:
    """
    محاسبه سود/زیان شناور پوزیشن بر اساس tick_value / tick_size در MT5
    و fallback به contract_size در صورت نبود تیک زنده.
    """
    if mt5_reported_profit is not None:
        try:
            return float(mt5_reported_profit)
        except (TypeError, ValueError):
            pass

    vol = float(volume or 0.0)
    entry = float(entry_price or 0.0)
    curr = float(current_price or 0.0)
    if vol <= 0 or entry <= 0 or curr <= 0:
        return 0.0

    is_buy = str(side).upper() in ("BUY", "LONG")
    price_diff = (curr - entry) if is_buy else (entry - curr)

    specs = get_symbol_pricing_specs(symbol)
    tick_val = specs.get("tick_value")
    tick_sz = specs.get("tick_size")

    if tick_val and tick_sz and tick_sz > 0:
        ticks = price_diff / tick_sz
        return float(ticks * tick_val * vol)

    contract_size = float(specs.get("contract_size") or 1.0)
    return float(price_diff * contract_size * vol)