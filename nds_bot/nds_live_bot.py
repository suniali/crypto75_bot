from __future__ import annotations

import logging
import os
import time
from logging.handlers import RotatingFileHandler
from typing import Dict, Optional, Tuple

import pandas as pd

from bot_app.models import Watchlist
from bot_app.services.market_data_service import norm_tf
from bot_app.services.mt5_service import (
    GLOBAL_NETWORK_GUARD,
    start_mt5_connection,
    stop_mt5_connection,
)
from bot_app.services.notification_service import process_pending_notifications
from nds_bot.nds_core import (
    TREND_TFS_FOR,
    NDSAnalyzer,
    NDSSignal,
    dispatch_signal_via_notification_service,
    fetch_mt5_rates,
    get_shared_rf_model_path,
    persist_analysis_log,
)

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


def setup_live_logger(log_dir: str = "logs", log_filename: str = "nds_live_bot.log") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)

    bot_logger = logging.getLogger("NDS_LiveBot")
    bot_logger.setLevel(logging.INFO)
    bot_logger.propagate = False

    if not bot_logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        bot_logger.addHandler(console_handler)

        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        bot_logger.addHandler(file_handler)

    return bot_logger


logger = setup_live_logger()


class LiveCandleCache:
    """کش کندل‌های HTF و LTF برای هر جفت (نماد، تایم‌فریم)."""

    def __init__(self) -> None:
        self._store: Dict[str, dict] = {}

    def update_and_check_new_bar(
        self,
        symbol: str,
        htf_tf: int | str,
        ltf_tf: int | str,
        htf_count: int,
        ltf_count: int,
    ) -> Tuple[bool, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        key = f"{symbol}:{ltf_tf}:{htf_tf}"
        entry = self._store.setdefault(
            key,
            {
                "df_htf": None,
                "df_ltf": None,
                "last_ltf_bar_time": None,
                "last_htf_bar_time": None,
            },
        )

        t0 = time.perf_counter()
        fresh_ltf = fetch_mt5_rates(symbol=symbol, timeframe=ltf_tf, count=ltf_count)
        if fresh_ltf is None or len(fresh_ltf) < 60:
            logger.warning("دیتای LTF برای %s ناکافی یا خالی است.", symbol)
            return False, entry["df_htf"], entry["df_ltf"]

        latest_ltf_closed_time = fresh_ltf.index[-2]
        is_new_ltf_bar = (
            entry["last_ltf_bar_time"] is None
            or latest_ltf_closed_time > entry["last_ltf_bar_time"]
        )

        if not is_new_ltf_bar and entry["df_ltf"] is not None and entry["df_htf"] is not None:
            return False, entry["df_htf"], entry["df_ltf"]

        fresh_htf = fetch_mt5_rates(symbol=symbol, timeframe=htf_tf, count=htf_count)
        if fresh_htf is None or len(fresh_htf) < 40:
            logger.warning("دیتای HTF برای %s ناکافی یا خالی است.", symbol)
            return False, entry["df_htf"], entry["df_ltf"]

        entry["df_ltf"] = fresh_ltf
        entry["df_htf"] = fresh_htf
        entry["last_ltf_bar_time"] = latest_ltf_closed_time
        entry["last_htf_bar_time"] = (
            fresh_htf.index[-2] if len(fresh_htf) >= 2 else fresh_htf.index[-1]
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "کش کندل %s به‌روز شد (%.1f ms) | LTF=%s (%d) | HTF=%s (%d)",
            symbol,
            elapsed_ms,
            entry["last_ltf_bar_time"],
            len(entry["df_ltf"]),
            entry["last_htf_bar_time"],
            len(entry["df_htf"]),
        )
        return True, entry["df_htf"], entry["df_ltf"]


_SHARED_CACHE = LiveCandleCache()
_SHARED_ANALYZERS: Dict[str, NDSAnalyzer] = {}
_LAST_SENT_BAR: Dict[str, pd.Timestamp] = {}


def _get_shared_analyzer(symbol: str) -> NDSAnalyzer:
    key = symbol.upper()
    if key not in _SHARED_ANALYZERS:
        _SHARED_ANALYZERS[key] = NDSAnalyzer(model_path=get_shared_rf_model_path(symbol))
    return _SHARED_ANALYZERS[key]


def run_live_nds_tick(
    symbol: str,
    ltf_label: str,
    htf_label: Optional[str] = None,
    ltf_count: Optional[int] = None,
    htf_count: Optional[int] = None,
) -> Optional[NDSSignal]:
    """
    اجرای یک گام (Tick) تحلیل لایو بدون حلقه بی‌نهایت.
    مدل شبکه عصبی فقط زمانی که سیگنال معتبر صادر شود آپدیت/بازآموزش و ذخیره می‌شود.
    """
    norm_ltf = norm_tf(ltf_label)
    resolved_htf = norm_tf(htf_label) if htf_label else None
    if not resolved_htf:
        trend_tfs = TREND_TFS_FOR.get(norm_ltf, [])
        if not trend_tfs:
            logger.warning("تایم‌فریم روند برای %s یافت نشد.", norm_ltf)
            return None
        resolved_htf = trend_tfs[-1]

    resolved_ltf_count = int(ltf_count or os.getenv("NDS_LTF_CANDLES", "3000"))
    resolved_htf_count = int(htf_count or os.getenv("NDS_HTF_CANDLES", "1200"))

    has_new_bar, df_htf, df_ltf = _SHARED_CACHE.update_and_check_new_bar(
        symbol=symbol,
        htf_tf=resolved_htf,
        ltf_tf=norm_ltf,
        htf_count=resolved_htf_count,
        ltf_count=resolved_ltf_count,
    )
    if not (has_new_bar and df_htf is not None and df_ltf is not None):
        return None

    eval_idx = len(df_ltf) - 2
    eval_bar_time = df_ltf.index[eval_idx]
    sent_key = f"{symbol}:{norm_ltf}:{resolved_htf}"
    if _LAST_SENT_BAR.get(sent_key) == eval_bar_time:
        return None

    analyzer = _get_shared_analyzer(symbol)
    htf_trend, htf_nodes, htf_scenario, htf_target_864 = analyzer.detect_htf_trend_and_nodes(df_htf)
    
    if htf_trend == "SIDEWAYS":
        return None

    signal = analyzer.evaluate_123flag_at_index(
        df_ltf=df_ltf,
        idx=eval_idx,
        htf_trend=htf_trend,
        symbol=symbol,
        htf_label=resolved_htf,
        ltf_label=norm_ltf,
        htf_nodes=htf_nodes,
        htf_scenario=htf_scenario,
        htf_cycle_target_864=htf_target_864,
        train_nn_on_signal=True,
    )
    if signal is not None:
        logger.info(
            "[LIVE SIGNAL] %s %s @ %s | SL=%s | TP1=%s | TP2=%s | Node123Exit=%s | RR=%s",
            signal.symbol,
            signal.direction,
            signal.entry_price,
            signal.stop_loss,
            signal.take_profit_1,
            signal.take_profit_2,
            signal.node123_exit_level,
            signal.rr_ratio,
        )
        persist_analysis_log(
            {
                "event": "LIVE_SIGNAL_CONFIRMED",
                "symbol": signal.symbol,
                "htf": signal.htf,
                "ltf": signal.ltf,
                "direction": signal.direction,
                "analysis_log": signal.analysis_log,
            }
        )
        dispatch_signal_via_notification_service(signal=signal)
        process_pending_notifications()
        analyzer.nn_corrector.save_model()
        _LAST_SENT_BAR[sent_key] = eval_bar_time

    return signal


def _resolve_watchlist_targets() -> list[tuple[str, str]]:
    try:
        active_items = list(
            Watchlist.objects.filter(is_active=True).values_list("symbol", "time_frame")
        )
        if active_items:
            return [(str(sym), norm_tf(tf)) for sym, tf in active_items]
    except Exception as exc:
        logger.warning("امکان خواندن Watchlist از دیتابیس نبود: %s", exc)

    env_sym = os.getenv("NDS_LIVE_SYMBOL", "").strip()
    env_tf = norm_tf(os.getenv("NDS_LIVE_TF", "M1"))
    if env_sym:
        return [(env_sym, env_tf)]
    return []


def run_live_nds_bot(
    targets: Optional[list[tuple[str, str]]] = None,
    ltf_count: Optional[int] = None,
    htf_count: Optional[int] = None,
    poll_seconds: Optional[int] = None,
) -> None:
    if mt5 is None:
        raise RuntimeError("کتابخانه MetaTrader5 نصب نیست.")
    if not start_mt5_connection():
        raise RuntimeError("اتصال اولیه به MetaTrader 5 برقرار نشد.")

    active_targets = targets or _resolve_watchlist_targets()
    if not active_targets:
        stop_mt5_connection()
        raise ValueError("هیچ نماد فعالی در ورودی، Watchlist یا NDS_LIVE_SYMBOL تعریف نشده است.")

    interval_sec = int(poll_seconds or os.getenv("NDS_POLL_SECONDS", "10"))
    cycle_count = 0

    logger.info("ربات لایو NDS برای نمادهای %s (هر %ss) آغاز شد.", active_targets, interval_sec)
    try:
        while True:
            cycle_count += 1
            for sym, tf in active_targets:
                try:
                    run_live_nds_tick(
                        symbol=sym,
                        ltf_label=tf,
                        ltf_count=ltf_count,
                        htf_count=htf_count,
                    )
                except ConnectionError as net_err:
                    logger.error("اختلال شبکه/MT5 برای %s [%s]: %s", sym, tf, net_err)
                except Exception as err:
                    logger.exception("خطا در بررسی %s [%s]: %s", sym, tf, err)

            if cycle_count % 30 == 0:
                logger.info(
                    "وضعیت سلامت ربات: چرخه #%d | خطاهای متوالی گارد=%d",
                    cycle_count,
                    GLOBAL_NETWORK_GUARD.consecutive_failures,
                )
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        logger.info("توقف دستی ربات لایو.")
    finally:
        stop_mt5_connection()


if __name__ == "__main__":
    run_live_nds_bot()