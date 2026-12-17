import asyncio
import logging
import os
import threading
from datetime import timedelta
from typing import Optional

import numpy as np
from decouple import config
from django.db import close_old_connections

from bot_app.models import BotProfile, MarketCandle, TradeDecisionLog
from bot_app.services.market_data_service import (
    TREND_TFS_FOR,
    norm_tf,
    prepare_and_update_candles,
    _timeframe_seconds,
)
from bot_app.services.notification_service import enqueue_signal_for_notification
from nds_bot.nds_engine import (
    Candle,
    Direction,
    NDSConfig,
    NDSSuperScalpBot,
    ScalpSignal,
)
from nds_bot.virtual_trade_service import dispatch_signal_to_virtual_thread

logger = logging.getLogger(__name__)

def _parse_env_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}

SEND_TELEGRAM_SIGNALS = config("SEND_TELEGRAM_SIGNALS", default=True, cast=_parse_env_bool)
ACTIVE_VIRTUAL_TRADER = config("ACTIVE_VIRTUAL_TRADER", default=True, cast=_parse_env_bool)

_BOT_INSTANCES: dict[str, NDSSuperScalpBot] = {}
_BOT_EXECUTION_LOCKS: dict[str, threading.RLock] = {}
_BOT_REGISTRY_LOCK = threading.Lock()

def _bot_key(model_path: Optional[str]) -> str:
    return os.path.abspath(model_path) if model_path else "__default__"


def _runtime_state_path(model_path: Optional[str]) -> str:
    if not model_path:
        return "models/nds_runtime_default_state.json"
    folder, filename = os.path.split(model_path)
    stem = os.path.splitext(filename)[0]
    stem = stem.replace("nds_rf_", "nds_runtime_", 1)
    return os.path.join(folder, f"{stem}_state.json" if not stem.endswith("_state") else f"{stem}.json")


def _get_nds_bot(model_path: Optional[str]) -> NDSSuperScalpBot:
    key = _bot_key(model_path)
    with _BOT_REGISTRY_LOCK:
        bot = _BOT_INSTANCES.get(key)
        if bot is None:
            cfg = NDSConfig()
            bot = NDSSuperScalpBot(cfg=cfg, sinks=[])
            runtime_path = _runtime_state_path(model_path)
            if os.path.exists(runtime_path):
                bot.load_runtime_state(runtime_path)
                logger.info("📂 Loaded persistent NDS runtime state from %s", runtime_path)
            elif model_path and bot.rf_model.load_state(model_path):
                logger.info(
                    "📂 Loaded NDS auxiliary Random Forest state from %s (steps=%d)",
                    model_path,
                    bot.rf_model.trained_steps,
                )
            _BOT_INSTANCES[key] = bot
            _BOT_EXECUTION_LOCKS[key] = threading.RLock()
        return bot

def _get_bot_execution_lock(model_path: Optional[str]) -> threading.RLock:
    key = _bot_key(model_path)
    _get_nds_bot(model_path)
    with _BOT_REGISTRY_LOCK:
        return _BOT_EXECUTION_LOCKS[key]

def _sync_bot_runtime_state(bot: NDSSuperScalpBot) -> None:
    profile = (
        BotProfile.objects.filter(is_active=True)
        .order_by("-updated_at", "-id")
        .first()
    )
    if profile is None:
        profile = BotProfile.objects.order_by("-updated_at", "-id").first()
    if profile is None:
        return

    balance = float(profile.balance or 0.0)
    peak = float(profile.peak_balance or balance)
    bot.sync_runtime_state(
        account_balance=balance,
        peak_balance=peak,
        current_drawdown_pct=float(profile.current_drawdown_pct or 0.0),
        loss_to_recover=max(0.0, peak - balance),
        point_value_per_lot=float(profile.point_value_per_lot or bot.cfg.point_value_per_lot),
    )


def _load_candles_from_db(
    symbol: str,
    tf: str,
    limit: Optional[int] = None,
    after=None,
) -> list[Candle]:
    qs = MarketCandle.objects.filter(symbol=symbol, timeframe=tf)
    if after is not None:
        qs = qs.filter(open_time__gt=after)
        rows = list(qs.order_by("open_time"))
    elif limit is not None:
        rows = list(qs.order_by("-open_time")[:limit])
        rows.reverse()
    else:
        rows = list(qs.order_by("open_time"))
    return [
        Candle(
            timestamp=r.open_time,
            open=float(r.open_price),
            high=float(r.high_price),
            low=float(r.low_price),
            close=float(r.close_price),
            volume=float(r.volume),
        )
        for r in rows
    ]


def _persist_and_notify_signal(
    symbol: str,
    ltf: str,
    htf: Optional[str],
    sigs: list[ScalpSignal],
    ltf_count: int,
    htf_count: int,
    model_path: Optional[str] = None,
):
    for sig in sigs:
        action = "BUY" if sig.direction == Direction.LONG else "SELL"
        sym_dev = float(sig.math_metrics.get("symmetry_deviation_st", 0.0))
        confidence = float(np.clip(1.0 - sym_dev, 0.05, 0.99))
        bot=_get_nds_bot(model_path=model_path)

        snapshot = {
            "strategy_type": "SUPER_SCALP",
            "symbol": symbol,
            "timeframe": ltf,
            "htf": htf,
            "side": action,
            "nds_direction": sig.direction.value,
            "entry_price": sig.entry_price,
            "stop_loss": sig.stop_loss,
            "tp": sig.take_profit_z,
            "tp_z": sig.take_profit_z,
            "take_profit": sig.take_profit_z,
            "rr": sig.risk_reward,
            "calculated_volume": sig.lot_size,
            "cycle_polarity": sig.cycle_polarity.value,
            "hook_type": sig.hook_type.value if sig.hook_type else None,
            "confirmations": sig.confirmations,
            "math_metrics": sig.math_metrics,
            "rf_trained_steps": bot.rf_model.trained_steps,
            "ltf_candles_used": ltf_count,
            "htf_candles_used": htf_count,
            "analysis_log": sig.notes,
            "dva_risk": {
                "lot_size": sig.lot_size,
                "current_drawdown_pct": sig.math_metrics.get("dva_current_drawdown_pct", 0.0),
                "max_drawdown_pct": sig.math_metrics.get("dva_max_drawdown_pct", 0.10),
                "loss_to_recover": sig.math_metrics.get("dva_loss_to_recover", 0.0),
                "recovery_horizon_trades": sig.math_metrics.get("dva_recovery_horizon", 5.0),
                "point_value_per_lot": sig.math_metrics.get("dva_point_value_per_lot", 1.0),
                "circuit_breaker_active": bool(sig.math_metrics.get("dva_circuit_breaker_active", 0.0)),
            },
            "notifications_enabled": SEND_TELEGRAM_SIGNALS,
            "chart_annotations": sig.chart_annotations,
        }

        log_entry = TradeDecisionLog.objects.create(
            symbol=symbol,
            action=action,
            ai_confidence=confidence,
            features_snapshot=snapshot,
            notification_status="pending" if SEND_TELEGRAM_SIGNALS else "skipped",
        )
        if ACTIVE_VIRTUAL_TRADER:
            try:
                vt = dispatch_signal_to_virtual_thread(
                    sig=sig,
                    decision_log=log_entry,
                    poll_seconds=2.0,
                )
                logger.info(
                    "🧵 Virtual trade #%s started in thread pool for %s [%s] %s",
                    vt.id,
                    symbol,
                    ltf,
                    action,
                )
            except Exception as vt_exc:
                logger.exception(
                    "⚠️ Failed dispatching signal to virtual trade engine for %s [%s]: %s",
                    symbol,
                    ltf,
                    vt_exc,
                )

        if SEND_TELEGRAM_SIGNALS:
            enqueue_signal_for_notification(log_entry.id)

        if SEND_TELEGRAM_SIGNALS and bot.sinks:
            try:
                asyncio.run(bot.dispatch_signal(sig))
                logger.info(
                    "✅ Live NDS Super-Scalp signal (#%s) created & queued for %s [%s] %s",
                    log_entry.id,
                    symbol,
                    ltf,
                    log_entry.action,
                )
            except RuntimeError:
                loop = asyncio.get_event_loop()
                loop.create_task(bot.dispatch_signal(sig))



def run_market_ai_analysis_task(
    symbol: str,
    time_frame: str,
    ltf_candles: Optional[int] = None,
    htf_candles: Optional[int] = None,
):
    model_path = f"models/nds_rf_{symbol}_state.joblib"
    runtime_path = _runtime_state_path(model_path)

    close_old_connections()
    ltf = norm_tf(time_frame)
    trend_tfs = TREND_TFS_FOR.get(ltf, [])
    htf = trend_tfs[0] if trend_tfs else "M30"

    # Bootstrap count is only used when the database/runtime state is empty.
    # There is no rolling history cap after initialization: every later closed bar
    # is appended to the persistent stream state.
    ltf_bootstrap = int(ltf_candles or os.getenv("NDS_LTF_BOOTSTRAP_CANDLES", "10000"))
    htf_bootstrap = int(htf_candles or os.getenv("NDS_HTF_BOOTSTRAP_CANDLES", "10000"))

    try:
        updated = prepare_and_update_candles(
            symbol=symbol,
            time_frame=ltf,
            full_limit=ltf_bootstrap,
            short_limit=300,
            trend_full_limit=htf_bootstrap,
        )
        if not updated:
            logger.warning("⚠️ Candle update failed for %s [%s]; skipping analysis.", symbol, ltf)
            return

        bot = _get_nds_bot(model_path=model_path)
        all_signals: list[ScalpSignal] = []
        with _get_bot_execution_lock(model_path):
            _sync_bot_runtime_state(bot)
            ltf_key = (symbol, ltf.upper())
            htf_key = (symbol, htf.upper())
            ltf_state = bot._stream_ltf.get(ltf_key, [])
            htf_state = bot._stream_htf.get(htf_key, [])
            htf_seconds = _timeframe_seconds(htf)

            if not ltf_state:
                # First boot: seed from all closed candles currently in the DB.
                ltf_history = _load_candles_from_db(symbol=symbol, tf=ltf, limit=None)
                htf_history = _load_candles_from_db(symbol=symbol, tf=htf, limit=None)
                if not ltf_history:
                    logger.info("ℹ️ No candles available for %s [%s]", symbol, ltf)
                    return
                last_ltf_open = ltf_history[-1].timestamp
                htf_history = [
                    c for c in htf_history
                    if c.timestamp + timedelta(seconds=htf_seconds) <= last_ltf_open
                ]
                sigs = bot.seed_stream(
                    symbol=symbol,
                    timeframe=ltf,
                    ltf_history=ltf_history,
                    htf_history=htf_history,
                    evaluate_last=True,
                )
                if sigs:
                    all_signals.extend(sigs)
            else:
                # Only read bars newer than the last persisted timestamp.
                new_ltf = _load_candles_from_db(
                    symbol=symbol, tf=ltf, after=ltf_state[-1].timestamp)
                htf_after = htf_state[-1].timestamp if htf_state else None
                new_htf = _load_candles_from_db(
                    symbol=symbol, tf=htf, after=htf_after)
                for bar in new_ltf:
                    # Respect the exact HTF close boundary at this LTF open timestamp.
                    available_htf = [
                        c for c in new_htf
                        if c.timestamp + timedelta(seconds=htf_seconds) <= bar.timestamp
                    ]
                    sigs = bot.update_closed_candle(
                        symbol=symbol,
                        timeframe=ltf,
                        candle=bar,
                        htf_candles=available_htf,
                        evaluate=True,
                    )
                    if sigs:
                        all_signals.extend(sigs)

            bot.save_runtime_state(runtime_path)
            ltf_count = len(bot._stream_ltf.get(ltf_key, []))
            htf_count = len(bot._stream_htf.get(htf_key, []))
            logger.info(
                "NDS stream updated: %s [%s], LTF=%d HTF=%d, newly generated signals=%d",
                symbol, ltf, ltf_count, htf_count, len(all_signals),
            )

        if not all_signals:
            return

        _persist_and_notify_signal(
            symbol=symbol,
            ltf=ltf,
            htf=htf,
            sigs=all_signals,
            ltf_count=ltf_count,
            htf_count=htf_count,
            model_path=model_path,
        )
    except Exception as e:
        logger.exception("❌ Error in run_market_ai_analysis_task (%s, %s): %s", symbol, time_frame, e)
    finally:
        close_old_connections()
