import asyncio
import logging
import os
import threading
from typing import Optional

import numpy as np
from decouple import config
from django.db import close_old_connections

from bot_app.models import BotProfile, MarketCandle, TradeDecisionLog
from bot_app.services.market_data_service import (
    TREND_TFS_FOR,
    norm_tf,
    prepare_and_update_candles,
)
from bot_app.services.notification_service import enqueue_signal_for_notification
from nds_bot.scalp_engine import (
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

_LAST_PROCESSED_BAR: dict[str, str] = {}
_BOT_INSTANCES: dict[str, NDSSuperScalpBot] = {}
_BOT_EXECUTION_LOCKS: dict[str, threading.RLock] = {}
_BOT_REGISTRY_LOCK = threading.Lock()

def _bot_key(model_path: Optional[str]) -> str:
    return os.path.abspath(model_path) if model_path else "__default__"

def _get_nds_bot(model_path: Optional[str]) -> NDSSuperScalpBot:
    key = _bot_key(model_path)
    with _BOT_REGISTRY_LOCK:
        bot = _BOT_INSTANCES.get(key)
        if bot is None:
            cfg = NDSConfig()
            bot = NDSSuperScalpBot(cfg=cfg, sinks=[])
            if model_path and bot.hybrid_nn.load_state(model_path):
                logger.info(
                    "📂 Loaded NDS Hybrid NN state from %s (steps=%d)",
                    model_path,
                    bot.hybrid_nn.trained_steps,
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


def _load_candles_from_db(symbol: str, tf: str, limit: int) -> list[Candle]:
    qs = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=tf)
        .order_by("-open_time")[:limit]
    )
    rows = list(qs)
    if not rows:
        return []
    rows.reverse()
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
            "nn_trained_steps": bot.hybrid_nn.trained_steps,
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
                    "✅ Live NDS Super-Scalp + Hybrid NN signal (#%s) created & queued for %s [%s] %s",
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
    model_path = f"models/nds_hybrid_nn_{symbol}_state.npz"

    close_old_connections()
    ltf = norm_tf(time_frame)
    trend_tfs = TREND_TFS_FOR.get(ltf, [])
    htf = trend_tfs[0] if trend_tfs else "M30"

    ltf_limit = int(ltf_candles or os.getenv("NDS_LTF_CANDLES", "1500"))
    htf_limit = int(htf_candles or os.getenv("NDS_HTF_CANDLES", "800"))

    try:
        updated = prepare_and_update_candles(
            symbol=symbol,
            time_frame=ltf,
            full_limit=ltf_limit,
            short_limit=min(300, ltf_limit),
        )
        if not updated:
            logger.warning("⚠️ Candle update failed for %s [%s]; skipping analysis.", symbol, ltf)
            return

        ltf_candle_objs = _load_candles_from_db(symbol=symbol, tf=ltf, limit=ltf_limit)
        htf_candle_objs = _load_candles_from_db(symbol=symbol, tf=htf, limit=htf_limit) if htf else []

        if not ltf_candle_objs:
            logger.info("ℹ️ No candles available for %s [%s]", symbol, ltf)
            return

        bot = _get_nds_bot(model_path=model_path)
        with _get_bot_execution_lock(model_path):
            bar_key = f"{symbol}:{ltf}:{ltf_candle_objs[-1].timestamp.isoformat()}"
            if _LAST_PROCESSED_BAR.get(f"{symbol}:{ltf}") == bar_key:
                logger.info("ℹ️ Already processed latest bar for %s [%s]; skipping.", symbol, ltf)
                return
            _LAST_PROCESSED_BAR[f"{symbol}:{ltf}"] = bar_key

            _sync_bot_runtime_state(bot)
            sigs: list[ScalpSignal] = bot.analyze_timeframe(
                symbol=symbol,
                timeframe=ltf,
                ltf_candles=ltf_candle_objs,
                htf_candles=htf_candle_objs or None,
            )
            # ذخیره وضعیت مدل ترکیبی حتی وقتی سیگنالی صادر نشود (چون train_step داخل analyze_timeframe اجرا شده است)
            bot.hybrid_nn.save_state(model_path)
        
        if sigs is None:
            return

        _persist_and_notify_signal(
            symbol=symbol,
            ltf=ltf,
            htf=htf,
            sigs=sigs,
            ltf_count=len(ltf_candle_objs),
            htf_count=len(htf_candle_objs),
            model_path=model_path
        )
    except Exception as e:
        logger.exception("❌ Error in run_market_ai_analysis_task (%s, %s): %s", symbol, time_frame, e)
    finally:
        close_old_connections()