import asyncio
import logging
import os
import threading
from typing import Optional,Any

import numpy as np
from decouple import config
from django.db import close_old_connections

from bot_app.models import BotProfile, MarketCandle, TradeDecisionLog
from bot_app.services.market_data_service import (
    norm_tf,
    prepare_and_update_candles,
)
from bot_app.services.notification_service import enqueue_signal_for_notification
from nds_bot.nds_engine import (
    Candle,
    Direction,
    NDSConfig,
    NDSM30Bot,
    NDSSignal,
)
from nds_bot.virtual_trade_service import dispatch_signal_to_virtual_thread

logger = logging.getLogger(__name__)


def _parse_env_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


SEND_TELEGRAM_SIGNALS = config("SEND_TELEGRAM_SIGNALS", default=True, cast=_parse_env_bool)
ACTIVE_VIRTUAL_TRADER = config("ACTIVE_VIRTUAL_TRADER", default=True, cast=_parse_env_bool)

_BOT_INSTANCES: dict[str, NDSM30Bot] = {}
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


def _get_nds_bot(model_path: Optional[str]) -> NDSM30Bot:
    key = _bot_key(model_path)
    with _BOT_REGISTRY_LOCK:
        bot = _BOT_INSTANCES.get(key)
        if bot is None:
            cfg = NDSConfig(trend_timeframe="30Min")
            bot = NDSM30Bot(cfg=cfg, sinks=[])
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


def _sync_bot_runtime_state(bot: NDSM30Bot) -> None:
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
    bot.dva_engine.sync_state(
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


def _normalize_confirmations(conf: dict[str, bool]) -> dict[str, bool]:
    out = dict(conf or {})
    out.setdefault(
        "m30_three_node_direction",
        bool(out.get("leg1_symmetry_calculated", True)),
    )
    out.setdefault(
        "m30_n3_predicted",
        bool(out.get("n3_zone_predicted", False)),
    )
    out.setdefault(
        "random_forest_alignment",
        bool(out.get("random_forest_trust", False)),
    )
    return out


def _normalize_math_metrics(mm: dict[str, float]) -> dict[str, float]:
    out = dict(mm or {})
    if "m30_predicted_n3_price" not in out and "predicted_n3_price" in out:
        out["m30_predicted_n3_price"] = float(out["predicted_n3_price"])
    if "m30_projected_864" not in out and "projected_864" in out:
        out["m30_projected_864"] = float(out["projected_864"])
    if "m30_distance_z_to_n3" not in out and "distance_z_to_n3" in out:
        out["m30_distance_z_to_n3"] = float(out["distance_z_to_n3"])
    return out


def _normalize_chart_annotations(sig: NDSSignal) -> dict[str, Any]:
    ann = dict(sig.chart_annotations or {})
    n3_zone = ann.get("n3_prediction_and_zone") or {}
    nodes = ann.get("nodes") or {}
    if "m30_trend" not in ann:
        ann["m30_trend"] = {
            "direction": ann.get("direction", sig.direction.value),
            "predicted_n3_price": n3_zone.get("predicted_n3_price", sig.math_metrics.get("predicted_n3_price")),
            "n3_zone_low": n3_zone.get("n3_zone_low", sig.math_metrics.get("n3_zone_low")),
            "n3_zone_high": n3_zone.get("n3_zone_high", sig.math_metrics.get("n3_zone_high")),
            "projected_864_z_to_terminal": n3_zone.get("projected_864", sig.math_metrics.get("projected_864")),
            "nodes": nodes,
        }
    if sig.chart_image_path and "chart_image_path" not in ann:
        ann["chart_image_path"] = sig.chart_image_path
    return ann


def _persist_and_notify_signal(
    symbol: str,
    tf: str,
    sigs: list[NDSSignal],
    htf_count: int,
    model_path: Optional[str] = None,
):
    for sig in sigs:
        action = "BUY" if sig.direction == Direction.LONG else "SELL"
        mm = _normalize_math_metrics(sig.math_metrics)
        conf = _normalize_confirmations(sig.confirmations)
        ann = _normalize_chart_annotations(sig)

        err_norm = float(mm.get("rf_error_norm", 1.0))
        confidence = float(np.clip(1.0 - min(err_norm, 0.94), 0.05, 0.99))
        bot = _get_nds_bot(model_path=model_path)

        snapshot = {
            "strategy_type": "M30_3NODE",
            "symbol": symbol,
            "timeframe": tf,
            "htf": tf,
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
            "hook_type": None,
            "confirmations": conf,
            "math_metrics": mm,
            "rf_trained_steps": bot.rf_model.trained_steps,
            "htf_candles_used": htf_count,
            "analysis_log": [n for n in (sig.notes or []) if n],
            "chart_image_path": sig.chart_image_path,
            "dva_risk": {
                "lot_size": sig.lot_size,
                "current_drawdown_pct": bot.dva_engine.current_drawdown_pct,
                "max_drawdown_pct": bot.dva_engine.cfg.max_drawdown_pct,
                "loss_to_recover": bot.dva_engine.loss_to_recover,
                "recovery_horizon_trades": bot.dva_engine.cfg.recovery_horizon_trades,
                "point_value_per_lot": bot.dva_engine.cfg.point_value_per_lot,
                "circuit_breaker_active": bool(bot.dva_engine.current_drawdown_pct >= bot.dva_engine.cfg.max_drawdown_pct),
            },
            "notifications_enabled": SEND_TELEGRAM_SIGNALS,
            "chart_annotations": ann,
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
                    tf,
                    action,
                )
            except Exception as vt_exc:
                logger.exception(
                    "⚠️ Failed dispatching signal to virtual trade engine for %s [%s]: %s",
                    symbol,
                    tf,
                    vt_exc,
                )

        if SEND_TELEGRAM_SIGNALS:
            enqueue_signal_for_notification(log_entry.id)

        if SEND_TELEGRAM_SIGNALS and bot.sinks:
            try:
                asyncio.run(bot.dispatch_signal(sig))
                logger.info(
                    "✅ Live NDS M30 3-Node signal (#%s) created & queued for %s [%s] %s",
                    log_entry.id,
                    symbol,
                    tf,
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
    tf = norm_tf(time_frame)
    target_tf = "M30" if tf in ("M1", "M5", "M15", "M30") else tf
    htf_bootstrap = int(htf_candles or os.getenv("NDS_HTF_BOOTSTRAP_CANDLES", "10000"))

    try:
        updated = prepare_and_update_candles(
            symbol=symbol,
            time_frame=target_tf,
            full_limit=htf_bootstrap,
            short_limit=300,
            trend_full_limit=htf_bootstrap,
        )
        if not updated:
            logger.warning("⚠️ Candle update failed for %s [%s]; skipping analysis.", symbol, target_tf)
            return

        bot = _get_nds_bot(model_path=model_path)
        all_signals: list[NDSSignal] = []
        with _get_bot_execution_lock(model_path):
            _sync_bot_runtime_state(bot)
            htf_key = (symbol, bot.cfg.trend_timeframe.upper())
            htf_state = bot._stream_htf.get(htf_key, [])

            if not htf_state:
                htf_history = _load_candles_from_db(symbol=symbol, tf=target_tf, limit=None)
                if not htf_history:
                    logger.info("ℹ️ No candles available for %s [%s]", symbol, target_tf)
                    return
                for idx, bar in enumerate(htf_history):
                    sigs = bot.update_closed_candle(
                        symbol=symbol,
                        timeframe=target_tf,
                        candle=bar,
                        evaluate=(idx == len(htf_history) - 1),
                    )
                    if sigs:
                        all_signals.extend(sigs)
            else:
                new_htf = _load_candles_from_db(symbol=symbol, tf=target_tf, after=htf_state[-1].timestamp)
                for bar in new_htf:
                    sigs = bot.update_closed_candle(
                        symbol=symbol,
                        timeframe=target_tf,
                        candle=bar,
                        evaluate=True,
                    )
                    if sigs:
                        all_signals.extend(sigs)

            bot.save_runtime_state(runtime_path)
            report_dir = os.path.join(os.path.dirname(runtime_path) or ".", "n3_forecast_reports")
            bot.export_forecast_report(report_dir)
            htf_count = len(bot._stream_htf.get(htf_key, []))
            logger.info(
                "NDS M30 stream updated: %s [%s], HTF=%d, newly generated signals=%d",
                symbol, target_tf, htf_count, len(all_signals),
            )

        if not all_signals:
            return

        _persist_and_notify_signal(
            symbol=symbol,
            tf=target_tf,
            sigs=all_signals,
            htf_count=htf_count,
            model_path=model_path,
        )
    except Exception as e:
        logger.exception("❌ Error in run_market_ai_analysis_task (%s, %s): %s", symbol, time_frame, e)
    finally:
        close_old_connections()