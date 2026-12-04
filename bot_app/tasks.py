import logging
import os
from typing import Optional

import numpy as np
from django.db import close_old_connections

from bot_app.models import MarketCandle, TradeDecisionLog
from bot_app.services.market_data_service import (
    TREND_TFS_FOR,
    norm_tf,
    prepare_and_update_candles,
)
from bot_app.services.telegram_service import (
    build_signal_payload_for_telegram,
    try_send_super_scalp_signal,
)
from nds_bot.scalp_engine import (
    Candle,
    Direction,
    NDSConfig,
    NDSSuperScalpBot,
    ScalpSignal,
)
from nds_bot.virtual_trade_service import dispatch_signal_to_virtual_thread

logger = logging.getLogger(__name__)

_LAST_PROCESSED_BAR: dict[str, str] = {}
_BOT_INSTANCES: dict[str, NDSSuperScalpBot] = {}
_BOT_MODEL_PATHS: dict[str, str] = {}


def _default_model_path(symbol: str, ltf: str = "1Min") -> str:
    safe_symbol = symbol.replace("/", "_").upper()
    return f"models/nds_hybrid_nn_{safe_symbol}_{ltf}_state.npz"


def _get_nds_bot(
    symbol: str,
    ltf: str = "1Min",
    model_path: Optional[str] = None,
) -> NDSSuperScalpBot:
    key = f"{symbol.upper()}:{ltf}"
    resolved_path = model_path or _default_model_path(symbol, ltf)
    _BOT_MODEL_PATHS[key] = resolved_path

    if key not in _BOT_INSTANCES:
        cfg = NDSConfig(scalp_timeframe="1Min")
        bot = NDSSuperScalpBot(cfg=cfg, sinks=[])
        if resolved_path and (os.path.exists(resolved_path) or os.path.exists(f"{resolved_path}.npz")):
            if bot.hybrid_nn.load_state(resolved_path):
                logger.info(
                    "📂 Loaded NDS Hybrid NN state for %s from %s (steps=%d)",
                    key,
                    resolved_path,
                    bot.hybrid_nn.trained_steps,
                )
        _BOT_INSTANCES[key] = bot

    return _BOT_INSTANCES[key]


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
    if not sigs:
        return

    bot = _get_nds_bot(symbol=symbol, ltf=ltf, model_path=model_path)
    resolved_path = _BOT_MODEL_PATHS.get(f"{symbol.upper()}:{ltf}") or model_path

    # ذخیره وزن‌های شبکه عصبی دقیقاً هنگام دریافت/ثبت سیگنال
    if resolved_path:
        bot.hybrid_nn.save_state(resolved_path)

    for sig in sigs:
        if sig is None:
            continue

        action = "BUY" if sig.direction == Direction.LONG else "SELL"
        sym_dev = float(sig.math_metrics.get("symmetry_deviation_st", 0.0))
        confidence = float(np.clip(1.0 - sym_dev, 0.05, 0.99))
        confirmations = dict(sig.confirmations) if isinstance(sig.confirmations, dict) else {}
        math_metrics = dict(sig.math_metrics) if isinstance(sig.math_metrics, dict) else {}
        chart_annotations = dict(sig.chart_annotations) if isinstance(sig.chart_annotations, dict) else {}
        ai_approved = bool(confirmations.get("hybrid_nn_alignment", confidence >= 0.55))

        snapshot = {
            "strategy_type": "SUPER_SCALP",
            "symbol": symbol,
            "timeframe": ltf,
            "htf": htf,
            "side": action,
            "nds_direction": sig.direction.value,
            "entry_price": float(sig.entry_price),
            "stop_loss": float(sig.stop_loss),
            "tp": float(sig.take_profit_z),
            "tp_z": float(sig.take_profit_z),
            "take_profit": float(sig.take_profit_z),
            "rr": float(sig.risk_reward),
            "final_rr": float(sig.risk_reward),
            "calculated_volume": float(sig.lot_size),
            "cycle_polarity": sig.cycle_polarity.value if sig.cycle_polarity else None,
            "hook_type": sig.hook_type.value if sig.hook_type else None,
            "confirmations": confirmations,
            "math_metrics": math_metrics,
            "ai_prob": confidence,
            "ai_approved": ai_approved,
            "nn_trained_steps": bot.hybrid_nn.trained_steps,
            "ltf_candles_used": ltf_count,
            "htf_candles_used": htf_count,
            "analysis_log": list(sig.notes) if sig.notes else [],
            "dva_risk": {
                "lot_size": float(sig.lot_size),
                "current_drawdown_pct": float(math_metrics.get("dva_current_drawdown_pct", 0.0)),
                "max_drawdown_pct": float(math_metrics.get("dva_max_drawdown_pct", 0.10)),
                "loss_to_recover": float(math_metrics.get("dva_loss_to_recover", 0.0)),
                "recovery_horizon_trades": float(math_metrics.get("dva_recovery_horizon", 5.0)),
                "circuit_breaker_active": bool(math_metrics.get("dva_circuit_breaker_active", 0.0)),
            },
            "chart_annotations": chart_annotations,
        }

        log_entry = TradeDecisionLog.objects.create(
            symbol=symbol,
            action=action,
            ai_confidence=confidence,
            features_snapshot=snapshot,
            notification_status="pending",
        )

        dispatch_signal_to_virtual_thread(sig=sig, decision_log=log_entry)

        if getattr(bot, "send_telegram_signal", False):
            telegram_payload = build_signal_payload_for_telegram(
                sig=sig,
                snapshot=snapshot,
                log_id=log_entry.id,
            )
            sent_ok, msg_id, err_txt = try_send_super_scalp_signal(telegram_payload)
            if sent_ok:
                log_entry.notification_status = "sent"
                log_entry.save(update_fields=["notification_status"])
                logger.info(
                    "✅ Live NDS Super-Scalp signal + chart (#%s, msg_id=%s) sent for %s [%s] %s",
                    log_entry.id,
                    msg_id,
                    symbol,
                    ltf,
                    log_entry.action,
                )
            else:
                log_entry.notification_status = "failed"
                log_entry.save(update_fields=["notification_status"])
                logger.warning(
                    "⚠️ Failed sending Super-Scalp signal (#%s) for %s [%s]: %s",
                    log_entry.id,
                    symbol,
                    ltf,
                    err_txt,
                )


def run_market_ai_analysis_task(
    symbol: str,
    time_frame: str,
    ltf_candles: Optional[int] = None,
    htf_candles: Optional[int] = None,
):
    close_old_connections()
    ltf = norm_tf(time_frame)
    model_path = _default_model_path(symbol, ltf)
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

        bar_key = f"{symbol}:{ltf}:{ltf_candle_objs[-1].timestamp.isoformat()}"
        if _LAST_PROCESSED_BAR.get(f"{symbol}:{ltf}") == bar_key:
            logger.info("ℹ️ Already processed latest bar for %s [%s]; skipping.", symbol, ltf)
            return
        _LAST_PROCESSED_BAR[f"{symbol}:{ltf}"] = bar_key

        # در اولین بار لود وزن‌های ذخیره‌شده انجام می‌شود و در هر بار جدید analyze_timeframe آموزش را ادامه می‌دهد
        bot = _get_nds_bot(symbol=symbol, ltf=ltf, model_path=model_path)
        sigs = bot.analyze_timeframe(
            symbol=symbol,
            timeframe=ltf,
            ltf_candles=ltf_candle_objs,
            htf_candles=htf_candle_objs or None,
        )

        # ذخیره پیشرفت آموزش روی کندل‌های جدید
        bot.hybrid_nn.save_state(model_path)

        if not sigs:
            return

        _persist_and_notify_signal(
            symbol=symbol,
            ltf=ltf,
            htf=htf,
            sigs=sigs,
            ltf_count=len(ltf_candle_objs),
            htf_count=len(htf_candle_objs),
            model_path=model_path,
        )
    except Exception as e:
        logger.exception("❌ Error in run_market_ai_analysis_task (%s, %s): %s", symbol, time_frame, e)
    finally:
        close_old_connections()