import asyncio
import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
from django.db import close_old_connections

from bot_app.models import MarketCandle, TradeDecisionLog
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

logger = logging.getLogger(__name__)

_LAST_PROCESSED_BAR: dict[str, str] = {}
_BOT_INSTANCE: Optional[NDSSuperScalpBot] = None


def _get_nds_bot() -> NDSSuperScalpBot:
    global _BOT_INSTANCE
    if _BOT_INSTANCE is None:
        cfg = NDSConfig(
            scalp_timeframe="1Min",
            trend_timeframe="30Min",
            require_all_five_confirmations=False,
            enforce_rr_1_to_10=False,
            account_balance=float(os.getenv("NDS_ACCOUNT_BALANCE", "100.0")),
            risk_per_trade_pct=float(os.getenv("NDS_RISK_PER_TRADE_PCT", "0.01")),
            point_value_per_lot=float(os.getenv("NDS_POINT_VALUE_PER_LOT", "1.0")),
        )
        _BOT_INSTANCE = NDSSuperScalpBot(cfg=cfg, sinks=[])
    return _BOT_INSTANCE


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


def _load_df_from_db(symbol: str, tf: str, limit: int) -> pd.DataFrame:
    qs = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=tf)
        .order_by("-open_time")[:limit]
    )
    rows = list(qs)
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    rows.reverse()
    df = pd.DataFrame(
        [
            {
                "time": r.open_time,
                "open": float(r.open_price),
                "high": float(r.high_price),
                "low": float(r.low_price),
                "close": float(r.close_price),
                "volume": float(r.volume),
            }
            for r in rows
        ]
    )
    df.set_index("time", inplace=True)
    return df


def _persist_and_notify_signal(
    symbol: str,
    ltf: str,
    htf: Optional[str],
    sig: ScalpSignal,
    ltf_count: int,
    htf_count: int,
) -> TradeDecisionLog:
    action = "BUY" if sig.direction == Direction.LONG else "SELL"
    sym_dev = float(sig.math_metrics.get("symmetry_deviation_st", 0.0))
    confidence = float(np.clip(1.0 - sym_dev, 0.05, 0.99))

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
        "nn_trained_steps": _get_nds_bot().hybrid_nn.trained_steps,
        "ltf_candles_used": ltf_count,
        "htf_candles_used": htf_count,
        "analysis_log": sig.notes,
    }

    log_entry = TradeDecisionLog.objects.create(
        symbol=symbol,
        action=action,
        ai_confidence=confidence,
        features_snapshot=snapshot,
        notification_status="pending",
    )
    enqueue_signal_for_notification(log_entry.id)

    bot = _get_nds_bot()
    if bot.sinks:
        try:
            asyncio.run(bot.dispatch_signal(sig))
        except RuntimeError:
            loop = asyncio.get_event_loop()
            loop.create_task(bot.dispatch_signal(sig))

    return log_entry


def run_market_ai_analysis_task(
    symbol: str,
    time_frame: str,
    ltf_candles: Optional[int] = None,
    htf_candles: Optional[int] = None,
):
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

        bar_key = f"{symbol}:{ltf}:{ltf_candle_objs[-1].timestamp.isoformat()}"
        if _LAST_PROCESSED_BAR.get(f"{symbol}:{ltf}") == bar_key:
            return
        _LAST_PROCESSED_BAR[f"{symbol}:{ltf}"] = bar_key

        bot = _get_nds_bot()
        sig: Optional[ScalpSignal] = bot.analyze_timeframe(
            symbol=symbol,
            timeframe=ltf,
            ltf_candles=ltf_candle_objs,
            htf_candles=htf_candle_objs or None,
        )
        if sig is None:
            logger.info(f"ℹ️ No valid signal generated for {symbol} [{ltf}]")
            return

        log_entry = _persist_and_notify_signal(
            symbol=symbol,
            ltf=ltf,
            htf=htf,
            sig=sig,
            ltf_count=len(ltf_candle_objs),
            htf_count=len(htf_candle_objs),
        )
        logger.info(
            "✅ Live NDS Super-Scalp + Hybrid NN signal (#%s) created & queued for %s [%s] %s",
            log_entry.id,
            symbol,
            ltf,
            log_entry.action,
        )
    except Exception as e:
        logger.exception("❌ Error in run_market_ai_analysis_task (%s, %s): %s", symbol, time_frame, e)
    finally:
        close_old_connections()