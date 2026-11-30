import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
from django.db import close_old_connections

from bot_app.models import MarketCandle, TradeDecisionLog
from bot_app.services.market_data_service import norm_tf, prepare_and_update_candles
from bot_app.services.notification_service import enqueue_signal_for_notification
from nds_bot.nds_core import TREND_TFS_FOR, get_shared_rf_model_path,NDSAnalyzer, NDSSignal, persist_analysis_log


logger = logging.getLogger(__name__)

_ANALYZER_CACHE: dict[str, NDSAnalyzer] = {}
_LAST_PROCESSED_BAR: dict[str, str] = {}


def _get_analyzer(symbol: str) -> NDSAnalyzer:
    key = symbol.upper()
    if key not in _ANALYZER_CACHE:
        _ANALYZER_CACHE[key] = NDSAnalyzer(model_path=get_shared_rf_model_path(symbol))
    return _ANALYZER_CACHE[key]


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


def run_market_ai_analysis_task(
    symbol: str,
    time_frame: str,
    ltf_candles: Optional[int] = None,
    htf_candles: Optional[int] = None,
):
    """
    تسک لایو تحلیل بازار NDS:
    مدل RF را فقط وقتی سیگنال تاییدشده صادر شود آپدیت/بازآموزش و ذخیره می‌کند.
    """
    close_old_connections()
    ltf = norm_tf(time_frame)
    trend_tfs = TREND_TFS_FOR.get(ltf, [])
    if not trend_tfs:
        logger.warning("⚠️ No trend timeframes configured for LTF=%s (%s).", ltf, symbol)
        return

    htf = trend_tfs[-1]
    ltf_limit = int(ltf_candles or os.getenv("NDS_LTF_CANDLES", "3000"))
    htf_limit = int(htf_candles or os.getenv("NDS_HTF_CANDLES", "1200"))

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

        df_ltf = _load_df_from_db(symbol=symbol, tf=ltf, limit=ltf_limit)
        df_htf = _load_df_from_db(symbol=symbol, tf=htf, limit=htf_limit)
        if len(df_ltf) < 60 or len(df_htf) < 40:
            logger.info("ℹ️ Insufficient candles for %s: LTF=%d, HTF=%d", symbol, len(df_ltf), len(df_htf))
            return

        eval_idx = len(df_ltf) - 1
        bar_key = f"{symbol}:{ltf}:{df_ltf.index[eval_idx].isoformat()}"
        if _LAST_PROCESSED_BAR.get(f"{symbol}:{ltf}") == bar_key:
            return

        analyzer = _get_analyzer(symbol)
        htf_trend, htf_nodes, htf_scenario, htf_target_864 = analyzer.detect_htf_trend_and_nodes(df_htf)
        _LAST_PROCESSED_BAR[f"{symbol}:{ltf}"] = bar_key

        persist_analysis_log(
                    {
                        "event": "HTF_TREND_DETECTED",
                        "source": "celery_task",
                        "symbol": symbol,
                        "htf": htf,
                        "ltf": ltf,
                        "bar_time": str(df_ltf.index[eval_idx]),
                        "htf_trend": htf_trend,
                        "htf_scenario": htf_scenario,
                        "htf_cycle_target_864": htf_target_864,
                        "htf_nodes": htf_nodes,
                    }
        )

        if htf_trend == "SIDEWAYS":
            return

        sig: Optional[NDSSignal] = analyzer.evaluate_123flag_at_index(
            df_ltf=df_ltf,
            idx=eval_idx,
            htf_trend=htf_trend,
            symbol=symbol,
            htf_label=htf,
            ltf_label=ltf,
            htf_nodes=htf_nodes,
            htf_scenario=htf_scenario,
            htf_cycle_target_864=htf_target_864,
            train_rf_on_signal=True,
        )
        if sig is None:
            return

        confidence = float(np.clip(1.0 - float(sig.symmetry_deviation), 0.05, 0.99))
        snapshot = {
            "strategy_type": "NDS_DAY_TRADE",
            "symbol": symbol,
            "timeframe": ltf,
            "htf": htf,
            "htf_trend": htf_trend,
            "htf_scenario": sig.htf_scenario,
            "hook_sequence_trace": sig.hook_sequence_trace,
            "side": sig.direction,
            "entry_price": sig.entry_price,
            "stop_loss": sig.stop_loss,
            "tp1": sig.take_profit_1,
            "tp2": sig.take_profit_2,
            "take_profit": sig.take_profit_2,
            "tp1_source": sig.tp1_source,
            "tp2_source": sig.tp2_source,
            "node123_exit_level": sig.node123_exit_level,
            "exit_rule": "NODE_123_FINAL_EXIT_ALWAYS",
            "rr": sig.rr_ratio,
            "hurst": sig.hurst,
            "fractal_dimension": sig.fractal_dimension,
            "symmetry_error": sig.symmetry_deviation,
            "kalman_leg_length": sig.kalman_leg_length,
            "rf_corrected_leg_length": sig.rf_corrected_leg_length,
            "displacement_atr_ratio": sig.displacement_atr_ratio,
            "hook_type": sig.hook_type,
            "cycle_phase": sig.cycle_phase,
            "flag_transition": sig.flag_transition,
            "nsi_score": sig.nsi_score,
            "lml_tail_risk": sig.lml_tail_risk,
            "ltf_candles_used": len(df_ltf),
            "htf_candles_used": len(df_htf),
            "analysis_log": sig.analysis_log,
        }

        log_entry = TradeDecisionLog.objects.create(
            symbol=symbol,
            action=sig.direction,
            ai_confidence=confidence,
            features_snapshot=snapshot,
            notification_status="pending",
        )
        persist_analysis_log(
            {
                "event": "TASK_SIGNAL_CREATED",
                "trade_decision_log_id": log_entry.id,
                "symbol": symbol,
                "htf": htf,
                "ltf": ltf,
                "direction": sig.direction,
                "analysis_log": sig.analysis_log,
            }
        )
        enqueue_signal_for_notification(log_entry.id)
        analyzer.rf_corrector.save_model()
        logger.info(
            "✅ Live NDS signal (#%s) created & RF model saved for %s [%s<-%s] %s",
            log_entry.id,
            symbol,
            ltf,
            htf,
            sig.direction,
        )
    except Exception as e:
        logger.exception("❌ Error in run_market_ai_analysis_task (%s, %s): %s", symbol, time_frame, e)
    finally:
        close_old_connections()