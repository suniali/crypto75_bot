from __future__ import annotations

import logging
import time
from typing import Optional

from nds_core import (
    GLOBAL_NETWORK_GUARD,
    HTTP_SESSION,
    NDSAnalyzer,
    NDSSignal,
    fetch_mt5_rates,
    send_telegram_signal,
)

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

logger = logging.getLogger("NDS_LiveBot")


def run_live_nds_bot(
    symbol: str = "XAUUSD_l",
    htf_timeframe: Optional[int] = None,
    ltf_timeframe: Optional[int] = None,
    htf_label: str = "M30",
    ltf_label: str = "M1",
    bot_token: str = "YOUR_TELEGRAM_BOT_TOKEN",
    chat_id: str = "YOUR_TELEGRAM_CHAT_ID",
    poll_seconds: int = 10,
) -> None:
    if mt5 is None:
        raise RuntimeError("کتابخانه MetaTrader5 نصب نیست.")

    htf_tf = htf_timeframe if htf_timeframe is not None else mt5.TIMEFRAME_M30
    ltf_tf = ltf_timeframe if ltf_timeframe is not None else mt5.TIMEFRAME_M1

    analyzer = NDSAnalyzer()
    last_sent_bar_time = None

    logger.info(f"ربات لایو NDS روی نماد {symbol} (تحلیل {htf_label} -> ورود {ltf_label}) شروع به کار کرد...")

    try:
        while True:
            try:
                GLOBAL_NETWORK_GUARD.flush_telegram_queue(HTTP_SESSION)

                df_htf = fetch_mt5_rates(symbol=symbol, timeframe=htf_tf, count=400)
                df_ltf = fetch_mt5_rates(symbol=symbol, timeframe=ltf_tf, count=400)

                eval_idx = len(df_ltf) - 2
                eval_bar_time = df_ltf.index[eval_idx]

                if last_sent_bar_time != eval_bar_time:
                    htf_trend, htf_nodes = analyzer.detect_htf_trend_and_nodes(df_htf)
                    if htf_trend != "SIDEWAYS":
                        signal: Optional[NDSSignal] = analyzer.evaluate_123flag_at_index(
                            df_ltf=df_ltf,
                            idx=eval_idx,
                            htf_trend=htf_trend,
                            symbol=symbol,
                            htf_label=htf_label,
                            ltf_label=ltf_label,
                            htf_nodes=htf_nodes,
                        )
                        if signal is not None:
                            logger.info(f"[LIVE SIGNAL] {signal}")
                            tg_resp = send_telegram_signal(
                                signal=signal,
                                bot_token=bot_token,
                                chat_id=chat_id,
                            )
                            logger.info(f"وضعیت ارسال تلگرام: {tg_resp}")
                            analyzer.rf_corrector.save_model()
                            last_sent_bar_time = eval_bar_time

            except ConnectionError as net_err:
                logger.error(f"اختلال شبکه یا اتصال MT5 مدیریت شد: {net_err}")
                time.sleep(max(poll_seconds, 15))
                continue
            except Exception as loop_err:
                logger.exception(f"خطای غیرمنتظره در چرخه لایو (ادامه اجرا): {loop_err}")

            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        logger.info("توقف دستی ربات لایو.")
    finally:
        analyzer.rf_corrector.save_model()
        mt5.shutdown()


if __name__ == "__main__":
    run_live_nds_bot(
        symbol="XAUUSD_l",
        htf_label="M30",
        ltf_label="M1",
        bot_token="YOUR_TELEGRAM_BOT_TOKEN",
        chat_id="YOUR_TELEGRAM_CHAT_ID",
        poll_seconds=10,
    )
