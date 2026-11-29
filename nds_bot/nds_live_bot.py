from __future__ import annotations

import time
from typing import Optional

from nds_core import (
    NDSAnalyzer,
    NDSSignal,
    fetch_mt5_rates,
    send_telegram_signal,
)

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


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
    """حلقه اجرای لایو ربات NDS (پیش‌فرض Day Trade: تحلیل M30 و ورود M1)."""
    if mt5 is None:
        raise RuntimeError("کتابخانه MetaTrader5 نصب نیست.")

    htf_tf = htf_timeframe if htf_timeframe is not None else mt5.TIMEFRAME_M30
    ltf_tf = ltf_timeframe if ltf_timeframe is not None else mt5.TIMEFRAME_M1

    analyzer = NDSAnalyzer()
    last_sent_bar_time = None

    print(f"ربات لایو NDS روی نماد {symbol} (تحلیل {htf_label} -> ورود {ltf_label}) شروع به کار کرد...")

    try:
        while True:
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
                        print(f"[LIVE SIGNAL] {signal}")
                        tg_resp = send_telegram_signal(
                            signal=signal,
                            bot_token=bot_token,
                            chat_id=chat_id,
                        )
                        print("پاسخ تلگرام:", tg_resp.get("ok"))
                        last_sent_bar_time = eval_bar_time

            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("توقف دستی ربات لایو.")
    finally:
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
