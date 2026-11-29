import logging
import os
from django.db import close_old_connections

logger = logging.getLogger(__name__)


def run_market_ai_analysis_task(symbol, time_frame: str):
    """تسک تحلیل بازار: NDS Day-trade و سپس (اختیاری) Super-Scalp. خاموش‌کردن اسکالپ: NDS_ENABLE_SCALP=0"""
    close_old_connections()
    # logger.info(f"🤖 [AI Task Triggered] Starting market analysis for {symbol} ...")
    # try:
    #     result = evaluate_market_and_execute(symbol=symbol, time_frame=time_frame)
    #     status = result.get("status")
    #     logger.info(f"⚙️ Status: {status}")
    #     if status == "approved_signal":
    #         logger.info(f"✅ Signal #{result.get('log_id')} queued for notification.")
    #     else:
    #         logger.info(f"ℹ️ Reason: {result.get('reason')}")

    #     if os.getenv("NDS_ENABLE_SCALP", "1") == "1":
    #         scalp_res = evaluate_super_scalp_and_execute(symbol=symbol, time_frame=time_frame, require_all_5_checks=False)
    #         logger.info(f"⚡ [SuperScalp] Status: {scalp_res.get('status')} | {scalp_res.get('reason', '')}")
    # except Exception as e:
    #     logger.exception(f"❌ Error in task: {e}")
    # finally:
    #     close_old_connections()
