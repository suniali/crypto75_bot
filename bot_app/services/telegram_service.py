import asyncio
import logging
import html

from decouple import config

from telegram import Bot, Update
from telegram.ext import ContextTypes
from telegram.request import HTTPXRequest

from bot_app.utils.keyboard_helper import MAIN_KEYBOARD
from bot_app.models import TelegramUser
from nds_bot.scalp_engine import ScalpSignal,Direction

logger = logging.getLogger(__name__)

# کاهش تایم‌اوت‌ها برای اینکه در صورت قطعی شبکه، سریع شکست بخورد و برود سراغ Retry
request_config = HTTPXRequest(connection_pool_size=8, read_timeout=10.0, connect_timeout=10.0)
bot = Bot(token=config('TELEGRAM_BOT_TOKEN'), request=request_config)


# ==========================================
# بخش ۱: توابع امنیتی (برای ربات تلگرام)
# ==========================================
async def security_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = await TelegramUser.objects.filter(is_blocked=False).afirst()
    if not user or update.effective_user.id != user.chat_id:
        user_id = update.effective_user.id if update.effective_user else 'Unknown'
        logger.warning(f'⚠️ Unauthorized access attempt by user ID: {user_id}')
        if update.message:
            await update.message.reply_text('⛔ Access Denied.')
        return False
    return True


# ==========================================
# بخش ۲: ساخت متن پیام
# ==========================================
def _fmt_price(val, default: str = "-") -> str:
    if val is None or val == "":
        return default
    try:
        num = float(val)
        return f"{num:.2f}".rstrip("0").rstrip(".") if "." in f"{num:.2f}" else f"{num:.2f}"
    except (TypeError, ValueError):
        return html.escape(str(val))


def build_nds_message(sig: ScalpSignal) -> str:
    """تولید توضیح مختصر و خوانای ستاپ برای لاگ یا تلگرام بدون تغییر در منطق ربات."""
    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    flag_txt = "تأیید شده با حجم پایین" if sig.confirmations.get("flag_f") else "در انتظار/بدون تأیید حجمی"
    sym_txt = "در محدوده تقارن" if sig.confirmations.get("symmetry") else "خارج از محدوده تقارن"
    nn_txt = "هم‌راستا" if sig.confirmations.get("hybrid_nn_alignment") else "ناهم‌راستا"
    p_txt = "هم‌راستا" if sig.confirmations.get("hhrr_p_trend") else "غیرهم‌راستا"
    hook_txt = sig.hook_type.value if sig.hook_type else "نامشخص"

    return (
        f"ستاپ {side_fa} روی {sig.symbol} [{sig.timeframe}] | "
        f"ورود: {sig.entry_price:.5f}، حد ضرر: {sig.stop_loss:.5f}، حد سود: {sig.take_profit_z:.5f} | "
        f"هوک: {hook_txt}، پرچم F: {flag_txt}، تقارن: {sym_txt}، "
        f"مدل ترکیبی LS+NN: {nn_txt}، مدل دو هوک P(t): {p_txt}."
    )

# ==========================================
# بخش ۳: موتور ارسال با قابلیت Retry (Outbox)
# ==========================================
async def _try_send_async(message: str, reply_markup=None) -> tuple:
    """برمی‌گرداند: (موفقیت، message_id، متن خطا)"""
    try:
        # نکته: در نسخه‌های جدید python-telegram-bot استفاده از async with bot ضروری نیست
        # مگر اینکه ربات را در حال خاموش کردن باشد. اما برای امنیت نگه می‌داریم.
        user = await TelegramUser.objects.filter(is_blocked=False).afirst()
        if not user:
            return False, None, "No active user found"
            
        msg = await bot.send_message(
            chat_id=user.chat_id,
            text=message,
            parse_mode='HTML',
            reply_markup=reply_markup,
        )
        return True, msg.message_id, None
    except Exception as e:
        return False, None, str(e)


def try_send_signal(signal_data: dict) -> tuple:
    """ارسال سیگنال (توسط notification_service.py صدا زده می‌شود)"""
    try:
        message = build_nds_message(signal_data)
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


def try_send_text(text: str) -> tuple:
    """ارسال پیام متنی ساده (مثلاً گزارش آموزش مدل توسط nds_trainer.py)"""
    try:
        return asyncio.run(_try_send_async(html.escape(text)))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"

def _fmt_bool_badge(val: bool | None) -> str:
    if val is True:
        return "✅"
    if val is False:
        return "❌"
    return "➖"


def build_super_scalp_message(signal_data: dict) -> str:
    """متن HTML اختصاصی سیگنال Super-Scalping برای تلگرام (چک‌لیست ۵گانه + کمر فلگ + AI مشورتی)."""
    f = signal_data.get("features") or {}
    chk = f.get("checklist") or {}

    symbol = html.escape(str(signal_data.get("symbol") or f.get("symbol") or "XAUUSD_l"))
    side_raw = str(signal_data.get("action") or signal_data.get("side") or f.get("side") or "").upper()
    if side_raw in ("BUY", "LONG", "1", "+1"):
        side_label = "🟢 خرید اسکالپ (BUY)"
    elif side_raw in ("SELL", "SHORT", "-1"):
        side_label = "🔴 فروش اسکالپ (SELL)"
    else:
        side_label = html.escape(side_raw or "N/A")

    timeframe = html.escape(str(signal_data.get("timeframe") or f.get("timeframe") or "M1"))
    htf = html.escape(str(f.get("htf") or "M30"))

    entry = _fmt_price(signal_data.get("entry_price") or f.get("entry_price") or f.get("entry"))
    sl = _fmt_price(signal_data.get("stop_loss") or f.get("stop_loss") or f.get("sl"))
    tp = _fmt_price(signal_data.get("take_profit") or f.get("take_profit") or f.get("tp"))
    waist = _fmt_price(f.get("waist_price"))
    lvl_864 = _fmt_price(f.get("level_864"))
    rr = _fmt_price(f.get("rr"))

    m30_aligned = bool(f.get("m30_aligned", False))
    m30_line = (
        f"🧭 <b>هم‌راستایی روند ({htf}):</b> ✅ هم‌جهت (اعتبار بالاتر)"
        if m30_aligned
        else f"🧭 <b>هم‌راستایی روند ({htf}):</b> ℹ️ مستقل از روند {htf}"
    )

    score = f.get("checklist_score", sum(1 for v in chk.values() if v))
    checklist_line = (
        f"📋 <b>چک‌لیست اسکالپ ({html.escape(str(score))}/5):</b> "
        f"Flag {_fmt_bool_badge(chk.get('flag'))} | "
        f"Seq {_fmt_bool_badge(chk.get('sequencing'))} | "
        f"86.4% {_fmt_bool_badge(chk.get('fib_864'))} | "
        f"Sym {_fmt_bool_badge(chk.get('symmetry'))} | "
        f"HHRR {_fmt_bool_badge(chk.get('hhrr'))}"
    )

    atr_str = _fmt_price(f.get("atr"))
    garch_raw = f.get("garch_vol")
    try:
        garch_str = f"{float(garch_raw):.6f}" if garch_raw is not None else "-"
    except (TypeError, ValueError):
        garch_str = html.escape(str(garch_raw))

    sym_err = f.get("symmetry_error")
    try:
        sym_str = f"{float(sym_err):.2%}" if sym_err is not None else "-"
    except (TypeError, ValueError):
        sym_str = html.escape(str(sym_err))

    ai_prob = signal_data.get("ai_prob") if signal_data.get("ai_prob") is not None else f.get("ai_prob")
    ai_thr = signal_data.get("ai_threshold") if signal_data.get("ai_threshold") is not None else f.get("ai_threshold")
    ai_approved = signal_data.get("ai_approved") if signal_data.get("ai_approved") is not None else f.get("ai_approved")

    try:
        prob_val = float(ai_prob)
        if ai_approved is None and ai_thr is not None:
            ai_approved = prob_val >= float(ai_thr)
        if ai_approved is True:
            verdict_text = "✅ تایید AI"
        elif ai_approved is False:
            verdict_text = "⚠️ رد AI (مشورتی)"
        else:
            verdict_text = "ℹ️ مشورتی"
        thr_part = f" | حد: {float(ai_thr):.0%}" if ai_thr is not None else ""
        ai_line = f"🤖 <b>نظر AI:</b> {verdict_text} (<code>{prob_val:.1%}{thr_part}</code>)"
    except (TypeError, ValueError):
        ai_line = "🤖 <b>نظر AI:</b> <code>مشورتی (بدون مدل فعال)</code>"

    risk_pct = f.get("risk_percentage", 0.5)
    volume = _fmt_price(signal_data.get("calculated_volume") or f.get("calculated_volume"), default="0")
    risk_usd = _fmt_price(signal_data.get("risk_amount_usd") or f.get("risk_amount_usd"), default="0")
    log_id = html.escape(str(signal_data.get("log_id") or signal_data.get("id") or "N/A"))

    lines = [
        f"⚡ <b>سیگنال Super-Scalp NDS — {symbol}</b> | {side_label}",
        f"⏱ <b>تایم‌فریم:</b> <code>{timeframe}</code> | {m30_line}",
        checklist_line,
        "",
        "🎯 <b>سطوح معاملاتی (Heikin Ashi -> OHLC):</b>",
        f"• ورود (Entry): <code>{entry}</code>",
        f"• حد ضرر (SL پشت فلگ): <code>{sl}</code>",
        f"• حد سود (TP کمر فلگ / نقاط ۱و۲ باز): <code>{tp}</code> (R:R = <code>{rr}</code>)",
        f"• مرجع کمر فلگ: <code>{waist}</code> | تراز 86.4%: <code>{lvl_864}</code>",
        "",
        "📐 <b>نوسان و تقارن:</b>",
        f"• ATR: <code>{atr_str}</code> | GARCH: <code>{garch_str}</code> | خطای تقارن: <code>{sym_str}</code>",
        ai_line,
        "",
        f"📊 <b>حجم (ریسک {html.escape(str(risk_pct))}%):</b> <code>{volume}</code> لوت | 💵 <b>ریسک:</b> <code>{risk_usd}</code>$",
        f"🔖 <i>شناسه لاگ: #{log_id}</i>",
    ]
    return "\n".join(lines)


def try_send_super_scalp_signal(signal_data: dict) -> tuple:
    """ارسال سیگنال Super-Scalp به تلگرام با همان موتور Retry و کیبورد اصلی."""
    try:
        message = build_super_scalp_message(signal_data)
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"