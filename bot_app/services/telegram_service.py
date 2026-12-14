import asyncio
import logging
import html
import io

from decouple import config

from telegram import Bot, Update
from telegram.ext import ContextTypes
from telegram.request import HTTPXRequest

from bot_app.utils.keyboard_helper import MAIN_KEYBOARD

from nds_bot.scalp_engine import ScalpSignal,Direction
from bot_app.services.chart_service import build_signal_chart_png

from bot_app.models import TelegramUser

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


def build_nds_message(sig: ScalpSignal | dict) -> str:
    """تولید توضیح مختصر برای سیگنال NDS؛ پشتیبانی از شیء و دیکشنری outbox."""
    if isinstance(sig, dict):
        features = sig.get("features") or {}
        confirmations = features.get("confirmations") or {}
        action = str(sig.get("action") or features.get("side") or "BUY").upper()
        side_fa = "لانگ (خرید)" if action in ("BUY", "LONG", "1", "+1") else "شورت (فروش)"
        symbol = sig.get("symbol") or features.get("symbol") or "-"
        timeframe = sig.get("timeframe") or features.get("timeframe") or "M1"
        entry = features.get("entry_price", features.get("entry", "-"))
        stop = features.get("stop_loss", features.get("sl", "-"))
        target = features.get("take_profit", features.get("tp", "-"))
        flag_txt = "تأیید شده با حجم پایین" if confirmations.get("flag_f") else "در انتظار/بدون تأیید حجمی"
        sym_txt = "در محدوده تقارن" if confirmations.get("symmetry") else "خارج از محدوده تقارن"
        nn_txt = "هم‌راستا" if confirmations.get("hybrid_nn_alignment") else "ناهم‌راستا"
        p_txt = "هم‌راستا" if confirmations.get("hhrr_p_trend") else "غیرهم‌راستا"
        hook_txt = features.get("hook_type") or "نامشخص"
        return (
            f"ستاپ {side_fa} روی {html.escape(str(symbol))} [{html.escape(str(timeframe))}] | "
            f"ورود: {_fmt_price(entry)}، حد ضرر: {_fmt_price(stop)}، حد سود: {_fmt_price(target)} | "
            f"هوک: {html.escape(str(hook_txt))}، پرچم F: {flag_txt}، تقارن: {sym_txt}، "
            f"مدل ترکیبی LS+NN: {nn_txt}، مدل دو هوک P(t): {p_txt}."
        )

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
    """قالب کاربرپسند، خوانا و منظم سیگنال Super-Scalp NDS همراه با کانفیدنس AI و خلاصه تحلیل."""
    f = signal_data.get("features") or {}
    conf = f.get("confirmations") or {}
    chk = f.get("checklist") or {}
    mm = f.get("math_metrics") or {}
    dva = f.get("dva_risk") or {}

    symbol = html.escape(str(signal_data.get("symbol") or f.get("symbol") or ""))
    side_raw = str(
        signal_data.get("action")
        or f.get("side")
        or f.get("nds_direction")
        or ""
    ).upper()
    if side_raw in ("BUY", "LONG", "1", "+1"):
        side_label = "🟢 خرید (BUY)"
    elif side_raw in ("SELL", "SHORT", "-1"):
        side_label = "🔴 فروش (SELL)"
    else:
        side_label = html.escape(side_raw or "N/A")

    timeframe = html.escape(str(signal_data.get("timeframe") or f.get("timeframe") or "M1"))
    htf = html.escape(str(f.get("htf") or "M30"))

    raw_entry = f.get("entry_price") if f.get("entry_price") is not None else f.get("entry")
    raw_sl = f.get("stop_loss") if f.get("stop_loss") is not None else f.get("sl")
    raw_tp = (
        f.get("take_profit")
        if f.get("take_profit") is not None
        else (f.get("tp_z") if f.get("tp_z") is not None else f.get("tp"))
    )

    if raw_entry is None or raw_sl is None:
        raise ValueError("سیگنال Super-Scalp فاقد Entry یا SL معتبر است و نباید ارسال شود.")

    entry = _fmt_price(raw_entry)
    sl = _fmt_price(raw_sl)
    tp = _fmt_price(raw_tp)
    rr = _fmt_price(f.get("rr"))

    waist_val = mm.get("flag_waist") if mm.get("flag_waist") is not None else f.get("waist_price")
    lvl_864_val = mm.get("level_864") if mm.get("level_864") is not None else f.get("level_864")
    waist = _fmt_price(waist_val)
    lvl_864 = _fmt_price(lvl_864_val)

    m30_aligned = bool(conf.get("m30_trend") or conf.get("m30_aligned") or f.get("m30_aligned", False))
    m30_txt = f"هم‌جهت با {htf}" if m30_aligned else f"مستقل از {htf}"

    flag_ok = chk.get("flag") if chk.get("flag") is not None else conf.get("flag_f")
    seq_ok = (
        chk.get("sequencing")
        if chk.get("sequencing") is not None
        else (conf.get("sequencing_123") if conf.get("sequencing_123") is not None else conf.get("sequencing"))
    )
    fib_ok = (
        chk.get("fib_864")
        if chk.get("fib_864") is not None
        else (conf.get("hook_864") if conf.get("hook_864") is not None else conf.get("fib_864"))
    )
    sym_ok = chk.get("symmetry") if chk.get("symmetry") is not None else conf.get("symmetry")
    hhrr_ok = (
        chk.get("hhrr")
        if chk.get("hhrr") is not None
        else (
            conf.get("hhrr_hook_context")
            if conf.get("hhrr_hook_context") is not None
            else (conf.get("hhrr_p_trend") if conf.get("hhrr_p_trend") is not None else conf.get("hhrr"))
        )
    )

    items = [flag_ok, seq_ok, fib_ok, sym_ok, hhrr_ok]
    score = sum(1 for v in items if v is True)
    checklist_line = (
        f"چک‌لیست ({score}/5): "
        f"Flag {_fmt_bool_badge(flag_ok)} · "
        f"Seq {_fmt_bool_badge(seq_ok)} · "
        f"86.4% {_fmt_bool_badge(fib_ok)} · "
        f"Sym {_fmt_bool_badge(sym_ok)} · "
        f"HHRR {_fmt_bool_badge(hhrr_ok)}"
    )

    # atr_val = mm.get("atr") if mm.get("atr") is not None else f.get("atr")
    # atr_str = _fmt_price(atr_val)

    sym_err = mm.get("symmetry_error") if mm.get("symmetry_error") is not None else f.get("symmetry_error")
    try:
        sym_str = f"{float(sym_err):.2%}" if sym_err is not None else "-"
    except (TypeError, ValueError):
        sym_str = html.escape(str(sym_err))

    ai_approved = (
        signal_data.get("ai_approved")
        if signal_data.get("ai_approved") is not None
        else (f.get("ai_approved") if f.get("ai_approved") is not None else mm.get("ai_approved"))
    )
    nn_steps = f.get("nn_trained_steps")

    if ai_approved is True:
        status_txt = "تایید"
    elif ai_approved is False:
        status_txt = "رد"
    elif nn_steps is not None and int(nn_steps) > 0:
        status_txt = "فعال"
    else:
        status_txt = "مشورتی"

    ai_txt = f"{status_txt} (مدل ترکیبی LS+NN: {nn_steps} مرحله آموزش دیده)" if nn_steps is not None else status_txt

    vol_raw = (
        signal_data.get("calculated_volume")
        if signal_data.get("calculated_volume") is not None
        else (f.get("calculated_volume") if f.get("calculated_volume") is not None else dva.get("lot_size"))
    )
    volume = _fmt_price(vol_raw, default="0")

    risk_usd_raw = (
        signal_data.get("risk_amount_usd")
        if signal_data.get("risk_amount_usd") is not None
        else (f.get("risk_amount_usd") if f.get("risk_amount_usd") is not None else mm.get("risk_amount_usd"))
    )
    risk_usd = _fmt_price(risk_usd_raw, default="0")

    risk_pct_raw = f.get("risk_percentage") if f.get("risk_percentage") is not None else mm.get("risk_percentage")
    risk_txt = (
        f"ریسک: <code>{html.escape(str(risk_pct_raw))}%</code> (<code>{risk_usd}</code>$)"
        if risk_pct_raw is not None
        else f"ریسک: <code>{risk_usd}</code>$"
    )

    cycle_pol = html.escape(str(f.get("cycle_polarity") or "-"))
    hook_type = html.escape(str(f.get("hook_type") or "-"))
    notes_list = f.get("analysis_log") or []
    summary_note = html.escape(str(notes_list[0])) if isinstance(notes_list, list) and notes_list else "-"

    log_id = html.escape(str(signal_data.get("log_id") or signal_data.get("id") or "N/A"))

    return "\n".join([
        f"<b>{symbol}</b> • {side_label} • <code>{timeframe}</code> ({m30_txt})",
        "────────────────────",
        f"ورود: <code>{entry}</code>  |  حد ضرر: <code>{sl}</code>  |  حد سود: <code>{tp}</code>",
        f"نسبت سود به ضرر (R:R): <code>{rr}</code>  |  کمر فلگ: <code>{waist}</code>  |  تراز 86.4%: <code>{lvl_864}</code>",
        "────────────────────",
        checklist_line,
        f"چرخه: <code>{cycle_pol}</code>  |  هوک: <code>{hook_type}</code>",
        f"خطای تقارن: <code>{sym_str}</code>",
        f"🤖 <code>{html.escape(ai_txt)}</code>",
        f"حجم: <code>{volume}</code> لوت  |  {risk_txt}  |  <code>#{log_id}</code>",
        f"📝 <i>تحلیل: {summary_note}</i>",
    ])

async def _try_send_photo_async(photo_bytes: bytes, caption: str, reply_markup=None) -> tuple:
    """ارسال عکس چارت همراه کپشن سیگنال به تلگرام و بازگرداندن (موفقیت، message_id، خطا)."""
    try:
        user = await TelegramUser.objects.filter(is_blocked=False).afirst()
        if not user:
            return False, None, "No active user found"

        bio = io.BytesIO(photo_bytes)
        bio.name = "nds_signal_chart.png"
        msg = await bot.send_photo(
            chat_id=user.chat_id,
            photo=bio,
            caption=caption,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return True, msg.message_id, None
    except Exception as e:
        return False, None, str(e)
    
def try_send_super_scalp_signal(signal_data: dict) -> tuple:
    """ارسال سیگنال Super-Scalp به تلگرام همراه با عکس چارت تحلیل در صورت امکان."""
    try:
        message = build_super_scalp_message(signal_data)
        chart_bytes = build_signal_chart_png(signal_data)
        if chart_bytes:
            return asyncio.run(_try_send_photo_async(chart_bytes, caption=message, reply_markup=MAIN_KEYBOARD))
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except ValueError as ve:
        logger.warning("Skipped incomplete Super-Scalp signal: %s", ve)
        return False, None, str(ve)
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"