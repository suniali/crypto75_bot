import asyncio
import html
import io
import logging
from typing import Any

from asgiref.sync import sync_to_async
from decouple import config
from telegram import Bot, Update
from telegram.ext import ContextTypes
from telegram.request import HTTPXRequest

from bot_app.models import TelegramUser
from bot_app.services.chart_service import render_nds_scalp_chart_bytes
from bot_app.utils.keyboard_helper import MAIN_KEYBOARD
from nds_bot.scalp_engine import Direction, ScalpSignal

logger = logging.getLogger(__name__)

request_config = HTTPXRequest(connection_pool_size=8, read_timeout=10.0, connect_timeout=10.0)
bot = Bot(token=config("TELEGRAM_BOT_TOKEN"), request=request_config)

TELEGRAM_CAPTION_MAX_LEN = 1024


# ==========================================
# بخش ۱: توابع امنیتی (برای ربات تلگرام)
# ==========================================
async def security_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = await TelegramUser.objects.filter(is_blocked=False).afirst()
    effective_user = update.effective_user
    if not user or not effective_user or effective_user.id != user.chat_id:
        user_id = effective_user.id if effective_user else "Unknown"
        logger.warning(f"⚠️ Unauthorized access attempt by user ID: {user_id}")
        if update.message:
            await update.message.reply_text("⛔ Access Denied.")
        return False
    return True


# ==========================================
# بخش ۲: ساخت متن پیام و ابزارهای کمکی
# ==========================================
def _run_coro_sync(coro):
    """اجرای ایمن coroutine چه در محیط بدون event loop و چه در محیط دارای loop فعال."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _as_dict(data: Any) -> dict[str, Any]:
    """تبدیل ایمن ScalpSignal یا هر آبجکت/دیکشنری به dict بدون خطای attribute."""
    if isinstance(data, dict):
        return data
    if isinstance(data, ScalpSignal):
        return {
            "symbol": data.symbol,
            "timeframe": data.timeframe,
            "action": "BUY" if data.direction == Direction.LONG else "SELL",
            "side": "BUY" if data.direction == Direction.LONG else "SELL",
            "nds_direction": data.direction.value,
            "entry_price": data.entry_price,
            "stop_loss": data.stop_loss,
            "take_profit": data.take_profit_z,
            "tp_z": data.take_profit_z,
            "rr": data.risk_reward,
            "calculated_volume": data.lot_size,
            "cycle_polarity": data.cycle_polarity.value if data.cycle_polarity else None,
            "hook_type": data.hook_type.value if data.hook_type else None,
            "confirmations": dict(data.confirmations or {}),
            "math_metrics": dict(data.math_metrics or {}),
            "analysis_log": list(data.notes or []),
            "chart_annotations": dict(data.chart_annotations or {}),
            "timestamp": data.timestamp.isoformat() if data.timestamp else None,
        }
    if data is None:
        return {}
    return {
        k: getattr(data, k)
        for k in (
            "symbol",
            "timeframe",
            "action",
            "side",
            "nds_direction",
            "entry_price",
            "stop_loss",
            "take_profit",
            "tp_z",
            "rr",
            "calculated_volume",
            "cycle_polarity",
            "hook_type",
            "confirmations",
            "math_metrics",
            "analysis_log",
            "chart_annotations",
            "features",
        )
        if hasattr(data, k)
    }


def _fmt_price(val, default: str = "-", decimals: int = 5) -> str:
    if val is None or val == "":
        return default
    try:
        num = float(val)
        if num == 0:
            return default
        formatted = f"{num:.{decimals}f}"
        return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted
    except (TypeError, ValueError):
        return html.escape(str(val))


def _fmt_bool_badge(val: bool | None) -> str:
    if val is True:
        return "✅"
    if val is False:
        return "❌"
    return "➖"


def _truncate_caption(text: str, max_len: int = TELEGRAM_CAPTION_MAX_LEN) -> str:
    if len(text) <= max_len:
        return text
    suffix = "…"
    return text[: max_len - len(suffix)] + suffix


def build_signal_payload_for_telegram(
    sig: ScalpSignal,
    snapshot: dict,
    log_id: int | str | None = None,
) -> dict:
    """آماده‌سازی payload یکپارچه برای ارسال پیام، انوتیشن‌ها و رسم چارت."""
    snap_dict = snapshot if isinstance(snapshot, dict) else {}
    payload = dict(snap_dict)
    payload["log_id"] = log_id
    payload["symbol"] = sig.symbol
    payload["timeframe"] = sig.timeframe
    payload["action"] = "BUY" if sig.direction == Direction.LONG else "SELL"
    payload["calculated_volume"] = sig.lot_size
    payload["features"] = snap_dict
    return payload


def _build_annotations_summary_line(ann: dict) -> str:
    """استخراج خلاصه هوک بزرگ، هوک دوم و نودهای 1-2-3 از chart_annotations."""
    if not isinstance(ann, dict) or not ann:
        return "🪝 انوتیشن: <code>-</code>"

    macro_hook = ann.get("macro_hook") if isinstance(ann.get("macro_hook"), dict) else {}
    hook_2 = ann.get("hook_2") if isinstance(ann.get("hook_2"), dict) else {}
    nodes_123 = ann.get("nodes_123") if isinstance(ann.get("nodes_123"), list) else []

    h1_lbl = html.escape(str(macro_hook.get("label") or "H1"))
    h1_amp = _fmt_price(macro_hook.get("amplitude"))

    h2_lbl = html.escape(str(hook_2.get("label") or "H2"))
    h2_end = hook_2.get("end") if isinstance(hook_2.get("end"), dict) else {}
    h2_price = _fmt_price(h2_end.get("price"))

    nodes_txt = (
        " &rarr; ".join(
            f"N{html.escape(str(nd.get('label', '')))}@{_fmt_price(nd.get('price'))}"
            for nd in nodes_123
            if isinstance(nd, dict)
        )
        or "-"
    )
    return f"🪝 <code>{h1_lbl} (amp:{h1_amp})</code> | <code>{h2_lbl}@{h2_price}</code> | نودها: <code>{nodes_txt}</code>"


def build_nds_message(sig) -> str:
    """تولید توضیح مختصر و خوانای ستاپ برای لاگ یا تلگرام (پشتیبانی از ScalpSignal و dict)."""
    d = _as_dict(sig)
    if not d:
        return html.escape(str(sig))

    feat = d.get("features") if isinstance(d.get("features"), dict) else {}
    conf = (
        feat.get("confirmations")
        if isinstance(feat.get("confirmations"), dict)
        else (d.get("confirmations") if isinstance(d.get("confirmations"), dict) else {})
    )
    side_raw = str(
        d.get("action") or d.get("side") or d.get("nds_direction") or feat.get("side") or ""
    ).upper()
    is_long = side_raw in ("BUY", "LONG", "1", "+1")
    symbol = html.escape(str(d.get("symbol") or feat.get("symbol") or "-"))
    tf = html.escape(str(d.get("timeframe") or feat.get("timeframe") or "1Min"))
    entry_val = d.get("entry_price") if d.get("entry_price") is not None else feat.get("entry_price")
    sl_val = d.get("stop_loss") if d.get("stop_loss") is not None else feat.get("stop_loss")
    tp_val = (
        d.get("take_profit")
        if d.get("take_profit") is not None
        else (d.get("tp_z") if d.get("tp_z") is not None else feat.get("take_profit"))
    )
    hook_txt = html.escape(str(d.get("hook_type") or feat.get("hook_type") or "نامشخص"))
    nn_align = d.get("ai_approved") if d.get("ai_approved") is not None else conf.get("hybrid_nn_alignment")
    hhrr_align = (
        conf.get("hhrr_hook_context") if conf.get("hhrr_hook_context") is not None else conf.get("hhrr_p_trend")
    )

    side_fa = "لانگ (خرید)" if is_long else "شورت (فروش)"
    flag_txt = "تأیید شده با حجم پایین" if conf.get("flag_f") else "در انتظار/بدون تأیید حجمی"
    sym_txt = "در محدوده تقارن" if conf.get("symmetry") else "خارج از محدوده تقارن"
    nn_txt = "هم‌راستا" if nn_align else "ناهم‌راستا"
    p_txt = "هم‌راستا" if hhrr_align else "غیرهم‌راستا"

    return (
        f"ستاپ {side_fa} روی {symbol} [{tf}] | "
        f"ورود: {_fmt_price(entry_val)}، حد ضرر: {_fmt_price(sl_val)}، حد سود: {_fmt_price(tp_val)} | "
        f"هوک: {hook_txt}، پرچم F: {flag_txt}، تقارن: {sym_txt}، "
        f"مدل ترکیبی LS+NN: {nn_txt}، مدل دو هوک P(t): {p_txt}."
    )


def build_super_scalp_message(signal_data: dict) -> str:
    """قالب کاربرپسند، خوانا و منظم سیگنال Super-Scalp NDS همراه با انوتیشن‌ها، AI و DVA."""
    data = _as_dict(signal_data)
    raw_f = data.get("features")
    f = raw_f if isinstance(raw_f, dict) and raw_f else data

    conf = (
        f.get("confirmations")
        if isinstance(f.get("confirmations"), dict)
        else (data.get("confirmations") if isinstance(data.get("confirmations"), dict) else {})
    )
    chk = f.get("checklist") if isinstance(f.get("checklist"), dict) else {}
    mm = (
        f.get("math_metrics")
        if isinstance(f.get("math_metrics"), dict)
        else (data.get("math_metrics") if isinstance(data.get("math_metrics"), dict) else {})
    )
    dva = (
        f.get("dva_risk")
        if isinstance(f.get("dva_risk"), dict)
        else (data.get("dva_risk") if isinstance(data.get("dva_risk"), dict) else {})
    )
    ann = (
        f.get("chart_annotations")
        if isinstance(f.get("chart_annotations"), dict)
        else (data.get("chart_annotations") if isinstance(data.get("chart_annotations"), dict) else {})
    )

    symbol = html.escape(str(data.get("symbol") or f.get("symbol") or ""))
    side_raw = str(data.get("action") or f.get("side") or f.get("nds_direction") or "").upper()
    if side_raw in ("BUY", "LONG", "1", "+1"):
        side_label = "🟢 خرید (BUY)"
    elif side_raw in ("SELL", "SHORT", "-1"):
        side_label = "🔴 فروش (SELL)"
    else:
        side_label = html.escape(side_raw or "N/A")

    timeframe = html.escape(str(data.get("timeframe") or f.get("timeframe") or "1Min"))
    htf = html.escape(str(f.get("htf") or data.get("htf") or "30Min"))

    raw_entry = f.get("entry_price") if f.get("entry_price") is not None else (data.get("entry_price") or f.get("entry"))
    raw_sl = f.get("stop_loss") if f.get("stop_loss") is not None else (data.get("stop_loss") or f.get("sl"))
    raw_tp = (
        f.get("take_profit")
        if f.get("take_profit") is not None
        else (
            data.get("take_profit")
            if data.get("take_profit") is not None
            else (f.get("tp_z") if f.get("tp_z") is not None else f.get("tp"))
        )
    )

    if raw_entry is None or raw_sl is None:
        raise ValueError("سیگنال Super-Scalp فاقد Entry یا SL معتبر است و نباید ارسال شود.")

    entry = _fmt_price(raw_entry)
    sl = _fmt_price(raw_sl)
    tp = _fmt_price(raw_tp)
    rr = _fmt_price(f.get("rr") or data.get("final_rr"), decimals=2)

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

    sym_err = mm.get("symmetry_deviation_st") if mm.get("symmetry_deviation_st") is not None else f.get("symmetry_error")
    try:
        sym_str = f"{float(sym_err):.2%}" if sym_err is not None else "-"
    except (TypeError, ValueError):
        sym_str = html.escape(str(sym_err))

    ai_approved = (
        data.get("ai_approved")
        if data.get("ai_approved") is not None
        else (f.get("ai_approved") if f.get("ai_approved") is not None else mm.get("ai_approved"))
    )
    nn_steps = f.get("nn_trained_steps") if f.get("nn_trained_steps") is not None else data.get("nn_trained_steps")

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
        data.get("calculated_volume")
        if data.get("calculated_volume") is not None
        else (f.get("calculated_volume") if f.get("calculated_volume") is not None else dva.get("lot_size"))
    )
    volume = _fmt_price(vol_raw, default="0", decimals=2)

    risk_usd_raw = (
        data.get("risk_amount_usd")
        if data.get("risk_amount_usd") is not None
        else (
            f.get("risk_amount_usd")
            if f.get("risk_amount_usd") is not None
            else (mm.get("dva_risk_amount") if mm.get("dva_risk_amount") is not None else mm.get("risk_amount_usd"))
        )
    )
    risk_usd = _fmt_price(risk_usd_raw, default="0", decimals=2)

    risk_pct_raw = (
        f.get("risk_percentage")
        if f.get("risk_percentage") is not None
        else (mm.get("dva_risk_per_trade_pct") if mm.get("dva_risk_per_trade_pct") is not None else mm.get("risk_percentage"))
    )
    risk_txt = (
        f"ریسک: <code>{html.escape(str(risk_pct_raw))}%</code> (<code>{risk_usd}</code>$)"
        if risk_pct_raw is not None
        else f"ریسک: <code>{risk_usd}</code>$"
    )

    cycle_pol = html.escape(str(f.get("cycle_polarity") or data.get("cycle_polarity") or "-"))
    hook_type = html.escape(str(f.get("hook_type") or data.get("hook_type") or "-"))
    notes_list = f.get("analysis_log") or data.get("analysis_log") or []
    summary_note = html.escape(str(notes_list[0])) if isinstance(notes_list, list) and notes_list else "-"

    log_id = html.escape(str(data.get("log_id") or data.get("id") or "N/A"))
    hurst_val = mm.get("hurst_h")
    hurst_str = f"{float(hurst_val):.3f}" if hurst_val is not None else "-"
    seq_stage = html.escape(str(f.get("sequence_stage") or mm.get("ns_sequence_stage") or "NONE"))
    seq_next = html.escape(str(f.get("expected_next") or mm.get("ns_expected_next") or "NONE"))
    dva_lot = _fmt_price(dva.get("lot_size") or mm.get("dva_lot_size"), default=volume, decimals=2)
    dva_dd_raw = dva.get("current_drawdown_pct", mm.get("dva_current_drawdown_pct", 0.0))
    dva_dd_num = float(dva_dd_raw or 0.0)
    dva_dd = f"{(dva_dd_num * 100 if dva_dd_num <= 1 else dva_dd_num):.1f}%"
    cb_active = bool(dva.get("circuit_breaker_active") or mm.get("dva_circuit_breaker_active"))
    dva_engine_status = "🔴 قفل (CB)" if cb_active else "🟢 نرمال"
    bal_raw = dva.get("account_balance") if dva.get("account_balance") is not None else mm.get("dva_account_balance")
    bal_txt = f" | بالانس: <code>{_fmt_price(bal_raw, decimals=2)}</code>$" if bal_raw is not None else ""
    ann_line = _build_annotations_summary_line(ann)

    return "\n".join([
        f"<b>{symbol}</b> • {side_label} • <code>{timeframe}</code> ({m30_txt})",
        "────────────────────",
        f"ورود: <code>{entry}</code>  |  حد ضرر: <code>{sl}</code>  |  حد سود: <code>{tp}</code>",
        f"نسبت سود به ضرر (R:R): <code>{rr}</code>  |  کمر فلگ: <code>{waist}</code>  |  تراز 86.4%: <code>{lvl_864}</code>",
        ann_line,
        "────────────────────",
        checklist_line,
        f"چرخه: <code>{cycle_pol}</code>  |  هوک: <code>{hook_type}</code>  |  Hurst: <code>{hurst_str}</code>",
        f"خطای تقارن: <code>{sym_str}</code>  |  استراکچر: <code>{seq_stage} &rarr; {seq_next}</code>",
        f"🤖 <code>{html.escape(ai_txt)}</code>",
        f"🛡️ DVA: <b>{dva_engine_status}</b> | حجم: <code>{dva_lot}</code> | DD: <code>{dva_dd}</code>{bal_txt}",
        f"{risk_txt}  |  <code>#{log_id}</code>",
        f"📝 <i>تحلیل: {summary_note}</i>",
    ])


# ==========================================
# بخش ۳: موتور ارسال عکس و پیام به تلگرام
# ==========================================
async def _get_active_telegram_user() -> TelegramUser | None:
    try:
        return await TelegramUser.objects.filter(is_blocked=False).afirst()
    except Exception:
        return await sync_to_async(lambda: TelegramUser.objects.filter(is_blocked=False).first())()


async def _try_send_async(message: str, reply_markup=None) -> tuple:
    """برمی‌گرداند: (موفقیت، message_id، متن خطا)"""
    try:
        user = await _get_active_telegram_user()
        if not user:
            return False, None, "No active user found"

        msg = await bot.send_message(
            chat_id=user.chat_id,
            text=message,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return True, msg.message_id, None
    except Exception as e:
        return False, None, str(e)


async def _try_send_photo_async(photo_bytes: bytes, caption: str, reply_markup=None) -> tuple:
    """ارسال عکس چارت همراه کپشن سیگنال به تلگرام و بازگرداندن (موفقیت، message_id، خطا)."""
    try:
        user = await _get_active_telegram_user()
        if not user:
            return False, None, "No active user found"

        bio = io.BytesIO(photo_bytes)
        bio.name = "nds_signal_chart.png"
        safe_caption = _truncate_caption(caption)
        msg = await bot.send_photo(
            chat_id=user.chat_id,
            photo=bio,
            caption=safe_caption,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return True, msg.message_id, None
    except Exception as e:
        return False, None, str(e)


def try_send_signal(signal_data: dict) -> tuple:
    """ارسال سیگنال متنی (توسط notification_service.py صدا زده می‌شود)."""
    try:
        message = build_nds_message(signal_data)
        return _run_coro_sync(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except Exception as e:
        return False, None, f"telegram wrapper error: {e}"


def try_send_text(text: str) -> tuple:
    """ارسال پیام متنی ساده."""
    try:
        return _run_coro_sync(_try_send_async(html.escape(text)))
    except Exception as e:
        return False, None, f"telegram wrapper error: {e}"


def try_send_super_scalp_signal(signal_data: dict) -> tuple:
    """ارسال سیگنال Super-Scalp به تلگرام همراه با عکس چارت تحلیل در صورت امکان."""
    try:
        message = build_super_scalp_message(signal_data)
        chart_bytes = render_nds_scalp_chart_bytes(signal_data)
        if chart_bytes:
            photo_ok, msg_id, err = _run_coro_sync(
                _try_send_photo_async(chart_bytes, caption=message, reply_markup=MAIN_KEYBOARD)
            )
            if photo_ok:
                return True, msg_id, None
            logger.warning("Photo send failed (%s); falling back to text message.", err)
        return _run_coro_sync(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except ValueError as ve:
        logger.warning("Skipped incomplete Super-Scalp signal: %s", ve)
        return False, None, str(ve)
    except Exception as e:
        return False, None, f"telegram wrapper error: {e}"