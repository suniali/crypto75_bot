import asyncio
import logging
import html
import io
import os

from decouple import config
from telegram import Bot, Update
from telegram.ext import ContextTypes
from telegram.request import HTTPXRequest

from bot_app.utils.keyboard_helper import MAIN_KEYBOARD
from nds_bot.nds_engine import Direction, NDSSignal
from bot_app.services.chart_service import build_signal_chart_png
from bot_app.models import TelegramUser

logger = logging.getLogger(__name__)

request_config = HTTPXRequest(connection_pool_size=8, read_timeout=10.0, connect_timeout=10.0)
bot = Bot(token=config("TELEGRAM_BOT_TOKEN"), request=request_config)


async def security_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = await TelegramUser.objects.filter(is_blocked=False).afirst()
    if not user or update.effective_user.id != user.chat_id:
        user_id = update.effective_user.id if update.effective_user else "Unknown"
        logger.warning(f"⚠️ Unauthorized access attempt by user ID: {user_id}")
        if update.message:
            await update.message.reply_text("⛔ Access Denied.")
        return False
    return True


def _fmt_price(val, default: str = "-") -> str:
    if val is None or val == "":
        return default
    try:
        num = float(val)
        formatted = f"{num:.5f}".rstrip("0").rstrip(".")
        return formatted if formatted else "0"
    except (TypeError, ValueError):
        return html.escape(str(val))


def _resolve_confirmations(conf: dict) -> tuple[bool, bool, bool]:
    m30_ok = bool(conf.get("m30_three_node_direction", conf.get("leg1_symmetry_calculated", False)))
    n3_ok = bool(conf.get("m30_n3_predicted", conf.get("n3_zone_predicted", False)))
    rf_ok = bool(conf.get("random_forest_alignment", conf.get("random_forest_trust", False)))
    return m30_ok, n3_ok, rf_ok


def build_nds_message(sig: NDSSignal | dict) -> str:
    if isinstance(sig, dict):
        features = sig.get("features") or {}
        confirmations = features.get("confirmations") or {}
        m30_ok, n3_ok, rf_ok = _resolve_confirmations(confirmations)
        action = str(sig.get("action") or features.get("side") or "BUY").upper()
        side_fa = "لانگ (خرید)" if action in ("BUY", "LONG", "1", "+1") else "شورت (فروش)"
        symbol = sig.get("symbol") or features.get("symbol") or "-"
        timeframe = sig.get("timeframe") or features.get("timeframe") or "M30"
        entry = features.get("entry_price", features.get("entry", "-"))
        stop = features.get("stop_loss", features.get("sl", "-"))
        target = features.get("take_profit", features.get("tp", "-"))
        return (
            f"ستاپ {side_fa} روی {html.escape(str(symbol))} [{html.escape(str(timeframe))}] | "
            f"ورود: {_fmt_price(entry)}، حد ضرر: {_fmt_price(stop)}، حد سود: {_fmt_price(target)} | "
            f"N3: {'تایید/پیش‌بینی' if n3_ok else 'نامشخص'}، "
            f"RF: {'هم‌راستا' if rf_ok else 'اطلاعاتی/ناهم‌راستا'}، "
            f"M30: {'هم‌جهت' if m30_ok else 'نامشخص'}."
        )

    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    m30_ok, n3_ok, rf_ok = _resolve_confirmations(sig.confirmations)
    return (
        f"ستاپ {side_fa} روی {sig.symbol} [{sig.timeframe}] | "
        f"ورود: {sig.entry_price:.5f}، حد ضرر: {sig.stop_loss:.5f}، حد سود: {sig.take_profit_z:.5f} | "
        f"N3: {'تایید/پیش‌بینی' if n3_ok else 'نامشخص'}، "
        f"RF: {'هم‌راستا' if rf_ok else 'اطلاعاتی/ناهم‌راستا'}، "
        f"M30: {'هم‌جهت' if m30_ok else 'نامشخص'}."
    )


def build_nds_m30_message(signal_data: dict) -> str:
    f = signal_data.get("features") or {}
    conf = f.get("confirmations") or {}
    mm = f.get("math_metrics") or {}
    dva = f.get("dva_risk") or {}
    ann = f.get("chart_annotations") or {}
    n3_zone = ann.get("n3_prediction_and_zone") or {}

    symbol = html.escape(str(signal_data.get("symbol") or f.get("symbol") or ""))
    side_raw = str(signal_data.get("action") or f.get("side") or f.get("nds_direction") or "").upper()
    if side_raw in ("BUY", "LONG", "1", "+1"):
        side_label = "🟢 خرید (BUY)"
    elif side_raw in ("SELL", "SHORT", "-1"):
        side_label = "🔴 فروش (SELL)"
    else:
        side_label = html.escape(side_raw or "N/A")

    timeframe = html.escape(str(signal_data.get("timeframe") or f.get("timeframe") or "M30"))
    entry = _fmt_price(f.get("entry_price") if f.get("entry_price") is not None else f.get("entry"))
    sl = _fmt_price(f.get("stop_loss") if f.get("stop_loss") is not None else f.get("sl"))
    tp = _fmt_price(f.get("take_profit") if f.get("take_profit") is not None else f.get("tp_z"))
    if entry == "-" or sl == "-":
        raise ValueError("سیگنال فاقد Entry یا SL معتبر است.")

    rr = _fmt_price(f.get("rr"))
    m30_864 = _fmt_price(mm.get("m30_projected_864") if mm.get("m30_projected_864") is not None else mm.get("projected_864"))
    n3_pred = _fmt_price(mm.get("m30_predicted_n3_price") if mm.get("m30_predicted_n3_price") is not None else mm.get("predicted_n3_price"))
    z_low = _fmt_price(mm.get("n3_zone_low") if mm.get("n3_zone_low") is not None else n3_zone.get("n3_zone_low"))
    z_high = _fmt_price(mm.get("n3_zone_high") if mm.get("n3_zone_high") is not None else n3_zone.get("n3_zone_high"))
    rf_steps = f.get("rf_trained_steps")
    rf_txt = f"RF LS+RF ({rf_steps} مرحله)" if rf_steps is not None else "RF فعال"
    vol = _fmt_price(signal_data.get("calculated_volume") or dva.get("lot_size"), "0")
    notes_list = f.get("analysis_log") or []
    summary_note = html.escape(str(notes_list[0])) if isinstance(notes_list, list) and notes_list else "-"
    log_id = html.escape(str(signal_data.get("log_id") or signal_data.get("id") or "N/A"))

    m30_ok, n3_ok, rf_ok = _resolve_confirmations(conf)
    checklist_line = (
        f"چک‌لیست: M30 {_fmt_bool_badge(m30_ok)} · "
        f"N3 {_fmt_bool_badge(n3_ok)} · "
        f"RF {_fmt_bool_badge(rf_ok)}"
    )

    lines = [
        f"<b>{symbol}</b> • {side_label} • <code>{timeframe}</code>",
        "────────────────────",
        f"ورود: <code>{entry}</code>  |  SL: <code>{sl}</code>  |  TP: <code>{tp}</code>",
        f"R:R: <code>{rr}</code>  |  N3 پیش‌بینی: <code>{n3_pred}</code>  |  86.4%: <code>{m30_864}</code>",
    ]
    if z_low != "-" and z_high != "-":
        lines.append(f"محدوده N3: <code>[{z_low} - {z_high}]</code>")
    lines.extend([
        checklist_line,
        f"🤖 <code>{html.escape(rf_txt)}</code>  |  حجم: <code>{vol}</code> لوت  |  <code>#{log_id}</code>",
        f"📝 <i>{summary_note}</i>",
    ])
    return "\n".join(lines)


def _load_engine_chart_bytes(signal_data: dict) -> bytes | None:
    f = signal_data.get("features") or {}
    ann = f.get("chart_annotations") or {}
    path = (
        signal_data.get("chart_image_path")
        or f.get("chart_image_path")
        or ann.get("chart_image_path")
    )
    if path and os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except OSError as exc:
            logger.warning("Failed reading engine chart %s: %s", path, exc)
    return None


def try_send_nds_signal(signal_data: dict) -> tuple:
    try:
        message = build_nds_m30_message(signal_data)
        chart_bytes = _load_engine_chart_bytes(signal_data) or build_signal_chart_png(signal_data)
        if chart_bytes:
            return asyncio.run(_try_send_photo_async(chart_bytes, caption=message, reply_markup=MAIN_KEYBOARD))
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except ValueError as ve:
        logger.warning("Skipped incomplete NDS signal: %s", ve)
        return False, None, str(ve)
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


async def _try_send_async(message: str, reply_markup=None) -> tuple:
    try:
        user = await TelegramUser.objects.filter(is_blocked=False).afirst()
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


def try_send_signal(signal_data: dict) -> tuple:
    try:
        message = build_nds_message(signal_data)
        return asyncio.run(_try_send_async(message, reply_markup=MAIN_KEYBOARD))
    except Exception as e:
        return False, None, f"asyncio wrapper error: {e}"


def try_send_text(text: str) -> tuple:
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


async def _try_send_photo_async(photo_bytes: bytes, caption: str, reply_markup=None) -> tuple:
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