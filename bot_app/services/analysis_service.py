import io
import json
import math
import logging
import asyncio
import httpx

from decimal import Decimal,ROUND_CEILING,ROUND_HALF_UP
from datetime import timedelta
from django.utils import timezone
from datetime import timezone as dt_timezone
from zoneinfo import ZoneInfo
from django.db.models import DecimalField, ExpressionWrapper, F, Sum
from django.db.models.functions import Abs, Coalesce
from collections import defaultdict
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
import pandas_ta as ta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from google import genai
from google.genai import types
from decouple import config
from PIL import Image

from bot_app.services.mt5_service import get_rates_data
from bot_app.utils.math_helpers import calculate_symbol_breakdown
from bot_app.utils.month_calender_data import get_monthly_calendar_data,calculate_streaks
from bot_app.utils.ai_modules import AI_MODULES
from nds_bot.dva_ar_engine import DVAARConfig, DVAARRiskEngine, replay_account_state, replay_return_state

from bot_app.models import TradeJournal, TelegramUser

logger = logging.getLogger(__name__)

API_KEY = config('GEMINI_API_KEY', default='')
CURENCY_UNIT=config("CURENCY_UNIT", default="$")


async def get_lower_tf_candles(symbol: str, lower_timeframe: str = "1m", count: int = 8,
                               market_type: str = "FOREX") -> str:
    """دریافت غیرهمزمان کندل‌های تایم‌فریم پایین‌تر"""
    logger.info("Fetching lower TF candles | Symbol: %s | TF: %s | Market: %s", symbol, lower_timeframe, market_type)

    try:
        if market_type == "FOREX":
            rates, msg = await asyncio.to_thread(get_rates_data, symbol, lower_timeframe)
            if rates is None or isinstance(rates, bool) or len(rates) == 0:
                return "اطلاعات کندل‌های تایم پایین در دسترس نیست."

            rates = rates[-count:]
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s').dt.strftime('%H:%M')

        elif market_type == "CRYPTO":
            url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={lower_timeframe}&limit={count}"
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                if response.status_code != 200:
                    return "خطا در دریافت کندل‌های تایم پایین از بایننس."
                res = response.json()

            if not res or isinstance(res, dict):
                return "داده‌ای برای کندل‌های تایم پایین بایننس یافت نشد."

            df = pd.DataFrame(res,
                              columns=['time', 'open', 'high', 'low', 'close', 'volume', '_', '_', '_', '_', '_', '_'])
            df['time'] = pd.to_datetime(df['time'], unit='ms').dt.strftime('%H:%M')
            for col in ['open', 'high', 'low', 'close']:
                df[col] = df[col].astype(float)
        else:
            return "نوع بازار برای دریافت کندل‌ها نامعتبر است."

        candles_text = [
            f"کندل {idx + 1} ({row['time']}): Open={row['open']}, High={row['high']}, Low={row['low']}, Close={row['close']}"
            for idx, row in df.iterrows()
        ]
        return "\n".join(candles_text)

    except Exception as e:
        logger.exception("Error in get_lower_tf_candles for %s: %s", symbol, e)
        return "خطا در پردازش کندل‌های تایم پایین."


# ------------------------------------------------------------------
# Report & Chart Generation (RAM Protected)
# ------------------------------------------------------------------

def generate_equity_chart(trades: list) -> io.BytesIO | None:
    if not trades:
        return None

    fig = None
    try:
        sorted_trades = sorted(trades, key=lambda x: x['time'])
        cumulative_profit = [0.0]
        current_total = 0.0

        for t in sorted_trades:
            current_total += t['profit']
            cumulative_profit.append(current_total)

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)

        line_color = '#00E676' if current_total >= 0 else '#FF5252'
        fill_color = '#00E676' if current_total >= 0 else '#FF5252'

        ax.plot(cumulative_profit, color=line_color, linewidth=2, label=f"سود/زیان انباشته ({CURENCY_UNIT})")
        ax.fill_between(range(len(cumulative_profit)), cumulative_profit, color=fill_color, alpha=0.15)

        ax.set_title("Equity Curve (رشد انباشته حساب)", fontsize=11, color='white', pad=10)
        ax.set_xlabel("تعداد معاملات", fontsize=9, color='#CCCCCC')
        ax.set_ylabel(f"سود/زیان ({CURENCY_UNIT})", fontsize=9, color='#CCCCCC')
        ax.grid(True, linestyle='--', alpha=0.3, color='#555555')
        ax.axhline(0, color='white', linewidth=0.8, linestyle=':')

        plt.tight_layout()

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
        img_buf.seek(0)
        return img_buf
    except Exception as e:
        logger.error("Error generating equity chart: %s", e)
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def generate_report_charts(trades: list) -> dict:
    if not trades:
        return {}

    plt.style.use('dark_background')
    charts = {}

    # تابع کمکی برای استخراج امن زمان و سود از هر نوع دیتایی (چه Dict چه Object)
    def get_trade_time(t):
        if isinstance(t, dict):
            return t.get('time') or t.get('entry_time') or ''
        else:
            return getattr(t, 'entry_time', None) or getattr(t, 'created_at', '')

    def get_trade_profit(t):
        if isinstance(t, dict):
            val = t.get('profit') if t.get('profit') is not None else t.get('net_profit', 0.0)
            return float(val or 0.0)
        else:
            val = getattr(t, 'net_profit', None)
            return float(val if val is not None else 0.0)

    # مرتب‌سازی ایمن معاملات بر اساس زمان
    try:
        sorted_trades = sorted(trades, key=lambda x: str(get_trade_time(x)))
    except Exception:
        sorted_trades = trades

    profits = [get_trade_profit(t) for t in sorted_trades]

    # 📈 نمودار ۱: Equity Curve & Drawdown
    fig1 = None
    try:
        fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        cum_profits = np.cumsum(profits) if profits else np.array([0.0])
        peaks = np.maximum.accumulate(cum_profits)
        drawdowns = cum_profits - peaks

        ax1.plot(cum_profits, color='#00E676', linewidth=1.5, label='Equity')
        ax1.set_title("Equity Curve & Drawdown Analysis", fontsize=10, color='white')
        ax1.grid(True, linestyle='--', alpha=0.2)

        ax2.fill_between(range(len(drawdowns)), drawdowns, color='#FF5252', alpha=0.5)
        ax2.set_ylabel(f"DD ({CURENCY_UNIT})", fontsize=7, color='#CCCCCC')
        ax2.grid(True, linestyle='--', alpha=0.2)

        plt.tight_layout()
        buf1 = io.BytesIO()
        plt.savefig(buf1, format='png', dpi=150, bbox_inches='tight')
        buf1.seek(0)
        charts['equity'] = buf1
    except Exception as e:
        logger.error("Error generating chart 1: %s", e)
    finally:
        if fig1 is not None:
            plt.close(fig1)

    # 📊 نمودار ۲: وین‌ریت نمادها
    breakdown = calculate_symbol_breakdown(trades)
    if breakdown:
        fig2 = None
        try:
            fig2, ax = plt.subplots(figsize=(7, 2.5))
            symbols = [item['symbol'] for item in breakdown]
            win_rates = [item['win_rate'] for item in breakdown]

            bars = ax.bar(symbols, win_rates, color='#29B6F6', width=0.4)
            ax.set_title("Win Rate by Symbol (%)", fontsize=10, color='white')
            ax.set_ylim(0, 100)
            ax.grid(axis='y', linestyle='--', alpha=0.2)

            for bar in bars:
                yval = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, yval + 2, f"{yval}%", ha='center', va='bottom', fontsize=8, color='white')

            plt.tight_layout()
            buf2 = io.BytesIO()
            plt.savefig(buf2, format='png', dpi=150, bbox_inches='tight')
            buf2.seek(0)
            charts['win_rate_symbol'] = buf2
        except Exception as e:
            logger.error("Error generating chart 2: %s", e)
        finally:
            if fig2 is not None:
                plt.close(fig2)

    # ⚖️ نمودار ۳: توزیع سود و زیان PnL
    fig3 = None
    try:
        fig3, ax = plt.subplots(figsize=(7, 2.5))
        colors_list = ['#00E676' if p > 0 else '#FF5252' for p in profits]

        ax.bar(range(len(profits)), profits, color=colors_list, alpha=0.8)
        ax.axhline(0, color='white', linewidth=0.8, linestyle='--')
        ax.set_title(f"Trade-by-Trade PnL Distribution ({CURENCY_UNIT})", fontsize=10, color='white')
        ax.grid(True, linestyle='--', alpha=0.2)

        plt.tight_layout()
        buf3 = io.BytesIO()
        plt.savefig(buf3, format='png', dpi=150, bbox_inches='tight')
        buf3.seek(0)
        charts['pnl_dist'] = buf3
    except Exception as e:
        logger.error("Error generating chart 3: %s", e)
    finally:
        if fig3 is not None:
            plt.close(fig3)

    return charts


# ------------------------------------------------------------------
# Calculate Tradeing Functions
# ------------------------------------------------------------------
MIN_HEARTS_STRONG = 4        # قلب لازم برای تریدر قوی
MAX_HEARTS_WEAK = 10         # قلب لازم برای تریدر ضعیف
START_REQUIRED_HEARTS = 7    # نقطه‌ی شروع (خنثی)
MIN_TRADES_FOR_SCORE = 20    # زیر این تعداد، امتیاز خنثی
SCORE_WINDOW = 50            # امتیاز فقط روی N معامله‌ی آخر
EVAL_EVERY = 10              # هر چند معامله یک بار بازبینی شود
GROWTH_CAP = Decimal('1.5')  # حداکثر رشد ریسک نسبت به مرحله‌ی قبل
TARGET_HEARTS_PER_LEVEL = 4  # سود هر مرحله بر حسب قلب
PAYOUT_EVERY = 4             # هر چند مرحله برداشت
PAYOUT_RATIO = Decimal('0.10')
DEFENSE_LOSS_HEARTS_PER_STEP = 3        # هر ۳ قلب ضرر = یک پله کاهش
DEFENSE_STEP_DOWN = Decimal('0.25')     # هر پله ۲۵٪ از ریسک کم می‌کند
DEFENSE_MIN_FACTOR = Decimal('0.25')    # کف: ۲۵٪ ریسک پایه
LOSS_STREAK_PER_STEP = 3         # هر ۳ ضرر متوالی = یک پله کاهش
WIN_STREAK_PER_STEP_BACK = 2     # هر ۲ برد متوالی = یک پله برگشت
DISCIPLINE_OUTLIER_MULT = Decimal('2.0')   # ضرر بیش از ۲× میانه‌ی ضررهای اخیر = تخطی از ریسک
RETURN_STRONG_SCORE = Decimal('0.70')      # قفل بازگشت: کیفیت قوی -> ۱ برد لازم
RETURN_MEDIUM_SCORE = Decimal('0.45')      # متوسط -> ۲ برد ، ضعیف‌تر -> ۳ برد
RETURN_EXTRA_TRADES = 2                    # سقف ایمنی: برد لازم + ۲ معامله، بعد قفل به هر حال تمام می‌شود

def classify_trade(t):
    """برمی‌گرداند: 'win' / 'loss' / 'be' بر اساس فیلد result"""
    result = str(t.result or '').upper()
    if result == 'WIN':
        return 'win'
    if result == 'LOSS':
        return 'loss'
    if result == 'BE':
        return 'be'
    # مقدار غیرمنتظره: بر اساس علامت سود خالص
    p = t.net_profit
    return 'win' if p > 0 else 'loss' if p < 0 else 'be'

def _clamp01(x):
    return max(Decimal('0'), min(Decimal('1'), x))

def streak_defense_steps(trades):
    max_steps = int((Decimal('1') - DEFENSE_MIN_FACTOR) / DEFENSE_STEP_DOWN)
    steps = loss_run = win_run = 0
    for t in trades:
        kind = classify_trade(t)
        if kind == 'loss':
            loss_run += 1
            win_run = 0
            if loss_run % LOSS_STREAK_PER_STEP == 0:
                steps = min(steps + 1, max_steps)
        elif kind == 'win':
            win_run += 1
            loss_run = 0
            if win_run % WIN_STREAK_PER_STEP_BACK == 0:
                steps = max(steps - 1, 0)
        # 'be': هیچ اثری ندارد
    return steps

def _return_requirements(score):
    """کیفیت معامله‌گر -> (برد لازم، سقف معامله) برای قفل بازگشت. کیفیت بهتر = برد کمتر."""
    s = Decimal(str(score))
    wins = 1 if s >= RETURN_STRONG_SCORE else (2 if s >= RETURN_MEDIUM_SCORE else 3)
    return wins, wins + RETURN_EXTRA_TRADES


def _compute_return_state(trades, initial_bal: Decimal, max_dd_pct: Decimal,
                          profile_name: str, has_open_trade: bool):
    """
    قفل بازگشت بعد از وقفه‌ی طولانی (مثل تعطیلات): ریسک روی کف دفاعی تا چند برد.
    فقط وقتی ژورنال معامله دارد و از آخرین معامله بیش از آستانه‌ی پروفایل گذشته فعال است.
    """
    cfg = DVAARConfig.from_profile(profile_name)
    prefix = [Decimal('0')]
    for t in trades:
        prefix.append(prefix[-1] + Decimal(str(t.net_profit or 0)))

    def requirements(i):
        lo = max(0, i - SCORE_WINDOW)
        score = trader_quality_score(trades[lo:i], initial_bal + prefix[lo], max_dd_pct)
        return _return_requirements(score)

    events = []
    for t in trades:
        close = getattr(t, 'close_time', None)
        events.append((getattr(t, 'entry_time', None) or close, close, classify_trade(t)))
    return replay_return_state(events, timezone.now(), cfg.inactivity_days, requirements, has_open_trade)


def _history_stats(trades):
    """آمار واقعی ژورنال برای پیش‌فرض شبیه‌ساز: وین‌ریت و میانگین ریوارد (برد ÷ ضرر). کمتر از ۱۰ معامله = None"""
    wins = [Decimal(str(t.net_profit)) for t in trades if classify_trade(t) == 'win']
    losses = [abs(Decimal(str(t.net_profit))) for t in trades if classify_trade(t) == 'loss']
    n = len(wins) + len(losses)
    if n < 10 or not wins or not losses:
        return None
    avg_win = sum(wins, Decimal('0')) / len(wins)
    avg_loss = sum(losses, Decimal('0')) / len(losses)
    rr = (avg_win / avg_loss) if avg_loss > 0 else Decimal('2')
    return {
        'n': n,
        'win_rate': float(Decimal(len(wins)) / Decimal(n) * 100),
        'rr': float(max(Decimal('0.5'), min(Decimal('4'), rr))),
    }


def current_win_streak(trades):
    """تعداد برد متوالی در انتهای تاریخچه (بریک‌ایون نادیده گرفته می‌شود)"""
    n = 0
    for t in reversed(trades):
        kind = classify_trade(t)
        if kind == 'win':
            n += 1
        elif kind == 'loss':
            break
    return n


def current_loss_streak(trades):
    n = 0
    for t in reversed(trades):
        kind = classify_trade(t)
        if kind == 'loss':
            n += 1
        elif kind == 'win':
            break
    return n


def target_hearts_from_score(score):
    """امتیاز 1 -> 4 قلب ، امتیاز 0 -> 10 قلب"""
    span = MAX_HEARTS_WEAK - MIN_HEARTS_STRONG
    return MAX_HEARTS_WEAK - int((score * span).quantize(Decimal('1'), rounding=ROUND_HALF_UP))



def risk_from_reserve(reserve, base_risk, required_hearts, prev_risk=None):
    """
    بزرگ‌ترین ضریب k که ذخیره بعد از افزایش ریسک هنوز حداقل
    required_hearts قلب بدهد؛ با سقف رشد نسبت به مرحله‌ی قبل.
    """
    if reserve <= 0:
        return base_risk
    k = int(reserve / (base_risk * Decimal(required_hearts)))
    risk = base_risk * max(k, 1)
    if prev_risk is not None and prev_risk > 0:
        risk = min(risk, prev_risk * GROWTH_CAP)
    risk = max(risk, base_risk)
    return risk.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)


def defensive_risk(base_risk, level_risk, total_net_profit, streak_steps=0):
    """
    ریسک دفاعی: بیشینه‌ی دو قانون
      ۱) ضرر خالص حساب (زیر صفر)
      ۲) ضرر متوالی
    Returns: (ریسک جدید، تعداد پله‌ی کاهش، دلیل: '' / 'loss' / 'streak')
    """
    max_steps = int((Decimal('1') - DEFENSE_MIN_FACTOR) / DEFENSE_STEP_DOWN)

    loss_steps = 0
    if total_net_profit < 0:
        loss_hearts = abs(total_net_profit) / base_risk
        loss_steps = int(loss_hearts / Decimal(DEFENSE_LOSS_HEARTS_PER_STEP))

    steps = min(max(loss_steps, streak_steps), max_steps)
    factor = Decimal('1') - DEFENSE_STEP_DOWN * steps
    risk = max((level_risk * factor).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP),
               Decimal('0.01'))

    if steps == 0:
        reason = ''
    elif loss_steps >= streak_steps:
        reason = 'loss'
    else:
        reason = 'streak'
    return risk, steps, reason

def _normalize_dva_profile(user) -> str:
    raw_profile = str(getattr(user, "risk_profile", "") or "").strip().lower()
    alias_map = {
        "low": "conservative",
        "conservative": "conservative",
        "moderate": "balanced",
        "balanced": "balanced",
        "high": "aggressive",
        "aggressive": "aggressive",
    }
    return alias_map.get(raw_profile, "balanced")


def _compute_peak_and_dd(trades, initial_bal: Decimal, profile_name: str = "balanced"):
    """
    سود خالص، موجودی فعلی، قله، زیان تا قله و افت درصدی را برمی‌گرداند.
    قله و قفل از انجین DVA می‌آید: بعد از رسیدن به سقف افت، قفل به‌مدت cooldown می‌ماند،
    سپس خودکار باز می‌شود و قله‌ی مبنا از موجودی همان لحظه ساخته می‌شود.
    Returns: (running_pnl, current_equity, peak_equity, loss_to_recover, dd_pct, state)
    """
    cfg = DVAARConfig.from_profile(profile_name)
    running_pnl = sum((Decimal(str(t.net_profit or 0)) for t in trades), Decimal("0.00"))

    events = [(getattr(t, 'close_time', None), float(t.net_profit or 0)) for t in trades]
    state = replay_account_state(
        events,
        initial_equity=float(initial_bal),
        max_drawdown_pct=cfg.max_drawdown_pct,
        lock_cooldown_hours=cfg.lock_cooldown_hours,
        probation_trades=cfg.probation_trades,
        now=timezone.now(),
    )

    current_equity = max(Decimal("0.01"), initial_bal + running_pnl)
    peak_equity = max(current_equity, Decimal(str(round(state.peak, 2))))
    loss_to_recover = max(Decimal("0.00"), peak_equity - current_equity)
    dd_pct = ((loss_to_recover / peak_equity) * Decimal("100")) if peak_equity > 0 else Decimal("0.00")
    return running_pnl, current_equity, peak_equity, loss_to_recover, dd_pct, state


def trader_quality_score(trades, start_equity: Decimal, max_dd_pct: Decimal):
    """
    امتیاز کیفیت تریدر بین 0 تا 1. ترتیب trades باید زمانی باشد.
    همه‌ی معیارها مستقل از اندازه‌ی ریسک هستند، پس رشد ریسک در مراحل بالاتر
    کیفیت را کاذب پایین نمی‌آورد:
      ۱) وین‌ریت  ۲) پروفیت‌فاکتور
      ۳) بیشترین افت سرمایه (٪ از قله) نسبت به سقف افت پروفایل DVA
      ۴) انضباط: ضررهای پرت نسبت به ضررهای اخیر خود تریدر
    """
    kinds = [classify_trade(t) for t in trades]
    profits = [Decimal(str(t.net_profit)) for t in trades]

    n_wins = kinds.count('win')
    n_losses = kinds.count('loss')
    decisive = n_wins + n_losses              # بریک‌ایون‌ها حساب نمی‌شوند
    if decisive < MIN_TRADES_FOR_SCORE:
        return Decimal('0.5')

    gross_win = sum((p for p, k in zip(profits, kinds) if k == 'win'), Decimal('0'))
    gross_loss = -sum((p for p, k in zip(profits, kinds) if k == 'loss'), Decimal('0'))

    # ۱) وین‌ریت: 40% -> 0 ، 70% -> 1
    win_rate = Decimal(n_wins) / Decimal(decisive)
    wr_score = _clamp01((win_rate - Decimal('0.40')) / Decimal('0.30'))

    # ۲) پروفیت‌فاکتور: 1.0 -> 0 ، 2.0 -> 1
    if gross_loss == 0:
        pf_score = Decimal('1') if gross_win > 0 else Decimal('0')
    else:
        pf_score = _clamp01(gross_win / gross_loss - Decimal('1'))

    # ۳) ثبات: بیشترین افت (٪ از قله) نسبت به سقف مجاز پروفایل DVA
    equity = peak = max(Decimal(str(start_equity)), Decimal('0.01'))
    worst_dd_pct = Decimal('0')
    for p in profits:
        equity += p
        peak = max(peak, equity)
        if peak > 0:
            worst_dd_pct = max(worst_dd_pct, (peak - equity) / peak * Decimal('100'))
    dd_limit = max(Decimal('1.0'), Decimal(str(max_dd_pct)))
    dd_score = _clamp01(Decimal('1') - worst_dd_pct / dd_limit)

    # ۴) انضباط: ضرری که بیش از ۲ برابر میانه‌ی ۱۰ ضرر قبلی خود تریدر باشد = تخطی از ریسک
    recent_losses = []
    violated = 0
    for p, k in zip(profits, kinds):
        if k != 'loss':
            continue
        size = abs(p)
        if len(recent_losses) >= 3:
            ordered = sorted(recent_losses)
            mid = len(ordered) // 2
            median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            if median > 0 and size > median * DISCIPLINE_OUTLIER_MULT:
                violated += 1
        recent_losses.append(size)
        recent_losses = recent_losses[-10:]
    discipline_score = _clamp01(Decimal('1') - Decimal(violated) / Decimal(max(1, n_losses)))

    return (
        Decimal('0.25') * wr_score
        + Decimal('0.25') * pf_score
        + Decimal('0.30') * dd_score
        + Decimal('0.20') * discipline_score
    )


def smoothed_required_hearts(trades, start_equity: Decimal, max_dd_pct: Decimal):
    """
    از ابتدای تاریخچه جلو می‌رود؛ هر EVAL_EVERY معامله، امتیاز را روی
    SCORE_WINDOW معامله‌ی آخر حساب می‌کند و required_hearts را حداکثر
    یک پله به سمت هدف می‌برد. بدون نیاز به ذخیره در دیتابیس.
    Returns: (required_hearts, آخرین امتیاز)
    """
    prefix = [Decimal('0')]
    for t in trades:
        prefix.append(prefix[-1] + Decimal(str(t.net_profit)))

    hearts = START_REQUIRED_HEARTS
    score = Decimal('0.5')
    for i in range(EVAL_EVERY, len(trades) + 1, EVAL_EVERY):
        lo = max(0, i - SCORE_WINDOW)
        score = trader_quality_score(trades[lo:i], start_equity + prefix[lo], max_dd_pct)
        target = target_hearts_from_score(score)
        if target > hearts:
            hearts += 1
        elif target < hearts:
            hearts -= 1
    hearts = max(MIN_HEARTS_STRONG, min(MAX_HEARTS_WEAK, hearts))
    return hearts, score


def _build_dva_engine_state(
    profile_name: str,
    current_equity: Decimal,
    peak_equity: Decimal,
    loss_to_recover: Decimal,
    dd_pct: Decimal,
    state,
) -> dict:
    """
    انجین DVA-AR مالک این موارد است: قله و افت سرمایه، کلید قطع، جبران ADR،
    سقف افت و افق بازیابی پروفایل.
    """
    cfg = DVAARConfig.from_profile(
        profile_name,
        account_balance=float(current_equity),
        peak_balance=float(peak_equity),
    )
    engine = DVAARRiskEngine(cfg)
    engine.lock_state = state       # قفل از بازپخش معاملات می‌آید (cooldown و آزمایشی)
    _, adr_amt, is_locked = engine.risk_budget(
        current_drawdown_pct=float(dd_pct / Decimal("100")),
        loss_to_recover=float(loss_to_recover),
    )
    return {
        "adr_amt": Decimal(str(adr_amt)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        "is_locked": bool(is_locked),
        "max_dd_limit_pct": (Decimal(str(cfg.max_drawdown_pct)) * Decimal("100")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        ),
        "recovery_horizon": int(cfg.recovery_horizon_trades),
        "recovery_cap_pct": float(cfg.recovery_cap_pct),
        "probation_remaining": int(state.probation_remaining),
        "probation_trades": int(cfg.probation_trades),
        "cooldown_hours": float(cfg.lock_cooldown_hours),
        "unlock_at": state.unlock_at,
    }


def _build_level_table(base_risk: Decimal, required_hearts: int) -> list:
    """جدول ۱۰۰ مرحله‌ای قلب‌ها: ریسک هر مرحله از روی ذخیره‌ی سود، با برداشت دوره‌ای."""
    levels = []
    cumulative = Decimal('0.0')
    reserve = Decimal('0.0')
    prev_risk = None

    for lvl in range(1, 101):
        risk_per_trade = risk_from_reserve(reserve, base_risk, required_hearts, prev_risk)
        prev_risk = risk_per_trade
        reserve_hearts = int(reserve / risk_per_trade) if risk_per_trade > 0 else 0

        stage_profit = risk_per_trade * Decimal(str(TARGET_HEARTS_PER_LEVEL))
        cumulative += stage_profit
        reserve += stage_profit

        has_payout = (lvl % PAYOUT_EVERY == 0)
        payout_amount = reserve * PAYOUT_RATIO if has_payout else Decimal('0.0')
        reserve -= payout_amount

        levels.append({
            'level_num': lvl,
            'risk_per_trade': risk_per_trade,
            'target_hearts': TARGET_HEARTS_PER_LEVEL,
            'reserve_hearts': reserve_hearts,
            'stage_profit': stage_profit,
            'cumulative_profit': cumulative,
            'has_payout': has_payout,
            'payout_amount': payout_amount,
        })
    return levels


def get_user_progression_plan(user):
    all_trades = list(
        TradeJournal.active_objects
        .filter(user=user)
        .exclude(result='PENDING')
        .annotate(close_time=Coalesce('exit_time', 'entry_time', 'created_at'))
        .order_by('close_time', 'id')
    )

    # ── پروفایل و ریسک پایه (از پروفایل DVA: ۰.۵٪ / ۱٪ / ۲٪ از بالانس اولیه) ──
    initial_bal = Decimal(str(getattr(user, 'initial_balance', None) or Decimal("100.0")))
    profile_name = _normalize_dva_profile(user)
    profile_risk_pct = Decimal(str(DVAARConfig.from_profile(profile_name).risk_per_trade_pct))
    base_risk = max(
        (initial_bal * profile_risk_pct).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP),
        Decimal('0.01'),
    )

    # ── وضعیت حساب و انجین DVA ──
    total_net_profit, current_equity, peak_equity, loss_to_recover, dd_pct, account_state = (
        _compute_peak_and_dd(all_trades, initial_bal, profile_name)
    )
    dva = _build_dva_engine_state(
        profile_name, current_equity, peak_equity, loss_to_recover, dd_pct, account_state
    )
    dva_is_locked = dva["is_locked"]
    probation_left = dva["probation_remaining"]
    lock_remaining_hours = 0
    if dva_is_locked and dva["unlock_at"] is not None:
        secs = (dva["unlock_at"] - timezone.now()).total_seconds()
        lock_remaining_hours = max(1, math.ceil(secs / 3600))
    max_dd_limit_pct = dva["max_dd_limit_pct"]
    recovery_horizon = dva["recovery_horizon"]

    # ── کیفیت تریدر و قلب لازم ──
    required_hearts, quality_score = smoothed_required_hearts(all_trades, initial_bal, max_dd_limit_pct)
    streak_steps = streak_defense_steps(all_trades)
    loss_streak = current_loss_streak(all_trades)

    # ── قفل بازگشت (وقفه‌ی طولانی) ──
    has_open_trade = TradeJournal.active_objects.filter(user=user, result='PENDING').exists()
    return_state = _compute_return_state(all_trades, initial_bal, max_dd_limit_pct, profile_name, has_open_trade)
    return_active = return_state.active

    # ── مرحله‌ی فعلی از روی سود تجمعی (زیر صفر = مرحله‌ی ۱) ──
    levels = _build_level_table(base_risk, required_hearts)
    first_stage_target = levels[0]['cumulative_profit']
    max_defense_steps = int((Decimal('1') - DEFENSE_MIN_FACTOR) / DEFENSE_STEP_DOWN)

    is_in_loss = total_net_profit < 0
    is_below_peak = loss_to_recover > 0

    if is_in_loss:
        active_idx = 0
    else:
        active_idx = len(levels) - 1
        for i, lv in enumerate(levels):
            if total_net_profit < lv['cumulative_profit']:
                active_idx = i
                break

    current_level = levels[active_idx]
    normal_risk = current_level['risk_per_trade']
    next_4_levels = levels[active_idx: active_idx + 4]

    # ── ریسک معامله‌ی بعدی: قفل DVA > حالت دفاعی > جبران ADR ──
    if dva_is_locked:
        defense_steps, defense_reason = max_defense_steps, 'dva_lock'
        current_risk = Decimal("0.00")
        next_adr = Decimal("0.00")
    elif probation_left > 0:
        # دوره‌ی آزمایشی بعد از باز شدن قفل: ریسک روی کف دفاعی
        defense_steps, defense_reason = max_defense_steps, 'probation'
        current_risk = max(
            (normal_risk * DEFENSE_MIN_FACTOR).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
            Decimal("0.01"),
        )
        next_adr = Decimal("0.00")
    elif return_active:
        # بازگشت آرام بعد از وقفه: ریسک کف دفاعی تا چند برد (ضرر پیشرفت را صفر نمی‌کند)
        defense_steps, defense_reason = max_defense_steps, 'return'
        current_risk = max(
            (normal_risk * DEFENSE_MIN_FACTOR).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
            Decimal("0.01"),
        )
        next_adr = Decimal("0.00")
    else:
        current_risk, defense_steps, defense_reason = defensive_risk(
            base_risk, normal_risk, total_net_profit, streak_steps
        )
        # حالت دفاعی (کاهش ریسک) و جبران ADR (افزایش ریسک) متضادند؛ در دفاع، ADR خاموش است
        next_adr = Decimal("0.00") if defense_steps > 0 else dva["adr_amt"]

    next_base_risk = current_risk
    next_total_risk = (current_risk + next_adr).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    # ── پیشرفت و قلب‌ها ──
    earned_hearts_in_level = 0
    required_recovery_hearts = 0

    if is_in_loss:
        loss_from_zero = abs(total_net_profit)
        completion_percentage = min(100, max(1, int(loss_from_zero / first_stage_target * Decimal('100'))))
        if not dva_is_locked:
            step_for_hearts = current_risk if current_risk > 0 else Decimal("0.01")
            required_recovery_hearts = int(
                (loss_from_zero / step_for_hearts).to_integral_value(rounding=ROUND_CEILING)
            )
    else:
        prev_cumulative = (levels[active_idx - 1]['cumulative_profit']
                           if active_idx > 0 else Decimal('0.0'))
        progress_in_level = total_net_profit - prev_cumulative
        level_span = current_level['stage_profit']
        if level_span > 0:
            pct_calc = (progress_in_level / level_span) * Decimal('100')
            completion_percentage = min(100, max(0, int(pct_calc.quantize(Decimal('1'), rounding=ROUND_HALF_UP))))
        else:
            completion_percentage = 0
        earned_hearts_in_level = int(progress_in_level / normal_risk) if normal_risk > 0 else 0

    # ── متن و رنگ وضعیت ──
    if dva_is_locked:
        trend_status = f"قفل DVA ({dd_pct:.2f}% / {max_dd_limit_pct:.2f}%): باز شدن حدود {lock_remaining_hours} ساعت دیگر 🔒"
        trend_color = "text-rose-400"
    elif probation_left > 0:
        trend_status = f"دوره‌ی آزمایشی DVA: {probation_left} معامله با ریسک دفاعی 🧪"
        trend_color = "text-amber-400"
    elif return_active:
        trend_status = (f"بازگشت آرام: {return_state.wins_done} از {return_state.wins_needed} برد "
                        f"با ریسک کم 🌅")
        trend_color = "text-sky-400"
    elif is_in_loss:
        trend_status = f"حساب در ضرر (-{abs(total_net_profit):.1f}{CURENCY_UNIT}): نیازمند جبران ⚠️"
        trend_color = "text-rose-400"
    elif is_below_peak:
        trend_status = f"افت {dd_pct:.2f}% از قله: بازیابی تدریجی 🛡️"
        trend_color = "text-amber-400"
    elif completion_percentage >= 75:
        trend_status = "نزدیک به پایان مرحله (عالی) 🚀"
        trend_color = "text-emerald-400"
    elif completion_percentage > 0:
        trend_status = "در حال پیشروی در مرحله 📈"
        trend_color = "text-sky-400"
    else:
        trend_status = "در آستانه شروع مرحله جدید 📊"
        trend_color = "text-amber-400"

    heart_slots = [i <= required_hearts for i in range(1, 11)]
    stage_heart_slots = [i <= earned_hearts_in_level for i in range(1, TARGET_HEARTS_PER_LEVEL + 1)]

    next_total_risk_pct = (
        (next_total_risk / current_equity) * Decimal("100")
    ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    # ── سلامت DVA (٪) از فاصله تا سقف افت و ضرر متوالی ──
    hearts_max = MAX_HEARTS_WEAK
    if dva_is_locked:
        dva_health_pct = Decimal("0.0")
    else:
        dd_consumed_pct = (dd_pct / max(Decimal("0.01"), max_dd_limit_pct)) * Decimal("100")
        streak_consumed_pct = min(Decimal("100"), Decimal(loss_streak) * Decimal("10"))
        total_consumed_pct = min(Decimal("100"), max(dd_consumed_pct, streak_consumed_pct))
        dva_health_pct = (Decimal("100") - total_consumed_pct).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )

    lost_hearts = int(
        (((Decimal("100") - dva_health_pct) / Decimal("100")) * Decimal(hearts_max))
        .to_integral_value(rounding=ROUND_CEILING)
    )
    hearts_remaining = max(0, hearts_max - min(hearts_max, max(0, lost_hearts)))
    hearts_list = [i < hearts_remaining for i in range(hearts_max)]

    # امتیاز نمایشی همان امتیازی است که required_hearts را تعیین می‌کند
    quality_score_int = int((quality_score * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))

    # ── درصد کاهش ریسک نسبت به ریسک عادی ──
    if dva_is_locked:
        defense_reduction_pct = Decimal("100.0")
    elif normal_risk > 0 and current_risk < normal_risk:
        defense_reduction_pct = (((normal_risk - current_risk) / normal_risk) * Decimal("100")).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
    else:
        defense_reduction_pct = Decimal("0.0")

    # ── تنظیمات شبیه‌ساز ارتقای مراحل (داشبورد؛ فقط خواندنی و بدون اثر روی ژورنال) ──
    sim_config = {
        'base_risk': float(base_risk),
        'required_hearts': required_hearts,
        'target_hearts': TARGET_HEARTS_PER_LEVEL,
        'levels': [
            {
                'n': lv['level_num'],
                'risk': float(lv['risk_per_trade']),
                'stage': float(lv['stage_profit']),
                'cum': float(lv['cumulative_profit']),
                'payout': float(lv['payout_amount']) if lv['has_payout'] else 0.0,
            }
            for lv in levels[:60]
        ],
        'defense': {
            'loss_hearts_per_step': DEFENSE_LOSS_HEARTS_PER_STEP,
            'step_down': float(DEFENSE_STEP_DOWN),
            'min_factor': float(DEFENSE_MIN_FACTOR),
            'loss_streak_per_step': LOSS_STREAK_PER_STEP,
            'win_streak_back': WIN_STREAK_PER_STEP_BACK,
        },
        'dva': {
            'max_dd_pct': float(max_dd_limit_pct),
            'horizon': recovery_horizon,
            'cap_pct': dva['recovery_cap_pct'],
            'cooldown_hours': dva['cooldown_hours'],
            'probation_trades': dva['probation_trades'],
        },
        'hist': _history_stats(all_trades),
        'start': {
            'ret': {
                'active': bool(return_active),
                'need': int(return_state.wins_needed),
                'wins': int(return_state.wins_done),
                'trades': int(return_state.trades_done),
                'maxTrades': int(return_state.max_trades),
            },
            'profit': float(total_net_profit),
            'equity': float(current_equity),
            'peak': float(peak_equity),
            'lossRun': loss_streak,
            'winRun': current_win_streak(all_trades),
            'streakSteps': streak_steps,
            'probation': probation_left,
            'locked': bool(dva_is_locked),
        },
    }

    return {
        'sim_config': sim_config,
        'current_level_num': current_level['level_num'],
        'current_risk': current_risk,
        'normal_risk': normal_risk,
        'defense_steps': defense_steps,
        'defense_reason': defense_reason,
        'defense_reduction_pct': defense_reduction_pct,
        'is_defensive': defense_steps > 0 or dva_is_locked,
        'loss_streak': loss_streak,
        'WIN_STREAK_PER_STEP_BACK': WIN_STREAK_PER_STEP_BACK,
        'completion_percentage': completion_percentage,
        'is_in_loss': is_in_loss,
        'is_below_peak': is_below_peak,
        'loss_to_recover': loss_to_recover.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        'earned_hearts_in_level': earned_hearts_in_level,
        'required_recovery_hearts': required_recovery_hearts,
        'target_hearts': current_level['target_hearts'],
        'required_hearts': required_hearts,
        'quality_score': quality_score_int,
        'next_4_levels': next_4_levels,
        'trend_status': trend_status,
        'trend_color': trend_color,
        'heart_slots': heart_slots,
        'stage_heart_slots': stage_heart_slots,
        'dva_profile': profile_name,
        'dva_is_locked': dva_is_locked,
        'dva_lock_remaining_hours': lock_remaining_hours,
        'dva_probation_remaining': probation_left,
        'dva_return_active': return_active,
        'dva_return_wins_needed': return_state.wins_needed,
        'dva_return_wins_done': return_state.wins_done,
        'dva_return_wins_left': max(0, return_state.wins_needed - return_state.wins_done),
        'dva_return_trades_left': max(0, return_state.max_trades - return_state.trades_done),
        'dva_return_gap_days': int(round(return_state.gap_days)),
        'dva_return_days_since': int(return_state.days_since_last),
        'dva_return_slots': [i < return_state.wins_done for i in range(return_state.wins_needed)],
        'dva_probation_trades': dva["probation_trades"],
        'dva_cooldown_hours': dva["cooldown_hours"],
        'dva_current_dd_pct': dd_pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        'dva_max_dd_limit_pct': max_dd_limit_pct,
        'dva_health_pct': dva_health_pct,
        'dva_recovery_horizon': recovery_horizon,
        'dva_next_base_risk': next_base_risk,
        'dva_next_adr_risk': next_adr,
        'dva_next_total_risk': next_total_risk,
        'dva_next_total_risk_pct': next_total_risk_pct,
        'hearts_list': hearts_list,
        'hearts_remaining': hearts_remaining,
        'hearts_max': hearts_max,
    }


RATIO_CAP = 99.0                       # سقف نسبت‌هایی که مخرج صفر دارند
CLOSED_RESULTS = ['WIN', 'LOSS', 'BE']  # PENDING وارد محاسبات نمی‌شود
 
# معادل دیتابیسیِ property مدل:  net_profit = profit - abs(commission) + swap
NET_PROFIT_EXPR = ExpressionWrapper(
    F('profit') - Abs(F('commission')) + F('swap'),
    output_field=DecimalField(max_digits=20, decimal_places=2),
)
 
 
def _dec(value) -> Decimal:
    return Decimal(str(value)) if value is not None else Decimal('0.00')
 
 
def _local(dt):
    if dt is not None and timezone.is_aware(dt):
        return timezone.localtime(dt)
    return dt
 
 
def compute_drawdown(pnls, start_equity: Decimal) -> dict:
    """
    منحنی اکوییتی و درادان را از لیست PnL معاملات (به ترتیب زمان بسته‌شدن) می‌سازد.
    قله از اکوییتی ابتدای بازه شروع می‌شود (نه از صفر).
    درادان درصدی نسبت به قله اکوییتی است؛ درادان دلاری هم جداگانه برگردانده می‌شود.
    """
    running = Decimal('0.00')
    peak_running = Decimal('0.00')
    peak_equity = start_equity
 
    cumulative, dd_pct_curve = [], []
    max_dd_usd = Decimal('0.00')
    max_dd_pct = Decimal('0.00')
 
    for pnl in pnls:
        running += pnl
        equity = start_equity + running
 
        peak_running = max(peak_running, running)
        peak_equity = max(peak_equity, equity)
 
        max_dd_usd = min(max_dd_usd, running - peak_running)
 
        dd_pct = ((equity - peak_equity) / peak_equity * 100) if peak_equity > 0 else Decimal('0.00')
        max_dd_pct = min(max_dd_pct, dd_pct)
 
        cumulative.append(running)
        dd_pct_curve.append(dd_pct)
 
    return {
        'cumulative': cumulative,
        'dd_pct_curve': dd_pct_curve,
        'max_dd_usd': max_dd_usd,
        'max_dd_pct': max_dd_pct,
        'total': running,
    }
# ----------------------------------------------------------------------
# سشن‌های معاملاتی: ساعت‌ها به وقت محلی بازار هستند، پس DST خودکار اعمال می‌شود
# ----------------------------------------------------------------------
TEHRAN_TZ = ZoneInfo('Asia/Tehran')

# open/close = (ساعت, دقیقه) به وقت محلی خود بازار؛ DST را zoneinfo خودکار اعمال می‌کند
SESSIONS = [
    {'key': 'sydney',  'name': 'سیدنی',   'icon': '🦘', 'tz': 'Australia/Sydney', 'open': (7, 0), 'close': (16, 0)},
    {'key': 'tokyo',   'name': 'توکیو',   'icon': '🗼', 'tz': 'Asia/Tokyo',       'open': (9, 0),  'close': (18, 0)},
    {'key': 'london',  'name': 'لندن',    'icon': '🎡', 'tz': 'Europe/London',    'open': (8, 0),  'close': (17, 0)},
    {'key': 'newyork', 'name': 'نیویورک', 'icon': '🗽', 'tz': 'America/New_York', 'open': (8, 0),  'close': (17, 0)},
]
_SESSION_TZ = {s['key']: ZoneInfo(s['tz']) for s in SESSIONS}
SESSION_META = {s['key']: s for s in SESSIONS}

def _active_sessions(dt) -> set:
    """سشن‌هایی که در لحظه dt باز بودند (آخر هفته‌ی محلی هر بازار بسته است)."""
    active = set()
    for s in SESSIONS:
        local = dt.astimezone(_SESSION_TZ[s['key']])
        if local.weekday() >= 5:
            continue
        minutes = local.hour * 60 + local.minute
        if s['open'][0] * 60 + s['open'][1] <= minutes < s['close'][0] * 60 + s['close'][1]:
            active.add(s['key'])
    return active


def _zone_key(active: set) -> str:
    """کلید ناحیه: سشن‌های باز به ترتیب ثابت، مثل 'london_newyork' یا 'off'."""
    keys = [s['key'] for s in SESSIONS if s['key'] in active]
    return '_'.join(keys) if keys else 'off'


def _zone_meta(zkey: str):
    """(نام، آیکون، تعداد سشن‌های همزمان)"""
    if zkey == 'off':
        return 'خارج از سشن‌ها', '🌙', 0
    keys = zkey.split('_')
    if len(keys) == 1:
        s = SESSION_META[keys[0]]
        return f"فقط {s['name']}", s['icon'], 1
    name = 'همپوشانی ' + ' / '.join(SESSION_META[k]['name'] for k in keys)
    icon = '🔥' if zkey == 'london_newyork' else '🔁'
    return name, icon, len(keys)


def session_tehran_window(s) -> str:
    """بازه یک سشن اصلی به وقت تهران، بر اساس DST امروز."""
    tz = _SESSION_TZ[s['key']]
    today = timezone.now().astimezone(tz)
    o = today.replace(hour=s['open'][0], minute=s['open'][1], second=0, microsecond=0)
    c = today.replace(hour=s['close'][0], minute=s['close'][1], second=0, microsecond=0)
    return f"{c.astimezone(TEHRAN_TZ):%H:%M} تا {o.astimezone(TEHRAN_TZ):%H:%M}"


def zone_windows_tehran() -> dict:
    """
    ساعت هر ناحیه (فقط یک سشن، همپوشانی، خارج از سشن) به وقت تهران.
    یک روز کاری (چهارشنبه‌ی اخیر) را هر ۱۵ دقیقه اسکن می‌کند، پس DST فعلی خودکار لحاظ می‌شود.
    """
    now = timezone.now().astimezone(dt_timezone.utc)
    ref = (now - timedelta(days=(now.weekday() - 2) % 7)).replace(
        hour=0, minute=0, second=0, microsecond=0)

    slots = defaultdict(set)   # zone_key -> {دقیقه‌ی روز به وقت تهران}
    for i in range(96):
        dt = ref + timedelta(minutes=15 * i)
        th = dt.astimezone(TEHRAN_TZ)
        slots[_zone_key(_active_sessions(dt))].add(th.hour * 60 + th.minute)

    out = {}
    for zkey, sl in slots.items():
        if len(sl) == 96:
            out[zkey] = 'تمام روز'
            continue
        starts = sorted(m for m in sl if (m - 15) % 1440 not in sl)
        parts = []
        for st in starts:
            e = st
            while (e + 15) % 1440 in sl:
                e = (e + 15) % 1440
            e = (e + 15) % 1440
            parts.append(f"{st // 60:02d}:{st % 60:02d} تا {e // 60:02d}:{e % 60:02d}")
        out[zkey] = ' و '.join(parts)
    return out


# ----------------------------------------------------------------------
# انباشت و نهایی‌سازی آمار
# ----------------------------------------------------------------------
def _new_acc():
    return {'trades': 0, 'wins': 0, 'losses': 0, 'be': 0,
            'gw': Decimal('0'), 'gl': Decimal('0'), 'pnl': Decimal('0'),
            'best': None, 'worst': None}


def _acc_add(a, result, pnl):
    a['trades'] += 1
    a['pnl'] += pnl
    if result == 'WIN':
        a['wins'] += 1
        a['gw'] += pnl
    elif result == 'LOSS':
        a['losses'] += 1
        a['gl'] += abs(pnl)
    else:
        a['be'] += 1
    a['best'] = pnl if a['best'] is None else max(a['best'], pnl)
    a['worst'] = pnl if a['worst'] is None else min(a['worst'], pnl)


def _finalize(a, total, eq) -> dict:
    n = a['trades']
    pnl = float(a['pnl'])
    if a['gl'] > 0:
        pf = round(min(float(a['gw'] / a['gl']), RATIO_CAP), 2)
    else:
        pf = RATIO_CAP if a['gw'] > 0 else 0.0
    return {
        'trades': n, 'wins': a['wins'], 'losses': a['losses'], 'be': a['be'],
        'win_rate': round(a['wins'] / n * 100, 1) if n else 0.0,
        'pnl': round(pnl, 2),
        'pnl_pct': round(pnl / eq * 100, 2) if eq > 0 else 0.0,
        'avg_pnl': round(pnl / n, 2) if n else 0.0,
        'profit_factor': pf,
        'best': float(round(a['best'], 2)) if a['best'] is not None else 0.0,
        'worst': float(round(a['worst'], 2)) if a['worst'] is not None else 0.0,
        'share': round(n / total * 100, 1) if total else 0.0,
    }


def _add_bars(rows):
    max_abs = max((abs(r['pnl']) for r in rows), default=0.0)
    for r in rows:
        r['bar'] = round(abs(r['pnl']) / max_abs * 100) if max_abs else 0


def compute_session_stats(trades, start_equity) -> dict:
    windows = zone_windows_tehran()
    main_acc = {s['key']: _new_acc() for s in SESSIONS}   # شمارش شامل (هر سشن بازِ آن لحظه)
    zone_acc = {}                                          # شمارش انحصاری (هر معامله یک ناحیه)
    hourly = [{'hour': h, 'trades': 0, 'pnl': Decimal('0')} for h in range(24)]

    for t in trades:
        # سشن بر اساس زمان ورود؛ اگر نبود زمان خروج
        when = t.entry_time or t.close_time
        if timezone.is_naive(when):
            when = timezone.make_aware(when)
        active = _active_sessions(when.astimezone(dt_timezone.utc))
        pnl = _dec(t.net_profit)

        slot = hourly[timezone.localtime(when).hour]
        slot['trades'] += 1
        slot['pnl'] += pnl

        for k in active:
            _acc_add(main_acc[k], t.result, pnl)
        _acc_add(zone_acc.setdefault(_zone_key(active), _new_acc()), t.result, pnl)

    total = len(trades)
    eq = float(start_equity) if start_equity else 0.0

    # ---- چهار سشن اصلی (شامل) ----
    main = []
    for s in SESSIONS:
        row = _finalize(main_acc[s['key']], total, eq)
        row.update({'key': s['key'], 'name': s['name'], 'icon': s['icon'],
                    'is_main': True, 'window': f"{session_tehran_window(s)} (تهران)"})
        main.append(row)
    _add_bars(main)

    # ---- ناحیه‌های انحصاری (جمع = کل معاملات) ----
    zkeys = set(windows) | set(zone_acc) | {'off'}
    zones = []
    for zk in zkeys:
        name, icon, count = _zone_meta(zk)
        row = _finalize(zone_acc.get(zk) or _new_acc(), total, eq)
        row.update({'key': zk, 'name': name, 'icon': icon, 'count': count,
                    'window': windows.get(zk, '—')})
        zones.append(row)
    # اول همپوشانی‌ها، بعد تک‌سشن‌ها، آخر خارج از سشن
    zones.sort(key=lambda r: (r['count'] == 0, -r['count'], r['key']))
    _add_bars(zones)

    traded = [r for r in main if r['trades'] > 0]

    max_h = max((abs(float(h['pnl'])) for h in hourly), default=0.0)
    hourly_out = [{
        'hour': f"{h['hour']:02d}",
        'trades': h['trades'],
        'pnl': float(round(h['pnl'], 2)),
        'bar': round(abs(float(h['pnl'])) / max_h * 100) if max_h else 0,
    } for h in hourly]

    return {
        'main': main,
        'zones': zones,
        'overlaps': [z for z in zones if z['count'] >= 2],
        'off': next(z for z in zones if z['key'] == 'off'),
        'best': max(traded, key=lambda r: r['pnl']) if traded else None,
        'worst': min(traded, key=lambda r: r['pnl']) if traded else None,
        'most_active': max(traded, key=lambda r: r['trades']) if traded else None,
        'best_winrate': max(traded, key=lambda r: r['win_rate']) if traded else None,
        'hourly': hourly_out,
    }


def calculate_trading_metrics(period: str = 'weekly', req_year: int = None,
                              req_month: int = None, user=None) -> dict:
    now = timezone.localtime(timezone.now())
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    month_start = today_start.replace(day=1)
 
    # ------------------------------------------------------------------
    # ۱. بازه زمانی
    # ------------------------------------------------------------------
    def week_start():
        days_since_saturday = (now.weekday() - 5) % 7   # شروع هفته: شنبه
        return today_start - timedelta(days=days_since_saturday)
 
    if period == 'daily':
        start_date = today_start
    elif period == 'weekly':
        start_date = week_start()
    elif period == 'monthly':
        # از اول ماه جاری
        start_date = month_start
    elif period == '3months':
        # ماه جاری + 2 ماه قبل
        start_date = month_start - relativedelta(months=2)
    elif period == '6months':
        # 6 ماه اول سال (از اول ژانویه)
        start_date = today_start.replace(month=1, day=1)
    elif period == 'yearly':
        # از اول سال جاری
        start_date = today_start.replace(month=1, day=1)
    elif period == 'all':
        start_date = None
    else:
        period = 'weekly'
        start_date = week_start()
 
    # ------------------------------------------------------------------
    # ۲. حساب، بالانس اولیه و کوئری پایه
    # ------------------------------------------------------------------
    account = user or TelegramUser.objects.filter(is_blocked=False).order_by('id').first()
    initial_balance = _dec(account.initial_balance) if account else Decimal('100.00')
 
    # زمان تحقق سود = زمان خروج؛ اگر خالی بود ورود؛ اگر آن هم خالی بود زمان ثبت
    base_qs = (
        TradeJournal.active_objects
        .filter(result__in=CLOSED_RESULTS)
        .annotate(close_time=Coalesce('exit_time', 'entry_time', 'created_at'))
    )
    if account:
        base_qs = base_qs.filter(user=account)
 
    prior_pnl = Decimal('0.00')
    trades_qs = base_qs
    if start_date:
        prior_pnl = _dec(
            base_qs.filter(close_time__lt=start_date).aggregate(s=Sum(NET_PROFIT_EXPR))['s']
        )
        trades_qs = base_qs.filter(close_time__gte=start_date)
 
    start_equity = initial_balance + prior_pnl
    trades_ascending = list(trades_qs.order_by('close_time', 'id'))
 
    # ------------------------------------------------------------------
    # ۳. پردازش معاملات
    # ------------------------------------------------------------------
    processed_trades = []
    pnl_list = []
    symbol_pnl = defaultdict(Decimal)
    day_pnl = {i: Decimal('0.00') for i in range(7)}
 
    planned_rr_list = [0.0]
    realized_rr_list = [0.0]
    chart_labels = ['Start']
 
    gross_wins = Decimal('0.00')
    gross_losses = Decimal('0.00')
    total_commission = Decimal('0.00')
    total_swap = Decimal('0.00')
    wins = losses = be_count = 0
 
    for trade in trades_ascending:
        entry = _dec(trade.entry_price) if trade.entry_price is not None else None
        exit_p = _dec(trade.exit_price) if trade.exit_price is not None else None
        sl = _dec(trade.stop_loss) if trade.stop_loss is not None else None
        tp = _dec(trade.take_profit) if trade.take_profit is not None else None
 
        # R:R برنامه‌ریزی‌شده
        planned_val, planned_rr = 0.0, "-"
        if entry and sl and tp:
            risk = abs(entry - sl)
            if risk > 0:
                planned_val = round(float(abs(tp - entry) / risk), 2)
                planned_rr = f"1:{planned_val:g}"
 
        # R:R واقعی علامت‌دار (ضرر منفی)
        realized_val, realized_rr = 0.0, "-"
        if entry and sl and exit_p:
            risk = abs(entry - sl)
            if risk > 0:
                move = (exit_p - entry) if trade.trade_type == 'BUY' else (entry - exit_p)
                realized_val = round(float(move / risk), 2)
                realized_rr = f"{realized_val:+g}R"
 
        pnl = _dec(trade.net_profit)                 # profit - abs(commission) + swap
        comm = -abs(_dec(trade.commission))          # همیشه هزینه (منفی)، هماهنگ با net_profit
        swp = _dec(trade.swap)
 
        total_commission += comm
        total_swap += swp
 
        # شمارش و جمع ناخالص هر دو بر اساس result
        if trade.result == 'WIN':
            wins += 1
            gross_wins += pnl
        elif trade.result == 'LOSS':
            losses += 1
            gross_losses += abs(pnl)
        else:
            be_count += 1
 
        close_time = _local(trade.close_time)
        symbol_pnl[trade.symbol] += pnl
        day_pnl[close_time.weekday()] += pnl
 
        pnl_list.append(pnl)
        planned_rr_list.append(planned_val)
        realized_rr_list.append(realized_val)
        chart_labels.append(close_time.strftime('%Y-%m-%d %H:%M'))
 
        trade.fmt_comm = float(comm)
        trade.fmt_entry = float(entry) if entry else None
        trade.fmt_exit = float(exit_p) if exit_p else None
        trade.fmt_sl = float(sl) if sl else None
        trade.fmt_tp = float(tp) if tp else None
        trade.calc_planned_rr = planned_rr
        trade.calc_realized_rr = realized_rr
        processed_trades.append(trade)
 
    # ------------------------------------------------------------------
    # ۴. درادان و منحنی سود
    # ------------------------------------------------------------------
    dd = compute_drawdown(pnl_list, start_equity)
    cumulative_pnl_data = [0.0] + [float(round(x, 2)) for x in dd['cumulative']]
    drawdown_data = [0.0] + [float(round(x, 2)) for x in dd['dd_pct_curve']]
    max_drawdown_usd = dd['max_dd_usd']
    max_drawdown_pct = dd['max_dd_pct']
    abs_dd_pct = abs(float(max_drawdown_pct))
    running_total = dd['total']
 
    # ------------------------------------------------------------------
    # ۵. آمار کل
    # ------------------------------------------------------------------
    total_trades = len(processed_trades)
    win_rate = round(wins / total_trades * 100, 1) if total_trades > 0 else 0.0
    total_net_profit = float(round(running_total, 2))
 
    avg_win = float(round(gross_wins / wins, 2)) if wins > 0 else 0.0
    avg_loss = float(round(gross_losses / losses, 2)) if losses > 0 else 0.0
 
    if avg_loss > 0:
        payoff_ratio = round(avg_win / avg_loss, 2)
    elif avg_win > 0:
        payoff_ratio = RATIO_CAP
    else:
        payoff_ratio = 0.0
 
    win_prob = wins / total_trades if total_trades > 0 else 0.0
    loss_prob = losses / total_trades if total_trades > 0 else 0.0
    expectancy = round(win_prob * avg_win - loss_prob * avg_loss, 2) if total_trades > 0 else 0.0
 
    # Sharpe per-trade (annualize نشده، واریانس نمونه n-1)
    trade_pnls = [float(p) for p in pnl_list]
    if len(trade_pnls) > 1:
        mean_pnl = sum(trade_pnls) / len(trade_pnls)
        variance = sum((x - mean_pnl) ** 2 for x in trade_pnls) / (len(trade_pnls) - 1)
        std_dev = math.sqrt(variance)
        sharpe_ratio = round(mean_pnl / std_dev, 2) if std_dev > 0 else 0.0
    else:
        sharpe_ratio = 0.0
 
    if gross_losses > 0:
        profit_factor = round(min(float(gross_wins / gross_losses), RATIO_CAP), 2)
    elif gross_wins > 0:
        profit_factor = RATIO_CAP
    else:
        profit_factor = 0.0
 
    streaks_data = calculate_streaks(processed_trades)
 
    # ------------------------------------------------------------------
    # ۶. بازدهی بر اساس اکوییتی ابتدای بازه و روزهای واقعی
    # ------------------------------------------------------------------
    start_equity_f = float(start_equity)
    gain_percent = round(total_net_profit / start_equity_f * 100, 2) if start_equity_f > 0 else 0.0
 
    if start_date:
        period_days = max(1, (now - start_date).days)
    elif processed_trades:
        first_time = _local(processed_trades[0].close_time)
        period_days = max(1, (now - first_time).days)
    else:
        period_days = 1
 
    if total_trades > 0:
        period_daily_return = round(gain_percent / period_days, 2)
        period_weekly_return = round(gain_percent / period_days * 7, 2)
        period_monthly_return = round(gain_percent / period_days * 30, 2)
        period_annual_return = round(gain_percent / period_days * 365, 2)
    else:
        period_daily_return = period_weekly_return = period_monthly_return = period_annual_return = 0.0
 
    # ------------------------------------------------------------------
    # ۷. ریسک، پایداری، رادار (همه بر پایه درادان درصدی)
    # ------------------------------------------------------------------
    if abs_dd_pct <= 5.0:
        risk_level_label, risk_level_color = "پایین (ایمن)", "text-emerald-400"
    elif abs_dd_pct <= 15.0:
        risk_level_label, risk_level_color = "متوسط (کنترل‌شده)", "text-sky-400"
    elif abs_dd_pct <= 25.0:
        risk_level_label, risk_level_color = "بالا (هشدار)", "text-amber-400"
    else:
        risk_level_label, risk_level_color = "بسیار بالا (خطرناک)", "text-rose-400"
 
    if profit_factor >= 2.0 and win_rate >= 50:
        stability_label, stability_color = "عالی و باثبات", "text-emerald-400"
    elif profit_factor >= 1.2 and win_rate >= 40:
        stability_label, stability_color = "بسیار خوب", "text-emerald-400"
    elif profit_factor >= 1.0:
        stability_label, stability_color = "نرمال / لب‌مرز", "text-amber-400"
    else:
        stability_label, stability_color = "نیاز به بازنگری ریسک", "text-rose-400"
 
    entry_score = max(0, min(100, int(win_rate * 1.5)))
    exit_score = max(0, min(100, int(payoff_ratio * 35)))
    risk_score = max(10, min(100, 100 - int(abs_dd_pct * 2)))   # ۴۵٪ افت => ۱۰
    stability_score = max(0, min(100, int((sharpe_ratio + 1) * 30)))
    tempo_score = max(0, min(100, int(total_trades * 3)))
    radar_score_overall = int((entry_score + exit_score + risk_score + stability_score + tempo_score) / 5)
    radar_data = [entry_score, risk_score, exit_score, stability_score, tempo_score]
 
    # ------------------------------------------------------------------
    # ۸. زاویه گیج‌ها
    # ------------------------------------------------------------------
    abs_gain_percent = abs(gain_percent)
    gauge_angle = min(360, int((abs_gain_percent / 100) * 360)) if abs_gain_percent > 0 else 0
    win_rate_angle = int((win_rate / 100) * 360) if win_rate > 0 else 0
    pf_angle = min(360, int((profit_factor / 3.0) * 360)) if profit_factor > 0 else 0
    dd_angle = min(360, int((abs_dd_pct / 50.0) * 360)) if abs_dd_pct > 0 else 0   # ۵۰٪ افت = دایره کامل
 
    # ------------------------------------------------------------------
    # ۹. انضباط ذهنی
    # ------------------------------------------------------------------
    win_rate_bonus = min(20.0, (win_rate / 100.0) * 25.0)
    dd_penalty = min(25.0, abs_dd_pct * 1.5)
    payoff_bonus = min(15.0, float(payoff_ratio) * 5.0) if payoff_ratio > 0 else 0.0
    mental_discipline_score = max(10, min(100, int(50.0 + win_rate_bonus - dd_penalty + payoff_bonus)))
 
    if mental_discipline_score >= 80:
        discipline_label, discipline_color = "فوق‌العاده و حرفه‌ای", "text-emerald-400"
    elif mental_discipline_score >= 60:
        discipline_label, discipline_color = "پایدار و کنترل‌شده", "text-cyan-400"
    elif mental_discipline_score >= 40:
        discipline_label, discipline_color = "نیاز به تمرکز بیشتر", "text-amber-400"
    else:
        discipline_label, discipline_color = "رفتار هیجانی / پرخطر", "text-rose-400"
 
    # ------------------------------------------------------------------
    # ۱۰. داده‌های نمودار و context
    # ------------------------------------------------------------------
    days_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_pnl_values = [float(round(day_pnl[i], 2)) for i in range(7)]
    symbols_list = list(symbol_pnl.keys())
    symbols_pnl_values = [float(round(symbol_pnl[s], 2)) for s in symbols_list]

    # ------------------------------------------------------------------
    # داده‌های اضافه برای سکشن «گزارش کامل»
    # ------------------------------------------------------------------
    best_day = worst_day = None
    if any(day_pnl_values):
        bi = max(range(7), key=lambda i: day_pnl_values[i])
        wi = min(range(7), key=lambda i: day_pnl_values[i])
        best_day = {'name': days_names[bi], 'pnl': day_pnl_values[bi]}
        worst_day = {'name': days_names[wi], 'pnl': day_pnl_values[wi]}

    symbol_ranking = sorted(
        [{'symbol': s, 'pnl': v} for s, v in zip(symbols_list, symbols_pnl_values)],
        key=lambda x: x['pnl'], reverse=True,
    )
    best_symbol = symbol_ranking[0] if symbol_ranking else None
    worst_symbol = symbol_ranking[-1] if symbol_ranking else None

    planned_vals = [x for x in planned_rr_list[1:] if x]
    realized_vals = [x for x in realized_rr_list[1:] if x]
    avg_planned_rr = round(sum(planned_vals) / len(planned_vals), 2) if planned_vals else 0.0
    avg_realized_rr = round(sum(realized_vals) / len(realized_vals), 2) if realized_vals else 0.0

    radar_names = ['ورود', 'ریسک', 'خروج', 'ثبات', 'ریتم']
    radar_items = [{'name': n, 'value': v} for n, v in zip(radar_names, radar_data)]

    report_extra = {
        'best_day': best_day,
        'worst_day': worst_day,
        'best_symbol': best_symbol,
        'worst_symbol': worst_symbol,
        'symbol_ranking': symbol_ranking[:6],
        'avg_planned_rr': avg_planned_rr,
        'avg_realized_rr': avg_realized_rr,
        'radar_items': radar_items,
        'win_pct': win_rate,
        'loss_pct': round(losses / total_trades * 100, 1) if total_trades else 0.0,
        'be_pct': round(be_count / total_trades * 100, 1) if total_trades else 0.0,
    }

    session_stats = compute_session_stats(trades_ascending, start_equity)

    context = {
        'trades': processed_trades,
        'current_period': period,
        'total_trades': total_trades,
        'win_rate': win_rate,
        'wins': wins,
        'losses': losses,
        'be_count': be_count,
        'total_net_profit': total_net_profit,
        'profit_factor': profit_factor,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'payoff_ratio': payoff_ratio,
        'expectancy': expectancy,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': float(round(max_drawdown_usd, 2)),       # دلاری
        'max_drawdown_pct': float(round(max_drawdown_pct, 2)),   # درصدی
        'total_commission': float(round(total_commission, 2)),
        'total_swap': float(round(total_swap, 2)),
        'streaks': streaks_data,
        'stability_label': stability_label,
        'stability_color': stability_color,
        'radar_score_overall': radar_score_overall,
        'radar_json': json.dumps(radar_data),
        'gain_percent': gain_percent,
        'abs_gain_percent': abs_gain_percent,
        'period_returns': {
            'daily': period_daily_return,
            'weekly': period_weekly_return,
            'monthly': period_monthly_return,
            'annualized': period_annual_return,
        },
        'chart_labels_json': json.dumps(chart_labels),
        'chart_pnl_json': json.dumps(cumulative_pnl_data),
        'drawdown_json': json.dumps(drawdown_data),
        'win_loss_json': json.dumps([wins, losses, be_count]),
        'days_names_json': json.dumps(days_names),
        'day_pnl_json': json.dumps(day_pnl_values),
        'symbols_json': json.dumps(symbols_list),
        'symbols_pnl_json': json.dumps(symbols_pnl_values),
        'planned_rr_json': json.dumps(planned_rr_list),
        'realized_rr_json': json.dumps(realized_rr_list),
        'risk_level_label': risk_level_label,
        'risk_level_color': risk_level_color,
        'gauge_angle': gauge_angle,
        'win_rate_angle': win_rate_angle,
        'pf_angle': pf_angle,
        'dd_angle': dd_angle,
        'mental_discipline_score': mental_discipline_score,
        'discipline_label': discipline_label,
        'discipline_color': discipline_color,
        'report_extra': report_extra,
        'session_stats': session_stats,
    }
 
    if req_year and req_month:
        context.update(get_monthly_calendar_data(req_year, req_month, initial_balance))
 
    if account:
        context.update(get_user_progression_plan(account))
 
    return context

def format_dva_telegram_summary(metrics: dict) -> str:
    """تولید خلاصه شفاف وضعیت DVA، پله دفاعی و ریسک معامله بعدی برای تلگرام."""
    profile = str(metrics.get('dva_profile') or 'balanced').upper()
    health_pct = metrics.get('dva_health_pct', 100.0)
    cur_dd = metrics.get('dva_current_dd_pct', 0.0)
    max_dd = metrics.get('dva_max_dd_limit_pct', 12.0)
    steps = metrics.get('defense_steps', 0)
    red_pct = metrics.get('defense_reduction_pct', 0.0)
    next_risk = metrics.get('dva_next_total_risk', metrics.get('current_risk', 0.0))
    next_risk_pct = metrics.get('dva_next_total_risk_pct', 0.0)
    req_hearts = metrics.get('required_hearts', 7)
    qual_score = metrics.get('quality_score', 50)

    if metrics.get('dva_is_locked'):
        status_line = f"🔒 <b>قفل DVA</b> (افت <code>{cur_dd}%</code> از سقف <code>{max_dd}%</code>)"
        risk_line = f"⛔ ریسک معامله بعدی: <b><code>{CURENCY_UNIT}0.00</code></b> (قفل‌شده)"
    elif metrics.get('is_defensive'):
        status_line = (
            f"🛡️ <b>حالت دفاعی · پله {steps}</b> (<code>-{red_pct}%</code> ریسک) | "
            f"افت <code>{cur_dd}%</code> / سقف <code>{max_dd}%</code>"
        )
        risk_line = f"🎯 ریسک معامله بعدی: <b><code>{CURENCY_UNIT}{next_risk}</code></b>"
    else:
        status_line = (
            f"✅ <b>وضعیت عادی</b> | افت <code>{cur_dd}%</code> / سقف <code>{max_dd}%</code>"
        )
        risk_line = (
            f"🎯 ریسک معامله بعدی: <b><code>{CURENCY_UNIT}{next_risk}</code></b> "
            f"(<code>{next_risk_pct}%</code>)"
        )

    extra_line = ""
    if metrics.get('is_in_loss') and not metrics.get('dva_is_locked'):
        rec_hearts = metrics.get('required_recovery_hearts', 0)
        extra_line = f"\n❤️‍🩹 قلب لازم برای جبران: <b><code>{rec_hearts}</code></b>"

    return (
        f"⚙️ <b>DVA-AR ({profile})</b> — سلامت DVA: <b><code>{health_pct}%</code></b>\n"
        f"{status_line}\n"
        f"{risk_line} | 📊 کیفیت: <b><code>{qual_score}/100</code></b> | "
        f"🫀 قلب ذخیره لازم: <b><code>{req_hearts}</code></b>"
        f"{extra_line}"
    )

# ------------------------------------------------------------------
# Asynchronous AI Functions (Gemini 2.5 SDK)
# ------------------------------------------------------------------

async def get_ai_market_view(symbol: str, rsi_val: float, rsi_status: str, divergence: str,
                             market_type: str = "FOREX") -> str:
    """تحلیل هوشمند مارکت با Gemini به صورت Async بدون بلاک کردن Event Loop"""
    try:
        if not API_KEY:
            return "\u200f⚠️ کلید API هوش مصنوعی تنظیم نشده است."

        lower_candles = await get_lower_tf_candles(symbol, "1m", 8, market_type)

        prompt = f"""
        تو یک تحلیل‌گر و مدیریت‌کننده ریسک ارشد در بازارهای مالی (Day Trading و Scalping) هستی.
        اطلاعات لحظه‌ای زیر را بر اساس اصول پرایس‌اکشن و الگوهای کندلی تایم پایین تحلیل کن:

        📌 اطلاعات دریافتی:
        - نماد: {symbol}
        - مقدار RSI: {rsi_val}
        - وضعیت RSI: {rsi_status}
        - وضعیت واگرایی: {divergence}
        - ۱۰ کندل اخیر (Open, High, Low, Close):
        {lower_candles}

        🎯 وظیفه:
        یک توصیه کاملاً جدی، فشرده و عملیاتی (دقیقاً در ۲ جمله) به زبان فارسی ارائه بده:
        جمله ۱: وضعیت دقیق بازار، اعتبارسنجی سیگنال RSI/واگرایی و برچسب‌گذاری الگوهای کندلی بازگشتی دیده شده (مثل پین‌بار، انگالفینگ، دوجی یا عدم الگو).
        جمله ۲: اقدام معامله‌گری صریح (شرط تایید ورود با شکست سطح، حد ضرر، یا هشدار صریح عدم ورود).

        دستورالعمل نگارش:
        - فقط متن فارسی بدون هیچ عنوان یا مقدمه‌چینی بنویس.
        - جملات را کاملاً مرتب و روان بگو تا در فرمت راست‌چین تلگرام به شکل کاملاً تمیز دیده شوند.
        """
        client = genai.Client(api_key=API_KEY)
        for model_name in AI_MODULES:
            for attempt in range(2):
                try:
                    response = await client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(temperature=0.2)
                    )

                    if response and response.text:
                        raw_text = response.text.strip()
                        return "\u200f" + raw_text.replace("\n", "\n\u200f")

                except Exception as api_err:
                    err_str = str(api_err)
                    if "404" in err_str or "NOT_FOUND" in err_str:
                        logger.warning("Model %s not found. Switching to the next model...", model_name)
                        break

                    logger.warning("Gemini API Error (%s) attempt %d: %s", model_name, attempt + 1, api_err)
                    await asyncio.sleep(1.0)

        return "\u200f⚠️ سرویس هوش مصنوعی به دلیل ترافیک بالای سرورها موقتاً در دسترس نیست."

    except Exception as e:
        logger.error("AI Analysis generation error: %s", e)
        return "\u200f⚠️ تحلیل هوش مصنوعی در دسترس نیست."


async def extract_trade_from_image(image_path: str) -> str:
    """استخراج مشخصات پوزیشن از روی تصویر چارت به صورت Async"""
    if not API_KEY:
        return "\u200f⚠️ کلید API هوش مصنوعی تنظیم نشده است."

    try:
        img = await asyncio.to_thread(Image.open, image_path)

        prompt = """
این تصویر یک چارت یا پوزیشن معاملاتی است. 
دقیقاً مقادیر زیر را استخراج کن و بدون هیچ مقدمه یا توضیح اضافی، فقط فرمت زیر را خروجی بده:

SYMBOL: <نام نماد>
TYPE: <BUY یا SELL>
ENTRY: <قیمت ورود>
SL: <حد ضرر یا 0>
TP: <حد سود یا 0>
"""

        client = genai.Client(api_key=API_KEY)
        models_to_try = ['gemini-3.8-flash','gemini-3.7-flash','gemini-3.6-flash','gemini-3.5-flash']

        for model_name in models_to_try:
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=[img, prompt],
                    config=types.GenerateContentConfig(temperature=0.1)
                )
                raw_text = response.text.strip()
                return "\u200f" + raw_text.replace("\n", "\n\u200f")
            except Exception as e:
                logger.warning("Error with model %s on image extraction: %s", model_name, e)
                await asyncio.sleep(1.0)

        return "\u200f⚠️ خطا در پردازش تصویر چارت با هوش مصنوعی."

    except Exception as e:
        logger.error("Error in extract_trade_from_image: %s", e)
        return "\u200f⚠️ پردازش تصویر ناموفق بود."


def analyze_trades_with_gemini(metrics: dict, period_name: str) -> str:
    """نسخه معمولی (Sync) بدون نیاز به async/await"""
    if metrics.get('total_trades', 0) == 0:
        return "هیچ معامله‌ای برای تحلیل در این بازه یافت نشد."

    if not API_KEY:
        return "کلید API هوش مصنوعی تنظیم نشده است."

    # استخراج مستقیم تمام متریک‌ها از خروجی تابع calculate_trading_metrics
    total_trades = metrics.get('total_trades', 0)
    win_rate = metrics.get('win_rate', 0.0)
    wins = metrics.get('wins', 0)
    losses = metrics.get('losses', 0)
    be_count = metrics.get('be_count', 0)
    total_profit = metrics.get('total_net_profit', 0.0)
    profit_factor = metrics.get('profit_factor', 0.0)
    max_drawdown = metrics.get('max_drawdown', 0.0)
    payoff_ratio = metrics.get('payoff_ratio', 0.0)
    avg_win = metrics.get('avg_win', 0.0)
    avg_loss = metrics.get('avg_loss', 0.0)
    expectancy = metrics.get('expectancy', 0.0)
    sharpe_ratio = metrics.get('sharpe_ratio', 0.0)
    total_commission = metrics.get('total_commission', 0.0)
    total_swap = metrics.get('total_swap', 0.0)
    streaks = metrics.get('streaks', {})
    
    # استخراج نمادها و تحلیل سود/زیان هرکدام از داده‌های موجود در metrics
    processed_trades = metrics.get('trades', [])
    symbol_pnl_map = defaultdict(Decimal)
    all_notes = []

    for t in processed_trades:
        if t.symbol and t.net_profit is not None:
            symbol_pnl_map[t.symbol] += Decimal(str(t.net_profit))
        if t.notes and t.notes.strip():
            all_notes.append(f"[{t.symbol} - {t.result}]: {t.notes}")

    best_sym = max(symbol_pnl_map, key=symbol_pnl_map.get) if symbol_pnl_map else "نامشخص"
    worst_sym = min(symbol_pnl_map, key=symbol_pnl_map.get) if symbol_pnl_map else "نامشخص"
    notes_summary = " | ".join(all_notes[:15]) if all_notes else "یادداشتی ثبت نشده است."

    prompt = f"""
    تو یک مربی ارشد روانشناسی معاملات و تحلیل‌گر کمّی بازارهای مالی (فارکس و کریپتو) در سال ۲۰۲۷ هستی. بر اساس داده‌های دقیق زیر که مستقیماً از ژورنال کاربر استخراج شده، عملکرد او را در بازه ({period_name}) تحلیل کن:

    📊 **آمار جامع و کمّی محاسبه‌شده:**
    - تعداد کل معاملات: {total_trades} (برد: {wins} | باخت: {losses} | سر به سر: {be_count})
    - نرخ پیروزی (Win Rate): {win_rate}%
    - سود/زیان خالص کل: {CURENCY_UNIT}{total_profit} (کمیسیون پرداختی: {CURENCY_UNIT}{total_commission} | سواپ: {CURENCY_UNIT}{total_swap})
    - ضریب سودآوری (Profit Factor): {profit_factor}
    - حداکثر افت حساب (Max Drawdown): %{max_drawdown}
    - نسبت Payoff (میانگین سود به زیان): {payoff_ratio}
    - میانگین سود: %{avg_win} | میانگین زیان: {CURENCY_UNIT}{avg_loss}
    - امید ریاضی (Expectancy): %{expectancy}
    - نسبت شارپ (Sharpe Ratio): %{sharpe_ratio}
    - زنجیره برد/باخت متوالی: بیشترین برد روزانه ({streaks.get('max_win_streak_days', 0)} روز) | بیشترین ترید موفق ({streaks.get('max_win_streak_trades', 0)} ترید)

    📌 **عملکرد نمادها:**
    - سودآورترین نماد: {best_sym}
    - زیان‌ده‌ترین نماد: {worst_sym}

    🧠 **یادداشت‌ها و روانشناسی ثبت‌شده در معاملات:**
    "{notes_summary}"

    لطفاً تحلیل پیشرفته خود را دقیقاً در ۴ بخش زیر ارائه بده:
    ۱. **ارزیابی پایداری استراتژی** (بر اساس Profit Factor، Expectancy و Drawdown)
    ۲. **روانشناسی رفتار و ریشه‌یابی یادداشت‌ها** (کشف تله‌های ذهنی، FOMO یا عجله بر اساس نوت‌های بالا)
    ۳. **مدیریت ریسک و انضباط اجرایی** (تحلیل Payoff و استریک‌های باخت)
    ۴. **نقشه راه عملیاتی برای بازه بعدی** (تمرکز سود روی {best_sym} و متوقف کردن خطاها در {worst_sym})

    پاسخ را کاملاً حرفه‌ای، بدون حشو، ساختاریافته با ایموجی‌های مناسب و به زبان فارسی روان بنویس.
    """
    client = genai.Client(api_key=API_KEY)
    for model_name in AI_MODULES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.4)
            )
            if response and response.text:
                return response.text.strip()
        except Exception as e:
            logger.error("Error analyzing trades with Gemini: %s", e)
            continue

    return "`[SYSTEM_ALERT]:` ارتباط با هسته‌های عصبی هوش مصنوعی موقتاً قطع شد. لطفاً چند لحظه دیگر مجدداً تلاش کنید. ⚡️"