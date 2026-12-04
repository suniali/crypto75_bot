import io
import json
import logging
from typing import Any
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplfinance as mpf
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch,Rectangle
from datetime import datetime

from decouple import config

from bot_app.models import MarketCandle
from nds_bot.scalp_engine import Candle,ScalpSignal


logger = logging.getLogger(__name__)
CURENCY_UNIT=config("CURENCY_UNIT", default="$")
BG, GRID, TXT, TITLE = '#0D1117', '#30363D', '#8B949E', '#F0F6FC'
GREEN, RED, BLUE, AMBER, CYAN = '#23D160', '#FF3860', '#58A6FF', '#FFB020', '#22D3EE'


def calculate_heikin_ashi(df_ohlc: pd.DataFrame) -> pd.DataFrame:
    """
    محاسبه بهینه کندل‌های Heikin-Ashi با استفاده از الگوریتم برداری
    """
    ha_df = pd.DataFrame(index=df_ohlc.index)

    # 1. Close
    ha_df['Close'] = (df_ohlc['Open'] + df_ohlc['High'] + df_ohlc['Low'] + df_ohlc['Close']) / 4

    # 2. Open
    ha_open = np.zeros(len(df_ohlc))
    ha_open[0] = (df_ohlc['Open'].iloc[0] + df_ohlc['Close'].iloc[0]) / 2

    ha_close_vals = ha_df['Close'].values
    for i in range(1, len(df_ohlc)):
        ha_open[i] = (ha_open[i - 1] + ha_close_vals[i - 1]) / 2

    ha_df['Open'] = ha_open

    # 3. High & Low (سریع‌تر و بدون join)
    ha_df['High'] = np.maximum.reduce([df_ohlc['High'].values, ha_df['Open'].values, ha_df['Close'].values])
    ha_df['Low'] = np.minimum.reduce([df_ohlc['Low'].values, ha_df['Open'].values, ha_df['Close'].values])

    return ha_df


def _get_base_style() -> dict:
    """تم پایه مشترک برای تمام چارت‌ها"""
    return mpf.make_mpf_style(
        base_mpf_style='charles',
        gridcolor='#2f3542',
        facecolor='#1e1e2e',
        figcolor='#1e1e2e',
        y_on_right=True,
        rc={
            'text.color': '#ffffff',
            'axes.labelcolor': '#ffffff',
            'axes.edgecolor': '#4a4d6d',
            'xtick.color': '#ffffff',
            'ytick.color': '#ffffff',
            'figure.titlesize': 'x-large'
        }
    )


def _render_chart(ha_df: pd.DataFrame, title_text: str, title_color: str, line_color: str, line_style: str,
                  target_price: float) -> io.BytesIO:
    """
    تابع داخلی جهت رسم و ذخیره‌سازی چارت در حافظه با مدیریت کامل RAM
    """
    style = _get_base_style()
    hlines_config = dict(
        hlines=[target_price],
        colors=[line_color],
        linestyle=line_style,
        linewidths=1.5
    )

    buf = io.BytesIO()

    # mpf.plot شیء figure را برمی‌گرداند تا بتوانیم آن را صریحاً بست و RAM را آزاد کرد
    fig, _ = mpf.plot(
        ha_df,
        type='candle',
        style=style,
        title=dict(title=title_text, color=title_color, fontsize=12),
        hlines=hlines_config,
        savefig=dict(fname=buf, dpi=150, bbox_inches='tight'),
        volume=False,
        returnfig=True
    )

    # 🔴 بسیار مهم: پاکسازی حافظه جهت جلوگیری از Memory Leak
    plt.close(fig)

    buf.seek(0)
    return buf



def create_heikin_ashi_chart(df_ohlc: pd.DataFrame, target_price: float, symbol: str) -> io.BytesIO:
    """رسم چارت برای آلرت فعال‌شده (خط قرمز)"""
    ha_df = calculate_heikin_ashi(df_ohlc)
    title_text = f"ALERT TRIGGERED: {symbol} @ {target_price}"
    return _render_chart(ha_df, title_text, '#ffffff', '#ff4757', '--', target_price)


def create_pending_alert_chart(df_ohlc: pd.DataFrame, target_price: float, symbol: str) -> io.BytesIO:
    """رسم چارت برای آلرت در انتظار (خط فیروزه‌ای)"""
    ha_df = calculate_heikin_ashi(df_ohlc)
    title_text = f"NEW ALERT CREATED: {symbol} @ {target_price}"
    return _render_chart(ha_df, title_text, '#00d2d3', '#00d2d3', ':', target_price)

def generate_pro_daily_dashboard(wins: int, losses: int, net_profit: float, win_rate: float,
                                 avg_win: float, avg_loss: float, profits_history: list) -> io.BytesIO:
    """رسم داشبورد ۳ قسمتی بدون ایموجی در متن‌های Matplotlib جهت جلوگیری از Warning و عدم رندر"""
    plt.style.use('dark_background')

    fig = plt.figure(figsize=(10, 7), dpi=180)
    fig.patch.set_facecolor('#0D1117')

    gs = gridspec.GridSpec(2, 2, height_ratios=[1.1, 1], width_ratios=[1, 1], hspace=0.35, wspace=0.25)

    ax_equity = fig.add_subplot(gs[0, :])
    ax_pie = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1])

    for ax in [ax_equity, ax_pie, ax_bar]:
        ax.set_facecolor('#0D1117')

    # ------------ ۱. Equity Curve ------------
    cumulative_pnl = [0.0]
    for p in profits_history:
        cumulative_pnl.append(cumulative_pnl[-1] + p)

    x_points = list(range(len(cumulative_pnl)))
    line_color = '#23D160' if net_profit >= 0 else '#FF3860'

    ax_equity.plot(x_points, cumulative_pnl, color=line_color, linewidth=2.5, marker='o', markersize=5,
                   markerfacecolor='#FFFFFF')
    ax_equity.fill_between(x_points, cumulative_pnl, 0, color=line_color, alpha=0.15)
    ax_equity.axhline(0, color='#30363D', linestyle='--', linewidth=1)

    ax_equity.set_title("Equity Curve (Daily PnL Growth)", fontsize=11, pad=8, weight='bold', color='#F0F6FC')
    ax_equity.set_xlabel("Trades Count", fontsize=9, color='#8B949E')
    ax_equity.set_ylabel(f"Profit / Loss ({CURENCY_UNIT})", fontsize=9, color='#8B949E')
    ax_equity.tick_params(colors='#8B949E', labelsize=8)
    ax_equity.spines['top'].set_visible(False)
    ax_equity.spines['right'].set_visible(False)
    ax_equity.spines['left'].set_color('#30363D')
    ax_equity.spines['bottom'].set_color('#30363D')

    # ------------ ۲. Donut Chart ------------
    total_trades = wins + losses
    if total_trades == 0:
        sizes = [1]
        colors = ['#30363D']
        labels = ['No Trades']
    else:
        sizes = [wins, losses] if losses > 0 else [wins, 0.0001]
        colors = ['#23D160', '#FF3860']
        labels = [f'Win ({wins})', f'Loss ({losses})']

    wedges, texts, autotexts = ax_pie.pie(
        sizes,
        labels=labels,
        autopct='%1.0f%%' if total_trades > 0 else '',
        startangle=120,
        colors=colors,
        pctdistance=0.75,
        wedgeprops=dict(width=0.35, edgecolor='#0D1117', linewidth=2.5),
        textprops=dict(color='#C9D1D9', fontsize=9, weight='bold')
    )
    for at in autotexts:
        at.set_color('#FFFFFF')
        at.set_fontsize(10)

    p_color = '#23D160' if net_profit >= 0 else '#FF3860'
    p_sign = "+" if net_profit > 0 else ""
    ax_pie.text(0, 0.1, f"NET PnL\n{p_sign}{CURENCY_UNIT}{net_profit:,.2f}", ha='center', va='center',
                fontsize=11, weight='bold', color=p_color)
    ax_pie.text(0, -0.28, f"WinRate: {win_rate:.1f}%", ha='center', va='center',
                fontsize=8.5, weight='bold', color='#8B949E')
    ax_pie.set_title("Win / Loss Ratio", fontsize=10, pad=8, weight='bold', color='#F0F6FC')

    # ------------ ۳. Avg Win vs Avg Loss ------------
    categories = ['Avg Win', 'Avg Loss']
    values = [avg_win, avg_loss]
    bar_colors = ['#23D160', '#FF3860']

    bars = ax_bar.bar(categories, values, color=bar_colors, width=0.45, edgecolor='#0D1117', linewidth=1.5)

    for bar in bars:
        height = bar.get_height()
        ax_bar.annotate(f'{CURENCY_UNIT}{height:,.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8.5, weight='bold', color='#C9D1D9')

    max_val = max(max(values) * 1.25, 10)
    ax_bar.set_ylim(0, max_val)
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)
    ax_bar.spines['left'].set_color('#30363D')
    ax_bar.spines['bottom'].set_color('#30363D')
    ax_bar.tick_params(colors='#8B949E', labelsize=8.5)
    ax_bar.set_title("Average Win vs Loss", fontsize=10, pad=8, weight='bold', color='#F0F6FC')

    fig.suptitle(f"DAILY PERFORMANCE DASHBOARD - {datetime.now().strftime('%Y-%m-%d')}",
                 fontsize=11, weight='bold', color='#58A6FF', y=0.98)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=180)
    buf.seek(0)
    plt.close(fig)
    return buf

def _style_ax(ax):
    ax.set_facecolor(BG)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TXT, labelsize=8)


def _no_data(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, fontsize=10, pad=8, weight='bold', color=TITLE)
    ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes, ha='center', va='center',
            color=TXT, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)


def _to_buf(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=180)
    buf.seek(0)
    plt.close(fig)
    return buf

def _json(m: dict, key: str) -> list:
    """مقدار JSON-string داخل دیکشنری متریک‌ها را به لیست پایتون تبدیل می‌کند."""
    try:
        return json.loads(m.get(key) or '[]')
    except (TypeError, ValueError):
        return []
    
# ───────────────────────── داشبورد ۲: ریسک و انضباط ─────────────────────────
def generate_risk_discipline_dashboard(m: dict) -> io.BytesIO:
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(10, 7), dpi=180)
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1], hspace=0.4, wspace=0.3)

    # ---- درادان ----
    ax = fig.add_subplot(gs[0, :])
    dd = [-abs(float(v)) for v in _json(m, 'drawdown_json')]
    if len(dd) < 2:
        _no_data(ax, "Drawdown Curve")
    else:
        _style_ax(ax)
        x = list(range(len(dd)))
        ax.fill_between(x, dd, 0, color=RED, alpha=0.25)
        ax.plot(x, dd, color=RED, linewidth=2.2, marker='o', markersize=4, markerfacecolor='#FFFFFF')
        ax.axhline(0, color=GRID, linestyle='--', linewidth=1)
        low = min(dd)
        if low < 0:
            i = int(np.argmin(dd))
            ax.annotate(f"Max DD {low:.2f}%", xy=(i, low), xytext=(0, -14),
                        textcoords='offset points', ha='center',
                        color=RED, fontsize=9, weight='bold')
            ax.set_ylim(low * 1.4, abs(low) * 0.1)
        ax.set_xlabel("Trades Count", fontsize=9, color=TXT)
        ax.set_ylabel("Drawdown (%)", fontsize=9, color=TXT)
        ax.set_title(
            f"Daily Drawdown  |  Max {m.get('max_drawdown_pct', 0)}%  "
            f"({CURENCY_UNIT}{m.get('max_drawdown', 0):,.2f})",
            fontsize=11, pad=8, weight='bold', color=TITLE)

    # ---- گیج نظم ذهنی ----
    ax = fig.add_subplot(gs[1, 0])
    ax.set_facecolor(BG)
    score = max(0, min(100, int(m.get('mental_discipline_score', 0))))
    if score >= 80:
        color, label = GREEN, "Elite"
    elif score >= 60:
        color, label = CYAN, "Stable"
    elif score >= 40:
        color, label = AMBER, "Needs Focus"
    else:
        color, label = RED, "Emotional / High Risk"
    ax.pie([score, 100 - score, 100], startangle=180, counterclock=False,
           colors=[color, '#21262D', 'none'],
           wedgeprops=dict(width=0.35, edgecolor=BG, linewidth=2))
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.2, 1.15)
    ax.text(0, 0.2, f"{score}", ha='center', va='center', fontsize=28, weight='bold', color=color)
    ax.text(0, -0.02, f"/ 100  -  {label}", ha='center', va='center', fontsize=9, color=TXT)
    ax.set_title("Mental Discipline", fontsize=10, pad=8, weight='bold', color=TITLE)

    # ---- رادار ----
    radar = _json(m, 'radar_json')   # [entry, risk, exit, stability, tempo]
    if len(radar) == 5:
        ax = fig.add_subplot(gs[1, 1], projection='polar')
        ax.set_facecolor(BG)
        labels = ['Entry', 'Risk', 'Exit', 'Stability', 'Tempo']
        angles = np.linspace(0, 2 * np.pi, 5, endpoint=False).tolist()
        vals = [float(v) for v in radar]
        angles += angles[:1]
        vals += vals[:1]
        ax.plot(angles, vals, color=CYAN, linewidth=2)
        ax.fill(angles, vals, color=CYAN, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, color='#C9D1D9', fontsize=8.5)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(['25', '50', '75', '100'], color=TXT, fontsize=6)
        ax.grid(color=GRID)
        ax.spines['polar'].set_color(GRID)
        ax.set_title(f"WaveScore Radar - {m.get('radar_score_overall', 0)}/100",
                     fontsize=10, pad=14, weight='bold', color=TITLE)
    else:
        _no_data(fig.add_subplot(gs[1, 1]), "WaveScore Radar")

    fig.suptitle(f"RISK & DISCIPLINE - {datetime.now().strftime('%Y-%m-%d')}",
                 fontsize=11, weight='bold', color=BLUE, y=0.98)
    return _to_buf(fig)


# ───────────────────────── داشبورد ۳: تفکیک عملکرد ─────────────────────────
def generate_breakdown_dashboard(m: dict) -> io.BytesIO:
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(10, 7.5), dpi=180)
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], hspace=0.45, wspace=0.3)

    # ---- سود بر اساس روز هفته ----
    ax = fig.add_subplot(gs[0, 0])
    day_names = [d[:3] for d in _json(m, 'days_names_json')]
    day_vals = [float(v) for v in _json(m, 'day_pnl_json')]
    if not day_vals or not any(day_vals):
        _no_data(ax, "PnL by Weekday")
    else:
        _style_ax(ax)
        bars = ax.bar(day_names, day_vals, color=[GREEN if v >= 0 else RED for v in day_vals],
                      width=0.55, edgecolor=BG)
        ax.axhline(0, color=GRID, linewidth=1)
        for b, v in zip(bars, day_vals):
            if v != 0:
                ax.annotate(f"{v:,.1f}", xy=(b.get_x() + b.get_width() / 2, v),
                            xytext=(0, 3 if v > 0 else -10), textcoords='offset points',
                            ha='center', fontsize=7.5, weight='bold', color='#C9D1D9')
        ax.set_title("PnL by Weekday", fontsize=10, pad=8, weight='bold', color=TITLE)

    # ---- سود بر اساس نماد ----
    ax = fig.add_subplot(gs[0, 1])
    syms = _json(m, 'symbols_json')
    sym_vals = [float(v) for v in _json(m, 'symbols_pnl_json')]
    if not syms:
        _no_data(ax, "PnL by Symbol")
    else:
        _style_ax(ax)
        pairs = sorted(zip(syms, sym_vals), key=lambda p: abs(p[1]), reverse=True)[:10]
        pairs.sort(key=lambda p: p[1])
        names = [p[0] for p in pairs]
        vals = [p[1] for p in pairs]
        bars = ax.barh(names, vals, color=[GREEN if v >= 0 else RED for v in vals],
                       height=0.55, edgecolor=BG)
        ax.axvline(0, color=GRID, linewidth=1)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:,.1f}", xy=(v, b.get_y() + b.get_height() / 2),
                        xytext=(4 if v >= 0 else -4, 0), textcoords='offset points',
                        ha='left' if v >= 0 else 'right', va='center',
                        fontsize=7.5, weight='bold', color='#C9D1D9')
        ax.set_title("PnL by Symbol", fontsize=10, pad=8, weight='bold', color=TITLE)

    # ---- R:R برنامه‌ای در برابر واقعی ----
    ax = fig.add_subplot(gs[1, :])
    planned = [float(v) for v in _json(m, 'planned_rr_json')[1:]][-25:]
    realized = [float(v) for v in _json(m, 'realized_rr_json')[1:]][-25:]
    if not planned:
        _no_data(ax, "Planned R:R vs Realized R:R")
    else:
        _style_ax(ax)
        x = np.arange(1, len(planned) + 1)
        w = 0.38
        ax.bar(x - w / 2, planned, w, color=BLUE, edgecolor=BG)
        ax.bar(x + w / 2, realized, w,
               color=[GREEN if v >= 0 else RED for v in realized], edgecolor=BG)
        ax.axhline(0, color=GRID, linewidth=1)
        ax.set_xticks(x)
        ax.set_xlabel("Trade #", fontsize=9, color=TXT)
        ax.set_ylabel("R multiple", fontsize=9, color=TXT)
        ax.legend(handles=[Patch(color=BLUE, label='Planned'),
                           Patch(color=GREEN, label='Realized (+)'),
                           Patch(color=RED, label='Realized (-)')],
                  fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor='#C9D1D9', loc='upper right')
        ax.set_title("Planned R:R vs Realized R:R", fontsize=10, pad=8, weight='bold', color=TITLE)

    fig.suptitle(f"PERFORMANCE BREAKDOWN - {datetime.now().strftime('%Y-%m-%d')}",
                 fontsize=11, weight='bold', color=BLUE, y=0.98)
    return _to_buf(fig)


def generate_extra_dashboards(m: dict) -> list[tuple[str, io.BytesIO]]:
    """(caption, buffer) برای هر تصویر. اگر یکی خطا داد بقیه ساخته می‌شوند."""
    out = []
    for caption, fn in (
        ("🛡 <b>ریسک و انضباط</b> — درادان، نظم ذهنی و رادار", generate_risk_discipline_dashboard),
        ("📊 <b>تفکیک عملکرد</b> — روز هفته، نماد و R:R", generate_breakdown_dashboard),
    ):
        try:
            out.append((caption, fn(m)))
        except Exception:
            logger.exception("Chart generation failed: %s", fn.__name__)
    return out

def create_journal_heikin_ashi_chart(
        df_ohlc: pd.DataFrame,
        symbol: str,
        entry_price: float = 0.0,
        sl_price: float = 0.0,
        tp_price: float = 0.0
) -> io.BytesIO:
    ha_df = calculate_heikin_ashi(df_ohlc)

    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    fig.patch.set_facecolor('#0d1117') # پس‌زمینه بسیار تیره نئونی
    ax.set_facecolor('#0d1117')

    up = ha_df[ha_df['Close'] >= ha_df['Open']]
    down = ha_df[ha_df['Close'] < ha_df['Open']]

    # پالت رنگی کندل‌های نئونی
    col_up = '#00ffaa'    # سبز نئونی
    col_down = '#ff2a6d'  # قرمز/صورتی نئونی

    # سایه‌ها و بدنه کندل‌ها
    ax.vlines(ha_df.index, ha_df['Low'], ha_df['High'], color='#6272a4', linewidth=0.8, alpha=0.5)
    ax.vlines(up.index, up['Open'], up['Close'], color=col_up, linewidth=2.8)
    ax.vlines(down.index, down['Open'], down['Close'], color=col_down, linewidth=2.8)

    # تابع کمکی برای رسم خطوط صاف با افکت درخشش نئونی (Glow)
    def draw_neon_line(y_val, color, label_text):
        # خط پهن پس‌زمینه جهت ایجاد درخشش (Glow Effect)
        ax.axhline(y=y_val, color=color, linestyle='-', linewidth=4.0, alpha=0.25)
        # خط اصلی صاف
        ax.axhline(y=y_val, color=color, linestyle='-', linewidth=1.6, alpha=0.95, label=label_text)

    # ترسیم خطوط قیمت (صاف و نئونی)
    if entry_price and float(entry_price) > 0:
        draw_neon_line(float(entry_price), '#00d2d3', f'Entry: {entry_price}') # آبی نئونی استاندارد

    if sl_price and float(sl_price) > 0:
        draw_neon_line(float(sl_price), '#ff0055', f'SL: {sl_price}') # قرمز/صورتی نئونی

    if tp_price and float(tp_price) > 0:
        draw_neon_line(float(tp_price), '#00ff66', f'TP: {tp_price}') # سبز فسفری نئونی

    # تنظیمات ظاهری چارت
    ax.set_title(f"AUTOMATED JOURNAL CHART: {symbol} (400 HA Candles)", fontsize=11, color='#f8f8f2', pad=12, fontweight='bold')

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc='upper left', facecolor='#161b22', edgecolor='#30363d', labelcolor='#f8f8f2', framealpha=0.85)

    ax.grid(True, color='#21262d', linestyle='-', linewidth=0.7, alpha=0.6)

    fig.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return buf

def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _load_recent_candles(symbol: str, timeframe: str, limit: int = 80) -> list[dict[str, Any]]:
    if not symbol:
        return []
    qs = (
        MarketCandle.objects.filter(symbol=symbol, timeframe=timeframe)
        .order_by("-open_time")[:limit]
    )
    rows = list(qs)
    if not rows:
        return []
    rows.reverse()
    return [
        {
            "timestamp": r.open_time,
            "open": float(r.open_price),
            "high": float(r.high_price),
            "low": float(r.low_price),
            "close": float(r.close_price),
        }
        for r in rows
    ]


def _find_candle_index_by_iso(candles: list[dict[str, Any]], iso_ts: str | None) -> int | None:
    if not iso_ts or not candles:
        return None
    try:
        target_dt = datetime.fromisoformat(str(iso_ts))
    except ValueError:
        return None

    best_idx = None
    best_diff = None
    for idx, c in enumerate(candles):
        c_dt = c.get("timestamp")
        if c_dt is None:
            continue
        if c_dt.tzinfo is not None and target_dt.tzinfo is None:
            c_dt = c_dt.replace(tzinfo=None)
        elif c_dt.tzinfo is None and target_dt.tzinfo is not None:
            target_dt = target_dt.replace(tzinfo=None)
        diff = abs((c_dt - target_dt).total_seconds())
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_idx = idx
    return best_idx


def _extract_123_sequence(
    candles: list[dict[str, Any]],
    kind: str,
) -> list[tuple[int, float, int]]:
    """
    استخراج توالی نودهای 1-2-3 بر اساس اکسترمم کندل‌ها (HIGH یا LOW) بدون توجه به بدنه کندل.
    خروجی: لیست تاپل‌های (شماره_نود_1_تا_3, قیمت, ایندکس_کندل).
    """
    extrema: list[tuple[int, float]] = []
    for i in range(1, len(candles) - 1):
        prev_c = candles[i - 1]
        cur_c = candles[i]
        next_c = candles[i + 1]
        if kind == "HIGH":
            if cur_c["high"] > prev_c["high"] and cur_c["high"] >= next_c["high"]:
                extrema.append((i, float(cur_c["high"])))
        else:
            if cur_c["low"] < prev_c["low"] and cur_c["low"] <= next_c["low"]:
                extrema.append((i, float(cur_c["low"])))

    if len(extrema) < 3:
        return []

    last_three = extrema[-3:]
    return [
        (1, last_three[0][1], last_three[0][0]),
        (2, last_three[1][1], last_three[1][0]),
        (3, last_three[2][1], last_three[2][0]),
    ]


def build_signal_chart_png(signal_data: dict[str, Any]) -> bytes | None:
    """
    تولید تصویر PNG چارت کندلی همراه با:
    - خط‌چین‌های Entry / SL / TP
    - نودهای 1-2-3 و Flag (F) روی کندل‌ها و ترازهای افقی محور Y
    - باکس‌های توخالی تقارن (Symmetry Boxes) روی محورهای X و Y
    """
    f = signal_data.get("features") or {}
    conf = f.get("confirmations") or {}
    mm = f.get("math_metrics") or {}
    dva = f.get("dva_risk") or {}
    ann = f.get("chart_annotations") or {}

    symbol = str(signal_data.get("symbol") or f.get("symbol") or "").strip()
    timeframe = str(signal_data.get("timeframe") or f.get("timeframe") or "M1").strip()
    side_raw = str(signal_data.get("action") or f.get("side") or f.get("nds_direction") or "").upper()
    is_buy = side_raw in ("BUY", "LONG", "1", "+1")
    side_txt = "BUY (LONG)" if is_buy else ("SELL (SHORT)" if side_raw in ("SELL", "SHORT", "-1") else side_raw)

    entry = _to_float(f.get("entry_price") if f.get("entry_price") is not None else f.get("entry"))
    sl = _to_float(f.get("stop_loss") if f.get("stop_loss") is not None else f.get("sl"))
    tp = _to_float(
        f.get("take_profit")
        if f.get("take_profit") is not None
        else (f.get("tp_z") if f.get("tp_z") is not None else f.get("tp"))
    )
    if entry is None or sl is None:
        return None

    candles = _load_recent_candles(symbol=symbol, timeframe=timeframe, limit=100)
    if not candles:
        return None

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    for idx, c in enumerate(candles):
        o, h, l, cl = c["open"], c["high"], c["low"], c["close"]
        bull = cl >= o
        color = "#22c55e" if bull else "#ef4444"
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.0, zorder=2)
        body_low = min(o, cl)
        body_h = max(abs(cl - o), 1e-6)
        rect = Rectangle((idx - 0.35, body_low), 0.7, body_h, facecolor=color, edgecolor=color, zorder=3)
        ax.add_patch(rect)

    # خط‌چین‌های افقی ورود، حد ضرر و تارگت (بدون نقطه scatter)
    ax.axhline(entry, color="#38bdf8", linestyle="--", linewidth=1.5, label=f"Entry: {entry}")
    ax.axhline(sl, color="#ef4444", linestyle="--", linewidth=1.5, label=f"SL: {sl}")
    if tp is not None:
        ax.axhline(tp, color="#22c55e", linestyle="--", linewidth=1.5, label=f"TP (Z): {tp}")

    lvl_864 = _to_float(mm.get("level_864") if mm.get("level_864") is not None else f.get("level_864"))
    flag_info = ann.get("flag") or {}
    waist = _to_float(
        flag_info.get("waist")
        if flag_info.get("waist") is not None
        else (mm.get("flag_waist") if mm.get("flag_waist") is not None else f.get("waist_price"))
    )
    if lvl_864 is not None:
        ax.axhline(lvl_864, color="#f59e0b", linestyle=":", linewidth=1.0, alpha=0.8, label=f"86.4% Level: {lvl_864}")
    if waist is not None and waist > 0:
        ax.axhline(waist, color="#a855f7", linestyle=":", linewidth=1.0, alpha=0.8, label=f"Flag Waist: {waist}")

    # استخراج نودهای 1-2-3 سقف و کف روی چارت و نمایش ترازهای افقی محور Y
    high_123 = _extract_123_sequence(candles, "HIGH")
    low_123 = _extract_123_sequence(candles, "LOW")

    for ann_key, badge_color, lbl_default, y_off in (
        ("node_1", "#facc15", "N1", 12),
        ("node_2", "#fb923c", "N2", -14),
        ("node_3", "#f43f5e", "N3", 12),
    ):
        nd_item = ann.get(ann_key)
        if isinstance(nd_item, dict):
            nd_price = _to_float(nd_item.get("price"))
            nd_idx = _find_candle_index_by_iso(candles, nd_item.get("timestamp"))
            if nd_price is not None and nd_idx is not None:
                ax.annotate(
                    str(nd_item.get("label") or lbl_default),
                    xy=(nd_idx, nd_price),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if y_off > 0 else "top",
                    fontsize=8,
                    fontweight="bold",
                    color="#0f172a",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": badge_color, "edgecolor": "#ffffff", "linewidth": 0.7},
                    zorder=8,
                )

    for num, price_val, x_idx in high_123:
        ax.axhline(price_val, color="#f472b6", linestyle=":", linewidth=0.75, alpha=0.45, zorder=1)
        ax.annotate(
            f"H{num}",
            xy=(x_idx, price_val),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#fdf2f8",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#be185d", "edgecolor": "#f9a8d4", "linewidth": 0.7},
            zorder=7,
        )

    for num, price_val, x_idx in low_123:
        ax.axhline(price_val, color="#38bdf8", linestyle=":", linewidth=0.75, alpha=0.45, zorder=1)
        ax.annotate(
            f"L{num}",
            xy=(x_idx, price_val),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#38bdf8", "edgecolor": "#bae6fd", "linewidth": 0.7},
            zorder=7,
        )

    # رسم باکس توخالی تقارن بر اساس تحلیل ارسال‌شده در chart_annotations (و در صورت نبود آن، fallback به 1-2-3)
    sym_box_data = ann.get("symmetry_box") if isinstance(ann.get("symmetry_box"), dict) else None
    sym_dev_val = _to_float(
        sym_box_data.get("symmetry_deviation_st") if sym_box_data else None
    )
    if sym_dev_val is None:
        sym_dev_val = _to_float(
            mm.get("symmetry_deviation_st") if mm.get("symmetry_deviation_st") is not None else mm.get("symmetry_error")
        )

    if sym_box_data:
        sx0 = _to_float(sym_box_data.get("x_start"))
        sx1 = _to_float(sym_box_data.get("x_end"))
        sy0 = _to_float(sym_box_data.get("y_low"))
        sy1 = _to_float(sym_box_data.get("y_high"))
        if None not in (sx0, sx1, sy0, sy1):
            win_len = _to_float(sym_box_data.get("window_len"))
            base_len = int(win_len) if win_len and win_len > 0 else len(candles)
            shift = max(0, len(candles) - base_len)
            x0_plot = max(0.0, min(float(len(candles) - 1), sx0 + shift))
            x1_plot = max(x0_plot + 1.0, min(float(len(candles) - 1), sx1 + shift))
            y0_plot = min(sy0, sy1)
            y1_plot = max(sy0, sy1)
            if abs(y1_plot - y0_plot) > 0:
                box_col = "#e879f9" if is_buy else "#22d3ee"
                ax.add_patch(
                    Rectangle(
                        (x0_plot, y0_plot),
                        max(x1_plot - x0_plot, 1.0),
                        y1_plot - y0_plot,
                        fill=False,
                        edgecolor=box_col,
                        linestyle="--",
                        linewidth=1.4,
                        alpha=0.95,
                        label="Symmetry Box",
                        zorder=5,
                    )
                )
                sym_lbl = f"Sym (N3) | err:{sym_dev_val:.1%}" if sym_dev_val is not None else "Sym (N3)"
                ax.text(
                    x0_plot,
                    y1_plot,
                    sym_lbl,
                    ha="left",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#fdf4ff",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#86198f", "edgecolor": box_col, "linewidth": 0.6, "alpha": 0.9},
                    zorder=8,
                )
    else:
        sym_box_added = False
        for seq_nodes, box_color in ((high_123, "#e879f9"), (low_123, "#22d3ee")):
            if len(seq_nodes) == 3:
                _, p1, x1 = seq_nodes[0]
                _, p2, x2 = seq_nodes[1]
                _, p3, x3 = seq_nodes[2]
                leg1_x = max(abs(x2 - x1), 1.0)
                leg1_y = max(abs(p2 - p1), 1e-6)
                proj_x_end = min(len(candles) - 1, x3 + leg1_x)
                box_w = max(proj_x_end - x3, 1.0)
                box_y0 = min(p3, p3 + (leg1_y if p2 >= p1 else -leg1_y))
                ax.add_patch(
                    Rectangle(
                        (x3, box_y0),
                        box_w,
                        leg1_y,
                        fill=False,
                        edgecolor=box_color,
                        linestyle="--",
                        linewidth=1.3,
                        alpha=0.9,
                        label="Symmetry Box" if not sym_box_added else None,
                        zorder=5,
                    )
                )
                sym_box_added = True

    # نمایش تراز و برچسب Hook 86.4% (H) و TP1 از chart_annotations
    hook_864_info = ann.get("hook_864") if isinstance(ann.get("hook_864"), dict) else {}
    hook_864_price = _to_float(hook_864_info.get("price"))
    if hook_864_price is not None:
        h_idx = _find_candle_index_by_iso(candles, hook_864_info.get("timestamp"))
        h_x = h_idx if h_idx is not None else (len(candles) - 1)
        ax.axhline(hook_864_price, color="#a78bfa", linestyle="-.", linewidth=0.9, alpha=0.75, zorder=2)
        ax.annotate(
            str(hook_864_info.get("label") or "Hook 86.4% (H)"),
            xy=(h_x, hook_864_price),
            xytext=(-14, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#f5f3ff",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#6d28d9", "edgecolor": "#c4b5fd", "linewidth": 0.7},
            zorder=8,
        )

    tp1_info = ann.get("tp1") if isinstance(ann.get("tp1"), dict) else {}
    tp1_price_val = _to_float(tp1_info.get("price"))
    if tp1_price_val is not None:
        t1_idx = _find_candle_index_by_iso(candles, tp1_info.get("timestamp"))
        t1_x = t1_idx if t1_idx is not None else (len(candles) - 1)
        ax.axhline(tp1_price_val, color="#34d399", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
        ax.annotate(
            str(tp1_info.get("label") or "TP1"),
            xy=(t1_x, tp1_price_val),
            xytext=(10, -12),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            color="#064e3b",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#34d399", "edgecolor": "#a7f3d0", "linewidth": 0.7},
            zorder=8,
        )
        
    # نمایش برچسب Flag (F) در صورت تشخیص
    flag_price = _to_float(flag_info.get("price"))
    if flag_info.get("detected") and flag_price is not None:
        last_x = len(candles) - 1
        ax.annotate(
            "Flag (F)",
            xy=(last_x, flag_price),
            xytext=(-10, 14 if not is_buy else -16),
            textcoords="offset points",
            ha="center",
            va="bottom" if not is_buy else "top",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#c084fc", "edgecolor": "#ffffff", "linewidth": 0.7},
            arrowprops={"arrowstyle": "->", "color": "#c084fc", "lw": 1.1},
            zorder=7,
        )

    cycle_pol = str(f.get("cycle_polarity") or "-")
    hook_type = str(f.get("hook_type") or "-")
    rr_val = _to_float(f.get("rr"))
    rr_txt = f"{rr_val:.2f}" if rr_val is not None else "-"
    sym_dev = _to_float(mm.get("symmetry_deviation_st") if mm.get("symmetry_deviation_st") is not None else mm.get("symmetry_error"))
    sym_txt = f"{sym_dev:.2%}" if sym_dev is not None else "-"
    atr_val = _to_float(mm.get("atr") if mm.get("atr") is not None else f.get("atr"))
    atr_txt = f"{atr_val:.4f}" if atr_val is not None else "-"
    hurst_val = _to_float(mm.get("hurst_h"))
    hurst_txt = f"{hurst_val:.2f}" if hurst_val is not None else "-"
    vol_val = _to_float(signal_data.get("calculated_volume") if signal_data.get("calculated_volume") is not None else dva.get("lot_size"))
    vol_txt = f"{vol_val:.2f}" if vol_val is not None else "0.00"

    chk_map = {
        "Flag": bool(conf.get("flag_f")),
        "Seq123": bool(conf.get("sequencing_123") or conf.get("sequencing")),
        "86.4%": bool(conf.get("hook_864") or conf.get("fib_864")),
        "Sym": bool(conf.get("symmetry")),
        "HHRR": bool(conf.get("hhrr_hook_context") or conf.get("hhrr_p_trend") or conf.get("hhrr")),
    }
    chk_txt = " | ".join(f"{k}:{'OK' if v else 'NO'}" for k, v in chk_map.items())

    summary_box = (
        f"NDS Cycle: {cycle_pol} | Hook: {hook_type}\n"
        f"R:R: {rr_txt} | Vol: {vol_txt} lot | Hurst: {hurst_txt}\n"
        f"ATR: {atr_txt} | SymDev: {sym_txt}\n"
        f"{chk_txt}"
    )
    ax.text(
        0.015,
        0.97,
        summary_box,
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        ha="left",
        color="#e2e8f0",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#1e293b", "edgecolor": "#475569", "alpha": 0.92},
        zorder=8,
    )

    ax.set_title(f"{symbol} [{timeframe}] — NDS {side_txt}", color="#f8fafc", fontsize=11, pad=10)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.legend(loc="lower left", facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_nds_scalp_chart(candles: list[Candle], signal: ScalpSignal, output_path: str) -> str:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(13, 6.5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    # رسم کندل‌ها
    for idx, c in enumerate(candles):
        color = "#00ffaa" if c.close >= c.open else "#ff2a6d"
        ax.plot([idx, idx], [c.low, c.high], color=color, linewidth=1.0, zorder=2)
        body_low = min(c.open, c.close)
        body_h = max(abs(c.close - c.open), 1e-6)
        ax.add_patch(Rectangle((idx - 0.3, body_low), 0.6, body_h, facecolor=color, edgecolor=color, zorder=3))

    ann = signal.chart_annotations or {}

    # 1) رسم باکس‌های تقارن (Nodes Symmetry & Legs Symmetry)
    for box in ann.get("symmetry_boxes") or []:
        b_start = box["start_index"]
        b_width = max(box["end_index"] - b_start, 1)
        b_low = box["low"]
        b_height = max(box["high"] - b_low, 1e-6)
        b_color = box.get("color", "#ffd166")

        ax.add_patch(
            Rectangle(
                (b_start, b_low),
                b_width,
                b_height,
                facecolor=b_color,
                alpha=0.11,
                edgecolor=b_color,
                linestyle="--",
                linewidth=1.1,
                zorder=1,
            )
        )
        ax.text(
            b_start + b_width / 2.0,
            box["high"],
            box["label"],
            color=b_color,
            fontsize=8,
            ha="center",
            va="bottom",
            alpha=0.9,
        )

    # 2) رسم هوک بزرگ اول (H1- / H1+)
    hook1 = ann.get("macro_hook")
    if hook1 and hook1.get("high") and hook1.get("low"):
        h1x = [hook1["high"]["index"], hook1["low"]["index"]]
        h1y = [hook1["high"]["price"], hook1["low"]["price"]]
        ax.plot(h1x, h1y, linestyle="--", linewidth=2.0, color="#00d2d3", label=hook1["label"], zorder=4)
        ax.scatter(h1x, h1y, color="#00d2d3", s=45, zorder=5)
        ax.text(h1x[0], h1y[0], f" {hook1['label']} High", color="#00d2d3", fontsize=9, fontweight="bold")
        ax.text(h1x[1], h1y[1], f" {hook1['label']} Low", color="#00d2d3", fontsize=9, fontweight="bold")

    # 3) رسم هوک دوم (H2- / H2+) منتهی به گره ۳
    hook2 = ann.get("hook_2")
    if hook2 and hook2.get("start") and hook2.get("end"):
        h2x = [hook2["start"]["index"], hook2["end"]["index"]]
        h2y = [hook2["start"]["price"], hook2["end"]["price"]]
        ax.plot(h2x, h2y, linestyle="-.", linewidth=2.0, color="#38bdf8", label=hook2["label"], zorder=4)
        ax.scatter([h2x[0]], [h2y[0]], color="#38bdf8", s=40, zorder=5)
        ax.text(
            (h2x[0] + h2x[1]) / 2.0,
            (h2y[0] + h2y[1]) / 2.0,
            f" {hook2['label']}",
            color="#38bdf8",
            fontsize=9.5,
            fontweight="bold",
        )

    # 4) رسم مسیر نودهای 1 -> 2 -> 3
    nodes = ann.get("nodes_123") or []
    if nodes:
        nx = [n["index"] for n in nodes]
        ny = [n["price"] for n in nodes]
        ax.plot(nx, ny, linestyle="-", linewidth=2.2, color="#ffd166", marker="o", markersize=7, zorder=6)
        for n in nodes:
            ax.annotate(
                f"N{n['label']} ({n['price']:.5f})",
                xy=(n["index"], n["price"]),
                xytext=(0, 11 if n["kind"] == "HIGH" else -16),
                textcoords="offset points",
                ha="center",
                color="#ffd166",
                fontsize=9,
                fontweight="bold",
            )

    # 5) رسم باکس Flag در گره ۳
    flag_z = ann.get("flag_zone") or {}
    if flag_z.get("detected"):
        f_start = flag_z["start_index"]
        f_width = max(flag_z["end_index"] - flag_z["start_index"], 1)
        f_height = max(flag_z["high"] - flag_z["low"], 1e-6)
        ax.add_patch(
            Rectangle(
                (f_start - 0.35, flag_z["low"]),
                f_width + 0.7,
                f_height,
                facecolor="#00d2d3",
                alpha=0.20,
                edgecolor="#00d2d3",
                linewidth=1.4,
                zorder=4,
            )
        )
        ax.text(f_start, flag_z["high"], " Flag", color="#00d2d3", fontsize=9, va="bottom", fontweight="bold")

    # 6) خطوط افقی 86.40%، Entry، SL و TP
    levels = ann.get("levels") or {}
    if levels.get("hook_864"):
        ax.axhline(levels["hook_864"], color="#00d2d3", linestyle=":", linewidth=1.3, label="86.40%")
    ax.axhline(signal.entry_price, color="#ffffff", linestyle="-.", linewidth=1.1, label="Entry")
    ax.axhline(signal.stop_loss, color="#ff2a6d", linestyle="--", linewidth=1.2, label="Stop Loss")
    ax.axhline(signal.take_profit_z, color="#00ffaa", linestyle="--", linewidth=1.2, label="TP")

    ax.set_title(f"{signal.symbol} | {signal.timeframe} | {signal.direction.value}", color="#e6edf3", fontsize=11)
    ax.grid(True, color="#21262d", linestyle="--", linewidth=0.5)
    ax.legend(loc="best", facecolor="#161b22", edgecolor="#30363d", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path