"""
Django Management Command: Fast NDS Super-Scalp Backtester with Interactive Lightweight Charts (Heikin Ashi 1Min & 30Min)
----------------------------------------------------------------------------------------------------------------------
Usage:
    python manage.py backtest_nds_scalp --symbol XAUUSD --bars 5000

Save path:
    bot_app/management/commands/backtest_nds_scalp.py
"""
import json
import math
from collections import Counter
import os
import sys
import time
import webbrowser
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand, CommandError

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

from nds_bot.nds_engine import (
    Candle,
    Direction,
    NDSSuperScalpBot,
    NDSConfig,
    ScalpSignal,
)


@dataclass
class BacktestTrade:
    trade_id: int
    symbol: str
    direction: str
    entry_time: int
    entry_time_str: str
    entry_price: float
    stop_loss: float
    take_profit: float
    lot_size: float
    risk_reward: float
    hook_type: str
    cycle_polarity: str
    confirmations: dict[str, bool]
    math_metrics: dict[str, float]
    notes: list[str]
    setup_explanation_fa: str
    chart_annotations: dict[str, Any] = field(default_factory=dict)
    # MTF Day-Trading uses two one-third scale-outs at confirmed Y1/Y2.
    # The targets are copied from the exact signal annotations; they are not inferred here.
    partial_targets: list[dict[str, Any]] = field(default_factory=list)
    partial_exits: list[dict[str, Any]] = field(default_factory=list)
    remaining_fraction: float = 1.0
    realized_gross_points: float = 0.0
    exit_time: Optional[int] = None
    exit_time_str: str = ""
    exit_price: Optional[float] = None
    status: str = "OPEN"  # TP_HIT | SL_HIT | PARTIALS_COMPLETE | OPEN
    pnl_points: float = 0.0
    pnl_r: float = 0.0
    duration_bars: int = 0


def build_setup_explanation_fa(sig: ScalpSignal) -> str:
    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    mode = str(sig.chart_annotations.get("setup_mode", "mtf_123flag"))
    m30 = "هم‌جهت با M30" if sig.confirmations.get("m30_three_node_direction") else "بدون الزام/تأیید M30"
    symmetry = "تقارن در حد تلورانس ثبت شد" if sig.confirmations.get("symmetry_overall") else "تقارن صرفاً تشخیصی است"
    hook = ("Hook باز و 86.4% محلی اجباری/تأییدشده"
            if mode == "super_scalp" else "86.4% هوک M1 تشخیصی؛ کریدور M30 اعمال شد")
    return (
        f"ستاپ {side_fa} | پروفایل: {mode} | چهار نود 1-2-3-F و Flag: تأیید | "
        f"{hook} | {m30} | {symmetry}"
    )


def process_open_trade_bar(trade: BacktestTrade, candle: Candle, bar_index: int, entry_index: int) -> bool:
    """Advance one open position using closed-bar OHLC; return True when fully closed.

    Conservative intrabar policy: if the same candle touches SL and any profit level,
    SL is assumed first. Otherwise partial targets are filled nearest-to-entry first,
    then the final TP closes the remaining fraction. Targets are copied from the NDS
    signal's annotations and are never recomputed by the backtester.
    """
    if bar_index <= entry_index or trade.status != "OPEN":
        return False

    is_long = trade.direction == "LONG"
    side = 1.0 if is_long else -1.0
    spread = max(float(trade.math_metrics.get("spread_price", 0.0) or 0.0), 0.0)
    risk_distance = abs(float(trade.entry_price) - float(trade.stop_loss)) + spread
    risk_distance = max(risk_distance, 1e-12)
    now_ts = int(candle.timestamp.timestamp())
    now_str = candle.timestamp.strftime("%Y-%m-%d %H:%M")

    hit_sl = candle.low <= trade.stop_loss if is_long else candle.high >= trade.stop_loss
    if hit_sl:
        trade.realized_gross_points += trade.remaining_fraction * side * (trade.stop_loss - trade.entry_price)
        trade.remaining_fraction = 0.0
        trade.pnl_points = round(trade.realized_gross_points - spread, 6)
        trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
        trade.status = "SL_HIT"
        trade.exit_time = now_ts
        trade.exit_time_str = now_str
        trade.exit_price = float(trade.stop_loss)
        trade.duration_bars = bar_index - entry_index
        return True

    # Process lower/upper scale-out levels in the order price would normally visit them.
    targets = sorted(
        trade.partial_targets,
        key=lambda item: float(item.get("price", 0.0)),
        reverse=not is_long,
    )
    for target in targets:
        if bool(target.get("filled", False)) or trade.remaining_fraction <= 1e-9:
            continue
        try:
            price = float(target["price"])
            requested_fraction = max(float(target.get("fraction", 0.0)), 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        on_profit_side = price > trade.entry_price if is_long else price < trade.entry_price
        was_touched = candle.high >= price if is_long else candle.low <= price
        if not (on_profit_side and was_touched and requested_fraction > 0.0):
            continue
        fraction = min(requested_fraction, trade.remaining_fraction)
        gross_points = fraction * side * (price - trade.entry_price)
        trade.realized_gross_points += gross_points
        trade.remaining_fraction = max(0.0, trade.remaining_fraction - fraction)
        target["filled"] = True
        trade.partial_exits.append({
            "time": now_ts,
            "time_str": now_str,
            "price": price,
            "fraction": fraction,
            "pnl_points": round(gross_points, 6),
            "pnl_r": round(gross_points / risk_distance, 4),
            "label": str(target.get("label", "Partial exit")),
        })

    hit_tp = candle.high >= trade.take_profit if is_long else candle.low <= trade.take_profit
    if hit_tp:
        trade.realized_gross_points += trade.remaining_fraction * side * (trade.take_profit - trade.entry_price)
        trade.remaining_fraction = 0.0
        trade.pnl_points = round(trade.realized_gross_points - spread, 6)
        trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
        trade.status = "TP_HIT"
        trade.exit_time = now_ts
        trade.exit_time_str = now_str
        trade.exit_price = float(trade.take_profit)
        trade.duration_bars = bar_index - entry_index
        return True

    if trade.remaining_fraction <= 1e-9:
        # All of the size was closed by partial targets; preserve the last partial fill
        # as the terminal exit rather than leaving a zero-size position open.
        last_fill = trade.partial_exits[-1] if trade.partial_exits else None
        trade.pnl_points = round(trade.realized_gross_points - spread, 6)
        trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
        trade.status = "PARTIALS_COMPLETE"
        trade.exit_time = now_ts
        trade.exit_time_str = now_str
        trade.exit_price = float(last_fill["price"]) if last_fill else float(candle.close)
        trade.duration_bars = bar_index - entry_index
        return True

    # Open-position mark-to-realized PnL includes completed scale-outs only.
    trade.pnl_points = round(trade.realized_gross_points - spread, 6)
    trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
    return False


def compute_heikin_ashi_series(candles: list[Candle]) -> list[dict[str, Any]]:
    """تبدیل کندل‌های استاندارد به سری Heikin Ashi سازگار با Lightweight Charts."""
    ha_list: list[dict[str, Any]] = []
    prev_ha_open: Optional[float] = None
    prev_ha_close: Optional[float] = None

    for c in candles:
        t_sec = int(c.timestamp.timestamp())
        ha_close = (c.open + c.high + c.low + c.close) / 4.0
        if prev_ha_open is None or prev_ha_close is None:
            ha_open = (c.open + c.close) / 2.0
        else:
            ha_open = (prev_ha_open + prev_ha_close) / 2.0
        ha_high = max(c.high, ha_open, ha_close)
        ha_low = min(c.low, ha_open, ha_close)

        ha_list.append(
            {
                "time": t_sec,
                "open": round(ha_open, 6),
                "high": round(ha_high, 6),
                "low": round(ha_low, 6),
                "close": round(ha_close, 6),
            }
        )
        prev_ha_open = ha_open
        prev_ha_close = ha_close

    return ha_list


def compute_backtest_metrics(trades: list[BacktestTrade], initial_balance: float = 10000.0) -> dict[str, Any]:
    closed_statuses = {"TP_HIT", "SL_HIT", "PARTIALS_COMPLETE"}
    closed = [t for t in trades if t.status in closed_statuses]
    wins = [t for t in closed if t.pnl_r > 0]
    losses = [t for t in closed if t.pnl_r < 0]
    open_trades = [t for t in trades if t.status == "OPEN"]

    total_closed = len(closed)
    win_rate = (len(wins) / total_closed * 100.0) if total_closed > 0 else 0.0
    gross_profit_r = sum(max(t.pnl_r, 0.0) for t in closed)
    gross_loss_r = abs(sum(min(t.pnl_r, 0.0) for t in closed))
    profit_factor = (gross_profit_r / gross_loss_r) if gross_loss_r > 0 else (float("inf") if gross_profit_r > 0 else 0.0)
    net_r = sum(t.pnl_r for t in closed)
    expectancy_r = (net_r / total_closed) if total_closed > 0 else 0.0
    avg_win_r = (gross_profit_r / len(wins)) if wins else 0.0
    avg_loss_r = (gross_loss_r / len(losses)) if losses else 0.0

    risk_unit = initial_balance * 0.01
    equity = initial_balance
    peak = initial_balance
    max_dd_pct = 0.0
    max_dd_usd = 0.0
    max_consec_wins = max_consec_losses = cur_w = cur_l = 0
    for trade in closed:
        equity += trade.pnl_r * risk_unit
        peak = max(peak, equity)
        dd_usd = peak - equity
        dd_pct = (dd_usd / peak * 100.0) if peak > 0 else 0.0
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_pct)
        if trade.pnl_r > 0:
            cur_w += 1
            cur_l = 0
            max_consec_wins = max(max_consec_wins, cur_w)
        elif trade.pnl_r < 0:
            cur_l += 1
            cur_w = 0
            max_consec_losses = max(max_consec_losses, cur_l)
        else:
            cur_w = cur_l = 0

    return {
        "total_signals": len(trades),
        "closed_trades": total_closed,
        "open_trades": len(open_trades),
        "wins": len(wins),
        "losses": len(losses),
        "tp_exits": sum(t.status == "TP_HIT" for t in closed),
        "sl_exits": sum(t.status == "SL_HIT" for t in closed),
        "partials_complete": sum(t.status == "PARTIALS_COMPLETE" for t in closed),
        "partial_exit_fills": sum(len(t.partial_exits) for t in trades),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2) if math.isfinite(profit_factor) else 999.0,
        "net_r": round(net_r, 2),
        "expectancy_r": round(expectancy_r, 3),
        "avg_win_r": round(avg_win_r, 2),
        "avg_loss_r": round(avg_loss_r, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_consec_wins": max_consec_wins,
        "max_consec_losses": max_consec_losses,
        "final_equity": round(equity, 2),
    }


def generate_interactive_html_report(
    output_path: str,
    symbol: str,
    ha_1m: list[dict[str, Any]],
    ha_30m: list[dict[str, Any]],
    trades: list[BacktestTrade],
    metrics: dict[str, Any],
) -> None:
    payload = {
        "symbol": symbol,
        "ha_1m": ha_1m,
        "ha_30m": ha_30m,
        "trades": [asdict(t) for t in trades],
        "metrics": metrics,
    }
    json_blob = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NDS Super-Scalp Backtest — {symbol}</title>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #060a14;
    color: #e2e8f0;
    font-family: Tahoma, Vazirmatn, Segoe UI, sans-serif;
    padding: 14px;
  }}
  .header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    background: #0b1222;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 12px;
  }}
  .title {{ font-size: 16px; font-weight: bold; color: #38bdf8; }}
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 8px;
    margin-bottom: 12px;
  }}
  .stat-card {{
    background: #0b1222;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 8px 12px;
  }}
  .stat-label {{ font-size: 11px; color: #94a3b8; }}
  .stat-val {{ font-size: 15px; font-weight: bold; margin-top: 3px; font-family: monospace; }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    background: #0b1222;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 12px;
  }}
  button {{
    background: #0284c7;
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: bold;
    cursor: pointer;
    transition: 0.15s;
  }}
  button:hover {{ background: #0369a1; }}
  button.secondary {{ background: #1e293b; color: #cbd5e1; }}
  button.secondary:hover {{ background: #334155; }}
  .badge {{
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: bold;
    font-family: monospace;
  }}
  .badge-win {{ background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }}
  .badge-loss {{ background: rgba(244,63,94,0.2); color: #fb7185; border: 1px solid #f43f5e; }}
  .badge-open {{ background: rgba(251,191,36,0.2); color: #fbbf24; border: 1px solid #f59e0b; }}
  .detail-box {{
    background: #0b1222;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 12px;
    line-height: 1.8;
    font-size: 12px;
  }}
  .charts-wrap {{
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 12px;
  }}
  @media (max-width: 1024px) {{
    .charts-wrap {{ grid-template-columns: 1fr; }}
  }}
  .chart-panel {{
    background: #0b1222;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 10px;
  }}
  .chart-title {{
    font-size: 12px;
    color: #94a3b8;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }}
  #chart1m, #chart30m {{ width: 100%; height: 470px; }}
  .notes-list {{
    margin-top: 6px;
    padding-right: 16px;
    color: #cbd5e1;
    font-family: monospace;
    font-size: 11px;
  }}
</style>
</head>
<body>

<div class="header">
  <div class="title">📊 گزارش بکتست استراتژی NDS Super-Scalp — نماد {symbol} (Heikin Ashi 1Min &amp; 30Min)</div>
  <div style="font-size:12px; color:#94a3b8;">کلیک روی «سیگنال بعدی» برای مرور مرحله‌به‌مرحله معاملات روی چارت</div>
</div>

<div class="stats-grid" id="metricsGrid"></div>

<div class="controls">
  <button id="btnPrev" class="secondary">◀ سیگنال قبلی</button>
  <button id="btnNext">سیگنال بعدی ▶</button>
  <button id="btnAllMarkers" class="secondary">نمایش همه سیگنال‌ها</button>
  <span id="tradeCounter" style="font-family:monospace; font-size:13px; color:#38bdf8;">سیگنال 0 از 0</span>
  <span id="tradeStatusBadge" class="badge badge-open">-</span>
</div>

<div class="detail-box" id="signalDetailBox">
  در حال بارگذاری اطلاعات سیگنال...
</div>

<div class="charts-wrap">
  <div class="chart-panel">
    <div class="chart-title">
      <span>🕯️ چارت هیکن آشی تایم‌فریم 1 دقیقه (ورود / حد ضرر / تارگت)</span>
      <span id="chart1mInfo" style="font-family:monospace;">1Min Heikin Ashi</span>
    </div>
    <div id="chart1m"></div>
  </div>
  <div class="chart-panel">
    <div class="chart-title">
      <span>🕯️ چارت هیکن آشی تایم‌فریم 30 دقیقه (کانتکست روند)</span>
      <span id="chart30mInfo" style="font-family:monospace;">30Min Heikin Ashi</span>
    </div>
    <div id="chart30m"></div>
  </div>
</div>

<script>
const DATA = {json_blob};
const trades = DATA.trades || [];
const metrics = DATA.metrics || {{}};
let currentIndex = 0;

function renderMetrics() {{
  const items = [
    ["کل سیگنال‌ها", metrics.total_signals ?? 0, "#38bdf8"],
    ["بسته‌شده", metrics.closed_trades ?? 0, "#e2e8f0"],
    ["خروج نهایی با TP", metrics.tp_exits ?? 0, "#34d399"],
    ["خروج نهایی با SL", metrics.sl_exits ?? 0, "#fb7185"],
    ["معاملات مثبت خالص", metrics.wins ?? 0, "#34d399"],
    ["معاملات منفی خالص", metrics.losses ?? 0, "#fb7185"],
    ["خروج‌های جزئی", metrics.partial_exit_fills ?? 0, "#22c55e"],
    ["وین‌ریت (Win Rate)", (metrics.win_rate_pct ?? 0) + "%", "#34d399"],
    ["پرافیت فکتور", metrics.profit_factor ?? 0, "#fbbf24"],
    ["برآیند خالص (R)", (metrics.net_r ?? 0) + "R", (metrics.net_r ?? 0) >= 0 ? "#34d399" : "#fb7185"],
    ["امید ریاضی (Expectancy)", (metrics.expectancy_r ?? 0) + "R", "#38bdf8"],
    ["بیشترین دراودان", (metrics.max_drawdown_pct ?? 0) + "%", "#fb7185"],
    ["حداکثر برد/باخت متوالی", `${{metrics.max_consec_wins ?? 0}} / ${{metrics.max_consec_losses ?? 0}}`, "#cbd5e1"]
  ];
  const grid = document.getElementById("metricsGrid");
  grid.innerHTML = items.map(([label, val, color]) => `
    <div class="stat-card">
      <div class="stat-label">${{label}}</div>
      <div class="stat-val" style="color:${{color}}">${{val}}</div>
    </div>
  `).join("");
}}

function createChartInstance(containerId) {{
  const el = document.getElementById(containerId);
  const chart = LightweightCharts.createChart(el, {{
    layout: {{
      background: {{ color: "#0b1222" }},
      textColor: "#cbd5e1",
    }},
    grid: {{
      vertLines: {{ color: "#151f36" }},
      horzLines: {{ color: "#151f36" }},
    }},
    crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
    timeScale: {{
      timeVisible: true,
      secondsVisible: false,
      borderColor: "#1e293b",
    }},
    rightPriceScale: {{
      borderColor: "#1e293b",
    }},
  }});
  const candleSeries = chart.addCandlestickSeries({{
    upColor: "#10b981",
    downColor: "#ef4444",
    borderVisible: false,
    wickUpColor: "#10b981",
    wickDownColor: "#ef4444",
  }});
  return {{ chart, candleSeries, el }};
}}

const c1 = createChartInstance("chart1m");
const c30 = createChartInstance("chart30m");

c1.candleSeries.setData(DATA.ha_1m);
c30.candleSeries.setData(DATA.ha_30m);

let activePriceLines1m = [];
let activePriceLines30m = [];

function clearPriceLines() {{
  activePriceLines1m.forEach(l => c1.candleSeries.removePriceLine(l));
  activePriceLines30m.forEach(l => c30.candleSeries.removePriceLine(l));
  activePriceLines1m = [];
  activePriceLines30m = [];
}}

function addTradePriceLines(series, store, t) {{
  store.push(series.createPriceLine({{
    price: t.entry_price,
    color: "#38bdf8",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Solid,
    axisLabelVisible: true,
    title: `ENTRY (${{t.direction}})`,
  }}));
  store.push(series.createPriceLine({{
    price: t.stop_loss,
    color: "#f43f5e",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    axisLabelVisible: true,
    title: "STOP LOSS",
  }}));
  store.push(series.createPriceLine({{
    price: t.take_profit,
    color: "#10b981",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    axisLabelVisible: true,
    title: "TARGET (TP)",
  }}));
}}

function isoToUnix(value) {{
  if (!value) return null;
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}}

function markerFromAnnotation(a, label, color, position) {{
  if (!a || !a.timestamp) return null;
  const time = isoToUnix(a.timestamp);
  if (time === null) return null;
  return {{ time, position: position || "aboveBar", color: color || "#38bdf8", shape: "circle", text: label }};
}}

function buildTradeMarkers(t) {{
  const isLong = t.direction === "LONG";
  const a = t.chart_annotations || {{}};
  const markers = [
    {{
      time: t.entry_time,
      position: isLong ? "belowBar" : "aboveBar",
      color: isLong ? "#38bdf8" : "#f59e0b",
      shape: isLong ? "arrowUp" : "arrowDown",
      text: `#${{t.trade_id}} ${{t.direction}} @ ${{t.entry_price.toFixed(5)}}`,
    }}
  ];
  const m1Nodes = [
    [a.hook_start, "H0 — open Hook", "#94a3b8", isLong ? "belowBar" : "aboveBar"],
    [a.hook_end, "T — Hook base", "#94a3b8", isLong ? "aboveBar" : "belowBar"],
    [a.x_1 || a.node_1, "X1 — rally 1", "#38bdf8", isLong ? "belowBar" : "aboveBar"],
    [a.y_1 || a.pullback_1, "Y1 — correction 1", "#c084fc", isLong ? "aboveBar" : "belowBar"],
    [a.x_2 || a.node_2, "X2 — rally 2", "#38bdf8", isLong ? "belowBar" : "aboveBar"],
    [a.y_2 || a.pullback_2, "Y2 — correction 2", "#c084fc", isLong ? "aboveBar" : "belowBar"],
    [a.x_3 || a.node_3, "X3 — rally 3", "#38bdf8", isLong ? "belowBar" : "aboveBar"],
    [a.y_3 || a.z, "Y3 / Z — correction 3", "#10b981", isLong ? "aboveBar" : "belowBar"],
    [a.flag, "F — Flag", "#f59e0b", isLong ? "belowBar" : "aboveBar"],
  ];
  for (const [node, label, color, position] of m1Nodes) {{
    const m = markerFromAnnotation(node, label, color, position);
    if (m) markers.push(m);
  }}
  for (const partial of (t.partial_exits || [])) {{
    markers.push({{
      time: partial.time, position: isLong ? "aboveBar" : "belowBar",
      color: "#22c55e", shape: "circle",
      text: `PARTIAL ${{Math.round(partial.fraction * 100)}}% @ ${{Number(partial.price).toFixed(2)}}`,
    }});
  }}
  if (t.exit_time && ["TP_HIT", "SL_HIT", "PARTIALS_COMPLETE"].includes(t.status)) {{
    const netPositive = Number(t.pnl_r) >= 0;
    const exitLabel = t.status === "TP_HIT" ? "TP" : (t.status === "SL_HIT" ? "SL" : "PARTIALS");
    markers.push({{
      time: t.exit_time,
      position: netPositive ? "aboveBar" : "belowBar",
      color: netPositive ? "#10b981" : "#f43f5e",
      shape: "circle",
      text: `${{exitLabel}} / NET ${{t.pnl_r >= 0 ? "+" : ""}}${{t.pnl_r}}R`,
    }});
  }}
  return markers;
}}

function floorTo30Min(ts) {{
  return Math.floor(ts / 1800) * 1800;
}}


function buildM30Markers(t) {{
  const a = (t.chart_annotations || {{}}).m30 || {{}};
  const markers = [];
  const labels = t.direction === "SHORT"
    ? [[a.T, "T", "#94a3b8", "belowBar"], [a.N1, "N1", "#f43f5e", "aboveBar"],
       [a.S1, "S1", "#64748b", "belowBar"], [a.N2, "N2", "#f43f5e", "aboveBar"],
       [a.S2, "S2", "#64748b", "belowBar"], [a.N3, "N3 / HTF", "#f59e0b", "aboveBar"]]
    : [[a.T, "T", "#94a3b8", "aboveBar"], [a.S1, "S1", "#10b981", "belowBar"],
       [a.N1, "N1", "#64748b", "aboveBar"], [a.S2, "S2", "#10b981", "belowBar"],
       [a.N2, "N2", "#64748b", "aboveBar"], [a.N3, "S3 / HTF", "#f59e0b", "belowBar"]];
  for (const [node, label, color, position] of labels) {{
    const m = markerFromAnnotation(node, label, color, position);
    if (m) {{ m.time = floorTo30Min(m.time); markers.push(m); }}
  }}
  markers.push({{
    time: floorTo30Min(t.entry_time), position: t.direction === "LONG" ? "belowBar" : "aboveBar",
    color: "#38bdf8", shape: t.direction === "LONG" ? "arrowUp" : "arrowDown",
    text: `#${{t.trade_id}} M1 Entry`
  }});
  return markers.sort((x, y) => x.time - y.time);
}}

function addAnnotationPriceLines(t) {{
  const a = t.chart_annotations || {{}};
  if (a.hook_864 && a.hook_864.price !== null && Number.isFinite(Number(a.hook_864.price))) {{
    activePriceLines1m.push(c1.candleSeries.createPriceLine({{
      price: Number(a.hook_864.price), color: "#eab308", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "M1 Hook 86.4%"
    }}));
  }}
  for (const p of (a.partial_targets || [])) {{
    activePriceLines1m.push(c1.candleSeries.createPriceLine({{
      price: Number(p.price), color: "#22c55e", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: p.label || "Partial TP"
    }}));
  }}
  if (a.m30 && a.m30.projected_864) {{
    activePriceLines30m.push(c30.candleSeries.createPriceLine({{
      price: Number(a.m30.projected_864.price), color: "#eab308", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "M30 86.4% final objective"
    }}));
  }}
}}

function renderTrade(idx) {{
  const box = document.getElementById("signalDetailBox");
  const counter = document.getElementById("tradeCounter");
  const badge = document.getElementById("tradeStatusBadge");

  if (!trades.length) {{
    counter.innerText = "سیگنال 0 از 0";
    box.innerHTML = "هیچ سیگنالی در این بازه زمانی صادر نشد.";
    return;
  }}

  currentIndex = ((idx % trades.length) + trades.length) % trades.length;
  const t = trades[currentIndex];

  counter.innerText = `سیگنال ${{currentIndex + 1}} از ${{trades.length}} (#${{t.trade_id}})`;

  if (t.status === "TP_HIT" || t.status === "SL_HIT" || t.status === "PARTIALS_COMPLETE") {{
    const positive = Number(t.pnl_r) >= 0;
    badge.className = positive ? "badge badge-win" : "badge badge-loss";
    const exitName = t.status === "TP_HIT" ? "TP" : (t.status === "SL_HIT" ? "SL" : "Partial close");
    badge.innerText = `${{exitName}} | نتیجه خالص: ${{t.pnl_r >= 0 ? "+" : ""}}${{t.pnl_r}}R`;
  }} else {{
    badge.className = "badge badge-open";
    badge.innerText = "⏳ باز مانده تا انتهای دیتا";
  }}

  const hhrAssessed = Number((t.math_metrics || {{}}).hook_hook_rally_assessed || 0) > 0;
  const confRows = Object.entries(t.confirmations || {{}}).map(([k, v]) => {{
    const unknownHhr = k === "hook_hook_rally" && !hhrAssessed;
    const label = unknownHhr ? "نامشخص؛ منبع قاعدهٔ عددی نداده" : (v ? "تأیید" : "تشخیصی/غایب");
    const color = unknownHhr ? "#94a3b8" : (v ? "#34d399" : "#fbbf24");
    return `<tr><td style="padding:3px 8px;">${{k}}</td><td style="padding:3px 8px;color:${{color}}">${{label}}</td></tr>`;
  }}).join("");
  const confKeys = Object.entries(t.confirmations || {{}})
    .filter(([_, v]) => Boolean(v)).map(([k, _]) => k).join(" | ");
  const notesHtml = (t.notes || []).map(n => `<li>${{n}}</li>`).join("");
  const partialHtml = (t.partial_exits || []).map(p =>
    `<li>${{p.time_str}} | ${{p.label || "خروج جزئی"}} | ${{Number(p.fraction * 100).toFixed(0)}}% @ ${{Number(p.price).toFixed(5)}} | ${{p.pnl_r >= 0 ? "+" : ""}}${{p.pnl_r}}R</li>`
  ).join("");

  box.innerHTML = `
    <div style="display:flex; flex-wrap:wrap; gap:14px; font-family:monospace; font-size:13px; margin-bottom:6px;">
      <span><b>جهت:</b> <span style="color:${{t.direction === 'LONG' ? '#34d399' : '#fb7185'}}">${{t.direction}}</span></span>
      <span><b>زمان ورود:</b> ${{t.entry_time_str}}</span>
      <span><b>ورود:</b> <span style="color:#38bdf8">${{t.entry_price.toFixed(5)}}</span></span>
      <span><b>استاپ (SL):</b> <span style="color:#fb7185">${{t.stop_loss.toFixed(5)}}</span></span>
      <span><b>تارگت (TP):</b> <span style="color:#34d399">${{t.take_profit.toFixed(5)}}</span></span>
      <span><b>R:R:</b> 1:${{t.risk_reward.toFixed(2)}}</span>
      <span><b>زمان خروج:</b> ${{t.exit_time_str || "-"}} (${{t.duration_bars}} کندل)</span>
    </div>
    <div style="color:#38bdf8; font-weight:bold; margin-bottom:4px;">📌 ${{t.setup_explanation_fa}}</div>
    <div style="color:#94a3b8; font-family:monospace; font-size:11px; margin:6px 0;">تأییدیه‌های فعال: ${{confKeys || "-"}}</div>
    <details style="margin:6px 0;"><summary style="cursor:pointer;color:#4ade80;">سوابق خروج جزئی (${{(t.partial_exits || []).length}})</summary><ul class="notes-list">${{partialHtml || "<li>خروج جزئی ثبت نشده است.</li>"}}</ul></details>
    <details style="margin:6px 0;"><summary style="cursor:pointer;color:#38bdf8;">وضعیت تمام شروط و تأییدیه‌ها</summary>
      <table style="width:100%;font-size:11px;border-collapse:collapse;direction:ltr;">${{confRows}}</table>
    </details>
    <ul class="notes-list">${{notesHtml}}</ul>
  `;

  clearPriceLines();
  addTradePriceLines(c1.candleSeries, activePriceLines1m, t);
  addTradePriceLines(c30.candleSeries, activePriceLines30m, t);
  addAnnotationPriceLines(t);

  const markers1m = buildTradeMarkers(t).sort((a, b) => a.time - b.time);
  c1.candleSeries.setMarkers(markers1m);
  c30.candleSeries.setMarkers(buildM30Markers(t));

  // زوم هوشمند روی محدوده معامله در 1 دقیقه و 30 دقیقه
  const endTs = t.exit_time || (t.entry_time + 1800);
  c1.chart.timeScale().setVisibleRange({{
    from: t.entry_time - 45 * 60,
    to: endTs + 30 * 60,
  }});
  c30.chart.timeScale().setVisibleRange({{
    from: floorTo30Min(t.entry_time) - 24 * 1800,
    to: floorTo30Min(endTs) + 12 * 1800,
  }});
}}

document.getElementById("btnNext").addEventListener("click", () => renderTrade(currentIndex + 1));
document.getElementById("btnPrev").addEventListener("click", () => renderTrade(currentIndex - 1));
document.getElementById("btnAllMarkers").addEventListener("click", () => {{
  clearPriceLines();
  const allMarkers = [];
  trades.forEach(t => allMarkers.push(...buildTradeMarkers(t)));
  allMarkers.sort((a, b) => a.time - b.time);
  c1.candleSeries.setMarkers(allMarkers);
  c1.chart.timeScale().fitContent();
  c30.chart.timeScale().fitContent();
}});

window.addEventListener("resize", () => {{
  c1.chart.applyOptions({{ width: c1.el.clientWidth }});
  c30.chart.applyOptions({{ width: c30.el.clientWidth }});
}});

renderMetrics();
if (trades.length > 0) {{
  renderTrade(0);
}} else {{
  c1.chart.timeScale().fitContent();
  c30.chart.timeScale().fitContent();
}}
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


class Command(BaseCommand):
    help = "اجرای بکتست سریع روی دیتای تاریخی متاتریدر برای NDSSuperScalpBot همراه با خروجی چارت تعاملی Lightweight Charts"

    def add_arguments(self, parser):
        parser.add_argument("--symbol", type=str, default="XAUUSD", help="نماد معاملاتی در متاتریدر (مثلاً XAUUSD یا EURUSD)")
        parser.add_argument("--setup-mode", type=str, default="mtf_123flag", choices=["mtf_123flag", "super_scalp", "legacy_n_s"], help="پروفایل ستاپ: M30 third-leg + M1 123Flag، Super-Scalp مستقل یا مسیر قدیمی N/S")
        parser.add_argument("--bars", type=int, default=5000, help="تعداد کندل 1 دقیقه‌ای دریافتی از متاتریدر")
        parser.add_argument("--step", type=int, default=1, help="برای همسانی زنده فقط مقدار 1 مجاز است")
        parser.add_argument("--cooldown", type=int, default=3, help="حداقل فاصله کندلی بین دو سیگنال متوالی")
        parser.add_argument("--allow-overlapping", action="store_true", help="اجازه باز شدن معامله جدید قبل از بسته شدن معامله قبلی")
        parser.add_argument("--train-nn", action="store_true", help="سازگاری عقب‌رو: ذخیره مدل RF در انتهای بک‌تست")
        parser.add_argument("--model-path", type=str, default=None, help="مسیر پایهٔ مدل RF (پیش‌فرض: مسیر اختصاصی backtest برای نماد)")
        parser.add_argument("--runtime-state", type=str, default=None, help="مسیر ذخیرهٔ state افزایشی بک‌تست (جدا از state زنده)")
        parser.add_argument("--output", type=str, default="backtest_reports/nds_scalp_report.html", help="مسیر فایل خروجی HTML")
        parser.add_argument("--no-browser", action="store_true", help="عدم باز کردن خودکار مرورگر پس از پایان بکتست")

    def _fetch_mt5_candles(self, symbol: str, bars_1m: int) -> tuple[list[Candle], list[Candle]]:
        if mt5 is None:
            raise CommandError("کتابخانه MetaTrader5 نصب نیست. با `pip install MetaTrader5` نصب کنید.")

        if not mt5.initialize():
            raise CommandError(f"اتصال به متاتریدر برقرار نشد: {mt5.last_error()}")

        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                raise CommandError(f"نماد {symbol} در متاتریدر یافت نشد.")
            if not info.visible:
                mt5.symbol_select(symbol, True)

            # MT5 position 0 is the still-forming candle; decisions use closed bars only.
            rates_1m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 1, bars_1m)
            if rates_1m is None or len(rates_1m) == 0:
                raise CommandError(f"دیتای 1 دقیقه‌ای برای {symbol} از متاتریدر دریافت نشد.")

            # Fetch the complete M30 coverage corresponding to the requested M1 range.
            bars_30m = max(2, int(math.ceil(bars_1m / 30.0)) + 2)
            rates_30m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M30, 1, bars_30m)
            if rates_30m is None or len(rates_30m) == 0:
                raise CommandError(f"دیتای 30 دقیقه‌ای برای {symbol} از متاتریدر دریافت نشد.")
        finally:
            mt5.shutdown()

        def to_candle_list(rates) -> list[Candle]:
            df = pd.DataFrame(rates).sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
            vol_col = "tick_volume" if "tick_volume" in df.columns else ("real_volume" if "real_volume" in df.columns else None)
            vols = df[vol_col].astype(float).tolist() if vol_col else [1.0] * len(df)
            raw_times = df["time"].astype(int).tolist()
            times = [datetime.fromtimestamp(ts, tz=timezone.utc) for ts in raw_times]
            opens = df["open"].astype(float).tolist()
            highs = df["high"].astype(float).tolist()
            lows = df["low"].astype(float).tolist()
            closes = df["close"].astype(float).tolist()

            return [
                Candle(
                    timestamp=times[i],
                    open=opens[i],
                    high=highs[i],
                    low=lows[i],
                    close=closes[i],
                    volume=vols[i],
                )
                for i in range(len(df))
            ]

        return to_candle_list(rates_1m), to_candle_list(rates_30m)

    def _print_progress(
        self,
        current: int,
        total: int,
        start_ts: float,
        signals_count: int,
        last_render_ts: float = 0.0,
        force: bool = False,
    ) -> float:
        now = time.perf_counter()
        if not force and (now - last_render_ts) < 0.15 and current < total:
            return last_render_ts

        pct = (current / total * 100.0) if total > 0 else 100.0
        elapsed = max(now - start_ts, 1e-6)
        speed = current / elapsed
        eta = (total - current) / speed if speed > 0 else 0.0

        bar_len = 30
        filled = min(bar_len, int(bar_len * pct / 100.0))
        bar = "━" * filled + ("╸" if filled < bar_len else "") + "─" * max(0, bar_len - filled - (1 if filled < bar_len else 0))

        line = (
            f"Backtest  [{bar}] {pct:6.2f}%  "
            f"({current}/{total})  Signals: {signals_count}  "
            f"{speed:,.0f} bar/s  ETA: {eta:4.1f}s"
        )
        # پاک کردن کامل خط فعلی در ترمینال‌های ANSI و بازگشت به ابتدای خط
        sys.stdout.write(f"\x1b[2K\r{line}")
        sys.stdout.flush()
        return now

    def handle(self, *args, **options):
        symbol: str = options["symbol"]
        bars_1m: int = options["bars"]
        requested_step = int(options["step"])
        if requested_step != 1:
            raise CommandError("برای همسانی اجرای زنده و بک‌تست، --step فقط باید 1 باشد.")
        cooldown: int = max(options["cooldown"], 1)
        allow_overlapping: bool = options["allow_overlapping"]
        train_nn: bool = options["train_nn"]
        model_path: str = options["model_path"] or f"backtest_states/nds_rf_{symbol}_state"
        runtime_state_path: str = options["runtime_state"] or f"backtest_states/nds_runtime_{symbol}_state.json"
        output_path: str = options["output"]
        no_browser: bool = options["no_browser"]
        setup_mode: str = options["setup_mode"]
        analyzed_calls = 0
        rejection_counts: dict[str, Counter[str]] = {"LONG": Counter(), "SHORT": Counter()}

        self.stdout.write(self.style.NOTICE(f"📥 دریافت {bars_1m} کندل 1 دقیقه و کندل‌های 30 دقیقه برای {symbol} از متاتریدر..."))
        candles_1m, candles_30m = self._fetch_mt5_candles(symbol, bars_1m)
        total_1m = len(candles_1m)
        self.stdout.write(
            self.style.SUCCESS(f"✅ دیتای دریافت‌شده: {total_1m} کندل 1Min و {len(candles_30m)} کندل 30Min.")
        )

        if total_1m < 1:
            raise CommandError("هیچ کندل بسته‌شده‌ای برای بک‌تست دریافت نشد.")

        bot = NDSSuperScalpBot(cfg=NDSConfig(scalp_timeframe="1Min", setup_mode=setup_mode), sinks=[])
        if os.path.exists(model_path) or os.path.exists(f"{model_path}.joblib"):
            if bot.rf_model.load_state(model_path):
                self.stdout.write(f"🧠 مدل قبلی Random Forest از {model_path} بارگذاری شد.")

        ts_30m = [c.timestamp.timestamp() for c in candles_30m]
        htf_cursor = 0

        trades: list[BacktestTrade] = []
        open_positions: list[tuple[int, BacktestTrade]] = []  # (entry_bar_idx, trade)
        last_signal_bar = -cooldown - 1

        sim_total = total_1m
        start_time = time.perf_counter()
        last_render_time = 0.0
        update_interval = max(sim_total // 100, 10)

        for idx in range(total_1m):
            c_now = candles_1m[idx]
            now_ts = int(c_now.timestamp.timestamp())

            # ۱) بررسی برخورد کندل فعلی به SL یا TP معاملات باز (بدون Look-Ahead Bias)
            still_open: list[tuple[int, BacktestTrade]] = []
            for entry_idx, tr in open_positions:
                closed_now = process_open_trade_bar(tr, c_now, idx, entry_idx)
                if not closed_now:
                    still_open.append((entry_idx, tr))

            open_positions = still_open

            # ۲) تغذیهٔ کندل بسته‌شده از همان API افزایشی که باید در اجرای زنده استفاده شود.
            processed = idx + 1
            is_last = idx == total_1m - 1
            last_render_time = self._print_progress(
                current=processed,
                total=sim_total,
                start_ts=start_time,
                signals_count=len(trades),
                last_render_ts=last_render_time,
                force=is_last,
            )

            # Only newly completed M30 candles are handed to the stream updater.
            # It merges them into persistent HTF history, just like the live task.
            htf_cutoff = c_now.timestamp.timestamp() - (30 * 60)
            htf_end = bisect_right(ts_30m, htf_cutoff)
            htf_new = candles_30m[htf_cursor:htf_end] if htf_end > htf_cursor else []
            htf_cursor = max(htf_cursor, htf_end)

            # The current NDS engine's adaptive BIC polynomial selector requires
            # at least 4 finite observations. Feed every closed candle into the
            # stream state, but defer analysis until that minimum history exists.
            # This keeps the engine unchanged and avoids predict() attempting a
            # polynomial fit on the first one to three bars.
            evaluate_now = processed >= 4

            # Collect one rejection reason per evaluated bar and direction.
            # Clear stale reasons so accepted setups are not counted as old rejections.
            bot.last_rejections.clear()
            sigs: list[ScalpSignal] | None = bot.update_closed_candle(
                symbol=symbol,
                timeframe="1Min",
                candle=c_now,
                htf_candles=htf_new,
                evaluate=evaluate_now,
            )
            if evaluate_now:
                analyzed_calls += 1
            for side, reason in bot.last_rejections.items():
                if side in rejection_counts:
                    rejection_counts[side][reason] += 1

            # Execution policy is applied after analysis; engine state still advances
            # on every closed candle, even while an earlier trade remains open.
            execution_allowed = allow_overlapping or not open_positions
            execution_allowed = execution_allowed and (idx - last_signal_bar) >= cooldown
            if sigs and execution_allowed:
              for sig in sigs:
                if sig is not None:
                    trade_obj = BacktestTrade(
                        trade_id=len(trades) + 1,
                        symbol=symbol,
                        direction=sig.direction.value,
                        entry_time=now_ts,
                        entry_time_str=c_now.timestamp.strftime("%Y-%m-%d %H:%M"),
                        entry_price=float(sig.entry_price),
                        stop_loss=float(sig.stop_loss),
                        take_profit=float(sig.take_profit_z),
                        lot_size=float(sig.lot_size),
                        risk_reward=float(sig.risk_reward),
                        hook_type=sig.hook_type.value if sig.hook_type else "UNKNOWN",
                        cycle_polarity=sig.cycle_polarity.value if sig.cycle_polarity else "UNKNOWN",
                        confirmations=dict(sig.confirmations),
                        math_metrics=dict(sig.math_metrics),
                        notes=list(sig.notes),
                        setup_explanation_fa=build_setup_explanation_fa(sig),
                        chart_annotations=dict(sig.chart_annotations),
                        partial_targets=[dict(p, filled=False) for p in sig.chart_annotations.get("partial_targets", [])],
                    )
                    trades.append(trade_obj)
                    open_positions.append((idx, trade_obj))
                    last_signal_bar = idx

        sys.stdout.write("")
        elapsed_total = time.perf_counter() - start_time

        # Structured diagnostics explain why zero-signal backtests did not qualify.
        ltf_detector = bot._stream_node_detectors.get((symbol, "1MIN"))
        htf_detector = bot._stream_htf_node_detectors.get((symbol, bot.cfg.trend_timeframe.upper()))
        self.stdout.write("\n" + "=" * 64)
        self.stdout.write(f"🔎 عیب‌یابی تشخیص ستاپ و وضعیت آموزش مدل | setup_mode={setup_mode}")
        self.stdout.write("=" * 64)
        self.stdout.write(
            f"• نودهای LTF: HIGH={len(ltf_detector.highs) if ltf_detector else 0}, "
            f"LOW={len(ltf_detector.lows) if ltf_detector else 0}"
        )
        self.stdout.write(
            f"• نودهای HTF: HIGH={len(htf_detector.highs) if htf_detector else 0}, "
            f"LOW={len(htf_detector.lows) if htf_detector else 0}"
        )
        self.stdout.write(
            f"• RF: model_fitted={bot.rf_model.model is not None}, "
            f"trained_steps={bot.rf_model.trained_steps}, "
            f"validation_samples={bot.rf_model.validation_samples}, "
            f"features={bot.rf_model.feature_count}, "
            f"degree={bot.rf_model.poly_degree}, "
            f"error_norm={bot.rf_model.last_error_norm:.4f}"
        )
        for side in ("LONG", "SHORT"):
            total_rejects = sum(rejection_counts[side].values())
            self.stdout.write(f"• دلایل رد {side} (مجموع {total_rejects}):")
            if rejection_counts[side]:
                for reason, count in rejection_counts[side].most_common(12):
                    pct = (100.0 * count / total_1m) if total_1m else 0.0
                    self.stdout.write(f"    - {reason}: {count} بار ({pct:.1f}% کندل‌ها)")
            else:
                self.stdout.write("    - بدون رد ثبت‌شده؛ مسیر ستاپ باید جداگانه بررسی شود.")
        self.stdout.write("=" * 64)

        if train_nn:
            bot.rf_model.save_state(model_path)
            self.stdout.write(self.style.SUCCESS(f"🧠 مدل Random Forest در {model_path} ذخیره شد."))

        # Save complete stream history, node/signal de-duplication, Kalman and RF state.
        bot.save_runtime_state(runtime_state_path)
        self.stdout.write(self.style.SUCCESS(f"💾 state افزایشی موتور در {runtime_state_path} ذخیره شد."))

        metrics = compute_backtest_metrics(trades)

        self.stdout.write("" + "=" * 64)
        self.stdout.write(self.style.SUCCESS(f"📊 نتایج نهایی بکتست NDS Super-Scalp ({symbol}) — زمان اجرا: {elapsed_total:.2f}s"))
        self.stdout.write("=" * 64)
        self.stdout.write(f"• کل سیگنال‌های صادرشده:     {metrics['total_signals']}")
        self.stdout.write(f"• معاملات بسته‌شده:         {metrics['closed_trades']} (باز مانده: {metrics['open_trades']})")
        self.stdout.write(f"• خروج نهایی با TP:         {metrics['tp_exits']}")
        self.stdout.write(f"• خروج نهایی با SL:         {metrics['sl_exits']}")
        self.stdout.write(f"• معاملات مثبت/منفی خالص:   {metrics['wins']} / {metrics['losses']}")
        self.stdout.write(f"• خروج‌های جزئی ثبت‌شده:    {metrics['partial_exit_fills']}")
        self.stdout.write(f"• وین‌ریت (Win Rate):        {metrics['win_rate_pct']}%")
        self.stdout.write(f"• پرافیت فکتور (PF):        {metrics['profit_factor']}")
        self.stdout.write(f"• برآیند خالص (Net R):      {metrics['net_r']} R")
        self.stdout.write(f"• امید ریاضی (Expectancy):  {metrics['expectancy_r']} R / trade")
        self.stdout.write(f"• میانگین سود / ضرر:        +{metrics['avg_win_r']}R / -{metrics['avg_loss_r']}R")
        self.stdout.write(f"• بیشترین دراودان (Max DD):  {metrics['max_drawdown_pct']}% (${metrics['max_drawdown_usd']})")
        self.stdout.write(f"• حداکثر برد/باخت متوالی:    {metrics['max_consec_wins']} / {metrics['max_consec_losses']}")
        self.stdout.write("=" * 64 + "")
        self.stdout.write(f"• تعداد کندل‌های ارزیابی‌شده: {analyzed_calls}")
        self.stdout.write(f"• تاریخچهٔ کامل پردازش‌شده: {total_1m} کندل (بدون پنجرهٔ ثابت)")
        self.stdout.write("=" * 64 + "")

        self.stdout.write("🎨 در حال ساخت چارت‌های Heikin Ashi (1Min و 30Min) با Lightweight Charts...")
        ha_1m = compute_heikin_ashi_series(candles_1m)
        ha_30m = compute_heikin_ashi_series(candles_30m)
        generate_interactive_html_report(
            output_path=output_path,
            symbol=symbol,
            ha_1m=ha_1m,
            ha_30m=ha_30m,
            trades=trades,
            metrics=metrics,
        )

        abs_report = os.path.abspath(output_path)
        self.stdout.write(self.style.SUCCESS(f"✅ گزارش تعاملی آماده شد: {abs_report}"))
        if not no_browser:
            webbrowser.open(f"file://{abs_report}")