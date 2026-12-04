from __future__ import annotations

import json
import math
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

from nds_bot.scalp_engine import (
    Candle,
    Direction,
    NDSConfig,
    NDSSuperScalpBot,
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
    exit_time: Optional[int] = None
    exit_time_str: str = ""
    exit_price: Optional[float] = None
    status: str = "OPEN"  # TP_HIT | SL_HIT | OPEN
    pnl_points: float = 0.0
    pnl_r: float = 0.0
    duration_bars: int = 0


def _ts_to_epoch_sec(ts: Any) -> int:
    if isinstance(ts, (int, float)):
        return int(ts)
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return int(ts.replace(tzinfo=timezone.utc).timestamp())
        return int(ts.timestamp())
    return 0


def build_setup_explanation_fa(sig: ScalpSignal) -> str:
    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    flag_txt = "تأیید شده (حجم پایین)" if sig.confirmations.get("flag_f") else "تأیید نشده"
    seq_txt = "تأیید شده" if sig.confirmations.get("sequencing_123") else "تأیید نشده"
    sym_txt = "در محدوده تقارن" if sig.confirmations.get("symmetry") else "خارج از تقارن"
    hook_txt = "تراز ۸۶.۴٪ فعال" if sig.confirmations.get("hook_864") else "خارج از محدوده ۸۶.۴٪"
    hhrr_txt = "تأیید شده" if sig.confirmations.get("hhrr_hook_context") else "تأیید نشده"
    disp_txt = "تأیید شده (>=1.5 ATR)" if sig.confirmations.get("micro_123_displacement_1_5_atr") else "ناکافی"
    nn_txt = "هم‌راستا" if sig.confirmations.get("hybrid_nn_alignment") else "ناهم‌راستا"
    hook_type_txt = sig.hook_type.value if sig.hook_type else "نامشخص"
    return (
        f"سوپر-اسکلپ 1Min {side_fa} | نوع هوک: {hook_type_txt} | "
        f"1) Flag F: {flag_txt} | 2) Seq 1-2-3: {seq_txt} | 3) Symmetry: {sym_txt} | "
        f"4) Hook 86.4%: {hook_txt} | 5) HHRR: {hhrr_txt} | "
        f"جابه‌جایی ریاضی: {disp_txt} | مدل ترکیبی LS+NN: {nn_txt}"
    )


def compute_heikin_ashi_series(candles: list[Candle]) -> list[dict[str, Any]]:
    """تبدیل کندل‌های استاندارد به سری Heikin Ashi سازگار با Lightweight Charts."""
    ha_list: list[dict[str, Any]] = []
    prev_ha_open: Optional[float] = None
    prev_ha_close: Optional[float] = None

    for c in candles:
        t_sec = _ts_to_epoch_sec(c.timestamp)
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
    closed = [t for t in trades if t.status in ("TP_HIT", "SL_HIT")]
    wins = [t for t in closed if t.status == "TP_HIT"]
    losses = [t for t in closed if t.status == "SL_HIT"]
    open_trades = [t for t in trades if t.status == "OPEN"]

    total_closed = len(closed)
    win_rate = (len(wins) / total_closed * 100.0) if total_closed > 0 else 0.0

    gross_profit_r = sum(max(t.pnl_r, 0.0) for t in wins)
    gross_loss_r = abs(sum(min(t.pnl_r, 0.0) for t in losses))
    profit_factor = (
        (gross_profit_r / gross_loss_r)
        if gross_loss_r > 0
        else (float("inf") if gross_profit_r > 0 else 0.0)
    )

    net_r = sum(t.pnl_r for t in closed)
    expectancy_r = (net_r / total_closed) if total_closed > 0 else 0.0
    avg_win_r = (gross_profit_r / len(wins)) if wins else 0.0
    avg_loss_r = (gross_loss_r / len(losses)) if losses else 0.0

    risk_unit = initial_balance * 0.01
    equity = initial_balance
    peak = initial_balance
    max_dd_pct = 0.0
    max_dd_usd = 0.0

    max_consec_wins = 0
    max_consec_losses = 0
    cur_w = 0
    cur_l = 0

    for t in closed:
        equity += t.pnl_r * risk_unit
        if equity > peak:
            peak = equity
        dd_usd = peak - equity
        dd_pct = (dd_usd / peak * 100.0) if peak > 0 else 0.0
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        if t.status == "TP_HIT":
            cur_w += 1
            cur_l = 0
            max_consec_wins = max(max_consec_wins, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_consec_losses = max(max_consec_losses, cur_l)

    return {
        "total_signals": len(trades),
        "closed_trades": total_closed,
        "open_trades": len(open_trades),
        "wins": len(wins),
        "losses": len(losses),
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
    json_blob = json.dumps(payload, ensure_ascii=False, default=str)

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
  .badge-be {{ background: rgba(56,189,248,0.2); color: #7dd3fc; border: 1px solid #38bdf8; }}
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
  .overlay-layer {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    overflow: hidden;
    z-index: 10;
  }}
  .node-tag {{
    position: absolute;
    transform: translate(-50%, -50%);
    background: rgba(11, 18, 34, 0.92);
    border: 1px solid #38bdf8;
    color: #e2e8f0;
    font-family: monospace;
    font-size: 10px;
    font-weight: bold;
    padding: 1px 5px;
    border-radius: 4px;
    white-space: nowrap;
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
      <span>🕯️ چارت هیکن آشی تایم‌فریم 30 دقیقه (کانتکست مرجع)</span>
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
    ["تارگت (TP)", metrics.wins ?? 0, "#34d399"],
    ["استاپ (SL)", metrics.losses ?? 0, "#fb7185"],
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
  el.style.position = "relative";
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
  const overlay = document.createElement("div");
  overlay.className = "overlay-layer";
  el.appendChild(overlay);
  return {{ chart, candleSeries, el, overlay }};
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

function buildTradeMarkers(t) {{
  const isLong = t.direction === "LONG";
  const markers = [
    {{
      time: t.entry_time,
      position: isLong ? "belowBar" : "aboveBar",
      color: isLong ? "#38bdf8" : "#f59e0b",
      shape: isLong ? "arrowUp" : "arrowDown",
      text: `#${{t.trade_id}} ${{t.direction}} @ ${{t.entry_price.toFixed(5)}}`,
    }}
  ];
  if (t.exit_time && (t.status === "TP_HIT" || t.status === "SL_HIT" || t.status === "BE_HIT")) {{
    const isWin = t.status === "TP_HIT" || (t.status === "BE_HIT" && t.pnl_r > 0);
    const isBe = t.status === "BE_HIT";
    const rPrefix = t.pnl_r > 0 ? `+${{t.pnl_r}}R` : `${{t.pnl_r}}R`;
    markers.push({{
      time: t.exit_time,
      position: isWin ? "aboveBar" : "belowBar",
      color: isBe ? "#38bdf8" : (isWin ? "#10b981" : "#f43f5e"),
      shape: "circle",
      text: isBe ? `🔒 BE (${{rPrefix}})` : (isWin ? `✅ TP (${{rPrefix}})` : `❌ SL (${{rPrefix}})`),
    }});
  }}
  return markers;
}}

function floorTo30Min(ts) {{
  return Math.floor(ts / 1800) * 1800;
}}

function renderTrade(idx) {{
  const box = document.getElementById("signalDetailBox");
  const counter = document.getElementById("tradeCounter");
  const badge = document.getElementById("tradeStatusBadge");

  if (!trades.length) {{
    counter.innerText = "سیگنال 0 از 0";
    box.innerHTML = "هیچ سیگنالی در این بازه زمانی صادر نشد.";
    c1.overlay.innerHTML = "";
    c30.overlay.innerHTML = "";
    return;
  }}

  currentIndex = ((idx % trades.length) + trades.length) % trades.length;
  const t = trades[currentIndex];

  counter.innerText = `سیگنال ${{currentIndex + 1}} از ${{trades.length}} (#${{t.trade_id}})`;

  if (t.status === "TP_HIT") {{
    badge.className = "badge badge-win";
    badge.innerText = `✅ تارگت شد (+${{t.pnl_r}}R)`;
  }} else if (t.status === "BE_HIT") {{
    badge.className = "badge badge-be";
    badge.innerText = `🔒 سر‌به‌سر (${{t.pnl_r}}R)`;
  }} else if (t.status === "SL_HIT") {{
    badge.className = "badge badge-loss";
    badge.innerText = `❌ استاپ شد (${{t.pnl_r}}R)`;
  }} else {{
    badge.className = "badge badge-open";
    badge.innerText = "⏳ باز مانده تا انتهای دیتا";
  }}

  const mm = t.math_metrics || {{}};
  const hurstVal = mm.hurst_h;
  const hurstStr = hurstVal !== undefined && hurstVal !== null && !Number.isNaN(Number(hurstVal))
    ? Number(hurstVal).toFixed(3)
    : "-";
  const symDevVal = mm.symmetry_deviation_st ?? mm.symmetry_error;
  const symDevStr = symDevVal !== undefined && symDevVal !== null && !Number.isNaN(Number(symDevVal))
    ? `${{(Number(symDevVal) * 100).toFixed(2)}}%`
    : "-";

  const confKeys = Object.entries(t.confirmations || {{}})
    .filter(([_, v]) => Boolean(v))
    .map(([k, _]) => k)
    .join(" | ");

  const notesHtml = (t.notes || []).map(n => `<li>${{n}}</li>`).join("");

  box.innerHTML = `
    <div style="display:flex; flex-wrap:wrap; gap:14px; font-family:monospace; font-size:13px; margin-bottom:6px;">
      <span><b>جهت:</b> <span style="color:${{t.direction === 'LONG' ? '#34d399' : '#fb7185'}}">${{t.direction}}</span></span>
      <span><b>زمان ورود:</b> ${{t.entry_time_str}}</span>
      <span><b>ورود:</b> <span style="color:#38bdf8">${{t.entry_price.toFixed(5)}}</span></span>
      <span><b>استاپ (SL):</b> <span style="color:#fb7185">${{t.stop_loss.toFixed(5)}}</span></span>
      <span><b>تارگت (TP):</b> <span style="color:#34d399">${{t.take_profit.toFixed(5)}}</span></span>
      <span><b>R:R:</b> 1:${{t.risk_reward.toFixed(2)}}</span>
      <span><b>Hurst:</b> ${{hurstStr}}</span>
      <span><b>خطای تقارن:</b> ${{symDevStr}}</span>
      <span><b>زمان خروج:</b> ${{t.exit_time_str || "-"}} (${{t.duration_bars}} کندل)</span>
    </div>
    <div style="color:#38bdf8; font-weight:bold; margin-bottom:4px;">📌 ${{t.setup_explanation_fa}}</div>
    <div style="color:#94a3b8; font-family:monospace; font-size:11px;">تأییدیه‌های فعال: ${{confKeys || "-"}}</div>
    <ul class="notes-list">${{notesHtml}}</ul>
  `;

  clearPriceLines();
  addTradePriceLines(c1.candleSeries, activePriceLines1m, t);
  addTradePriceLines(c30.candleSeries, activePriceLines30m, t);

  c1.candleSeries.setMarkers(buildTradeMarkers(t));
  c30.candleSeries.setMarkers([
    {{
      time: floorTo30Min(t.entry_time),
      position: t.direction === "LONG" ? "belowBar" : "aboveBar",
      color: "#38bdf8",
      shape: t.direction === "LONG" ? "arrowUp" : "arrowDown",
      text: `#${{t.trade_id}} ${{t.direction}}`,
    }}
  ]);

  const endTs = t.exit_time || (t.entry_time + 1800);
  c1.chart.timeScale().setVisibleRange({{
    from: t.entry_time - 45 * 60,
    to: endTs + 30 * 60,
  }});
  c30.chart.timeScale().setVisibleRange({{
    from: floorTo30Min(t.entry_time) - 24 * 1800,
    to: floorTo30Min(endTs) + 12 * 1800,
  }});

  const drawAnnotations = (panel, dataSeries, is30m) => {{
    panel.overlay.innerHTML = "";
    const ts = panel.chart.timeScale();
    const ann = t.chart_annotations || {{}};
    const items = [];
    const COLOR_30M_ANALYSIS = "#38bdf8";
    const COLOR_1M_123FLAG = "#f59e0b";

    const parseTs = (rawT) => {{
      if (typeof rawT === "number" && Number.isFinite(rawT)) return rawT;
      if (typeof rawT === "string" && rawT.trim()) {{
        const normalized = rawT.trim().replace(" ", "T");
        const withTz = /(?:Z|[+-][0-9]{{2}}:[0-9]{{2}})$/i.test(normalized) ? normalized : `${{normalized}}Z`;
        const parsed = Date.parse(withTz);
        if (!Number.isNaN(parsed)) return Math.floor(parsed / 1000);
      }}
      return t.entry_time;
    }};

    if (is30m) {{
      const htfNodes = Array.isArray(ann.htf_30m_nodes) ? ann.htf_30m_nodes : [];
      htfNodes.forEach((nd, i) => {{
        const p = Number(nd.price ?? nd.y);
        const tSec = floorTo30Min(parseTs(nd.time ?? nd.timestamp));
        if (Number.isFinite(p) && Number.isFinite(tSec)) {{
          items.push({{ label: nd.label || `30m N${{i + 1}}`, price: p, time: tSec, color: COLOR_30M_ANALYSIS }});
        }}
      }});
    }} else {{
      const nodes123 = Array.isArray(ann.nodes_123) ? ann.nodes_123 : [];
      nodes123.forEach((nd, i) => {{
        if (nd && typeof nd === "object") {{
          const p = Number(nd.price ?? nd.y);
          const tSec = parseTs(nd.time ?? nd.timestamp);
          if (Number.isFinite(p) && Number.isFinite(tSec)) {{
            items.push({{ label: `1m ${{nd.label || `N${{i + 1}}`}}`, price: p, time: tSec, color: COLOR_1M_123FLAG }});
          }}
        }}
      }});

      ["node_1", "node_2", "node_3"].forEach((key, i) => {{
        const nd = ann[key];
        if (nd && typeof nd === "object") {{
          const p = Number(nd.price ?? nd.y);
          const tSec = parseTs(nd.time ?? nd.timestamp);
          if (Number.isFinite(p) && Number.isFinite(tSec)) {{
            items.push({{ label: `1m ${{nd.label || `N${{i + 1}}`}}`, price: p, time: tSec, color: COLOR_1M_123FLAG }});
          }}
        }}
      }});

      const macroHook = ann.macro_hook;
      if (macroHook && typeof macroHook === "object") {{
        const mEnd = macroHook.end || macroHook.start || {{}};
        const p = Number(mEnd.price ?? macroHook.price);
        const tSec = parseTs(mEnd.timestamp ?? macroHook.timestamp);
        if (Number.isFinite(p) && Number.isFinite(tSec)) {{
          items.push({{ label: macroHook.label || "H1", price: p, time: tSec, color: "#a78bfa" }});
        }}
      }}

      const hook2 = ann.hook_2;
      if (hook2 && typeof hook2 === "object") {{
        const h2End = hook2.end || hook2.start || {{}};
        const p = Number(h2End.price ?? hook2.price);
        const tSec = parseTs(h2End.timestamp ?? hook2.timestamp);
        if (Number.isFinite(p) && Number.isFinite(tSec)) {{
          items.push({{ label: hook2.label || "H2", price: p, time: tSec, color: "#38bdf8" }});
        }}
      }}

      const flagInfo = ann.flag || {{}};
      if (flagInfo && typeof flagInfo === "object" && (flagInfo.price !== undefined || flagInfo.detected)) {{
        const p = Number(flagInfo.price ?? t.entry_price);
        const tSec = parseTs(flagInfo.time ?? flagInfo.timestamp);
        if (Number.isFinite(p) && Number.isFinite(tSec)) {{
          items.push({{ label: flagInfo.label || "Flag (F)", price: p, time: tSec, color: COLOR_1M_123FLAG }});
        }}
      }}

      if (ann.level_864 !== undefined && ann.level_864 !== null) {{
        const p = Number(ann.level_864);
        if (Number.isFinite(p)) {{
          items.push({{ label: "86.4%", price: p, time: t.entry_time, color: "#a78bfa" }});
        }}
      }}
    }}

    items.forEach((it) => {{
      const x = ts.timeToCoordinate(it.time);
      const y = dataSeries.priceToCoordinate(it.price);
      if (x !== null && y !== null) {{
        const tag = document.createElement("div");
        tag.className = "node-tag";
        tag.style.borderColor = it.color;
        tag.style.color = it.color;
        tag.style.left = `${{x}}px`;
        tag.style.top = `${{y}}px`;
        tag.innerText = it.label;
        panel.overlay.appendChild(tag);
      }}
    }});
  }};

  const refreshOverlays = () => {{
    drawAnnotations(c1, c1.candleSeries, false);
    drawAnnotations(c30, c30.candleSeries, true);
  }};
  requestAnimationFrame(refreshOverlays);
  c1.chart.timeScale().subscribeVisibleTimeRangeChange(refreshOverlays);
  c30.chart.timeScale().subscribeVisibleTimeRangeChange(refreshOverlays);
}}

document.getElementById("btnNext").addEventListener("click", () => renderTrade(currentIndex + 1));
document.getElementById("btnPrev").addEventListener("click", () => renderTrade(currentIndex - 1));
document.getElementById("btnAllMarkers").addEventListener("click", () => {{
  clearPriceLines();
  c1.overlay.innerHTML = "";
  c30.overlay.innerHTML = "";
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
        parser.add_argument("--bars", type=int, default=5000, help="تعداد کندل 1 دقیقه‌ای دریافتی از متاتریدر")
        parser.add_argument("--window", type=int, default=220, help="طول پنجره کندل‌های 1 دقیقه ارسالی به bot.analyze_timeframe")
        parser.add_argument("--step", type=int, default=1, help="گام حرکت روی کندل‌ها (1 = شبیه‌سازی کامل کندل‌به‌کندل)")
        parser.add_argument("--cooldown", type=int, default=3, help="حداقل فاصله کندلی بین دو سیگنال متوالی")
        parser.add_argument("--allow-overlapping", action="store_true", help="اجازه باز شدن معامله جدید قبل از بسته شدن معامله قبلی")
        parser.add_argument("--train-nn", action="store_true", help="ذخیره وزن‌های آموزش‌دیده شبکه عصبی (.npz) در انتهای بکتست")
        parser.add_argument("--model-path", type=str, default="", help="مسیر فایل وزن‌های شبکه عصبی")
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

            rates_1m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, bars_1m)
            if rates_1m is None or len(rates_1m) == 0:
                raise CommandError(f"دیتای 1 دقیقه‌ای برای {symbol} از متاتریدر دریافت نشد.")

            bars_30m = max(int(bars_1m / 30) + 250, 300)
            rates_30m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M30, 0, bars_30m)
            if rates_30m is None or len(rates_30m) == 0:
                raise CommandError(f"دیتای 30 دقیقه‌ای برای {symbol} از متاتریدر دریافت نشد.")
        finally:
            mt5.shutdown()

        def to_candle_list(rates) -> list[Candle]:
            df = pd.DataFrame(rates)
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
        bar = (
            "━" * filled
            + ("╸" if filled < bar_len else "")
            + "─" * max(0, bar_len - filled - (1 if filled < bar_len else 0))
        )

        line = (
            f"Backtest  [{bar}] {pct:6.2f}%  "
            f"({current}/{total})  Signals: {signals_count}  "
            f"{speed:,.0f} bar/s  ETA: {eta:4.1f}s"
        )
        sys.stdout.write(f"\x1b[2K\r{line}")
        sys.stdout.flush()
        return now

    def handle(self, *args, **options):
        symbol: str = options["symbol"]
        bars_1m: int = options["bars"]
        window: int = max(options["window"], 60)
        step: int = max(options["step"], 1)
        cooldown: int = max(options["cooldown"], 1)
        allow_overlapping: bool = options["allow_overlapping"]
        train_nn: bool = options["train_nn"]
        model_path: str = options["model_path"] or f"models/nds_hybrid_nn_{symbol}_state.npz"
        output_path: str = options["output"]
        no_browser: bool = options["no_browser"]
        analyzed_calls = 0
        skipped_open_pos = 0
        skipped_cooldown = 0

        self.stdout.write(
            self.style.NOTICE(f"📥 دریافت {bars_1m} کندل 1 دقیقه و کندل‌های 30 دقیقه برای {symbol} از متاتریدر...")
        )
        candles_1m, candles_30m = self._fetch_mt5_candles(symbol, bars_1m)
        total_1m = len(candles_1m)
        self.stdout.write(
            self.style.SUCCESS(f"✅ دیتای دریافت‌شده: {total_1m} کندل 1Min و {len(candles_30m)} کندل 30Min.")
        )

        if total_1m <= window + 5:
            raise CommandError(f"تعداد کندل دریافتی ({total_1m}) باید بیشتر از window ({window}) باشد.")

        cfg = NDSConfig(
            scalp_timeframe="1Min",
            require_all_five_confirmations=True,
            min_rr_math=3.0,
        )
        bot = NDSSuperScalpBot(cfg=cfg, sinks=[])
        if os.path.exists(model_path):
            if bot.hybrid_nn.load_state(model_path):
                self.stdout.write(f"🧠 وزن‌های قبلی شبکه عصبی از {model_path} بارگذاری شد.")

        ts_30m = [_ts_to_epoch_sec(c.timestamp) for c in candles_30m]

        trades: list[BacktestTrade] = []
        open_positions: list[tuple[int, BacktestTrade]] = []
        last_signal_bar = -cooldown - 1

        sim_total = total_1m - window
        start_time = time.perf_counter()
        last_render_time = 0.0

        for idx in range(window, total_1m):
            c_now = candles_1m[idx]
            now_ts = _ts_to_epoch_sec(c_now.timestamp)

            still_open: list[tuple[int, BacktestTrade]] = []
            for entry_idx, tr in open_positions:
                if idx <= entry_idx:
                    still_open.append((entry_idx, tr))
                    continue

                is_long = tr.direction == "LONG"
                risk_dist = abs(tr.entry_price - tr.stop_loss)
                if risk_dist <= 0:
                    risk_dist = 1e-6

                hit_sl = (c_now.low <= tr.stop_loss) if is_long else (c_now.high >= tr.stop_loss)
                hit_tp = (c_now.high >= tr.take_profit) if is_long else (c_now.low <= tr.take_profit)

                if hit_sl:
                    tr.status = "SL_HIT"
                    tr.exit_time = now_ts
                    tr.exit_time_str = c_now.timestamp.strftime("%Y-%m-%d %H:%M")
                    tr.exit_price = tr.stop_loss
                    tr.pnl_points = round(
                        (tr.stop_loss - tr.entry_price) if is_long else (tr.entry_price - tr.stop_loss), 6
                    )
                    tr.pnl_r = -1.0
                    tr.duration_bars = idx - entry_idx
                elif hit_tp:
                    tr.status = "TP_HIT"
                    tr.exit_time = now_ts
                    tr.exit_time_str = c_now.timestamp.strftime("%Y-%m-%d %H:%M")
                    tr.exit_price = tr.take_profit
                    tr.pnl_points = round(
                        (tr.take_profit - tr.entry_price) if is_long else (tr.entry_price - tr.take_profit), 6
                    )
                    tr.pnl_r = round(abs(tr.take_profit - tr.entry_price) / risk_dist, 2)
                    tr.duration_bars = idx - entry_idx
                else:
                    still_open.append((entry_idx, tr))

            open_positions = still_open

            processed = idx - window + 1
            is_last = idx == total_1m - 1
            last_render_time = self._print_progress(
                current=processed,
                total=sim_total,
                start_ts=start_time,
                signals_count=len(trades),
                last_render_ts=last_render_time,
                force=is_last,
            )

            if (idx - window) % step != 0:
                continue

            if not allow_overlapping and open_positions:
                skipped_open_pos += 1
                continue

            if (idx - last_signal_bar) < cooldown:
                skipped_cooldown += 1
                continue

            ltf_slice = candles_1m[idx - window + 1 : idx + 1]
            htf_end = bisect_right(ts_30m, now_ts)
            htf_slice = candles_30m[max(0, htf_end - 120) : htf_end] if htf_end > 0 else None

            sigs = bot.analyze_timeframe(
                symbol=symbol,
                timeframe="1Min",
                ltf_candles=ltf_slice,
                htf_candles=htf_slice,
            )
            analyzed_calls += 1
            if sigs:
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
                            chart_annotations=dict(sig.chart_annotations) if isinstance(sig.chart_annotations, dict) else {},
                        )
                        trades.append(trade_obj)
                        open_positions.append((idx, trade_obj))
                        last_signal_bar = idx

        sys.stdout.write("\n")
        elapsed_total = time.perf_counter() - start_time

        if train_nn:
            bot.hybrid_nn.save_state(model_path)
            self.stdout.write(self.style.SUCCESS(f"🧠 وزن‌های آموزش‌دیده شبکه عصبی در {model_path} ذخیره شد."))

        metrics = compute_backtest_metrics(trades)

        self.stdout.write("=" * 64)
        self.stdout.write(
            self.style.SUCCESS(f"📊 نتایج نهایی بکتست NDS Super-Scalp ({symbol}) — زمان اجرا: {elapsed_total:.2f}s")
        )
        self.stdout.write("=" * 64)
        self.stdout.write(f"• کل سیگنال‌های صادرشده:     {metrics['total_signals']}")
        self.stdout.write(f"• معاملات بسته‌شده:         {metrics['closed_trades']} (باز مانده: {metrics['open_trades']})")
        self.stdout.write(f"• تارگت‌شده (TP):           {metrics['wins']}")
        self.stdout.write(f"• استاپ‌شده (SL):           {metrics['losses']}")
        self.stdout.write(f"• وین‌ریت (Win Rate):        {metrics['win_rate_pct']}%")
        self.stdout.write(f"• پرافیت فکتور (PF):        {metrics['profit_factor']}")
        self.stdout.write(f"• برآیند خالص (Net R):      {metrics['net_r']} R")
        self.stdout.write(f"• امید ریاضی (Expectancy):  {metrics['expectancy_r']} R / trade")
        self.stdout.write(f"• میانگین سود / ضرر:        +{metrics['avg_win_r']}R / -{metrics['avg_loss_r']}R")
        self.stdout.write(f"• بیشترین دراودان (Max DD):  {metrics['max_drawdown_pct']}% (${metrics['max_drawdown_usd']})")
        self.stdout.write(f"• حداکثر برد/باخت متوالی:    {metrics['max_consec_wins']} / {metrics['max_consec_losses']}")
        self.stdout.write(f"• تعداد اجرای analyze_tf:    {analyzed_calls}")
        self.stdout.write(f"• ردشده به دلیل پوزیشن باز:  {skipped_open_pos}")
        self.stdout.write(f"• ردشده به دلیل cooldown:     {skipped_cooldown}")
        self.stdout.write("=" * 64)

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