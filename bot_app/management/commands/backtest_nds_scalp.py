"""
Django Management Command: NDS M30 3-Node Backtester with Interactive Lightweight Charts
-------------------------------------------------------------------------------------
Usage:
    python manage.py backtest_nds_scalp --symbol YM_l --bars 80000 --train-nn --model-path models/nds_rf_YM_l_state.joblib --runtime-state models/nds_runtime_YM_l_state.json

Save path:
    bot_app/management/commands/backtest_nds_scalp.py
"""
import json
import math
import os
import sys
import time
import webbrowser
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
    NDSConfig,
    NDSM30Bot,
    NDSSignal,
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
    partial_targets: list[dict[str, Any]] = field(default_factory=list)
    partial_exits: list[dict[str, Any]] = field(default_factory=list)
    remaining_fraction: float = 1.0
    realized_gross_points: float = 0.0
    exit_time: Optional[int] = None
    exit_time_str: str = ""
    exit_price: Optional[float] = None
    status: str = "OPEN"
    pnl_points: float = 0.0
    pnl_r: float = 0.0
    duration_bars: int = 0


def build_setup_explanation_fa(sig: NDSSignal) -> str:
    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    m30 = "هم‌جهت با M30" if sig.confirmations.get("m30_three_node_direction") else "بدون تأیید M30"
    n3_pred = "N3 پیش‌بینی شد" if sig.confirmations.get("m30_n3_predicted") else "در انتظار N3"
    rf = "RF هم‌راستا" if sig.confirmations.get("random_forest_alignment") else "RF غیرهم‌راستا"
    return f"ستاپ {side_fa} | M30 3-Node | {m30} | {n3_pred} | {rf}"


def process_open_trade_bar(trade: BacktestTrade, candle: Candle, bar_index: int, entry_index: int) -> bool:
    if bar_index <= entry_index or trade.status != "OPEN":
        return False

    is_long = trade.direction == "LONG"
    side = 1.0 if is_long else -1.0
    spread = max(float(trade.math_metrics.get("spread_price", 0.0) or 0.0), 0.0)
    risk_distance = max(abs(float(trade.entry_price) - float(trade.stop_loss)) + spread, 1e-12)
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
        last_fill = trade.partial_exits[-1] if trade.partial_exits else None
        trade.pnl_points = round(trade.realized_gross_points - spread, 6)
        trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
        trade.status = "PARTIALS_COMPLETE"
        trade.exit_time = now_ts
        trade.exit_time_str = now_str
        trade.exit_price = float(last_fill["price"]) if last_fill else float(candle.close)
        trade.duration_bars = bar_index - entry_index
        return True

    trade.pnl_points = round(trade.realized_gross_points - spread, 6)
    trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
    return False


def compute_heikin_ashi_series(candles: list[Candle]) -> list[dict[str, Any]]:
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

        ha_list.append({
            "time": t_sec,
            "open": round(ha_open, 6),
            "high": round(ha_high, 6),
            "low": round(ha_low, 6),
            "close": round(ha_close, 6),
        })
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
<title>NDS M30 3-Node Backtest — {symbol}</title>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #060a14; color: #e2e8f0; font-family: Tahoma, Vazirmatn, Segoe UI, sans-serif; padding: 14px; }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: #0b1222; border: 1px solid #1e293b; border-radius: 12px; padding: 12px 16px; margin-bottom: 12px; }}
  .title {{ font-size: 16px; font-weight: bold; color: #38bdf8; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 8px; margin-bottom: 12px; }}
  .stat-card {{ background: #0b1222; border: 1px solid #1e293b; border-radius: 10px; padding: 8px 12px; }}
  .stat-label {{ font-size: 11px; color: #94a3b8; }}
  .stat-val {{ font-size: 15px; font-weight: bold; margin-top: 3px; font-family: monospace; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; background: #0b1222; border: 1px solid #1e293b; border-radius: 12px; padding: 10px 14px; margin-bottom: 12px; }}
  button {{ background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: bold; cursor: pointer; }}
  button.secondary {{ background: #1e293b; color: #cbd5e1; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: bold; font-family: monospace; }}
  .badge-win {{ background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }}
  .badge-loss {{ background: rgba(244,63,94,0.2); color: #fb7185; border: 1px solid #f43f5e; }}
  .badge-open {{ background: rgba(251,191,36,0.2); color: #fbbf24; border: 1px solid #f59e0b; }}
  .detail-box {{ background: #0b1222; border: 1px solid #1e293b; border-radius: 12px; padding: 12px 16px; margin-bottom: 12px; line-height: 1.8; font-size: 12px; }}
  .charts-wrap {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 12px; }}
  @media (max-width: 1024px) {{ .charts-wrap {{ grid-template-columns: 1fr; }} }}
  .chart-panel {{ background: #0b1222; border: 1px solid #1e293b; border-radius: 12px; padding: 10px; }}
  .chart-title {{ font-size: 12px; color: #94a3b8; margin-bottom: 8px; display: flex; justify-content: space-between; }}
  #chart1m, #chart30m {{ width: 100%; height: 470px; }}
  .notes-list {{ margin-top: 6px; padding-right: 16px; color: #cbd5e1; font-family: monospace; font-size: 11px; }}
</style>
</head>
<body>
<div class="header">
  <div class="title">📊 گزارش بکتست NDS M30 3-Node — نماد {symbol}</div>
  <div style="font-size:12px; color:#94a3b8;">مرور مرحله‌به‌مرحله نودهای M30 و تراز ۸۶.۴٪ روی چارت</div>
</div>
<div class="stats-grid" id="metricsGrid"></div>
<div class="controls">
  <button id="btnPrev" class="secondary">◀ سیگنال قبلی</button>
  <button id="btnNext">سیگنال بعدی ▶</button>
  <button id="btnAllMarkers" class="secondary">نمایش همه سیگنال‌ها</button>
  <span id="tradeCounter" style="font-family:monospace; font-size:13px; color:#38bdf8;">سیگنال 0 از 0</span>
  <span id="tradeStatusBadge" class="badge badge-open">-</span>
</div>
<div class="detail-box" id="signalDetailBox">در حال بارگذاری اطلاعات سیگنال...</div>
<div class="charts-wrap">
  <div class="chart-panel">
    <div class="chart-title"><span>🕯️ 30Min Heikin Ashi (Primary)</span><span id="chart30mInfo">30Min</span></div>
    <div id="chart30m"></div>
  </div>
  <div class="chart-panel">
    <div class="chart-title"><span>🕯️ 1Min Heikin Ashi (Reference)</span><span id="chart1mInfo">1Min</span></div>
    <div id="chart1m"></div>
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
    ["خروج TP", metrics.tp_exits ?? 0, "#34d399"],
    ["خروج SL", metrics.sl_exits ?? 0, "#fb7185"],
    ["وین‌ریت", (metrics.win_rate_pct ?? 0) + "%", "#34d399"],
    ["پرافیت فکتور", metrics.profit_factor ?? 0, "#fbbf24"],
    ["برآیند (R)", (metrics.net_r ?? 0) + "R", (metrics.net_r ?? 0) >= 0 ? "#34d399" : "#fb7185"],
    ["امید ریاضی", (metrics.expectancy_r ?? 0) + "R", "#38bdf8"],
    ["Max DD", (metrics.max_drawdown_pct ?? 0) + "%", "#fb7185"],
  ];
  document.getElementById("metricsGrid").innerHTML = items.map(([label, val, color]) => `
    <div class="stat-card"><div class="stat-label">${{label}}</div><div class="stat-val" style="color:${{color}}">${{val}}</div></div>
  `).join("");
}}

function createChartInstance(containerId) {{
  const el = document.getElementById(containerId);
  const chart = LightweightCharts.createChart(el, {{
    layout: {{ background: {{ color: "#0b1222" }}, textColor: "#cbd5e1" }},
    grid: {{ vertLines: {{ color: "#151f36" }}, horzLines: {{ color: "#151f36" }} }},
    crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
    timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: "#1e293b" }},
    rightPriceScale: {{ borderColor: "#1e293b" }},
  }});
  const candleSeries = chart.addCandlestickSeries({{
    upColor: "#10b981", downColor: "#ef4444", borderVisible: false, wickUpColor: "#10b981", wickDownColor: "#ef4444",
  }});
  return {{ chart, candleSeries, el }};
}}

const c30 = createChartInstance("chart30m");
const c1 = createChartInstance("chart1m");
c30.candleSeries.setData(DATA.ha_30m);
c1.candleSeries.setData(DATA.ha_1m);

let activePriceLines1m = [];
let activePriceLines30m = [];

function clearPriceLines() {{
  activePriceLines1m.forEach(l => c1.candleSeries.removePriceLine(l));
  activePriceLines30m.forEach(l => c30.candleSeries.removePriceLine(l));
  activePriceLines1m = [];
  activePriceLines30m = [];
}}

function isoToUnix(value) {{
  if (!value) return null;
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}}

function markerFromAnnotation(a, label, color, position) {{
  const ts = a && (a.pivot_timestamp || a.confirmed_timestamp || a.timestamp);
  if (!ts) return null;
  const time = isoToUnix(ts);
  if (time === null) return null;
  return {{ time, position: position || "aboveBar", color: color || "#38bdf8", shape: "circle", text: label }};
}}

function floorTo30Min(ts) {{ return Math.floor(ts / 1800) * 1800; }}

function buildM30Markers(t) {{
  const isLong = t.direction === "LONG";
  const m30 = ((t.chart_annotations || {{}}).m30_trend || {{}}).nodes || {{}};
  const markers = [{{
    time: floorTo30Min(t.entry_time), position: isLong ? "belowBar" : "aboveBar",
    color: isLong ? "#38bdf8" : "#f59e0b", shape: isLong ? "arrowUp" : "arrowDown",
    text: `#${{t.trade_id}} ${{t.direction}} @ ${{t.entry_price.toFixed(5)}}`,
  }}];
  for (const [key, node] of Object.entries(m30)) {{
    const m = markerFromAnnotation(node, key, "#f59e0b", node.kind === "HIGH" ? "aboveBar" : "belowBar");
    if (m) {{ m.time = floorTo30Min(m.time); markers.push(m); }}
  }}
  if (t.exit_time && ["TP_HIT", "SL_HIT", "PARTIALS_COMPLETE"].includes(t.status)) {{
    const netPositive = Number(t.pnl_r) >= 0;
    markers.push({{
      time: floorTo30Min(t.exit_time), position: netPositive ? "aboveBar" : "belowBar",
      color: netPositive ? "#10b981" : "#f43f5e", shape: "circle",
      text: `${{t.status}} (${{t.pnl_r >= 0 ? "+" : ""}}${{t.pnl_r}}R)`,
    }});
  }}
  return markers.sort((x, y) => x.time - y.time);
}}

function addTradePriceLines(series, store, t) {{
  store.push(series.createPriceLine({{ price: t.entry_price, color: "#38bdf8", lineWidth: 2, lineStyle: LightweightCharts.LineStyle.Solid, axisLabelVisible: true, title: "ENTRY" }}));
  store.push(series.createPriceLine({{ price: t.stop_loss, color: "#f43f5e", lineWidth: 2, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "SL" }}));
  store.push(series.createPriceLine({{ price: t.take_profit, color: "#10b981", lineWidth: 2, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "TP" }}));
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
  const netPositive = Number(t.pnl_r) >= 0;
  badge.className = t.status === "OPEN" ? "badge badge-open" : (netPositive ? "badge badge-win" : "badge badge-loss");
  badge.innerText = t.status === "OPEN" ? "⏳ باز" : `${{t.status}} | ${{t.pnl_r >= 0 ? "+" : ""}}${{t.pnl_r}}R`;
  const notesHtml = (t.notes || []).map(n => `<li>${{n}}</li>`).join("");
  box.innerHTML = `
    <div style="display:flex; flex-wrap:wrap; gap:14px; font-family:monospace;">
      <span><b>جهت:</b> ${{t.direction}}</span>
      <span><b>ورود:</b> ${{t.entry_price.toFixed(5)}}</span>
      <span><b>SL:</b> ${{t.stop_loss.toFixed(5)}}</span>
      <span><b>TP:</b> ${{t.take_profit.toFixed(5)}}</span>
      <span><b>R:R:</b> 1:${{t.risk_reward.toFixed(2)}}</span>
    </div>
    <div style="color:#38bdf8; margin-top:4px;">📌 ${{t.setup_explanation_fa}}</div>
    <ul class="notes-list">${{notesHtml}}</ul>
  `;
  clearPriceLines();
  addTradePriceLines(c30.candleSeries, activePriceLines30m, t);
  addTradePriceLines(c1.candleSeries, activePriceLines1m, t);
  const m30Trend = (t.chart_annotations || {{}}).m30_trend || {{}};
  if (m30Trend.projected_864_z_to_terminal) {{
    activePriceLines30m.push(c30.candleSeries.createPriceLine({{
      price: Number(m30Trend.projected_864_z_to_terminal), color: "#eab308", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "M30 86.4%"
    }}));
  }}
  c30.candleSeries.setMarkers(buildM30Markers(t));
  const endTs = t.exit_time || (t.entry_time + 1800);
  c30.chart.timeScale().setVisibleRange({{ from: floorTo30Min(t.entry_time) - 24 * 1800, to: floorTo30Min(endTs) + 12 * 1800 }});
  c1.chart.timeScale().setVisibleRange({{ from: t.entry_time - 45 * 60, to: endTs + 30 * 60 }});
}}

document.getElementById("btnNext").addEventListener("click", () => renderTrade(currentIndex + 1));
document.getElementById("btnPrev").addEventListener("click", () => renderTrade(currentIndex - 1));
document.getElementById("btnAllMarkers").addEventListener("click", () => {{
  clearPriceLines();
  const allMarkers = [];
  trades.forEach(t => allMarkers.push(...buildM30Markers(t)));
  allMarkers.sort((a, b) => a.time - b.time);
  c30.candleSeries.setMarkers(allMarkers);
  c30.chart.timeScale().fitContent();
  c1.chart.timeScale().fitContent();
}});
renderMetrics();
if (trades.length > 0) renderTrade(0);
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


class Command(BaseCommand):
    help = "اجرای بکتست NDS M30 3-Node روی دیتای متاتریدر همراه با آموزش مدل RF و چارت تعاملی"

    def add_arguments(self, parser):
        parser.add_argument("--symbol", type=str, default="XAUUSD")
        parser.add_argument("--bars", type=int, default=5000)
        parser.add_argument("--step", type=int, default=1)
        parser.add_argument("--cooldown", type=int, default=3)
        parser.add_argument("--allow-overlapping", action="store_true")
        parser.add_argument("--train-nn", action="store_true")
        parser.add_argument("--model-path", type=str, default=None)
        parser.add_argument("--runtime-state", type=str, default=None)
        parser.add_argument("--output", type=str, default="backtest_reports/nds_m30_report.html")
        parser.add_argument("--no-browser", action="store_true")

    def _fetch_mt5_candles(self, symbol: str, bars_1m: int) -> tuple[list[Candle], list[Candle]]:
        if mt5 is None:
            raise CommandError("کتابخانه MetaTrader5 نصب نیست.")
        if not mt5.initialize():
            raise CommandError(f"اتصال به متاتریدر برقرار نشد: {mt5.last_error()}")
        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                raise CommandError(f"نماد {symbol} در متاتریدر یافت نشد.")
            if not info.visible:
                mt5.symbol_select(symbol, True)
            rates_1m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 1, bars_1m)
            if rates_1m is None or len(rates_1m) == 0:
                raise CommandError(f"دیتای 1 دقیقه‌ای برای {symbol} دریافت نشد.")
            bars_30m = max(2, int(math.ceil(bars_1m / 30.0)) + 2)
            rates_30m = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M30, 1, bars_30m)
            if rates_30m is None or len(rates_30m) == 0:
                raise CommandError(f"دیتای 30 دقیقه‌ای برای {symbol} دریافت نشد.")
        finally:
            mt5.shutdown()

        def to_candle_list(rates) -> list[Candle]:
            df = pd.DataFrame(rates).sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
            vol_col = "tick_volume" if "tick_volume" in df.columns else ("real_volume" if "real_volume" in df.columns else None)
            vols = df[vol_col].astype(float).tolist() if vol_col else [1.0] * len(df)
            times = [datetime.fromtimestamp(int(ts), tz=timezone.utc) for ts in df["time"].astype(int).tolist()]
            opens = df["open"].astype(float).tolist()
            highs = df["high"].astype(float).tolist()
            lows = df["low"].astype(float).tolist()
            closes = df["close"].astype(float).tolist()
            return [Candle(times[i], opens[i], highs[i], lows[i], closes[i], vols[i]) for i in range(len(df))]

        return to_candle_list(rates_1m), to_candle_list(rates_30m)

    def _print_progress(self, current: int, total: int, start_ts: float, signals_count: int, last_render_ts: float = 0.0, force: bool = False) -> float:
        now = time.perf_counter()
        if not force and (now - last_render_ts) < 0.15 and current < total:
            return last_render_ts
        pct = (current / total * 100.0) if total > 0 else 100.0
        elapsed = max(now - start_ts, 1e-6)
        speed = current / elapsed
        eta = (total - current) / speed if speed > 0 else 0.0
        line = f"Backtest  {pct:6.2f}%  ({current}/{total})  Signals: {signals_count}  {speed:,.0f} bar/s  ETA: {eta:4.1f}s"
        sys.stdout.write(f"\x1b[2K\r{line}")
        sys.stdout.flush()
        return now

    def handle(self, *args, **options):
        symbol: str = options["symbol"]
        bars_1m: int = options["bars"]
        if int(options["step"]) != 1:
            raise CommandError("برای همسانی اجرای زنده و بک‌تست، --step فقط باید 1 باشد.")
        cooldown: int = max(options["cooldown"], 1)
        allow_overlapping: bool = options["allow_overlapping"]
        train_nn: bool = options["train_nn"]
        model_path: str = options["model_path"] or f"backtest_states/nds_rf_{symbol}_state"
        runtime_state_path: str = options["runtime_state"] or f"backtest_states/nds_runtime_{symbol}_state.json"
        output_path: str = options["output"]
        no_browser: bool = options["no_browser"]

        candles_1m, candles_30m = self._fetch_mt5_candles(symbol, bars_1m)
        total_30m = len(candles_30m)
        if total_30m < 1:
            raise CommandError("هیچ کندل 30 دقیقه‌ای بسته‌شده‌ای دریافت نشد.")

        bot = NDSM30Bot(cfg=NDSConfig(trend_timeframe="30Min"), sinks=[])
        if os.path.exists(model_path) or os.path.exists(f"{model_path}.joblib"):
            bot.rf_model.load_state(model_path)

        trades: list[BacktestTrade] = []
        open_positions: list[tuple[int, BacktestTrade]] = []
        last_signal_bar = -cooldown - 1
        start_time = time.perf_counter()
        last_render_time = 0.0

        for idx in range(total_30m):
            c_now = candles_30m[idx]
            now_ts = int(c_now.timestamp.timestamp())
            open_positions = [(e_idx, tr) for e_idx, tr in open_positions if not process_open_trade_bar(tr, c_now, idx, e_idx)]

            processed = idx + 1
            last_render_time = self._print_progress(processed, total_30m, start_time, len(trades), last_render_time, idx == total_30m - 1)

            evaluate_now = processed >= 4
            bot.last_rejections.clear()
            sigs = bot.update_closed_candle(symbol=symbol, timeframe="30Min", candle=c_now, evaluate=evaluate_now)

            execution_allowed = (allow_overlapping or not open_positions) and (idx - last_signal_bar) >= cooldown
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
                            hook_type="M30_3NODE",
                            cycle_polarity=sig.cycle_polarity.value if sig.cycle_polarity else "UNKNOWN",
                            confirmations=dict(sig.confirmations),
                            math_metrics=dict(sig.math_metrics),
                            notes=list(sig.notes),
                            setup_explanation_fa=build_setup_explanation_fa(sig),
                            chart_annotations=dict(sig.chart_annotations),
                        )
                        trades.append(trade_obj)
                        open_positions.append((idx, trade_obj))
                        last_signal_bar = idx

        sys.stdout.write("\n")
        if train_nn and len(candles_30m) >= bot.rf_model.min_training_samples:
            closes = np.array([c.close for c in candles_30m], dtype=float)
            bot.rf_model.train_step(np.arange(len(closes), dtype=float), closes, candles=candles_30m)
            bot.rf_model.save_state(model_path)
            self.stdout.write(self.style.SUCCESS(f"🧠 مدل RF آموزش دید و در {model_path} ذخیره شد."))

        bot.save_runtime_state(runtime_state_path)
        metrics = compute_backtest_metrics(trades)
        generate_interactive_html_report(
            output_path=output_path,
            symbol=symbol,
            ha_1m=compute_heikin_ashi_series(candles_1m),
            ha_30m=compute_heikin_ashi_series(candles_30m),
            trades=trades,
            metrics=metrics,
        )
        abs_report = os.path.abspath(output_path)
        self.stdout.write(self.style.SUCCESS(f"✅ گزارش بکتست آماده شد: {abs_report} | Signals={metrics['total_signals']} | NetR={metrics['net_r']}"))
        if not no_browser:
            webbrowser.open(f"file://{abs_report}")