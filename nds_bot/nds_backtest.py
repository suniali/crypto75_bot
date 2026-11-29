from __future__ import annotations

import json
import os
import tempfile
import webbrowser
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nds_core import (
    NDSAnalyzer,
    NDSSignal,
    fetch_mt5_rates,
    send_telegram_signal,
)

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


@dataclass
class BacktestTrade:
    trade_id: int
    symbol: str
    htf: str
    ltf: str
    direction: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    exit_price: float
    outcome: str
    pnl_points: float
    r_multiple: float
    hurst: float
    fractal_dimension: float
    symmetry_deviation: float
    kalman_leg_length: float
    rf_corrected_leg_length: float
    displacement_atr_ratio: float
    hook_type: str
    cycle_phase: str
    flag_transition: str
    low_volume_spike_at_f: bool
    lml_tail_risk: float
    nsi_score: float
    tp1_source: str
    nodes: Dict[str, tuple]


def simulate_trade_outcome(df_ltf: pd.DataFrame, signal: NDSSignal, trade_id: int) -> BacktestTrade:
    """شبیه‌سازی مسیر معامله پس از نقطه ورود برای محاسبه سود/زیان واقعی، R-Multiple و وضعیت خروج."""
    entry_idx = df_ltf.index.get_indexer([signal.timestamp], method="nearest")[0]
    future_df = df_ltf.iloc[entry_idx + 1 :]

    risk_dist = abs(signal.entry_price - signal.stop_loss)
    if risk_dist <= 1e-12:
        risk_dist = 1e-6

    exit_time = signal.timestamp
    exit_price = signal.entry_price
    outcome = "OPEN_END"

    for ts, row in future_df.iterrows():
        high = float(row["high"])
        low = float(row["low"])

        if signal.direction == "BUY":
            if low <= signal.stop_loss:
                exit_time = ts
                exit_price = signal.stop_loss
                outcome = "SL_LOSS"
                break
            if high >= signal.take_profit_2:
                exit_time = ts
                exit_price = signal.take_profit_2
                outcome = "TP2_WIN"
                break
            if high >= signal.take_profit_1:
                exit_time = ts
                exit_price = signal.take_profit_1
                outcome = "TP1_WIN"
                break
        else:
            if high >= signal.stop_loss:
                exit_time = ts
                exit_price = signal.stop_loss
                outcome = "SL_LOSS"
                break
            if low <= signal.take_profit_2:
                exit_time = ts
                exit_price = signal.take_profit_2
                outcome = "TP2_WIN"
                break
            if low <= signal.take_profit_1:
                exit_time = ts
                exit_price = signal.take_profit_1
                outcome = "TP1_WIN"
                break

    if outcome == "OPEN_END" and len(future_df) > 0:
        exit_time = future_df.index[-1]
        exit_price = float(future_df["close"].iloc[-1])

    pnl_points = (exit_price - signal.entry_price) if signal.direction == "BUY" else (signal.entry_price - exit_price)
    r_multiple = pnl_points / risk_dist

    return BacktestTrade(
        trade_id=trade_id,
        symbol=signal.symbol,
        htf=signal.htf,
        ltf=signal.ltf,
        direction=signal.direction,
        entry_time=signal.timestamp,
        exit_time=exit_time,
        entry_price=signal.entry_price,
        stop_loss=signal.stop_loss,
        take_profit_1=signal.take_profit_1,
        take_profit_2=signal.take_profit_2,
        exit_price=round(float(exit_price), 5),
        outcome=outcome,
        pnl_points=round(float(pnl_points), 5),
        r_multiple=round(float(r_multiple), 2),
        hurst=signal.hurst,
        fractal_dimension=signal.fractal_dimension,
        symmetry_deviation=signal.symmetry_deviation,
        kalman_leg_length=signal.kalman_leg_length,
        rf_corrected_leg_length=signal.rf_corrected_leg_length,
        displacement_atr_ratio=signal.displacement_atr_ratio,
        hook_type=signal.hook_type,
        cycle_phase=signal.cycle_phase,
        flag_transition=signal.flag_transition,
        low_volume_spike_at_f=signal.low_volume_spike_at_f,
        lml_tail_risk=signal.lml_tail_risk,
        nsi_score=signal.nsi_score,
        tp1_source=signal.tp1_source,
        nodes=signal.nodes,
    )


def compute_backtest_metrics(trades: List[BacktestTrade]) -> Dict[str, float]:
    """محاسبه شاخص‌های حرفه‌ای بک‌تست شامل Win Rate، Profit Factor، Expectancy و Max Drawdown."""
    if not trades:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "net_pnl_points": 0.0,
            "net_r": 0.0,
            "max_drawdown_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
        }

    closed = [t for t in trades if t.outcome != "OPEN_END"]
    eval_list = closed if closed else trades

    wins = [t for t in eval_list if t.pnl_points > 0]
    losses = [t for t in eval_list if t.pnl_points < 0]

    gross_profit = sum(t.pnl_points for t in wins)
    gross_loss = abs(sum(t.pnl_points for t in losses))

    win_rate = (len(wins) / len(eval_list)) * 100.0 if eval_list else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-12 else (float("inf") if gross_profit > 0 else 0.0)

    r_values = np.array([t.r_multiple for t in eval_list], dtype=float)
    expectancy_r = float(np.mean(r_values)) if len(r_values) > 0 else 0.0
    net_r = float(np.sum(r_values)) if len(r_values) > 0 else 0.0
    net_pnl_points = float(sum(t.pnl_points for t in eval_list))

    equity_curve = np.cumsum(r_values)
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = running_peak - equity_curve
    max_dd_r = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    avg_win_r = float(np.mean([t.r_multiple for t in wins])) if wins else 0.0
    avg_loss_r = float(np.mean([t.r_multiple for t in losses])) if losses else 0.0

    return {
        "total_trades": len(eval_list),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else 999.0,
        "expectancy_r": round(expectancy_r, 2),
        "net_pnl_points": round(net_pnl_points, 5),
        "net_r": round(net_r, 2),
        "max_drawdown_r": round(max_dd_r, 2),
        "avg_win_r": round(avg_win_r, 2),
        "avg_loss_r": round(avg_loss_r, 2),
    }


def print_backtest_report(trades: List[BacktestTrade], metrics: Dict[str, float]) -> None:
    """چاپ تمام تریدهای انجام‌شده همراه با Win Rate و شاخص‌های حرفه‌ای بک‌تست."""
    print("" + "=" * 115)
    print("لیست تمام تریدهای انجام‌شده در بک‌تست NDS:")
    print("=" * 115)
    for t in trades:
        print(
            f"#{t.trade_id:02d} | {t.symbol} | {t.htf}->{t.ltf} | {t.direction:4s} | "
            f"{t.hook_type} | {t.flag_transition} | {t.cycle_phase} | LowVol@F={t.low_volume_spike_at_f} | "
            f"Entry: {t.entry_price} @ {t.entry_time} | Exit: {t.exit_price} @ {t.exit_time} | "
            f"SL: {t.stop_loss} | TP1({t.tp1_source}): {t.take_profit_1} | TP2: {t.take_profit_2} | "
            f"Status: {t.outcome} | PnL: {t.pnl_points:+.5f} | R: {t.r_multiple:+.2f}R | "
            f"H={t.hurst} | D={t.fractal_dimension} | NSI={t.nsi_score} | LML={t.lml_tail_risk} | "
            f"KalmanL={t.kalman_leg_length} | RF_L={t.rf_corrected_leg_length}"
        )

    print("" + "-" * 115)
    print("شاخص‌های حرفه‌ای بک‌تست:")
    print("-" * 115)
    print(f"• تعداد کل تریدها (بسته‌شده/ارزیابی‌شده): {metrics['total_trades']}")
    print(f"• تعداد تریدهای برنده / بازنده: {metrics['wins']} برد / {metrics['losses']} باخت")
    print(f"• Win Rate: {metrics['win_rate_pct']}%")
    print(f"• Profit Factor: {metrics['profit_factor']}")
    print(f"• Expectancy (میانگین سود انتظاری به ازای هر ترید): {metrics['expectancy_r']:+.2f}R")
    print(f"• خالص سود/زیان (بر حسب R): {metrics['net_r']:+.2f}R")
    print(f"• خالص سود/زیان (بر حسب نقاط قیمت): {metrics['net_pnl_points']:+.5f}")
    print(f"• میانگین برد / میانگین باخت: {metrics['avg_win_r']:+.2f}R / {metrics['avg_loss_r']:+.2f}R")
    print(f"• حداکثر افت سرمایه (Max Drawdown): {metrics['max_drawdown_r']:.2f}R")
    print("-" * 115 + "")


def to_heikin_ashi_records(df: pd.DataFrame) -> List[dict]:
    """تبدیل دیتای OHLC به کندل‌های Heikin Ashi سازگار با Lightweight Charts."""
    if df is None or len(df) == 0:
        return []

    ha_records: List[dict] = []
    prev_open = (float(df["open"].iloc[0]) + float(df["close"].iloc[0])) / 2.0
    prev_close = (
        float(df["open"].iloc[0])
        + float(df["high"].iloc[0])
        + float(df["low"].iloc[0])
        + float(df["close"].iloc[0])
    ) / 4.0

    for i, (ts, row) in enumerate(df.iterrows()):
        o_raw = float(row["open"])
        h_raw = float(row["high"])
        l_raw = float(row["low"])
        c_raw = float(row["close"])

        ha_close = (o_raw + h_raw + l_raw + c_raw) / 4.0
        ha_open = prev_open if i == 0 else (prev_open + prev_close) / 2.0
        ha_high = max(h_raw, ha_open, ha_close)
        ha_low = min(l_raw, ha_open, ha_close)

        unix_ts = int(pd.Timestamp(ts).timestamp())
        ha_records.append(
            {
                "time": unix_ts,
                "open": round(ha_open, 5),
                "high": round(ha_high, 5),
                "low": round(ha_low, 5),
                "close": round(ha_close, 5),
            }
        )
        prev_open = ha_open
        prev_close = ha_close

    return ha_records


def render_unified_tradingview_dashboard(
    symbol: str,
    timeframe_dfs: Dict[str, pd.DataFrame],
    trades: List[BacktestTrade],
    metrics: Dict[str, float],
    default_htf: str = "M30",
    default_ltf: str = "M1",
    open_in_browser: bool = True,
    output_dir: Optional[str] = None,
) -> str:
    """نمایش تمام سیگنال‌ها روی یک چارت یکپارچه شبیه TradingView با Lightweight Charts."""
    available_tfs = [tf for tf, d in timeframe_dfs.items() if d is not None and len(d) > 0]
    if not available_tfs:
        raise ValueError("هیچ دیتای تایم‌فریمی برای نمایش چارت وجود ندارد.")

    init_htf = default_htf if default_htf in available_tfs else available_tfs[0]
    init_ltf = default_ltf if default_ltf in available_tfs else available_tfs[-1]

    ha_by_tf: Dict[str, List[dict]] = {tf: to_heikin_ashi_records(timeframe_dfs[tf]) for tf in available_tfs}

    trades_payload = []
    for t in trades:
        node_times: Dict[str, int] = {}
        ref_df = (
            timeframe_dfs[t.ltf]
            if (t.ltf in timeframe_dfs and len(timeframe_dfs[t.ltf]) > 0)
            else timeframe_dfs[init_ltf]
        )
        for n_key, (g_idx, _) in t.nodes.items():
            if 0 <= g_idx < len(ref_df):
                node_times[n_key] = int(pd.Timestamp(ref_df.index[g_idx]).timestamp())

        trades_payload.append(
            {
                "trade_id": t.trade_id,
                "symbol": t.symbol,
                "htf": t.htf,
                "ltf": t.ltf,
                "direction": t.direction,
                "entry_time": int(pd.Timestamp(t.entry_time).timestamp()),
                "exit_time": int(pd.Timestamp(t.exit_time).timestamp()),
                "entry_time_str": str(t.entry_time),
                "exit_time_str": str(t.exit_time),
                "entry_price": t.entry_price,
                "stop_loss": t.stop_loss,
                "take_profit_1": t.take_profit_1,
                "take_profit_2": t.take_profit_2,
                "exit_price": t.exit_price,
                "outcome": t.outcome,
                "pnl_points": t.pnl_points,
                "r_multiple": t.r_multiple,
                "hurst": t.hurst,
                "fractal_dimension": t.fractal_dimension,
                "symmetry_deviation": t.symmetry_deviation,
                "kalman_leg_length": t.kalman_leg_length,
                "rf_corrected_leg_length": t.rf_corrected_leg_length,
                "hook_type": t.hook_type,
                "cycle_phase": t.cycle_phase,
                "flag_transition": t.flag_transition,
                "low_volume_spike_at_f": t.low_volume_spike_at_f,
                "lml_tail_risk": t.lml_tail_risk,
                "nsi_score": t.nsi_score,
                "tp1_source": t.tp1_source,
                "node_times": node_times,
            }
        )

    target_dir = output_dir or tempfile.gettempdir()
    os.makedirs(target_dir, exist_ok=True)
    html_path = os.path.join(target_dir, f"nds_tradingview_dashboard_{symbol}.html")

    html_content = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <title>NDS TradingView Dashboard - {symbol}</title>
  <script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 14px;
      background-color: #0b1120;
      color: #e2e8f0;
      font-family: Tahoma, Arial, sans-serif;
    }}
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 10px;
      padding: 12px 16px;
      margin-bottom: 12px;
    }}
    .group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    label {{
      font-size: 12px;
      color: #94a3b8;
    }}
    select, button {{
      background: #1e293b;
      color: #f8fafc;
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 6px 12px;
      font-size: 12px;
      cursor: pointer;
    }}
    button:hover, select:hover {{
      background: #334155;
    }}
    .stats-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
    }}
    .stat-card {{
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 12px;
    }}
    .stat-card span {{
      color: #38bdf8;
      font-weight: bold;
    }}
    .signal-info {{
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 10px;
      padding: 10px 16px;
      margin-bottom: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 12px;
      align-items: center;
    }}
    .tag {{
      background: #1e293b;
      padding: 4px 10px;
      border-radius: 6px;
      border: 1px solid #334155;
    }}
    #chart {{
      width: 100%;
      height: 590px;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid #1f2937;
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="group">
      <strong>نماد: {symbol}</strong>
      <button id="btnPrev" type="button">◀ سیگنال قبلی</button>
      <button id="btnNext" type="button">سیگنال بعدی ▶</button>
      <select id="signalSelect"></select>
    </div>

    <div class="group">
      <label for="htfSelect">تایم‌فریم تحلیل (HTF):</label>
      <select id="htfSelect"></select>

      <label for="ltfSelect">تایم‌فریم ورود (LTF):</label>
      <select id="ltfSelect"></select>
    </div>
  </div>

  <div class="stats-bar">
    <div class="stat-card">تریدها: <span>{metrics.get('total_trades', 0)}</span></div>
    <div class="stat-card">Win Rate: <span>{metrics.get('win_rate_pct', 0)}%</span></div>
    <div class="stat-card">Profit Factor: <span>{metrics.get('profit_factor', 0)}</span></div>
    <div class="stat-card">Expectancy: <span>{metrics.get('expectancy_r', 0)}R</span></div>
    <div class="stat-card">Net R: <span>{metrics.get('net_r', 0)}R</span></div>
    <div class="stat-card">Max DD: <span>{metrics.get('max_drawdown_r', 0)}R</span></div>
  </div>

  <div class="signal-info" id="signalInfo"></div>
  <div id="chart"></div>

  <script>
    const AVAILABLE_TFS = {json.dumps(available_tfs)};
    const HA_BY_TF = {json.dumps(ha_by_tf)};
    const TRADES = {json.dumps(trades_payload)};
    const INIT_HTF = {json.dumps(init_htf)};
    const INIT_LTF = {json.dumps(init_ltf)};

    let currentTradeIdx = 0;
    let activeHtf = INIT_HTF;
    let activeLtf = INIT_LTF;
    let priceLines = [];

    const container = document.getElementById('chart');
    const chart = LightweightCharts.createChart(container, {{
      layout: {{
        background: {{ color: '#0b1120' }},
        textColor: '#cbd5e1',
      }},
      grid: {{
        vertLines: {{ color: '#1e293b' }},
        horzLines: {{ color: '#1e293b' }},
      }},
      crosshair: {{
        mode: LightweightCharts.CrosshairMode.Normal,
      }},
      timeScale: {{
        timeVisible: true,
        secondsVisible: false,
      }},
    }});

    const haSeries = chart.addCandlestickSeries({{
      upColor: '#16a34a',
      downColor: '#dc2626',
      borderVisible: false,
      wickUpColor: '#16a34a',
      wickDownColor: '#dc2626',
    }});

    const signalSelect = document.getElementById('signalSelect');
    const htfSelect = document.getElementById('htfSelect');
    const ltfSelect = document.getElementById('ltfSelect');
    const signalInfo = document.getElementById('signalInfo');

    function populateSelectors() {{
      signalSelect.innerHTML = '';
      if (TRADES.length === 0) {{
        const opt = document.createElement('option');
        opt.value = '-1';
        opt.textContent = 'سیگنالی ثبت نشده است';
        signalSelect.appendChild(opt);
      }} else {{
        TRADES.forEach((tr, idx) => {{
          const opt = document.createElement('option');
          opt.value = String(idx);
          opt.textContent = `#${{tr.trade_id}} | ${{tr.direction}} | ${{tr.hook_type}} | ${{tr.entry_time_str}} (${{tr.r_multiple >= 0 ? '+' : ''}}${{tr.r_multiple}}R)`;
          signalSelect.appendChild(opt);
        }});
      }}

      htfSelect.innerHTML = '';
      ltfSelect.innerHTML = '';
      AVAILABLE_TFS.forEach(tf => {{
        const o1 = document.createElement('option');
        o1.value = tf;
        o1.textContent = tf;
        if (tf === activeHtf) o1.selected = true;
        htfSelect.appendChild(o1);

        const o2 = document.createElement('option');
        o2.value = tf;
        o2.textContent = tf;
        if (tf === activeLtf) o2.selected = true;
        ltfSelect.appendChild(o2);
      }});
    }}

    function clearPriceLines() {{
      priceLines.forEach(line => haSeries.removePriceLine(line));
      priceLines = [];
    }}

    function findNearestBarTime(seriesData, targetUnix) {{
      if (!seriesData || seriesData.length === 0) return null;
      let best = seriesData[0].time;
      let minDiff = Math.abs(seriesData[0].time - targetUnix);
      for (let i = 1; i < seriesData.length; i++) {{
        const diff = Math.abs(seriesData[i].time - targetUnix);
        if (diff < minDiff) {{
          minDiff = diff;
          best = seriesData[i].time;
        }}
      }}
      return best;
    }}

    function renderView(focusSignal = true) {{
      const seriesData = HA_BY_TF[activeLtf] || [];
      haSeries.setData(seriesData);
      clearPriceLines();

      if (TRADES.length === 0 || currentTradeIdx < 0 || currentTradeIdx >= TRADES.length) {{
        haSeries.setMarkers([]);
        signalInfo.innerHTML = `<span class="tag">تایم‌فریم تحلیل (HTF): <strong>${{activeHtf}}</strong></span>
                                <span class="tag">تایم‌فریم ورود (LTF): <strong>${{activeLtf}}</strong></span>
                                <span class="tag">هیچ تریدی برای نمایش وجود ندارد</span>`;
        chart.timeScale().fitContent();
        return;
      }}

      const tr = TRADES[currentTradeIdx];
      signalSelect.value = String(currentTradeIdx);

      const markers = [];
      const isSell = tr.direction === 'SELL';

      if (tr.node_times) {{
        Object.entries(tr.node_times).forEach(([label, unixT]) => {{
          const mappedTime = findNearestBarTime(seriesData, unixT);
          if (mappedTime !== null) {{
            const colorMap = {{ 'F': '#f59e0b', 'Z': '#a855f7' }};
            markers.push({{
              time: mappedTime,
              position: isSell ? 'aboveBar' : 'belowBar',
              color: colorMap[label] || '#38bdf8',
              shape: isSell ? 'arrowDown' : 'arrowUp',
              text: `Node ${{label}}`,
            }});
          }}
        }});
      }}

      const mappedEntry = findNearestBarTime(seriesData, tr.entry_time);
      if (mappedEntry !== null) {{
        markers.push({{
          time: mappedEntry,
          position: isSell ? 'aboveBar' : 'belowBar',
          color: '#3b82f6',
          shape: 'circle',
          text: `ENTRY (${{tr.direction}})`,
        }});
      }}

      if (tr.outcome !== 'OPEN_END') {{
        const mappedExit = findNearestBarTime(seriesData, tr.exit_time);
        if (mappedExit !== null) {{
          markers.push({{
            time: mappedExit,
            position: isSell ? 'belowBar' : 'aboveBar',
            color: tr.pnl_points > 0 ? '#22c55e' : '#ef4444',
            shape: 'square',
            text: `${{tr.outcome}} (${{tr.r_multiple >= 0 ? '+' : ''}}${{tr.r_multiple}}R)`,
          }});
        }}
      }}

      markers.sort((a, b) => a.time - b.time);
      haSeries.setMarkers(markers);

      priceLines.push(haSeries.createPriceLine({{
        price: tr.entry_price,
        color: '#3b82f6',
        lineWidth: 2,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        axisLabelVisible: true,
        title: 'Entry',
      }}));

      priceLines.push(haSeries.createPriceLine({{
        price: tr.stop_loss,
        color: '#ef4444',
        lineWidth: 2,
        lineStyle: LightweightCharts.LineStyle.Dotted,
        axisLabelVisible: true,
        title: 'SL',
      }}));

      priceLines.push(haSeries.createPriceLine({{
        price: tr.take_profit_1,
        color: '#22c55e',
        lineWidth: 2,
        lineStyle: LightweightCharts.LineStyle.LargeDashed,
        axisLabelVisible: true,
        title: `TP1 (${{tr.tp1_source}})`,
      }}));

      priceLines.push(haSeries.createPriceLine({{
        price: tr.take_profit_2,
        color: '#10b981',
        lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Solid,
        axisLabelVisible: true,
        title: 'TP2',
      }}));

      signalInfo.innerHTML = `
        <span class="tag">سیگنال: <strong>#${{tr.trade_id}} از ${{TRADES.length}}</strong></span>
        <span class="tag">HTF: <strong>${{activeHtf}}</strong> | LTF: <strong>${{activeLtf}}</strong></span>
        <span class="tag">جهت: <strong>${{tr.direction}}</strong> | Hook: <strong>${{tr.hook_type}}</strong></span>
        <span class="tag">ساختار: <strong>${{tr.flag_transition}}</strong> | فاز: <strong>${{tr.cycle_phase}}</strong></span>
        <span class="tag">ورود: <strong>${{tr.entry_price}}</strong> | SL: <strong>${{tr.stop_loss}}</strong></span>
        <span class="tag">TP1 (${{tr.tp1_source}}): <strong>${{tr.take_profit_1}}</strong> | TP2: <strong>${{tr.take_profit_2}}</strong></span>
        <span class="tag">نتیجه: <strong>${{tr.outcome}} (${{tr.r_multiple >= 0 ? '+' : ''}}${{tr.r_multiple}}R)</strong></span>
        <span class="tag">H: <strong>${{tr.hurst}}</strong> | D: <strong>${{tr.fractal_dimension}}</strong> | NSI: <strong>${{tr.nsi_score}}</strong> | LML: <strong>${{tr.lml_tail_risk}}</strong></span>
        <span class="tag">KalmanL: <strong>${{tr.kalman_leg_length}}</strong> | RF_L: <strong>${{tr.rf_corrected_leg_length}}</strong> | LowVol@F: <strong>${{tr.low_volume_spike_at_f}}</strong></span>
      `;

      if (focusSignal && mappedEntry !== null && seriesData.length > 0) {{
        const idxInSeries = seriesData.findIndex(bar => bar.time === mappedEntry);
        if (idxInSeries >= 0) {{
          const fromIdx = Math.max(0, idxInSeries - 55);
          const toIdx = Math.min(seriesData.length - 1, idxInSeries + 35);
          chart.timeScale().setVisibleRange({{
            from: seriesData[fromIdx].time,
            to: seriesData[toIdx].time,
          }});
          return;
        }}
      }}
      chart.timeScale().fitContent();
    }}

    document.getElementById('btnPrev').addEventListener('click', () => {{
      if (TRADES.length === 0) return;
      currentTradeIdx = (currentTradeIdx - 1 + TRADES.length) % TRADES.length;
      renderView(true);
    }});

    document.getElementById('btnNext').addEventListener('click', () => {{
      if (TRADES.length === 0) return;
      currentTradeIdx = (currentTradeIdx + 1) % TRADES.length;
      renderView(true);
    }});

    signalSelect.addEventListener('change', (e) => {{
      const val = parseInt(e.target.value, 10);
      if (!Number.isNaN(val) && val >= 0) {{
        currentTradeIdx = val;
        renderView(true);
      }}
    }});

    htfSelect.addEventListener('change', (e) => {{
      activeHtf = e.target.value;
      renderView(false);
    }});

    ltfSelect.addEventListener('change', (e) => {{
      activeLtf = e.target.value;
      renderView(true);
    }});

    populateSelectors();
    renderView(true);
  </script>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    if open_in_browser:
        webbrowser.open(f"file://{os.path.abspath(html_path)}")

    return html_path


def run_nds_backtest(
    df_htf: pd.DataFrame,
    df_ltf: pd.DataFrame,
    symbol: str,
    htf_label: str = "M30",
    ltf_label: str = "M1",
    timeframe_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    step_bars: int = 1,
    cooldown_bars: int = 5,
    show_charts: bool = True,
    open_charts_in_browser: bool = True,
    save_model_after: bool = True,
) -> tuple[List[BacktestTrade], Dict[str, float]]:
    """اجرای بک‌تست کامل NDS با پیش‌فرض Day Trade (تحلیل M30 و ورود M1)."""
    analyzer = NDSAnalyzer()
    trades: List[BacktestTrade] = []
    last_signal_idx = -cooldown_bars
    trade_counter = 1

    for idx in range(50, len(df_ltf), step_bars):
        if idx - last_signal_idx < cooldown_bars:
            continue

        current_time = df_ltf.index[idx]
        htf_slice = df_htf[df_htf.index <= current_time]
        if len(htf_slice) < 40:
            continue

        htf_trend, htf_nodes = analyzer.detect_htf_trend_and_nodes(htf_slice)
        if htf_trend == "SIDEWAYS":
            continue

        sig: Optional[NDSSignal] = analyzer.evaluate_123flag_at_index(
            df_ltf=df_ltf,
            idx=idx,
            htf_trend=htf_trend,
            symbol=symbol,
            htf_label=htf_label,
            ltf_label=ltf_label,
            htf_nodes=htf_nodes,
        )
        if sig is not None:
            trade = simulate_trade_outcome(df_ltf=df_ltf, signal=sig, trade_id=trade_counter)
            trades.append(trade)
            trade_counter += 1
            last_signal_idx = idx

    if save_model_after:
        analyzer.rf_corrector.save_model()
        print("مدل آموزش‌دیده Random Forest در مسیر 'models/nds_rf_model.pkl' ذخیره شد.")

    metrics = compute_backtest_metrics(trades)
    print_backtest_report(trades=trades, metrics=metrics)

    if show_charts:
        merged_tfs: Dict[str, pd.DataFrame] = {}
        if timeframe_dfs:
            merged_tfs.update(timeframe_dfs)
        merged_tfs[htf_label] = df_htf
        merged_tfs[ltf_label] = df_ltf

        chart_file = render_unified_tradingview_dashboard(
            symbol=symbol,
            timeframe_dfs=merged_tfs,
            trades=trades,
            metrics=metrics,
            default_htf=htf_label,
            default_ltf=ltf_label,
            open_in_browser=open_charts_in_browser,
        )
        print(f"چارت یکپارچه TradingView بک‌تست ذخیره شد: {chart_file}")

    return trades, metrics

if __name__ == "__main__":
    SYMBOL = "XAUUSD_l"
    BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
    CHAT_ID = "YOUR_TELEGRAM_CHAT_ID"

    # حالت ۱: بک‌تست از فایل CSV
    # df_m30 = load_csv_rates("XAUUSD_M30.csv")
    # df_m1 = load_csv_rates("XAUUSD_M1.csv")
    # tf_map = {"M30": df_m30, "M1": df_m1}
    # backtest_trades, backtest_metrics = run_nds_backtest(
    #     df_htf=df_m30, df_ltf=df_m1, symbol=SYMBOL, htf_label="M30", ltf_label="M1",
    #     timeframe_dfs=tf_map, show_charts=True, open_charts_in_browser=True,
    # )

    # حالت ۲: بک‌تست از دیتای متاتریدر ۵ با پیش‌فرض Day Trade (M30 -> M1)
    if mt5 is not None:
        # df_h1 = fetch_mt5_rates(SYMBOL, mt5.TIMEFRAME_H1, count=1000)
        df_m30 = fetch_mt5_rates(SYMBOL, mt5.TIMEFRAME_M30, count=1500)
        # df_m5 = fetch_mt5_rates(SYMBOL, mt5.TIMEFRAME_M5, count=2500)
        df_m1 = fetch_mt5_rates(SYMBOL, mt5.TIMEFRAME_M1, count=4000)

        tf_map = {
            # "H1": df_h1,
            "M30": df_m30,
            # "M5": df_m5,
            "M1": df_m1,
        }

        backtest_trades, backtest_metrics = run_nds_backtest(
            df_htf=df_m30,
            df_ltf=df_m1,
            symbol=SYMBOL,
            htf_label="M30",
            ltf_label="M1",
            timeframe_dfs=tf_map,
            step_bars=1,
            cooldown_bars=5,
            show_charts=True,
            open_charts_in_browser=True,
        )

        # ارسال سیگنال‌های تاییدشده در صورت نیاز:
        # for tr in backtest_trades:
        #     sig_obj = NDSSignal(
        #         symbol=tr.symbol, htf=tr.htf, ltf=tr.ltf, direction=tr.direction,
        #         htf_trend="BEARISH" if tr.direction == "SELL" else "BULLISH",
        #         timestamp=tr.entry_time, entry_price=tr.entry_price, stop_loss=tr.stop_loss,
        #         take_profit_1=tr.take_profit_1, take_profit_2=tr.take_profit_2,
        #         rr_ratio=abs(tr.take_profit_1 - tr.entry_price) / max(abs(tr.entry_price - tr.stop_loss), 1e-6),
        #         hurst=tr.hurst, fractal_dimension=tr.fractal_dimension,
        #         symmetry_deviation=tr.symmetry_deviation, kalman_leg_length=tr.kalman_leg_length,
        #         rf_corrected_leg_length=tr.rf_corrected_leg_length,
        #         displacement_atr_ratio=tr.displacement_atr_ratio,
        #         hook_type=tr.hook_type, cycle_phase=tr.cycle_phase,
        #         flag_transition=tr.flag_transition, low_volume_spike_at_f=tr.low_volume_spike_at_f,
        #         lml_tail_risk=tr.lml_tail_risk, nsi_score=tr.nsi_score,
        #         tp1_source=tr.tp1_source, nodes=tr.nodes,
        #     )
        #     send_telegram_signal(sig_obj, BOT_TOKEN, CHAT_ID)

        mt5.shutdown()