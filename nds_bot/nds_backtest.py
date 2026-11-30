import os
import sys
import django

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# نام پکیج تنظیمات جنگوی خود را جایگزین کنید (مثلاً crypto_telegram_bot.settings)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

import json
import tempfile
import webbrowser
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from bot_app.services.mt5_service import start_mt5_connection, stop_mt5_connection
from nds_core import (
    NDSAnalyzer,
    NDSSignal,
    fetch_mt5_rates,
    get_shared_rf_model_path,
    persist_analysis_log,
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
    active_stop_loss: float
    take_profit_1: float
    take_profit_2: float
    exit_price: float
    tp1_hit: bool
    be_moved: bool
    outcome: str
    pnl_points: float
    r_multiple: float
    hurst: float
    fractal_dimension: float
    symmetry_deviation: float
    kalman_leg_length: float
    nn_refined_leg_length: float
    displacement_atr_ratio: float
    hook_type: str
    cycle_phase: str
    flag_transition: str
    low_volume_spike_at_f: bool
    lml_tail_risk: float
    nsi_score: float
    tp1_source: str
    nodes: Dict[str, tuple]
    htf_nodes: Dict[str, tuple]
    htf_scenario: str = "123_STRUCTURE"


def simulate_trade_outcome(
    df_ltf: pd.DataFrame,
    signal: NDSSignal,
    trade_id: int,
    tp1_close_fraction: float = 0.50,
    move_sl_to_be_on_tp1: bool = False,
    be_lock_r: float = 0.0,
) -> BacktestTrade:
    entry_idx = df_ltf.index.get_indexer([signal.timestamp], method="nearest")[0]
    future_df = df_ltf.iloc[entry_idx + 1 :]

    risk_dist = abs(signal.entry_price - signal.stop_loss)
    if risk_dist <= 1e-12:
        risk_dist = 1e-6

    tp1_frac = float(np.clip(tp1_close_fraction, 0.1, 0.9))
    rem_frac = 1.0 - tp1_frac

    current_sl = float(signal.stop_loss)
    tp1_hit = False
    be_moved = False
    realized_r = 0.0
    realized_points = 0.0

    exit_time = signal.timestamp
    exit_price = float(signal.entry_price)
    outcome = "OPEN_END"

    for step_offset, (ts, row) in enumerate(future_df.iterrows(), start=1):
        high = float(row["high"])
        low = float(row["low"])
        close_px = float(row["close"])

        node123_triggered = False
        if step_offset >= 6:
            hist_slice = df_ltf.iloc[max(0, entry_idx - 20) : entry_idx + step_offset + 1]
            s_highs, s_lows = NDSAnalyzer.find_swings(hist_slice, left=2, right=2, use_heikin_ashi=True)
            if signal.direction == "SELL" and len(s_lows) >= 3:
                l1, l2, l3 = s_lows[-3], s_lows[-2], s_lows[-1]
                if l1[0] < l2[0] < l3[0] and l3[1] > l2[1] > l1[1]:
                    node123_triggered = True
            elif signal.direction == "BUY" and len(s_highs) >= 3:
                h1, h2, h3 = s_highs[-3], s_highs[-2], s_highs[-1]
                if h1[0] < h2[0] < h3[0] and h3[1] < h2[1] < h1[1]:
                    node123_triggered = True

        if signal.direction == "BUY":
            if low <= current_sl:
                rem_w = rem_frac if tp1_hit else 1.0
                realized_points += (current_sl - signal.entry_price) * rem_w
                realized_r += ((current_sl - signal.entry_price) / risk_dist) * rem_w
                exit_time = ts
                exit_price = current_sl
                outcome = "TP1_PARTIAL_SL_EXIT" if tp1_hit else "SL_LOSS"
                break

            if not tp1_hit and high >= signal.take_profit_1:
                tp1_hit = True
                realized_points += (signal.take_profit_1 - signal.entry_price) * tp1_frac
                realized_r += ((signal.take_profit_1 - signal.entry_price) / risk_dist) * tp1_frac
                if move_sl_to_be_on_tp1:
                    current_sl = max(current_sl, signal.entry_price + be_lock_r * risk_dist)
                    be_moved = True

            if high >= signal.take_profit_2:
                if not tp1_hit:
                    tp1_hit = True
                    realized_points += (signal.take_profit_1 - signal.entry_price) * tp1_frac
                    realized_r += ((signal.take_profit_1 - signal.entry_price) / risk_dist) * tp1_frac
                realized_points += (signal.take_profit_2 - signal.entry_price) * rem_frac
                realized_r += ((signal.take_profit_2 - signal.entry_price) / risk_dist) * rem_frac
                exit_time = ts
                exit_price = signal.take_profit_2
                outcome = "TP2_FULL_WIN"
                break

            if node123_triggered:
                rem_w = rem_frac if tp1_hit else 1.0
                realized_points += (close_px - signal.entry_price) * rem_w
                realized_r += ((close_px - signal.entry_price) / risk_dist) * rem_w
                exit_time = ts
                exit_price = close_px
                outcome = "NODE_123_FINAL_EXIT"
                break

        else:
            if high >= current_sl:
                rem_w = rem_frac if tp1_hit else 1.0
                realized_points += (signal.entry_price - current_sl) * rem_w
                realized_r += ((signal.entry_price - current_sl) / risk_dist) * rem_w
                exit_time = ts
                exit_price = current_sl
                outcome = "TP1_PARTIAL_SL_EXIT" if tp1_hit else "SL_LOSS"
                break

            if not tp1_hit and low <= signal.take_profit_1:
                tp1_hit = True
                realized_points += (signal.entry_price - signal.take_profit_1) * tp1_frac
                realized_r += ((signal.entry_price - signal.take_profit_1) / risk_dist) * tp1_frac
                if move_sl_to_be_on_tp1:
                    current_sl = min(current_sl, signal.entry_price - be_lock_r * risk_dist)
                    be_moved = True

            if low <= signal.take_profit_2:
                if not tp1_hit:
                    tp1_hit = True
                    realized_points += (signal.entry_price - signal.take_profit_1) * tp1_frac
                    realized_r += ((signal.entry_price - signal.take_profit_1) / risk_dist) * tp1_frac
                realized_points += (signal.entry_price - signal.take_profit_2) * rem_frac
                realized_r += ((signal.entry_price - signal.take_profit_2) / risk_dist) * rem_frac
                exit_time = ts
                exit_price = signal.take_profit_2
                outcome = "TP2_FULL_WIN"
                break

            if node123_triggered:
                rem_w = rem_frac if tp1_hit else 1.0
                realized_points += (signal.entry_price - close_px) * rem_w
                realized_r += ((signal.entry_price - close_px) / risk_dist) * rem_w
                exit_time = ts
                exit_price = close_px
                outcome = "NODE_123_FINAL_EXIT"
                break

    if outcome == "OPEN_END" and len(future_df) > 0:
        exit_time = future_df.index[-1]
        exit_price = float(future_df["close"].iloc[-1])
        open_rem = rem_frac if tp1_hit else 1.0
        rem_pnl = (
            (exit_price - signal.entry_price) * open_rem
            if signal.direction == "BUY"
            else (signal.entry_price - exit_price) * open_rem
        )
        realized_points += rem_pnl
        realized_r += rem_pnl / risk_dist

    trade_obj = BacktestTrade(
        trade_id=trade_id,
        symbol=signal.symbol,
        htf=signal.htf,
        ltf=signal.ltf,
        direction=signal.direction,
        entry_time=signal.timestamp,
        exit_time=exit_time,
        entry_price=signal.entry_price,
        stop_loss=signal.stop_loss,
        active_stop_loss=round(current_sl, 5),
        take_profit_1=signal.take_profit_1,
        take_profit_2=signal.take_profit_2,
        exit_price=round(float(exit_price), 5),
        tp1_hit=tp1_hit,
        be_moved=be_moved,
        outcome=outcome,
        pnl_points=round(float(realized_points), 5),
        r_multiple=round(float(realized_r), 2),
        hurst=signal.hurst,
        fractal_dimension=signal.fractal_dimension,
        symmetry_deviation=signal.symmetry_deviation,
        kalman_leg_length=signal.kalman_leg_length,
        nn_refined_leg_length=signal.rf_corrected_leg_length,
        displacement_atr_ratio=signal.displacement_atr_ratio,
        hook_type=signal.hook_type,
        cycle_phase=signal.cycle_phase,
        flag_transition=signal.flag_transition,
        low_volume_spike_at_f=signal.low_volume_spike_at_f,
        lml_tail_risk=signal.lml_tail_risk,
        nsi_score=signal.nsi_score,
        tp1_source=signal.tp1_source,
        nodes=signal.nodes,
        htf_nodes=signal.htf_nodes,
        htf_scenario=signal.htf_scenario,
    )
    persist_analysis_log(
        {
            "event": "BACKTEST_TRADE_SIMULATED",
            "trade_id": trade_obj.trade_id,
            "symbol": trade_obj.symbol,
            "direction": trade_obj.direction,
            "entry_time": str(trade_obj.entry_time),
            "exit_time": str(trade_obj.exit_time),
            "outcome": trade_obj.outcome,
            "r_multiple": trade_obj.r_multiple,
            "pnl_points": trade_obj.pnl_points,
        }
    )
    return trade_obj


def compute_backtest_metrics(trades: List[BacktestTrade]) -> Dict[str, float]:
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
    profit_factor = (
        (gross_profit / gross_loss)
        if gross_loss > 1e-12
        else (float("inf") if gross_profit > 0 else 0.0)
    )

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
    print("\n" + "=" * 115)
    print("لیست تمام تریدهای انجام‌شده در بک‌تست NDS:")
    print("=" * 115)
    for t in trades:
        print(
            f"#{t.trade_id:02d} | {t.symbol} | {t.htf}->{t.ltf} | {t.direction:4s} | "
            f"{t.hook_type} | {t.htf_scenario} | {t.flag_transition} | {t.cycle_phase} | "
            f"Entry: {t.entry_price} @ {t.entry_time} | Exit: {t.exit_price} @ {t.exit_time} | "
            f"SL: {t.stop_loss} | TP1({t.tp1_source}): {t.take_profit_1} | TP2: {t.take_profit_2} | "
            f"Status: {t.outcome} | PnL: {t.pnl_points:+.5f} | R: {t.r_multiple:+.2f}R"
        )
    print("-" * 115)
    print(
        f"تریدها: {metrics['total_trades']} | برد/باخت: {metrics['wins']}/{metrics['losses']} | "
        f"Win Rate: {metrics['win_rate_pct']}% | PF: {metrics['profit_factor']} | "
        f"Expectancy: {metrics['expectancy_r']:+.2f}R | Net R: {metrics['net_r']:+.2f}R | "
        f"Max DD: {metrics['max_drawdown_r']:.2f}R"
    )
    print("-" * 115)


def to_heikin_ashi_records(df: pd.DataFrame) -> List[dict]:
    """تبدیل دیتای OHLC به کندل‌های Heikin Ashi با تایم‌استمپ یونیکس استاندارد و مرتب‌سازی شده."""
    if df is None or len(df) == 0:
        return []

    clean_df = df.sort_index()
    ha_df = NDSAnalyzer.compute_heikin_ashi(clean_df)
    ha_records: List[dict] = []
    seen_times = set()

    for ts, row in ha_df.iterrows():
        unix_ts = int(pd.Timestamp(ts).timestamp())
        if unix_ts in seen_times:
            continue
        seen_times.add(unix_ts)
        ha_records.append(
            {
                "time": unix_ts,
                "open": round(float(row["open"]), 5),
                "high": round(float(row["high"]), 5),
                "low": round(float(row["low"]), 5),
                "close": round(float(row["close"]), 5),
            }
        )

    ha_records.sort(key=lambda item: item["time"])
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
    """
    نمایش یکپارچه چارت بک‌تست با رنگ‌بندی مجزا برای تحلیل M30 و M1
    و رفع باگ جابه‌جایی بین تایم‌فریم‌های M30 و M1.
    """
    available_tfs = [tf for tf, d in timeframe_dfs.items() if d is not None and len(d) > 0]
    if not available_tfs:
        raise ValueError("هیچ دیتای تایم‌فریمی برای نمایش چارت وجود ندارد.")

    init_htf = default_htf if default_htf in available_tfs else available_tfs[0]
    init_ltf = default_ltf if default_ltf in available_tfs else available_tfs[-1]

    ha_by_tf: Dict[str, List[dict]] = {tf: to_heikin_ashi_records(timeframe_dfs[tf]) for tf in available_tfs}

    trades_payload = []
    for t in trades:
        ltf_node_times: Dict[str, int] = {}
        htf_node_times: Dict[str, int] = {}

        ref_ltf = timeframe_dfs.get(t.ltf)
        if ref_ltf is not None and len(ref_ltf) > 0:
            for n_key, (g_idx, _) in t.nodes.items():
                if 0 <= int(g_idx) < len(ref_ltf):
                    ltf_node_times[n_key] = int(pd.Timestamp(ref_ltf.index[int(g_idx)]).timestamp())

        ref_htf = timeframe_dfs.get(t.htf)
        if ref_htf is not None and len(ref_htf) > 0:
            for n_key, (g_idx, _) in t.htf_nodes.items():
                if 0 <= int(g_idx) < len(ref_htf):
                    htf_node_times[n_key] = int(pd.Timestamp(ref_htf.index[int(g_idx)]).timestamp())

        trades_payload.append(
            {
                "trade_id": t.trade_id,
                "symbol": t.symbol,
                "htf": t.htf,
                "ltf": t.ltf,
                "direction": t.direction,
                "htf_scenario": t.htf_scenario,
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
                "nn_refined_leg_length": t.nn_refined_leg_length,
                "hook_type": t.hook_type,
                "cycle_phase": t.cycle_phase,
                "flag_transition": t.flag_transition,
                "nsi_score": t.nsi_score,
                "lml_tail_risk": t.lml_tail_risk,
                "ltf_node_times": ltf_node_times,
                "htf_node_times": htf_node_times,
            }
        )

    target_dir = output_dir or tempfile.gettempdir()
    os.makedirs(target_dir, exist_ok=True)
    html_path = os.path.join(target_dir, f"nds_tradingview_dashboard_{symbol}.html")

    html_content = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <title>NDS Dashboard (M30 vs M1) - {symbol}</title>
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
    button.active-tf {{
      border-color: #38bdf8;
      background: #0f172a;
      font-weight: bold;
    }}
    .legend-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 10px;
      font-size: 12px;
    }}
    .legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #111827;
      border: 1px solid #1f2937;
      padding: 5px 10px;
      border-radius: 7px;
    }}
    .dot-m30 {{ width: 10px; height: 10px; border-radius: 50%; background: #f59e0b; }}
    .dot-m1 {{ width: 10px; height: 10px; border-radius: 50%; background: #38bdf8; }}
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
    .stat-card span {{ color: #38bdf8; font-weight: bold; }}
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
      <button id="btnViewM30" type="button">نمایش چارت M30</button>
      <button id="btnViewM1" type="button">نمایش چارت M1</button>
      <label for="viewTfSelect">تایم‌فریم فعال:</label>
      <select id="viewTfSelect"></select>
    </div>
  </div>

  <div class="legend-bar">
    <div class="legend-item"><span class="dot-m30"></span> تحلیل‌های تایم ۳۰ دقیقه (M30) — رنگ کهربایی/بنفش</div>
    <div class="legend-item"><span class="dot-m1"></span> تحلیل‌ها و ورودهای تایم ۱ دقیقه (M1) — رنگ آبی/سبز/قرمز</div>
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
    const HTF_NAME = {json.dumps(init_htf)};
    const LTF_NAME = {json.dumps(init_ltf)};

    let currentTradeIdx = 0;
    let activeTf = AVAILABLE_TFS.includes(LTF_NAME) ? LTF_NAME : AVAILABLE_TFS[0];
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
      crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
      timeScale: {{ timeVisible: true, secondsVisible: false }},
    }});

    const haSeries = chart.addCandlestickSeries({{
      upColor: '#16a34a',
      downColor: '#dc2626',
      borderVisible: false,
      wickUpColor: '#16a34a',
      wickDownColor: '#dc2626',
    }});

    const signalSelect = document.getElementById('signalSelect');
    const viewTfSelect = document.getElementById('viewTfSelect');
    const btnViewM30 = document.getElementById('btnViewM30');
    const btnViewM1 = document.getElementById('btnViewM1');
    const signalInfo = document.getElementById('signalInfo');

    function syncTfButtons() {{
      btnViewM30.classList.toggle('active-tf', activeTf === HTF_NAME);
      btnViewM1.classList.toggle('active-tf', activeTf === LTF_NAME);
      viewTfSelect.value = activeTf;
    }}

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

      viewTfSelect.innerHTML = '';
      AVAILABLE_TFS.forEach(tf => {{
        const opt = document.createElement('option');
        opt.value = tf;
        opt.textContent = tf;
        if (tf === activeTf) opt.selected = true;
        viewTfSelect.appendChild(opt);
      }});
      syncTfButtons();
    }}

    function clearPriceLines() {{
      priceLines.forEach(line => {{
        try {{ haSeries.removePriceLine(line); }} catch (e) {{}}
      }});
      priceLines = [];
    }}

    function findNearestBarTime(seriesData, targetUnix) {{
      if (!seriesData || seriesData.length === 0 || targetUnix == null) return null;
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

    function applyLogicalRange(fromIdx, toIdx) {{
      requestAnimationFrame(() => {{
        chart.timeScale().setVisibleLogicalRange({{
          from: fromIdx,
          to: toIdx,
        }});
      }});
    }}

    function renderView(focusSignal = true) {{
      syncTfButtons();
      const seriesData = HA_BY_TF[activeTf] || [];
      clearPriceLines();
      haSeries.setData(seriesData);

      if (TRADES.length === 0 || currentTradeIdx < 0 || currentTradeIdx >= TRADES.length) {{
        haSeries.setMarkers([]);
        signalInfo.innerHTML = `<span class="tag">تایم‌فریم فعال: <strong>${{activeTf}}</strong></span>
                                <span class="tag">هیچ سیگنالی ثبت نشده است</span>`;
        chart.timeScale().fitContent();
        return;
      }}

      const tr = TRADES[currentTradeIdx];
      signalSelect.value = String(currentTradeIdx);
      const isSell = tr.direction === 'SELL';
      const markers = [];

      // مارکرهای مربوط به تایم M30 (رنگ کهربایی #f59e0b و بنفش #a855f7)
      if (tr.htf_node_times) {{
        Object.entries(tr.htf_node_times).forEach(([label, unixT]) => {{
          const mapped = findNearestBarTime(seriesData, unixT);
          if (mapped !== null) {{
            markers.push({{
              time: mapped,
              position: 'aboveBar',
              color: activeTf === HTF_NAME ? '#f59e0b' : '#a855f7',
              shape: 'arrowDown',
              text: `[M30] ${{label}}`,
            }});
          }}
        }});
      }}

      // مارکرهای مربوط به تایم M1 (رنگ آبی #38bdf8 و سبز/قرمز برای خروج)
      if (tr.ltf_node_times) {{
        Object.entries(tr.ltf_node_times).forEach(([label, unixT]) => {{
          const mapped = findNearestBarTime(seriesData, unixT);
          if (mapped !== null) {{
            markers.push({{
              time: mapped,
              position: isSell ? 'aboveBar' : 'belowBar',
              color: '#38bdf8',
              shape: isSell ? 'arrowDown' : 'arrowUp',
              text: `[M1] ${{label}}`,
            }});
          }}
        }});
      }}

      const mappedEntry = findNearestBarTime(seriesData, tr.entry_time);
      if (mappedEntry !== null) {{
        markers.push({{
          time: mappedEntry,
          position: isSell ? 'aboveBar' : 'belowBar',
          color: '#2563eb',
          shape: 'circle',
          text: `[M1] ENTRY (${{tr.direction}})`,
        }});
      }}

      if (tr.outcome !== 'OPEN_END') {{
        const mappedExit = findNearestBarTime(seriesData, tr.exit_time);
        if (mappedExit !== null) {{
          markers.push({{
            time: mappedExit,
            position: isSell ? 'belowBar' : 'aboveBar',
            color: tr.pnl_points > 0 ? '#10b981' : '#ef4444',
            shape: 'square',
            text: `[M1] ${{tr.outcome}} (${{tr.r_multiple >= 0 ? '+' : ''}}${{tr.r_multiple}}R)`,
          }});
        }}
      }}

      markers.sort((a, b) => a.time - b.time);
      haSeries.setMarkers(markers);

      priceLines.push(haSeries.createPriceLine({{
        price: tr.entry_price,
        color: '#38bdf8',
        lineWidth: 2,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        axisLabelVisible: true,
        title: 'Entry (M1)',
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
        title: 'TP1',
      }}));

      priceLines.push(haSeries.createPriceLine({{
        price: tr.take_profit_2,
        color: '#f59e0b',
        lineWidth: 2,
        lineStyle: LightweightCharts.LineStyle.Solid,
        axisLabelVisible: true,
        title: 'TP2 (Node 1 / 86.4%)',
      }}));

      signalInfo.innerHTML = `
        <span class="tag">سیگنال: <strong>#${{tr.trade_id}} از ${{TRADES.length}}</strong></span>
        <span class="tag" style="border-color:#f59e0b;">M30: <strong>${{tr.htf_scenario}}</strong></span>
        <span class="tag" style="border-color:#38bdf8;">M1: <strong>${{tr.direction}} | ${{tr.hook_type}}</strong></span>
        <span class="tag">چارت فعال: <strong>${{activeTf}}</strong></span>
        <span class="tag">Entry: <strong>${{tr.entry_price}}</strong> | SL: <strong>${{tr.stop_loss}}</strong></span>
        <span class="tag">TP1: <strong>${{tr.take_profit_1}}</strong> | TP2: <strong>${{tr.take_profit_2}}</strong></span>
        <span class="tag">نتیجه: <strong>${{tr.outcome}} (${{tr.r_multiple >= 0 ? '+' : ''}}${{tr.r_multiple}}R)</strong></span>
      `;

      const anchorUnix = tr.entry_time || null;
      if (focusSignal && anchorUnix !== null && seriesData.length > 0) {{
        const firstBarTime = seriesData[0].time;
        const lastBarTime = seriesData[seriesData.length - 1].time;

        if (anchorUnix >= firstBarTime && anchorUnix <= lastBarTime) {{
          const mappedAnchor = findNearestBarTime(seriesData, anchorUnix);
          const idxInSeries = seriesData.findIndex(bar => bar.time === mappedAnchor);
          if (idxInSeries >= 0) {{
            const spanBefore = activeTf === HTF_NAME ? 35 : 80;
            const spanAfter = activeTf === HTF_NAME ? 25 : 50;
            const fromIdx = Math.max(0, idxInSeries - spanBefore);
            const toIdx = Math.min(seriesData.length - 1, idxInSeries + spanAfter);
            applyLogicalRange(fromIdx, toIdx);
            return;
          }}
        }} else {{
          const endIdx = seriesData.length - 1;
          applyLogicalRange(Math.max(0, endIdx - 120), endIdx);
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

    btnViewM30.addEventListener('click', () => {{
      if (HA_BY_TF[HTF_NAME] && HA_BY_TF[HTF_NAME].length > 0) {{
        activeTf = HTF_NAME;
        renderView(true);
      }}
    }});

    btnViewM1.addEventListener('click', () => {{
      if (HA_BY_TF[LTF_NAME] && HA_BY_TF[LTF_NAME].length > 0) {{
        activeTf = LTF_NAME;
        renderView(true);
      }}
    }});

    viewTfSelect.addEventListener('change', (e) => {{
      if (HA_BY_TF[e.target.value]) {{
        activeTf = e.target.value;
        renderView(true);
      }}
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
    progress_every: int = 500,
    max_chart_bars: int = 12000,
    show_charts: bool = True,
    open_charts_in_browser: bool = True,
    save_model_after: bool = True,
    model_path: Optional[str] = None,
) -> tuple[List[BacktestTrade], Dict[str, float]]:
    resolved_model_path = model_path or get_shared_rf_model_path(symbol)
    analyzer = NDSAnalyzer(model_path=resolved_model_path)
    trades: List[BacktestTrade] = []
    last_signal_idx = -cooldown_bars
    trade_counter = 1

    total_steps = max(1, len(df_ltf) - 50)
    htf_times = df_htf.index
    htf_ptr = 0
    n_htf = len(df_htf)

    for idx in range(50, len(df_ltf), step_bars):
        if progress_every > 0 and ((idx - 50) % progress_every == 0 or idx == len(df_ltf) - 1):
            pct = ((idx - 50 + 1) / total_steps) * 100.0
            print(
                f"[بک‌تست {symbol}] پیشرفت: {pct:.1f}% ({idx}/{len(df_ltf) - 1}) | تریدها: {len(trades)}",
                flush=True,
            )

        if idx - last_signal_idx < cooldown_bars:
            continue

        current_time = df_ltf.index[idx]
        while htf_ptr < n_htf and htf_times[htf_ptr] <= current_time:
            htf_ptr += 1

        if htf_ptr < 40:
            continue

        htf_slice = df_htf.iloc[:htf_ptr]
        htf_trend, htf_nodes, htf_scenario, htf_target_864 = analyzer.detect_htf_trend_and_nodes(htf_slice)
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
            htf_scenario=htf_scenario,
            htf_cycle_target_864=htf_target_864,
        )
        if sig is not None:
            trade = simulate_trade_outcome(df_ltf=df_ltf, signal=sig, trade_id=trade_counter)
            trades.append(trade)
            trade_counter += 1
            last_signal_idx = idx

    if save_model_after:
        analyzer.nn_corrector.save_model()
        print(f"مدل شبکه عصبی ذخیره شد: {resolved_model_path}", flush=True)

    metrics = compute_backtest_metrics(trades)
    print_backtest_report(trades=trades, metrics=metrics)

    if show_charts:
        merged_tfs: Dict[str, pd.DataFrame] = {}
        if timeframe_dfs:
            for tf_name, tf_df in timeframe_dfs.items():
                if tf_df is not None:
                    merged_tfs[tf_name] = (
                        tf_df.iloc[-max_chart_bars:] if len(tf_df) > max_chart_bars else tf_df
                    )

        merged_tfs[htf_label] = (
            df_htf.iloc[-max_chart_bars:] if len(df_htf) > max_chart_bars else df_htf
        )
        merged_tfs[ltf_label] = (
            df_ltf.iloc[-max_chart_bars:] if len(df_ltf) > max_chart_bars else df_ltf
        )

        chart_file = render_unified_tradingview_dashboard(
            symbol=symbol,
            timeframe_dfs=merged_tfs,
            trades=trades,
            metrics=metrics,
            default_htf=htf_label,
            default_ltf=ltf_label,
            open_in_browser=open_charts_in_browser,
        )
        print(f"چارت یکپارچه TradingView بک‌تست باز شد: {chart_file}", flush=True)

    return trades, metrics


if __name__ == "__main__":
    SYMBOL = "XAUUSD_l"
    if mt5 is not None and start_mt5_connection():
        try:
            df_m30 = fetch_mt5_rates(SYMBOL, mt5.TIMEFRAME_M30, count=1500)
            df_m1 = fetch_mt5_rates(SYMBOL, mt5.TIMEFRAME_M1, count=6000)
            run_nds_backtest(
                df_htf=df_m30,
                df_ltf=df_m1,
                symbol=SYMBOL,
                htf_label="M30",
                ltf_label="M1",
                timeframe_dfs={"M30": df_m30, "M1": df_m1},
                step_bars=1,
                cooldown_bars=5,
            )
        finally:
            stop_mt5_connection()