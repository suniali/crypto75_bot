"""
Django Management Command: NDS Dual-Timeframe (M30 Analysis / M1 Entry) Backtester — Pro Validation Edition
-----------------------------------------------------------------------------------------------------------
Includes:
  1. CSV Data Loader (M1 -> auto resample to M30)
  2. Slippage & Transaction Costs (spread, slippage, commission per lot)
  3. Out-of-Sample (OOS) Testing (chronological split: e.g. 70% IS / 30% OOS)
  4. Walk-Forward Procedures (rolling IS -> OOS folds + optional meta-model training)
  5. Regime Change Stress-Testing (Volatility, Trend/Range, Session, and Cost-Stress breakdown)

Usage:
    python manage.py backtest_nds_scalp \
      --symbol XAUUSD \
      --csv xauusd-m1-bid-2024-11-22-2025-11-23.csv \
      --spread-points 0.20 --slippage-points 0.05 --commission-per-lot 7.0 \
      --oos-ratio 0.30 --wf-folds 4 --train-meta-model \
      --output backtest_reports/nds_m30_pro_report.html

Save path:
    bot_app/management/commands/backtest_nds_scalp.py
"""
import json
import math
import os
import re
import sys
import time
import webbrowser
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand, CommandError

from nds_bot.nds_engine import (
    Candle,
    Direction,
    NDSConfig,
    NDSM30Bot,
    NDSSignal,
)


@dataclass
class CostModel:
    spread_points: float = 0.0       # اسپرد به واحد قیمت (مثلاً 0.20 برای طلا)
    slippage_points: float = 0.0     # اسلیپیج هر سمت ورود/خروج به واحد قیمت
    commission_per_lot: float = 0.0  # کمیسیون رفت‌وبرگشت به دلار برای هر 1.0 لوت
    point_value_per_lot: float = 100.0  # ارزش هر 1.0 واحد تغییر قیمت به ازای هر 1.0 لوت (طلا=100)


@dataclass
class BacktestTrade:
    trade_id: int
    symbol: str
    direction: str
    entry_time: int
    entry_time_str: str
    entry_price: float
    raw_entry_price: float
    stop_loss: float
    take_profit: float
    lot_size: float
    risk_reward: float
    hook_type: str
    cycle_polarity: str
    confirmations: dict[str, Any]
    math_metrics: dict[str, float]
    notes: list[str]
    setup_explanation_fa: str
    split: str = "IS"                 # "IS" or "OOS"
    regime_vol: str = "UNKNOWN"       # "LOW_VOL" / "NORMAL_VOL" / "HIGH_VOL"
    regime_trend: str = "UNKNOWN"     # "TRENDING" / "RANGING"
    session: str = "UNKNOWN"          # "ASIA" / "LONDON" / "NY" / "OVERLAP"
    chart_annotations: dict[str, Any] = field(default_factory=dict)
    partial_targets: list[dict[str, Any]] = field(default_factory=list)
    partial_exits: list[dict[str, Any]] = field(default_factory=list)
    remaining_fraction: float = 1.0
    realized_gross_points: float = 0.0
    cost_points: float = 0.0
    commission_points: float = 0.0
    exit_time: Optional[int] = None
    exit_time_str: str = ""
    exit_price: Optional[float] = None
    status: str = "OPEN"
    pnl_gross_points: float = 0.0
    pnl_points: float = 0.0
    pnl_r: float = 0.0
    duration_bars: int = 0


def build_setup_explanation_fa(sig: NDSSignal) -> str:
    side_fa = "لانگ (خرید)" if sig.direction == Direction.LONG else "شورت (فروش)"
    seq_ok = "توالی تایید" if sig.confirmations.get("sequence_ok") else "توالی نامشخص"
    poly_ok = "پرچم تایید" if sig.confirmations.get("poly_flag") else "پرچم نامشخص"
    rr_ok = "R:R تایید" if sig.confirmations.get("reward_risk_ok") else "R:R پایین"
    return f"ستاپ {side_fa} | هوک {sig.hook_type or '-'} | {seq_ok} | {poly_ok} | {rr_ok}"


def build_partial_targets_from_signal(sig: NDSSignal) -> list[dict[str, Any]]:
    raw_targets = [
        t for t in (sig.targets or [])
        if isinstance(t, dict) and bool(t.get("profit_ok", True)) and t.get("price") is not None
    ]
    if not raw_targets:
        return []
    frac = 1.0 / len(raw_targets)
    return [
        {
            "label": str(t.get("label", f"Target {idx + 1}")),
            "price": float(t["price"]),
            "fraction": frac,
            "filled": False,
        }
        for idx, t in enumerate(raw_targets)
    ]


def classify_market_regimes(candles: list[Candle], atr_period: int = 14, trend_window: int = 60) -> list[dict[str, str]]:
    """
    تشخیص رژیم بازار در هر کندل 1 دقیقه‌ای بدون نشت اطلاعات آینده (کاملاً Causal):
      - Volatility regime: بر اساس رتبه‌ی صدکی ATR نسبت به گذشته (LOW_VOL / NORMAL_VOL / HIGH_VOL)
      - Trend regime: بر اساس Efficiency Ratio کافمن (TRENDING / RANGING)
      - Session: بر اساس ساعت UTC (ASIA / LONDON / OVERLAP / NY)
    """
    n = len(candles)
    if n == 0:
        return []
    closes = np.fromiter((c.close for c in candles), dtype=float, count=n)
    highs = np.fromiter((c.high for c in candles), dtype=float, count=n)
    lows = np.fromiter((c.low for c in candles), dtype=float, count=n)

    tr = np.zeros(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    atr = pd.Series(tr).rolling(window=atr_period, min_periods=1).mean().to_numpy()

    # Efficiency Ratio (|close[i] - close[i-W]| / sum(|diff|))
    abs_diff = np.abs(np.diff(closes, prepend=closes[0]))
    path_sum = pd.Series(abs_diff).rolling(window=trend_window, min_periods=1).sum().to_numpy()
    net_move = np.abs(closes - pd.Series(closes).shift(trend_window).fillna(closes[0]).to_numpy())
    er = np.divide(net_move, np.maximum(path_sum, 1e-12))

    # آستانه‌های صدکی متحرک روی گذشته (Expanding/Rolling window بدون look-ahead)
    vol_q33 = pd.Series(atr).rolling(window=5000, min_periods=100).quantile(0.33).fillna(np.median(atr[:min(n, 200)])).to_numpy()
    vol_q66 = pd.Series(atr).rolling(window=5000, min_periods=100).quantile(0.66).fillna(np.median(atr[:min(n, 200)])).to_numpy()

    regimes: list[dict[str, str]] = []
    for i in range(n):
        v = atr[i]
        if v <= vol_q33[i]:
            v_lbl = "LOW_VOL"
        elif v >= vol_q66[i]:
            v_lbl = "HIGH_VOL"
        else:
            v_lbl = "NORMAL_VOL"

        t_lbl = "TRENDING" if er[i] >= 0.30 else "RANGING"

        hr = candles[i].timestamp.hour
        if 0 <= hr < 7:
            sess = "ASIA"
        elif 7 <= hr < 12:
            sess = "LONDON"
        elif 12 <= hr < 16:
            sess = "OVERLAP"
        else:
            sess = "NY"
        regimes.append({"vol": v_lbl, "trend": t_lbl, "session": sess})
    return regimes


def process_open_trade_bar(
    trade: BacktestTrade,
    candle: Candle,
    bar_index: int,
    entry_index: int,
    costs: CostModel,
) -> bool:
    if bar_index <= entry_index or trade.status != "OPEN":
        return False

    is_long = trade.direction == "LONG"
    side = 1.0 if is_long else -1.0

    # هزینه‌ها به واحد قیمت (Spread + Slippage ورود و خروج + کمیسیون رفت‌وبرگشت)
    round_trip_spread_slip = float(costs.spread_points) + 2.0 * float(costs.slippage_points)
    comm_points = (float(costs.commission_per_lot) / max(float(costs.point_value_per_lot), 1e-12))
    total_cost_points = round_trip_spread_slip + comm_points

    risk_distance = max(abs(float(trade.raw_entry_price) - float(trade.stop_loss)) + float(costs.spread_points), 1e-12)
    now_ts = int(candle.timestamp.timestamp())
    now_str = candle.timestamp.strftime("%Y-%m-%d %H:%M")

    def _finalize(status: str, exit_px: float) -> bool:
        trade.cost_points = round(total_cost_points, 6)
        trade.commission_points = round(comm_points, 6)
        trade.pnl_gross_points = round(trade.realized_gross_points, 6)
        trade.pnl_points = round(trade.realized_gross_points - total_cost_points, 6)
        trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
        trade.status = status
        trade.exit_time = now_ts
        trade.exit_time_str = now_str
        trade.exit_price = float(exit_px)
        trade.duration_bars = bar_index - entry_index
        return True

    # 1. برخورد با SL
    hit_sl = candle.low <= trade.stop_loss if is_long else candle.high >= trade.stop_loss
    if hit_sl:
        exec_sl = trade.stop_loss - side * float(costs.slippage_points)
        trade.realized_gross_points += trade.remaining_fraction * side * (exec_sl - trade.raw_entry_price)
        trade.remaining_fraction = 0.0
        return _finalize("SL_HIT", exec_sl)

    # 2. خروج‌های پله‌ای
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
        on_profit_side = price > trade.raw_entry_price if is_long else price < trade.raw_entry_price
        was_touched = candle.high >= price if is_long else candle.low <= price
        if not (on_profit_side and was_touched and requested_fraction > 0.0):
            continue
        fraction = min(requested_fraction, trade.remaining_fraction)
        gross_points = fraction * side * (price - trade.raw_entry_price)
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

    # 3. برخورد با TP نهایی
    hit_tp = candle.high >= trade.take_profit if is_long else candle.low <= trade.take_profit
    if hit_tp:
        trade.realized_gross_points += trade.remaining_fraction * side * (trade.take_profit - trade.raw_entry_price)
        trade.remaining_fraction = 0.0
        return _finalize("TP_HIT", trade.take_profit)

    if trade.remaining_fraction <= 1e-9:
        last_fill = trade.partial_exits[-1] if trade.partial_exits else None
        return _finalize("PARTIALS_COMPLETE", float(last_fill["price"]) if last_fill else float(candle.close))

    trade.pnl_gross_points = round(trade.realized_gross_points, 6)
    trade.pnl_points = round(trade.realized_gross_points - total_cost_points, 6)
    trade.pnl_r = round(trade.pnl_points / risk_distance, 4)
    return False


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

    total_cost_pts = sum(t.cost_points for t in closed)
    total_gross_pts = sum(t.pnl_gross_points for t in closed)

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
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2) if math.isfinite(profit_factor) else 999.0,
        "net_r": round(net_r, 2),
        "expectancy_r": round(expectancy_r, 3),
        "avg_win_r": round(avg_win_r, 2),
        "avg_loss_r": round(avg_loss_r, 2),
        "gross_points": round(total_gross_pts, 4),
        "total_cost_points": round(total_cost_pts, 4),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_consec_wins": max_consec_wins,
        "max_consec_losses": max_consec_losses,
        "final_equity": round(equity, 2),
    }


def compute_regime_breakdown(trades: list[BacktestTrade]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for attr in ("regime_vol", "regime_trend", "session", "hook_type"):
        groups: dict[str, list[BacktestTrade]] = {}
        for t in trades:
            key = str(getattr(t, attr, "UNKNOWN"))
            groups.setdefault(key, []).append(t)
        out[attr] = {k: compute_backtest_metrics(v) for k, v in sorted(groups.items())}
    return out


def compute_cost_stress_test(trades: list[BacktestTrade], base_costs: CostModel) -> list[dict[str, Any]]:
    """استرس‌تست هزینه‌ها روی معاملات بسته‌شده با ضرایب 1x, 1.5x, 2x, 3x."""
    closed = [t for t in trades if t.status in {"TP_HIT", "SL_HIT", "PARTIALS_COMPLETE"}]
    results = []
    base_cost = float(base_costs.spread_points) + 2.0 * float(base_costs.slippage_points) + (
        float(base_costs.commission_per_lot) / max(float(base_costs.point_value_per_lot), 1e-12)
    )
    for mult in (0.0, 1.0, 1.5, 2.0, 3.0):
        net_r_sum = 0.0
        wins = 0
        for t in closed:
            risk = max(abs(t.raw_entry_price - t.stop_loss) + float(base_costs.spread_points) * mult, 1e-12)
            adj_pts = t.pnl_gross_points - base_cost * mult
            adj_r = adj_pts / risk
            net_r_sum += adj_r
            if adj_r > 0:
                wins += 1
        n = len(closed)
        results.append({
            "multiplier": f"{mult:.1f}x",
            "cost_per_trade_pts": round(base_cost * mult, 4),
            "closed_trades": n,
            "win_rate_pct": round((wins / n * 100.0) if n else 0.0, 2),
            "net_r": round(net_r_sum, 2),
            "expectancy_r": round((net_r_sum / n) if n else 0.0, 3),
        })
    return results


def run_walk_forward_validation(trades: list[BacktestTrade], n_folds: int = 4, train_meta_model: bool = False) -> dict[str, Any]:
    """
    ارزیابی Walk-Forward روی معاملات بسته‌شده به صورت کاملاً زمانی (Anchored / Rolling Folds):
      - هر fold بخش آموزش (IS) و سپس بخش آزمون بعدی (OOS) را می‌سنجد.
      - اگر train_meta_model=True باشد، یک RandomForestClassifier ساده روی فیچرهای IS
        برای فیلتر معاملات OOS آموزش داده می‌شود تا عملکرد واقعی خارج از نمونه سنجیده شود.
    """
    closed = [t for t in trades if t.status in {"TP_HIT", "SL_HIT", "PARTIALS_COMPLETE"}]
    n = len(closed)
    if n < max(12, n_folds * 3):
        return {"enabled": False, "reason": f"تعداد معاملات بسته‌شده ({n}) برای {n_folds} فولد کافی نیست.", "folds": []}

    fold_size = n // (n_folds + 1)
    folds_out = []

    def _extract_features(t: BacktestTrade) -> list[float]:
        mm = t.math_metrics or {}
        return [
            float(t.risk_reward),
            float(mm.get("c_macro", 0.0) or 0.0),
            float(mm.get("r_macro", 0.0) or 0.0),
            float(mm.get("S_t", 0.0) or 0.0),
            float(mm.get("L_star_length", 0.0) or 0.0),
            float(mm.get("L_star_velocity", 0.0) or 0.0),
            float(mm.get("L_star_duration", 0.0) or 0.0),
            float(mm.get("interval_probability", 0.0) or 0.0) if math.isfinite(float(mm.get("interval_probability", 0.0) or 0.0)) else 0.0,
            1.0 if t.direction == "LONG" else -1.0,
            1.0 if t.hook_type == "A" else (2.0 if t.hook_type == "A_S3" else 0.0),
            1.0 if t.regime_vol == "HIGH_VOL" else (0.0 if t.regime_vol == "NORMAL_VOL" else -1.0),
            1.0 if t.regime_trend == "TRENDING" else 0.0,
        ]

    for k in range(n_folds):
        train_end = (k + 1) * fold_size
        test_end = n if k == n_folds - 1 else (k + 2) * fold_size
        is_trades = closed[:train_end]
        oos_trades = closed[train_end:test_end]
        is_m = compute_backtest_metrics(is_trades)
        oos_m = compute_backtest_metrics(oos_trades)

        fold_entry: dict[str, Any] = {
            "fold": k + 1,
            "is_period": f"{is_trades[0].entry_time_str} → {is_trades[-1].entry_time_str}",
            "oos_period": f"{oos_trades[0].entry_time_str} → {oos_trades[-1].entry_time_str}",
            "is_metrics": is_m,
            "oos_metrics": oos_m,
            "meta_oos_metrics": None,
        }

        if train_meta_model and len(is_trades) >= 10 and len(oos_trades) >= 3:
            try:
                from sklearn.ensemble import RandomForestClassifier
                X_tr = np.asarray([_extract_features(t) for t in is_trades], dtype=float)
                y_tr = np.asarray([1 if t.pnl_r > 0 else 0 for t in is_trades], dtype=int)
                if len(np.unique(y_tr)) > 1:
                    clf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
                    clf.fit(X_tr, y_tr)
                    X_te = np.asarray([_extract_features(t) for t in oos_trades], dtype=float)
                    preds = clf.predict(X_te)
                    filtered_oos = [t for t, p in zip(oos_trades, preds) if p == 1]
                    fold_entry["meta_oos_metrics"] = compute_backtest_metrics(filtered_oos)
            except Exception:
                fold_entry["meta_oos_metrics"] = None

        folds_out.append(fold_entry)

    return {"enabled": True, "n_folds": n_folds, "folds": folds_out}


def compute_heikin_ashi_series(candles: list[Candle]) -> list[dict[str, Any]]:
    ha_list: list[dict[str, Any]] = []
    prev_ha_open: Optional[float] = None
    prev_ha_close: Optional[float] = None
    for c in candles:
        t_sec = int(c.timestamp.timestamp())
        ha_close = (c.open + c.high + c.low + c.close) / 4.0
        ha_open = (c.open + c.close) / 2.0 if prev_ha_open is None else (prev_ha_open + prev_ha_close) / 2.0
        ha_list.append({
            "time": t_sec,
            "open": round(ha_open, 6),
            "high": round(max(c.high, ha_open, ha_close), 6),
            "low": round(min(c.low, ha_open, ha_close), 6),
            "close": round(ha_close, 6),
        })
        prev_ha_open, prev_ha_close = ha_open, ha_close
    return ha_list


def generate_interactive_html_report(
    output_path: str,
    symbol: str,
    ha_1m: list[dict[str, Any]],
    ha_30m: list[dict[str, Any]],
    trades: list[BacktestTrade],
    overall_metrics: dict[str, Any],
    is_metrics: dict[str, Any],
    oos_metrics: dict[str, Any],
    wf_result: dict[str, Any],
    regime_breakdown: dict[str, dict[str, Any]],
    cost_stress: list[dict[str, Any]],
    oos_split_time_str: str,
) -> None:
    def _table_rows_metrics(mapping: dict[str, dict[str, Any]]) -> str:
        rows = []
        for k, m in mapping.items():
            color = "#34d399" if m["net_r"] >= 0 else "#fb7185"
            rows.append(
                f"<tr><td>{k}</td><td>{m['closed_trades']}</td><td>{m['win_rate_pct']}%</td>"
                f"<td>{m['profit_factor']}</td><td style='color:{color};font-weight:bold'>{m['net_r']}R</td>"
                f"<td>{m['expectancy_r']}R</td><td>{m['max_drawdown_pct']}%</td></tr>"
            )
        return "".join(rows)

    wf_rows = ""
    if wf_result.get("enabled"):
        for f in wf_result["folds"]:
            im, om = f["is_metrics"], f["oos_metrics"]
            mm = f.get("meta_oos_metrics")
            meta_txt = f"{mm['net_r']}R ({mm['closed_trades']} tr)" if mm else "—"
            wf_rows += (
                f"<tr><td>#{f['fold']}</td><td>{f['is_period']}</td><td>{im['net_r']}R ({im['win_rate_pct']}%)</td>"
                f"<td>{f['oos_period']}</td><td>{om['net_r']}R ({om['win_rate_pct']}%)</td><td>{meta_txt}</td></tr>"
            )
    else:
        wf_rows = f"<tr><td colspan='6'>{wf_result.get('reason', 'غیرفعال')}</td></tr>"

    stress_rows = "".join(
        f"<tr><td>{r['multiplier']}</td><td>{r['cost_per_trade_pts']}</td><td>{r['closed_trades']}</td>"
        f"<td>{r['win_rate_pct']}%</td><td style='color:{'#34d399' if r['net_r']>=0 else '#fb7185'};font-weight:bold'>{r['net_r']}R</td>"
        f"<td>{r['expectancy_r']}R</td></tr>"
        for r in cost_stress
    )

    payload = {"symbol": symbol, "ha_1m": ha_1m, "ha_30m": ha_30m, "trades": [asdict(t) for t in trades]}
    json_blob = json.dumps(payload, ensure_ascii=False)

    html_doc = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NDS Pro Validation Report — {symbol}</title>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #060a14; color: #e2e8f0; font-family: Tahoma, Vazirmatn, Segoe UI, sans-serif; padding: 14px; font-size: 13px; }}
  .panel {{ background: #0b1222; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; margin-bottom: 12px; }}
  h2 {{ font-size: 15px; color: #38bdf8; margin-bottom: 10px; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 8px; }}
  .stat-card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; }}
  .stat-label {{ font-size: 11px; color: #94a3b8; }}
  .stat-val {{ font-size: 15px; font-weight: bold; margin-top: 2px; font-family: monospace; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }}
  th, td {{ border: 1px solid #1e293b; padding: 6px 8px; text-align: center; font-family: monospace; }}
  th {{ background: #0f172a; color: #94a3b8; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 1024px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  button {{ background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 6px 12px; cursor: pointer; font-weight: bold; }}
  button.secondary {{ background: #1e293b; color: #cbd5e1; }}
  #chart1m, #chart30m {{ width: 100%; height: 420px; }}
</style>
</head>
<body>
<div class="panel">
  <h2>📊 گزارش اعتبارسنجی پیشرفته NDS — نماد {symbol} (نقطه برش OOS: {oos_split_time_str})</h2>
  <div class="stats-grid">
    <div class="stat-card"><div class="stat-label">کل (IS + OOS) NetR</div><div class="stat-val" style="color:{'#34d399' if overall_metrics['net_r']>=0 else '#fb7185'}">{overall_metrics['net_r']}R</div></div>
    <div class="stat-card"><div class="stat-label">IS WinRate / NetR</div><div class="stat-val">{is_metrics['win_rate_pct']}% / {is_metrics['net_r']}R</div></div>
    <div class="stat-card"><div class="stat-label">OOS WinRate / NetR</div><div class="stat-val" style="color:{'#34d399' if oos_metrics['net_r']>=0 else '#fb7185'}">{oos_metrics['win_rate_pct']}% / {oos_metrics['net_r']}R</div></div>
    <div class="stat-card"><div class="stat-label">IS Profit Factor</div><div class="stat-val">{is_metrics['profit_factor']}</div></div>
    <div class="stat-card"><div class="stat-label">OOS Profit Factor</div><div class="stat-val">{oos_metrics['profit_factor']}</div></div>
    <div class="stat-card"><div class="stat-label">مجموع هزینه‌ها (pts)</div><div class="stat-val" style="color:#fbbf24">{overall_metrics['total_cost_points']}</div></div>
    <div class="stat-card"><div class="stat-label">Max DD (کل)</div><div class="stat-val" style="color:#fb7185">{overall_metrics['max_drawdown_pct']}%</div></div>
  </div>
</div>

<div class="grid-2">
  <div class="panel">
    <h2>🔁 ارزیابی Walk-Forward</h2>
    <table>
      <tr><th>Fold</th><th>بازه IS</th><th>نتیجه IS</th><th>بازه OOS</th><th>نتیجه OOS</th><th>OOS + Meta-Model</th></tr>
      {wf_rows}
    </table>
  </div>
  <div class="panel">
    <h2>💸 استرس‌تست هزینه‌های معامله (Spread + Slippage + Commission)</h2>
    <table>
      <tr><th>ضریب هزینه</th><th>هزینه هر ترید (pts)</th><th>تعداد</th><th>وین‌ریت</th><th>برآیند NetR</th><th>امید ریاضی</th></tr>
      {stress_rows}
    </table>
  </div>
</div>

<div class="grid-2">
  <div class="panel">
    <h2>🌪️ تحلیل رژیم نوسان (Volatility Regime)</h2>
    <table><tr><th>رژیم</th><th>تعداد</th><th>وین‌ریت</th><th>PF</th><th>NetR</th><th>Exp</th><th>MaxDD</th></tr>{_table_rows_metrics(regime_breakdown['regime_vol'])}</table>
  </div>
  <div class="panel">
    <h2>📈 تحلیل رژیم روند (Trend vs Range)</h2>
    <table><tr><th>رژیم</th><th>تعداد</th><th>وین‌ریت</th><th>PF</th><th>NetR</th><th>Exp</th><th>MaxDD</th></tr>{_table_rows_metrics(regime_breakdown['regime_trend'])}</table>
  </div>
</div>

<div class="grid-2">
  <div class="panel">
    <h2>🕒 تحلیل سشن معاملاتی (UTC)</h2>
    <table><tr><th>سشن</th><th>تعداد</th><th>وین‌ریت</th><th>PF</th><th>NetR</th><th>Exp</th><th>MaxDD</th></tr>{_table_rows_metrics(regime_breakdown['session'])}</table>
  </div>
  <div class="panel">
    <h2>🪝 تحلیل نوع هوک (Hook Type)</h2>
    <table><tr><th>هوک</th><th>تعداد</th><th>وین‌ریت</th><th>PF</th><th>NetR</th><th>Exp</th><th>MaxDD</th></tr>{_table_rows_metrics(regime_breakdown['hook_type'])}</table>
  </div>
</div>

<div class="panel">
  <div class="controls">
    <button id="btnPrev" class="secondary">◀ قبلی</button>
    <button id="btnNext">بعدی ▶</button>
    <span id="tradeCounter" style="font-family:monospace; color:#38bdf8;">سیگنال 0 از 0</span>
  </div>
  <div id="signalDetailBox" style="font-family:monospace; font-size:12px; margin-bottom:8px;"></div>
  <div class="grid-2">
    <div id="chart30m"></div>
    <div id="chart1m"></div>
  </div>
</div>

<script>
const DATA = {json_blob};
const trades = DATA.trades || [];
let currentIndex = 0;
function mkChart(id) {{
  const el = document.getElementById(id);
  const chart = LightweightCharts.createChart(el, {{
    layout: {{ background: {{ color: "#0b1222" }}, textColor: "#cbd5e1" }},
    grid: {{ vertLines: {{ color: "#151f36" }}, horzLines: {{ color: "#151f36" }} }},
    timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: "#1e293b" }},
  }});
  return {{ chart, s: chart.addCandlestickSeries({{ upColor: "#10b981", downColor: "#ef4444", borderVisible: false, wickUpColor: "#10b981", wickDownColor: "#ef4444" }}) }};
}}
const c30 = mkChart("chart30m"), c1 = mkChart("chart1m");
c30.s.setData(DATA.ha_30m); c1.s.setData(DATA.ha_1m);
let lines1 = [], lines30 = [];
function clearLines() {{ lines1.forEach(l => c1.s.removePriceLine(l)); lines30.forEach(l => c30.s.removePriceLine(l)); lines1=[]; lines30=[]; }}
function floor30(ts) {{ return Math.floor(ts/1800)*1800; }}
function floor1(ts) {{ return Math.floor(ts/60)*60; }}
function renderTrade(idx) {{
  if (!trades.length) return;
  currentIndex = ((idx % trades.length) + trades.length) % trades.length;
  const t = trades[currentIndex];
  document.getElementById("tradeCounter").innerText = `سیگنال ${{currentIndex+1}} از ${{trades.length}} (#${{t.trade_id}} | ${{t.split}})`;
  document.getElementById("signalDetailBox").innerText =
    `[${{t.split}}] ${{t.direction}} | Hook=${{t.hook_type}} | Vol=${{t.regime_vol}} | Trend=${{t.regime_trend}} | Sess=${{t.session}} | Entry=${{t.entry_price.toFixed(5)}} | SL=${{t.stop_loss.toFixed(5)}} | TP=${{t.take_profit.toFixed(5)}} | Cost=${{t.cost_points}} | NetR=${{t.pnl_r}}R (${{t.status}})`;
  clearLines();
  [ [c1.s, lines1], [c30.s, lines30] ].forEach(([s, st]) => {{
    st.push(s.createPriceLine({{ price: t.entry_price, color: "#38bdf8", lineWidth: 2, title: "ENTRY" }}));
    st.push(s.createPriceLine({{ price: t.stop_loss, color: "#f43f5e", lineWidth: 1, title: "SL" }}));
    st.push(s.createPriceLine({{ price: t.take_profit, color: "#10b981", lineWidth: 1, title: "TP" }}));
  }});
  const endTs = t.exit_time || (t.entry_time + 1800);
  c30.chart.timeScale().setVisibleRange({{ from: floor30(t.entry_time) - 24*1800, to: floor30(endTs) + 12*1800 }});
  c1.chart.timeScale().setVisibleRange({{ from: floor1(t.entry_time) - 60*60, to: floor1(endTs) + 30*60 }});
}}
document.getElementById("btnNext").addEventListener("click", () => renderTrade(currentIndex+1));
document.getElementById("btnPrev").addEventListener("click", () => renderTrade(currentIndex-1));
if (trades.length) renderTrade(0);
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_doc)


def _render_progress_bar(current: int, total: int, start_time: float, signals: int, width: int = 28) -> str:
    """نمایش نوار پیشرفت گرافیکی با درصد، سرعت و زمان باقی‌مانده (ETA) بدون وابستگی اجباری به tqdm."""
    total = max(total, 1)
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(ratio * width)
    bar = "█" * filled + "░" * (width - filled)
    elapsed = max(time.perf_counter() - start_time, 1e-6)
    rate = current / elapsed
    eta_sec = (total - current) / max(rate, 1e-6) if current < total else 0.0
    eta_m, eta_s = divmod(int(eta_sec), 60)
    eta_h, eta_m = divmod(eta_m, 60)
    eta_txt = f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}" if eta_h > 0 else f"{eta_m:02d}:{eta_s:02d}"
    return f"[{bar}] {ratio * 100:6.2f}% ({current}/{total}) | Sig={signals} | {rate:,.0f} bar/s | ETA {eta_txt}"




class BaseNDSBacktestCommand(BaseCommand):
    """کلاس پایه مشترک برای بکتست NDS (اعتبارسنجی OOS، Walk-Forward، هزینه‌ها، رژیم‌ها و گزارش HTML)."""

    def add_common_arguments(self, parser):
        parser.add_argument("--symbol", type=str, default="XAUUSD")
        parser.add_argument("--bars", type=int, default=0)
        parser.add_argument("--step", type=int, default=1)
        parser.add_argument("--cooldown", type=int, default=3)
        parser.add_argument("--allow-overlapping", action="store_true")
        parser.add_argument("--spread-points", type=float, default=0.0, help="اسپرد به واحد قیمت")
        parser.add_argument("--slippage-points", type=float, default=0.0, help="اسلیپیج هر سمت (ورود/خروج)")
        parser.add_argument("--commission-per-lot", type=float, default=0.0, help="کمیسیون رفت‌وبرگشت دلاری هر لوت")
        parser.add_argument("--point-value-per-lot", type=float, default=100.0, help="ارزش 1 واحد قیمت به ازای هر 1 لوت")
        parser.add_argument("--oos-ratio", type=float, default=0.30, help="سهم انتهایی برای Out-of-Sample (مثلاً 0.30)")
        parser.add_argument("--wf-folds", type=int, default=4, help="تعداد فولدهای Walk-Forward")
        parser.add_argument("--train-meta-model", action="store_true", help="آموزش RandomForest در هر فولد Walk-Forward")
        parser.add_argument("--runtime-state", type=str, default=None)
        parser.add_argument("--output", type=str, default="backtest_reports/nds_m30_pro_report.html")
        parser.add_argument("--no-browser", action="store_true")

    def load_candles(self, *args, **options) -> tuple[list[Candle], list[Candle]]:
        raise NotImplementedError

    def _resample_1m_to_30m(self, candles_1m: list[Candle]) -> list[Candle]:
        if not candles_1m:
            return []
        df_1m = pd.DataFrame([
            {
                "dt": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in candles_1m
        ])
        df_1m["dt"] = pd.to_datetime(df_1m["dt"], utc=True)
        df_30m = df_1m.set_index("dt").resample("30min", label="left", closed="left").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna(subset=["open", "high", "low", "close"])
        return [
            Candle(ts.to_pydatetime(), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
            for ts, r in df_30m.iterrows()
        ]

    def handle(self, *args, **options):
        symbol: str = options["symbol"]
        cooldown: int = max(int(options["cooldown"]), 1)
        allow_overlapping: bool = bool(options["allow_overlapping"])
        oos_ratio: float = min(max(float(options["oos_ratio"]), 0.05), 0.50)
        wf_folds: int = max(int(options["wf_folds"]), 2)
        train_meta_model: bool = bool(options["train_meta_model"])
        runtime_state_path: str = options["runtime_state"] or f"backtest_states/nds_runtime_{symbol}_state.json"
        output_path: str = options["output"]
        no_browser: bool = bool(options["no_browser"])

        costs = CostModel(
            spread_points=float(options["spread_points"]),
            slippage_points=float(options["slippage_points"]),
            commission_per_lot=float(options["commission_per_lot"]),
            point_value_per_lot=float(options["point_value_per_lot"]),
        )

        candles_1m, candles_30m = self.load_candles(*args, **options)
        total_1m = len(candles_1m)
        if total_1m < 10:
            raise CommandError("تعداد کندل‌های 1 دقیقه‌ای برای بکتست کافی نیست.")

        oos_start_idx = int(total_1m * (1.0 - oos_ratio))
        oos_split_time_str = candles_1m[oos_start_idx].timestamp.strftime("%Y-%m-%d %H:%M UTC")
        regimes = classify_market_regimes(candles_1m)

        bot = NDSM30Bot(cfg=NDSConfig(trend_timeframe="30Min", entry_timeframe="1Min"), sinks=[])
        trades: list[BacktestTrade] = []
        open_positions: list[tuple[int, BacktestTrade]] = []
        last_signal_bar = -cooldown - 1
        start_time = time.perf_counter()
        htf_ptr, htf_total = 0, len(candles_30m)

        for idx in range(total_1m):
            c_1m = candles_1m[idx]
            now_ts = int(c_1m.timestamp.timestamp())
            open_positions = [
                (e_idx, tr) for e_idx, tr in open_positions
                if not process_open_trade_bar(tr, c_1m, idx, e_idx, costs)
            ]

            while htf_ptr < htf_total and candles_30m[htf_ptr].timestamp <= c_1m.timestamp:
                bot.update_closed_candle(symbol=symbol, timeframe="30Min", candle=candles_30m[htf_ptr], evaluate=True)
                htf_ptr += 1

            bot.last_rejections.clear()
            sigs = bot.update_closed_candle(symbol=symbol, timeframe="1Min", candle=c_1m, evaluate=True)

            progress_step = max(1, min(500, total_1m // 200)) if total_1m >= 200 else 1
            if (idx + 1) % progress_step == 0 or idx == total_1m - 1:
                line = _render_progress_bar(idx + 1, total_1m, start_time, len(trades))
                try:
                    sys.stdout.write(f"\r{line:<96}")
                    sys.stdout.flush()
                except Exception:
                    print(line, flush=True)

            execution_allowed = (allow_overlapping or not open_positions) and (idx - last_signal_bar) >= cooldown
            if sigs and execution_allowed:
                for sig in sigs:
                    if sig is None:
                        continue
                    side_sgn = 1.0 if sig.direction == Direction.LONG else -1.0
                    raw_entry = float(sig.entry_price)
                    eff_entry = raw_entry + side_sgn * float(costs.slippage_points)
                    reg = regimes[idx]
                    split_lbl = "OOS" if idx >= oos_start_idx else "IS"

                    trade_obj = BacktestTrade(
                        trade_id=len(trades) + 1,
                        symbol=symbol,
                        direction=sig.direction.value,
                        entry_time=now_ts,
                        entry_time_str=c_1m.timestamp.strftime("%Y-%m-%d %H:%M"),
                        entry_price=eff_entry,
                        raw_entry_price=raw_entry,
                        stop_loss=float(sig.stop_loss),
                        take_profit=float(sig.take_profit_z),
                        lot_size=float(sig.lot_size),
                        risk_reward=float(sig.risk_reward),
                        hook_type=sig.hook_type or "NDS",
                        cycle_polarity=sig.cycle_polarity.value if sig.cycle_polarity else "UNKNOWN",
                        confirmations=dict(sig.confirmations),
                        math_metrics=dict(sig.math_metrics),
                        notes=list(sig.notes),
                        setup_explanation_fa=build_setup_explanation_fa(sig),
                        split=split_lbl,
                        regime_vol=reg["vol"],
                        regime_trend=reg["trend"],
                        session=reg["session"],
                        chart_annotations=dict(sig.chart_annotations),
                        partial_targets=build_partial_targets_from_signal(sig),
                    )
                    trades.append(trade_obj)
                    open_positions.append((idx, trade_obj))
                    last_signal_bar = idx

        sys.stdout.write("\n")
        self.stdout.write("💾 ذخیره وضعیت انجین و اجرای مراحل اعتبارسنجی...")
        bot.save_runtime_state(runtime_state_path)

        overall_metrics = compute_backtest_metrics(trades)
        is_metrics = compute_backtest_metrics([t for t in trades if t.split == "IS"])
        oos_metrics = compute_backtest_metrics([t for t in trades if t.split == "OOS"])
        self.stdout.write("🔁 اجرای Walk-Forward Validation...")
        wf_result = run_walk_forward_validation(trades, n_folds=wf_folds, train_meta_model=train_meta_model)
        self.stdout.write("🌪️ تحلیل رژیم‌های بازار (Volatility / Trend / Session / Hook)...")
        regime_breakdown = compute_regime_breakdown(trades)
        self.stdout.write("💸 اجرای استرس‌تست هزینه‌ها (0x تا 3x)...")
        cost_stress = compute_cost_stress_test(trades, costs)

        generate_interactive_html_report(
            output_path=output_path,
            symbol=symbol,
            ha_1m=compute_heikin_ashi_series(candles_1m),
            ha_30m=compute_heikin_ashi_series(candles_30m),
            trades=trades,
            overall_metrics=overall_metrics,
            is_metrics=is_metrics,
            oos_metrics=oos_metrics,
            wf_result=wf_result,
            regime_breakdown=regime_breakdown,
            cost_stress=cost_stress,
            oos_split_time_str=oos_split_time_str,
        )
        abs_report = os.path.abspath(output_path)
        self.stdout.write(
            f"\n📌 خلاصه متنی: Total={overall_metrics['net_r']}R (WR={overall_metrics['win_rate_pct']}%, PF={overall_metrics['profit_factor']}, DD={overall_metrics['max_drawdown_pct']}%) | "
            f"IS={is_metrics['net_r']}R | OOS={oos_metrics['net_r']}R | Costs={overall_metrics['total_cost_points']} pts"
        )
        self.stdout.write(self.style.SUCCESS(
            f"✅ گزارش کامل آماده شد: {abs_report} | "
            f"IS={is_metrics['net_r']}R | OOS={oos_metrics['net_r']}R | "
            f"Total={overall_metrics['net_r']}R"
        ))
        if not no_browser:
            webbrowser.open(f"file://{abs_report}")
