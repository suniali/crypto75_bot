from __future__ import annotations

import json
import logging
import math
import os
import csv
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from statistics import NormalDist
from typing import Any, Protocol

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from bot_app.services.mt5_service import _get_broker_spread_price
from nds_bot.dva_ar_engine import DVAARConfig, DVAARRiskEngine

logger = logging.getLogger(__name__)


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class CyclePolarity(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


@dataclass(frozen=True)
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Node:
    index: int
    price: float
    timestamp: datetime
    kind: str  # "HIGH" or "LOW"
    x_coord: float = 0.0
    y_coord: float = 0.0
    pivot_timestamp: datetime | None = None
    confirmed_index: int = -1
    prominence: float = 0.0
    derivative: float = 0.0
    curvature: float = 0.0


@dataclass(frozen=True)
class OpenCycleMarker:
    polarity: CyclePolarity
    start_node: Node
    extreme_node: Node
    target_864: float
    is_closed: bool
    closure_reason: str = "OPEN"


@dataclass(frozen=True)
class SegmentMath:
    """ریاضیات یک سگمنت (T_i یا P_i) شامل ضرایب چندجمله‌ای، طول تابع و خطای باقی‌مانده."""
    name: str
    start_x: float
    end_x: float
    start_price: float
    end_price: float
    poly_degree: int
    poly_coeffs: list[float]
    length_y: float
    duration_x: float
    slope: float
    residual_rmse: float
    corrected_end_price: float


@dataclass
class NDSSequenceState:
    """حافظه ترتیبی چرخه NDS مطابق منطق Pseudo-Sequencing:
    Z -> N1 -> S1 (T1, P1, Symmetry Leg1) -> Pred(T2->N2) -> Pred(P2->S2) -> Pred(T3->N3 Zone)
    """
    direction: Direction
    z_node: Node
    n1_node: Node
    s1_node: Node
    t1_math: SegmentMath
    p1_math: SegmentMath
    leg1_symmetry: dict[str, float]
    # پیش‌بینی ذخیره شده لگ ۲ (T2 -> N2)
    leg2_prediction: dict[str, Any] | None = None
    # پس از تشکیل N2
    n2_node: Node | None = None
    t2_math: SegmentMath | None = None
    # پیش‌بینی اصلاح تا S2 (P2 -> S2)
    s2_prediction: dict[str, Any] | None = None
    # پس از تشکیل S2
    s2_node: Node | None = None
    p2_math: SegmentMath | None = None
    # پیش‌بینی حرکت تا N3 و محدوده آن
    n3_prediction: dict[str, Any] | None = None
    n3_node: Node | None = None
    stage: str = "LEG1_SYMMETRY_DONE"  # -> N2_PREDICTED -> S2_PREDICTED -> N3_PREDICTED


@dataclass
class NDSConfig:
    trend_timeframe: str = "30Min"
    m30_use_864_target: bool = True
    hook_retrace_ratio: float = 0.86
    hook_remaining_ratio: float = 0.14
    stop_buffer_atr: float = 0.15
    dedupe_signals: bool = True
    poly_degree: int | None = None
    node_prominence_sigma: float = 3.0
    rf_n_estimators: int = 120
    rf_max_depth: int | None = 6
    rf_min_samples_leaf: int = 3
    rf_min_training_samples: int = 24
    rf_validation_fraction: float = 0.20
    rf_random_state: int = 42
    rf_trust_error_norm_max: float = 0.50
    rf_retrain_interval_bars: int = 24
    account_balance: float = 100.0
    risk_per_trade_pct: float = 0.01
    point_value_per_lot: float = 1.0
    current_drawdown_pct: float = 0.0
    max_drawdown_pct: float = 0.10
    loss_to_recover: float = 0.0
    recovery_horizon_trades: int = 5
    tail_risk_atr_mult: float = 0.15
    chart_output_dir: str = "charts"
    render_signal_chart: bool = True


@dataclass
class NDSSignal:
    symbol: str
    timeframe: str
    direction: Direction
    entry_price: float
    stop_loss: float
    take_profit_z: float
    risk_reward: float
    lot_size: float
    cycle_polarity: CyclePolarity
    open_cycles: list[OpenCycleMarker]
    confirmations: dict[str, bool]
    math_metrics: dict[str, float]
    timestamp: datetime
    notes: list[str] = field(default_factory=list)
    chart_annotations: dict[str, Any] = field(default_factory=dict)
    chart_image_path: str | None = None


def compute_atr(candles: list[Candle], period: int | None = None) -> float:
    if len(candles) < 2:
        return 0.0
    trs = [
        max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )
        for i in range(1, len(candles))
    ]
    chosen_period = period if period is not None else int(math.ceil(math.sqrt(len(trs))))
    eff_period = min(max(1, int(chosen_period)), len(trs))
    return float(np.mean(trs[-eff_period:]))


def project_864_retracement(start_price: float, extreme_price: float, polarity: CyclePolarity) -> float:
    move = abs(extreme_price - start_price)
    if polarity == CyclePolarity.POSITIVE:
        return extreme_price - 0.864 * move
    return extreme_price + 0.864 * move


def _select_polynomial_degree(
    values: np.ndarray, min_degree: int = 1, max_degree: int | None = None
) -> tuple[np.ndarray, int] | None:
    y = np.asarray(values, dtype=float).reshape(-1)
    n = int(y.size)
    if n < 4 or not np.all(np.isfinite(y)):
        return None
    lower = max(1, int(min_degree))
    upper = min(n - 2, 8) if max_degree is None else min(n - 2, int(max_degree))
    if upper < lower:
        return None
    x = np.linspace(-1.0, 0.0, n)
    best: tuple[float, np.ndarray, int] | None = None
    for degree in range(lower, upper + 1):
        try:
            design = np.vander(x, N=degree + 1, increasing=False)
            coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
            if rank < degree + 1:
                continue
            residual = y - design @ coeff
            floor = np.finfo(float).eps * max(float(np.dot(y, y)), 1.0)
            rss = max(float(np.dot(residual, residual)), floor)
            bic = n * np.log(rss / n) + (degree + 1) * np.log(n)
            if np.isfinite(bic) and (best is None or bic < best[0]):
                best = (bic, coeff, degree)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    return (best[1], best[2]) if best is not None else None


def _adaptive_derivative_windows(
    values: np.ndarray,
    end_index: int,
    *,
    total_available: int | None = None,
    global_volatility: float | None = None,
) -> list[int]:
    y = np.asarray(values[: end_index + 1], dtype=float)
    available = int(total_available if total_available is not None else y.size)
    if available < 7 or y.size < 7:
        return []
    diffs = np.diff(y)
    if diffs.size >= 4:
        recent_n = min(diffs.size, max(3, int(math.ceil(math.sqrt(available)))))
        recent = diffs[-recent_n:]
        recent_med = float(np.median(np.abs(recent - np.median(recent))))
        global_scale = (
            float(np.median(np.abs(diffs - np.median(diffs))))
            if global_volatility is None
            else float(global_volatility)
        )
        regime_scale = (
            float(np.clip(math.sqrt(global_scale / recent_med), 0.65, 1.65))
            if (global_scale > 1e-12 and recent_med > 1e-12)
            else 1.0
        )
    else:
        regime_scale = 1.0
    base = min(available, max(7, int(round(math.sqrt(available) * regime_scale))))
    raw = (int(round(base * 0.75)), base, int(round(base * 1.35)))
    return sorted({min(available, max(7, x)) for x in raw})


def _local_polynomial_slope(
    values: np.ndarray,
    end_index: int,
    degree: int | None,
    window: int | None = None,
    *,
    total_available: int | None = None,
    global_volatility: float | None = None,
) -> tuple[float, float] | None:
    arr = np.asarray(values, dtype=float)
    if end_index < 0 or end_index >= arr.size:
        return None
    lengths = (
        [int(window)]
        if window is not None
        else _adaptive_derivative_windows(
            arr, end_index, total_available=total_available, global_volatility=global_volatility
        )
    )
    estimates: list[tuple[float, float]] = []
    for length in lengths:
        start = end_index - length + 1
        if start < 0 or length < 7:
            continue
        y = arr[start : end_index + 1]
        if len(y) != length or not np.all(np.isfinite(y)):
            continue
        x = np.linspace(-1.0, 0.0, length)
        try:
            if degree is None:
                selected = _select_polynomial_degree(y, min_degree=1, max_degree=None)
                if selected is None:
                    continue
                coeff, _ = selected
            else:
                coeff = np.polyfit(x, y, min(max(2, int(degree)), length - 1))
            scale = float(max(length - 1, 1))
            d1 = np.polyder(coeff, 1)
            d2 = np.polyder(coeff, 2) if len(coeff) > 2 else np.array([0.0])
            slope = float(np.polyval(d1, 0.0) / scale)
            curvature = float(np.polyval(d2, 0.0) / (scale * scale))
            if math.isfinite(slope) and math.isfinite(curvature):
                estimates.append((slope, curvature))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    if not estimates:
        return None
    return float(np.median([x[0] for x in estimates])), float(np.median([x[1] for x in estimates]))


class AdaptiveNodeDetector:
    def __init__(
        self,
        polynomial_degree: int | None = None,
        derivative_window: int | None = None,
        prominence_sigma: float = 3.0,
    ) -> None:
        if polynomial_degree is not None and int(polynomial_degree) < 1:
            raise ValueError("Node-detection polynomial degree must be a positive integer")
        self.polynomial_degree = polynomial_degree
        self.derivative_window = derivative_window
        self.prominence_sigma = float(max(0.0, prominence_sigma))
        self.candles: list[Candle] = []
        self.estimates: list[tuple[float, float] | None] = []
        self.nodes: list[Node] = []
        self._diff_count = 0
        self._diff_mean = 0.0
        self._diff_m2 = 0.0
        self._pending_kind: str | None = None
        self._pending_price: float | None = None
        self._pending_x: float | None = None
        self._deferred_kind: str | None = None
        self._deferred_price: float | None = None
        self._deferred_x: float | None = None

    def _prominence_threshold(self, closes: np.ndarray, total_available: int, global_vol: float) -> float:
        diffs = np.diff(closes)
        if diffs.size < 4:
            return 0.0
        recent_n = min(diffs.size, max(3, int(math.ceil(math.sqrt(total_available)))))
        recent = diffs[-recent_n:]
        mad = float(np.median(np.abs(recent - np.median(recent))))
        robust_sigma = 1.4826 * mad
        if robust_sigma <= 1e-12:
            robust_sigma = min(max(global_vol * 0.25, 0.0), max(global_vol, 0.0))
        scale = math.sqrt(max(math.log1p(float(recent_n)), 1.0))
        return float(self.prominence_sigma * robust_sigma * scale)

    def update(self, candle: Candle) -> None:
        if self.candles and candle.timestamp <= self.candles[-1].timestamp:
            raise ValueError("AdaptiveNodeDetector requires strictly increasing candle timestamps")
        previous_close = self.candles[-1].close if self.candles else None
        self.candles.append(candle)
        i = len(self.candles) - 1
        if previous_close is not None:
            delta = float(candle.close - previous_close)
            self._diff_count += 1
            delta_mean = delta - self._diff_mean
            self._diff_mean += delta_mean / self._diff_count
            self._diff_m2 += delta_mean * (delta - self._diff_mean)
        if i < 6:
            self.estimates.append(None)
            return

        total_available = len(self.candles)
        tail_size = min(total_available, max(7, int(math.ceil(2.35 * math.sqrt(total_available))) + 2))
        tail_candles = self.candles[-tail_size:]
        closes = np.fromiter((c.close for c in tail_candles), dtype=float, count=len(tail_candles))
        global_vol = math.sqrt(max(self._diff_m2 / max(self._diff_count, 1), 0.0))
        fit = _local_polynomial_slope(
            closes, len(closes) - 1, self.polynomial_degree, self.derivative_window,
            total_available=total_available, global_volatility=global_vol,
        )
        self.estimates.append(fit)

        def _extend_candidate(kind: str | None, price: float | None, x_coord: float | None):
            if kind == "HIGH" and price is not None and candle.high > price:
                return float(candle.high), float(i)
            if kind == "LOW" and price is not None and candle.low < price:
                return float(candle.low), float(i)
            return price, x_coord

        self._pending_price, self._pending_x = _extend_candidate(self._pending_kind, self._pending_price, self._pending_x)
        self._deferred_price, self._deferred_x = _extend_candidate(self._deferred_kind, self._deferred_price, self._deferred_x)

        if fit is not None and len(self.estimates) >= 2 and self.estimates[-2] is not None:
            d0, _ = self.estimates[-2]
            d1, curvature = fit
            kind = "HIGH" if (d0 > 0.0 and d1 <= 0.0 and curvature < 0.0) else (
                "LOW" if (d0 < 0.0 and d1 >= 0.0 and curvature > 0.0) else None
            )
            if kind is not None:
                denom = abs(d0) + abs(d1)
                frac = abs(d0) / denom if denom > 1e-15 else 0.5
                x_root = float((i - 1) + frac)
                left = max(0, int(math.floor(x_root)) - 1)
                right = min(i, int(math.ceil(x_root)) + 1)
                bracket = self.candles[left : right + 1]
                if kind == "HIGH":
                    offset = max(range(len(bracket)), key=lambda j: bracket[j].high)
                    price = float(bracket[offset].high)
                else:
                    offset = min(range(len(bracket)), key=lambda j: bracket[j].low)
                    price = float(bracket[offset].low)
                x_root = float(left + int(offset))
                if self._pending_kind is None:
                    self._pending_kind, self._pending_price, self._pending_x = kind, price, x_root
                elif kind == self._pending_kind:
                    improves = price > float(self._pending_price) if kind == "HIGH" else price < float(self._pending_price)
                    if improves:
                        self._pending_price, self._pending_x = price, x_root
                    self._deferred_kind = self._deferred_price = self._deferred_x = None
                elif self._deferred_kind is None or self._deferred_kind == kind:
                    self._deferred_kind = kind
                    if self._deferred_price is None:
                        self._deferred_price, self._deferred_x = price, x_root
                    else:
                        improves = price > self._deferred_price if kind == "HIGH" else price < self._deferred_price
                        if improves:
                            self._deferred_price, self._deferred_x = price, x_root
                else:
                    self._pending_kind, self._pending_price, self._pending_x = kind, price, x_root
                    self._deferred_kind = self._deferred_price = self._deferred_x = None

        if self._pending_kind is None or self._pending_price is None or self._pending_x is None:
            return
        threshold = self._prominence_threshold(closes, total_available, global_vol)
        reversal = (
            float(self._pending_price - candle.close)
            if self._pending_kind == "HIGH"
            else float(candle.close - self._pending_price)
        )
        if reversal + 1e-12 < threshold:
            return

        pivot_i = min(max(int(round(float(self._pending_x))), 0), len(self.candles) - 1)
        pivot_bar = self.candles[pivot_i]
        slope_now = float(fit[0]) if fit is not None else 0.0
        curvature_now = float(fit[1]) if fit is not None else 0.0
        self.nodes.append(
            Node(
                len(self.nodes) + 1, float(self._pending_price), candle.timestamp,
                self._pending_kind, float(pivot_i), float(self._pending_price),
                pivot_bar.timestamp, int(i), float(reversal), slope_now, curvature_now,
            )
        )
        self._pending_kind, self._pending_price, self._pending_x = (
            self._deferred_kind, self._deferred_price, self._deferred_x
        )
        self._deferred_kind = self._deferred_price = self._deferred_x = None

    @property
    def highs(self) -> list[Node]:
        return [n for n in self.nodes if n.kind == "HIGH"]

    @property
    def lows(self) -> list[Node]:
        return [n for n in self.nodes if n.kind == "LOW"]

    @property
    def open_cycles(self) -> list[OpenCycleMarker]:
        result: list[OpenCycleMarker] = []
        for a, b in zip(self.nodes, self.nodes[1:]):
            if a.kind == "LOW" and b.kind == "HIGH" and b.price > a.price:
                polarity = CyclePolarity.POSITIVE
            elif a.kind == "HIGH" and b.kind == "LOW" and b.price < a.price:
                polarity = CyclePolarity.NEGATIVE
            else:
                continue
            result.append(
                OpenCycleMarker(polarity, a, b, float(project_864_retracement(a.price, b.price, polarity)), False, "OPEN")
            )
        return result

    def snapshot(self) -> dict[str, Any]:
        highs, lows = self.highs, self.lows
        return {
            "latest_high": highs[-1] if highs else None,
            "previous_high": highs[-2] if len(highs) >= 2 else None,
            "latest_low": lows[-1] if lows else None,
            "previous_low": lows[-2] if len(lows) >= 2 else None,
            "high_count": len(highs),
            "low_count": len(lows),
            "latest_nodes": tuple(self.nodes[-3:]),
        }


def _build_causal_node_snapshots(
    candles: list[Candle] | None,
    polynomial_degree: int | None = None,
    derivative_window: int | None = None,
    node_prominence_sigma: float = 3.0,
) -> list[dict[str, Any]]:
    if not candles:
        return []
    detector = AdaptiveNodeDetector(polynomial_degree, derivative_window, node_prominence_sigma)
    snapshots: list[dict[str, Any]] = []
    for candle in candles:
        detector.update(candle)
        snapshots.append(detector.snapshot())
    return snapshots


class RandomForestNDSModel:
    """چندجمله‌ای (Least Squares) برای مدل‌سازی مسیر + Random Forest برای یادگیری و اصلاح خطای باقی‌مانده."""

    def __init__(
        self,
        poly_degree: int | None = None,
        n_estimators: int = 120,
        max_depth: int | None = 6,
        min_samples_leaf: int = 3,
        min_training_samples: int = 24,
        validation_fraction: float = 0.20,
        random_state: int = 42,
        node_prominence_sigma: float = 3.0,
        trust_error_norm_max: float = 0.50,
    ) -> None:
        self._adaptive_poly_degree = poly_degree is None
        if poly_degree is not None and int(poly_degree) < 1:
            raise ValueError("Polynomial degree must be a positive integer")
        self.poly_degree = None if poly_degree is None else int(poly_degree)
        self.n_estimators = max(10, int(n_estimators))
        self.max_depth = max_depth
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.min_training_samples = max(8, int(min_training_samples))
        self.validation_fraction = float(np.clip(validation_fraction, 0.10, 0.40))
        self.random_state = int(random_state)
        self.node_prominence_sigma = float(max(0.0, node_prominence_sigma))
        self.trust_error_norm_max = float(max(0.0, trust_error_norm_max))
        self.alpha: np.ndarray | None = None
        self.model: RandomForestRegressor | None = None
        self.last_mse: float = 0.0
        self.last_error_norm: float = float("inf")
        self.trained_steps: int = 0
        self.validation_samples: int = 0
        self.feature_count: int = 0
        self._t0: float = 0.0
        self._span: float = 1.0
        self._feature_span: float = 1.0
        self._snap_cache_key: tuple[int, datetime, datetime] | None = None
        self._snap_cache_val: list[dict[str, Any]] | None = None
        self._snap_cache: dict[tuple[int, datetime, datetime], list[dict[str, Any]]] = {}
        self._feat_row_cache: dict[tuple[int, datetime, float], np.ndarray] = {}

    def _poly_matrix(self, t_norm: np.ndarray) -> np.ndarray:
        return np.column_stack([t_norm ** d for d in range((self.poly_degree or 5) + 1)])

    @property
    def trusted(self) -> bool:
        return (
            self.model is not None
            and math.isfinite(self.last_error_norm)
            and self.last_error_norm <= self.trust_error_norm_max
        )

    def fit_least_squares(self, t_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        y_arr = np.asarray(y_vals, dtype=float).reshape(-1)
        self._t0 = float(t_arr[0])
        self._span = max(float(t_arr[-1] - t_arr[0]), 1.0)
        self._feature_span = self._span
        if self._adaptive_poly_degree or self.poly_degree is None:
            selected = _select_polynomial_degree(y_arr, min_degree=1, max_degree=None)
            if selected is None:
                # fallback برای سگمنت‌های کوتاه (حداقل خطی)
                self.poly_degree = 1
            else:
                self.poly_degree = selected[1]
        degree = int(min(self.poly_degree, max(1, t_arr.size - 1)))
        self.poly_degree = degree
        x = (t_arr - self._t0) / self._span
        design = np.column_stack([x ** d for d in range(degree + 1)])
        coef, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
        self.alpha = coef
        return coef

    def _poly_predict(self, t_vals: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        if self.alpha is None:
            return np.zeros(t_arr.size, dtype=float)
        norm = (t_arr - self._t0) / max(self._span, 1.0)
        return self._poly_matrix(norm) @ self.alpha

    def _feature_row(
        self,
        target_index: int,
        history_prices: np.ndarray,
        history_candles: list[Candle] | None,
        feature_span: float,
        node_snapshots: list[dict[str, Any]] | None = None,
        node_snapshot: dict[str, Any] | None = None,
    ) -> np.ndarray:
        prices = np.asarray(history_prices, dtype=float).reshape(-1)
        prices = prices[np.isfinite(prices)]
        px = float(prices[-1]) if prices.size else 0.0
        scale = max(abs(px), 1e-9)
        returns = np.diff(np.log(np.maximum(prices, 1e-12))) if prices.size >= 2 else np.array([], dtype=float)
        history_size = max(int(prices.size), 1)
        lags = [max(1, int(round(history_size ** p))) for p in (0.10, 0.18, 0.26, 0.34, 0.42, 0.50)]
        wins = [max(2, int(round(history_size ** p))) for p in (0.25, 0.40, 0.55)]
        feats: list[float] = [float(target_index / max(feature_span, 1.0))]
        for lag in lags:
            if prices.size > lag and prices[-1 - lag] > 0 and px > 0:
                feats.append(float(np.log(px / prices[-1 - lag])))
            else:
                feats.append(0.0)
        for win in wins:
            r = returns[-win:]
            feats.append(float(np.std(r)) if r.size >= 2 else 0.0)
            feats.append(float(np.mean(np.abs(r))) if r.size else 0.0)
        for win in wins:
            w = prices[-win:]
            if w.size >= 2:
                feats.append(float(np.polyfit(np.arange(w.size, dtype=float), w, 1)[0]) / scale)
            else:
                feats.append(0.0)
        history_candles = history_candles or []
        if history_candles and px != 0.0:
            c = history_candles[-1]
            vols = np.asarray([max(float(x.volume), 0.0) for x in history_candles[-8:]], dtype=float)
            med_vol = float(np.median(vols)) if vols.size else 0.0
            feats.extend([
                max(float(c.high - c.low), 0.0) / scale,
                float(c.close - c.open) / scale,
                float(c.high - max(c.open, c.close)) / scale,
                float(min(c.open, c.close) - c.low) / scale,
                float(c.volume / med_vol) if med_vol > 0 else 0.0,
                float(np.mean(vols) / med_vol) if med_vol > 0 else 0.0,
            ])
        else:
            feats.extend([0.0] * 6)
        snap = node_snapshot or (node_snapshots[target_index - 1] if node_snapshots and 0 < target_index <= len(node_snapshots) else {})
        lh, ph, ll, pl = snap.get("latest_high"), snap.get("previous_high"), snap.get("latest_low"), snap.get("previous_low")
        hist_len = max(len(history_candles), 1)
        feats.extend([
            (px - lh.price) / scale if lh else 0.0,
            (px - ll.price) / scale if ll else 0.0,
            (lh.price - ph.price) / scale if (lh and ph) else 0.0,
            (ll.price - pl.price) / scale if (ll and pl) else 0.0,
            (len(history_candles) - 1 - lh.x_coord) / hist_len if lh else 1.0,
            (len(history_candles) - 1 - ll.x_coord) / hist_len if ll else 1.0,
            0.0,
            float(snap.get("high_count", 0)),
            float(snap.get("low_count", 0)),
        ])
        row = np.asarray(feats, dtype=float)
        row[~np.isfinite(row)] = 0.0
        return row

    def _causal_snapshots(self, candles: list[Candle] | None) -> list[dict[str, Any]] | None:
        if not candles:
            return None
        key = (len(candles), candles[0].timestamp, candles[-1].timestamp)
        cached = self._snap_cache.get(key)
        if cached is not None:
            self._snap_cache_key, self._snap_cache_val = key, cached
            return cached
        snapshots = _build_causal_node_snapshots(
            candles, node_prominence_sigma=self.node_prominence_sigma
        )
        self._snap_cache[key] = snapshots
        # نگه‌داری چند مسیر فعال (تاریخچه کامل + سگمنت‌های T1/T2) بدون رشد نامحدود حافظه
        if len(self._snap_cache) > 8:
            oldest = next(iter(self._snap_cache))
            self._snap_cache.pop(oldest, None)
        self._snap_cache_key, self._snap_cache_val = key, snapshots
        return snapshots

    def train_step(self, t_vals: np.ndarray, y_vals: np.ndarray, candles: list[Candle] | None = None) -> float:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        y_arr = np.asarray(y_vals, dtype=float).reshape(-1)
        n = min(t_arr.size, y_arr.size)
        if n < 4:
            self.last_mse, self.last_error_norm = 0.0, float("inf")
            return 0.0

        t_arr, y_arr = t_arr[:n], y_arr[:n]
        candle_data = candles[:n] if candles is not None else None
        self.fit_least_squares(t_arr, y_arr)

        # آموزش فقط روی پنجره محلیِ انتهای لگ/مسیر (نه کل تاریخچه N^2)
        window = min(n, max(self.min_training_samples + 8, 64))
        start_i = n - window
        t_win = t_arr[start_i:]
        y_win = y_arr[start_i:]
        base_win = self._poly_predict(t_win)
        res_win = y_win - base_win

        if res_win.size < 8:
            self.model = None
            self.last_mse = float(np.mean(res_win ** 2)) if res_win.size else 0.0
            self.last_error_norm = float("inf")
            self.trained_steps += 1
            return self.last_mse

        # آموزش باید دقیقاً همان بردار ویژگی 31بعدیِ مسیر predict را بسازد؛
        # نسخه قبلی مدل را با 4 ویژگی fit می‌کرد اما predict با 31 ویژگی صدا می‌زد.
        # برای جلوگیری از نشت آینده، هر ردیف فقط از پیشوند داده تا همان کندل استفاده می‌کند.
        snaps = self._causal_snapshots(candle_data)
        feature_rows: list[np.ndarray] = []
        for j in range(len(t_win)):
            global_j = start_i + j
            snap = snaps[global_j - 1] if snaps is not None and global_j > 0 and global_j - 1 < len(snaps) else {}
            prefix_prices = y_arr[: global_j + 1]
            prefix_candles = candle_data[: global_j + 1] if candle_data else None
            feature_rows.append(self._feature_row(
                int(round(t_win[j])), prefix_prices, prefix_candles, self._feature_span,
                node_snapshot=snap,
            ))
        X_leg = np.vstack(feature_rows)
        self.feature_count = int(X_leg.shape[1])

        split = max(4, int(np.floor(len(t_win) * (1.0 - self.validation_fraction))))
        split = min(split, len(t_win) - 2)

        self.model = RandomForestRegressor(
            n_estimators=min(self.n_estimators, 60),
            max_depth=min(self.max_depth or 4, 4),
            min_samples_leaf=max(self.min_samples_leaf, 2),
            random_state=self.random_state,
            n_jobs=1,
            max_features="sqrt",
        ).fit(X_leg[:split], res_win[:split])

        val_pred = base_win[split:] + self.model.predict(X_leg[split:])
        errs = y_win[split:] - val_pred
        self.last_mse = float(np.mean(errs ** 2))
        self.last_error_norm = float(np.sqrt(self.last_mse) / max(float(np.std(y_win[split:])), 1e-9))
        self.validation_samples = int(len(errs))
        self.trained_steps += 1
        return self.last_mse

    def predict_leg_correction(self, leg_candles: list[Candle], poly_end_price: float) -> float:
        if not self.trusted or len(leg_candles) < 2:
            return float(poly_end_price)
        if getattr(self.model, "n_features_in_", self.feature_count) != self.feature_count:
            return float(poly_end_price)
        closes = np.asarray([c.close for c in leg_candles], dtype=float)
        snaps = self._causal_snapshots(leg_candles)
        snap = snaps[-1] if snaps else {}
        x_row = self._feature_row(
            len(closes), closes, leg_candles, self._feature_span, node_snapshot=snap
        ).reshape(1, -1)
        corr = float(self.model.predict(x_row)[0])
        return float(poly_end_price + corr)
    
    def predict(
        self,
        t_vals: np.ndarray,
        y_vals: np.ndarray | None = None,
        candles: list[Candle] | None = None,
        node_snapshot: dict[str, Any] | None = None,
    ) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        if t_arr.size == 0:
            return np.array([], dtype=float)
        if self.alpha is None and y_vals is not None and len(y_vals):
            self.fit_least_squares(np.arange(len(y_vals), dtype=float), np.asarray(y_vals, dtype=float))
        base = self._poly_predict(t_arr)
        if (not self.trusted or y_vals is None or len(y_vals) == 0
                or getattr(self.model, "n_features_in_", self.feature_count) != self.feature_count):
            return base
        y_arr = np.asarray(y_vals, dtype=float).reshape(-1)
        snaps = self._causal_snapshots(candles) if (candles and node_snapshot is None) else None
        inference_snapshot = node_snapshot or (snaps[-1] if snaps else None)
        feats = np.vstack([
            self._feature_row(int(round(t)), y_arr, candles, self._feature_span,
                              node_snapshot=inference_snapshot)
            for t in t_arr
        ])
        return base + self.model.predict(feats)

    def save_state(self, file_path: str) -> None:
        import joblib

        target = file_path if file_path.endswith(".joblib") else f"{file_path}.joblib"
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        joblib.dump({
            "poly_degree": self.poly_degree, "adaptive_poly_degree": self._adaptive_poly_degree,
            "alpha": self.alpha, "model": self.model, "last_mse": self.last_mse,
            "last_error_norm": self.last_error_norm, "trained_steps": self.trained_steps,
            "validation_samples": self.validation_samples, "feature_count": self.feature_count,
            "t0": self._t0, "span": self._span, "feature_span": self._feature_span,
            "node_prominence_sigma": self.node_prominence_sigma,
            "trust_error_norm_max": self.trust_error_norm_max,
        }, target)

    def load_state(self, file_path: str) -> bool:
        import joblib

        target = file_path if file_path.endswith(".joblib") else f"{file_path}.joblib"
        if not os.path.exists(target):
            return False
        state = joblib.load(target)
        self.poly_degree = state.get("poly_degree")
        self._adaptive_poly_degree = bool(state.get("adaptive_poly_degree", self.poly_degree is None))
        self.alpha, self.model = state.get("alpha"), state.get("model")
        self.last_mse = float(state.get("last_mse", 0.0))
        self.last_error_norm = float(state.get("last_error_norm", float("inf")))
        self.trained_steps = int(state.get("trained_steps", 0))
        self.validation_samples = int(state.get("validation_samples", 0))
        self.feature_count = int(state.get("feature_count", 0))
        self._t0, self._span, self._feature_span = (
            float(state.get("t0", 0.0)), float(state.get("span", 1.0)), float(state.get("feature_span", 1.0))
        )
        self.node_prominence_sigma = float(state.get("node_prominence_sigma", self.node_prominence_sigma))
        self.trust_error_norm_max = float(state.get("trust_error_norm_max", self.trust_error_norm_max))
        # مدل‌های قدیمی با تعداد ویژگی متفاوت قابل اعتماد نیستند و در مسیر پیش‌بینی نادیده گرفته می‌شوند.
        return True


def fit_segment_polynomial_with_error_correction(
    name: str,
    candles: list[Candle],
    start_node: Node,
    end_node: Node,
    rf_model: RandomForestNDSModel,
    fixed_degree: int | None = None,
) -> SegmentMath:
    i0 = max(0, min(len(candles) - 1, int(round(start_node.x_coord))))
    i1 = max(0, min(len(candles) - 1, int(round(end_node.x_coord))))
    if i1 <= i0:
        i1 = min(len(candles) - 1, i0 + 1)

    seg_candles = candles[i0 : i1 + 1]
    t_seg = np.arange(i0, i1 + 1, dtype=float)
    y_seg = np.array([c.close for c in seg_candles], dtype=float)
    # همیشه یک مسیر پایه برای خروجی چندجمله‌ای داشته باش؛
    # در سگمنت‌های کوتاه‌تر از ۴ کندل، برازش چندجمله‌ای انجام نمی‌شود.
    y_hat_poly = y_seg.copy()

    if len(y_seg) >= 4:
        selected = (
            _select_polynomial_degree(y_seg, min_degree=1, max_degree=None)
            if fixed_degree is None
            else None
        )
        if selected is not None:
            poly_coeffs_arr, poly_deg = selected
        else:
            poly_deg = int(min(max(1, fixed_degree or 1), len(y_seg) - 1))
            x_norm = (t_seg - t_seg[0]) / max(float(t_seg[-1] - t_seg[0]), 1.0)
            design = np.column_stack([x_norm ** d for d in range(poly_deg + 1)])
            poly_coeffs_arr, _, _, _ = np.linalg.lstsq(design, y_seg, rcond=None)
            x_eval = np.linspace(-1.0, 0.0, len(y_seg))
            y_hat_poly = np.vander(x_eval, N=poly_deg + 1, increasing=False) @ poly_coeffs_arr
            residuals = y_seg - y_hat_poly
            rmse = float(np.sqrt(np.mean(residuals ** 2)))
            poly_coeffs = [float(c) for c in poly_coeffs_arr]
        if selected is not None:
            x_eval = np.linspace(-1.0, 0.0, len(y_seg))
            y_hat_poly = np.vander(x_eval, N=poly_deg + 1, increasing=False) @ poly_coeffs_arr
            rmse = float(np.sqrt(np.mean((y_seg - y_hat_poly) ** 2)))
            poly_coeffs = [float(c) for c in poly_coeffs_arr]
    else:
        rmse = 0.0
        poly_coeffs = [float(y_seg[0]), float((y_seg[-1] - y_seg[0]) / max(len(y_seg) - 1, 1))]
        poly_deg = 1

    corrected_end = float(end_node.price)
    if rf_model.model is not None and len(seg_candles) >= 2:
        poly_end = float(y_hat_poly[-1]) if len(y_hat_poly) else float(end_node.price)
        rf_corr_end = rf_model.predict_leg_correction(seg_candles, poly_end)
        corrected_end = float(0.5 * end_node.price + 0.5 * rf_corr_end)

    duration_x = float(max(end_node.x_coord - start_node.x_coord, 1.0))
    length_y = float(abs(end_node.price - start_node.price))
    slope = float((end_node.price - start_node.price) / duration_x)

    return SegmentMath(
        name=name,
        start_x=float(start_node.x_coord),
        end_x=float(end_node.x_coord),
        start_price=float(start_node.price),
        end_price=float(end_node.price),
        poly_degree=poly_deg,
        poly_coeffs=poly_coeffs,
        length_y=length_y,
        duration_x=duration_x,
        slope=slope,
        residual_rmse=rmse,
        corrected_end_price=corrected_end,
    )


def compute_leg1_symmetry(
    z_node: Node,
    n1_node: Node,
    s1_node: Node,
    t1_math: SegmentMath,
    p1_math: SegmentMath,
    retrace_ratio: float = 0.86,
) -> dict[str, float]:
    """
    محاسبه تقارن لگ ۱ پس از Z -> N1 -> S1:
    - طول حرکت T1 (Z->N1) و نسبت اصلاح P1 (N1->S1)
    - محاسبه هوک: H_retrace = 0.86 * H و باقی‌مانده 0.14 * H
    - محاسبه تقارن قیمتی و زمانی (Symmetry Targets)
    """
    L1 = t1_math.length_y
    P1_len = p1_math.length_y
    retrace_pct = float(P1_len / max(L1, 1e-9))
    remaining_ratio = 1.0 - retrace_ratio

    is_up = n1_node.price > z_node.price
    sign = 1.0 if is_up else -1.0

    # نقطه ورود اصلاحی بر اساس قاعده 86% روی طول اصلاح‌شده T1
    L1_corr = abs(t1_math.corrected_end_price - z_node.price)
    entry_86 = float(t1_math.corrected_end_price - sign * retrace_ratio * L1_corr)
    first_target = float(entry_86 + sign * L1_corr)
    final_sym_target = float(entry_86 + sign * 2.0 * L1_corr)

    # تقارن زمانی و یک‌سوم روند (T = T/3 + T/3 + T/3)
    sym_n2_x = float(s1_node.x_coord + t1_math.duration_x)
    sym_n2_price = float(s1_node.price + sign * L1_corr)

    return {
        "L1": float(L1),
        "L1_corrected": float(L1_corr),
        "P1_len": float(P1_len),
        "P1_retrace_ratio": retrace_pct,
        "hook_86_price": entry_86,
        "hook_remaining_14": float(remaining_ratio * L1_corr),
        "sym_first_target": first_target,
        "sym_final_target": final_sym_target,
        "sym_n2_price": sym_n2_price,
        "sym_n2_x": sym_n2_x,
        "t1_third": float(L1_corr / 3.0),
    }


def predict_leg2_n2(
    candles: list[Candle],
    s1_node: Node,
    leg1_symmetry: dict[str, float],
    rf_model: RandomForestNDSModel,
    direction: Direction,
) -> dict[str, Any]:
    """
    محاسبه حرکت T2 تا N2 با چندجمله‌ای + رفع خطای RandomForest و ذخیره به عنوان پیش‌بینی لگ ۲.
    """
    sign = 1.0 if direction == Direction.SHORT else -1.0
    # نکته: در ساختار SHORT (Z(LOW)->N1(HIGH)->S1(LOW)->N2(HIGH)->S2(LOW)->N3(HIGH))،
    # لگ صعودی T2 به سمت بالا حرکت می‌کند تا N2 را بسازد.
    target_x = max(float(len(candles)), float(leg1_symmetry["sym_n2_x"]))
    closes = np.array([c.close for c in candles], dtype=float)
    rf_n2 = float(rf_model.predict(np.array([target_x]), closes, candles)[0])
    sym_n2 = float(leg1_symmetry["sym_n2_price"])

    # ترکیب تقارن لگ ۱ با خروجی چندجمله‌ای + رفع خطای RandomForest
    predicted_n2 = float(0.5 * sym_n2 + 0.5 * rf_n2) if rf_model.trusted else sym_n2
    if sign > 0 and predicted_n2 <= s1_node.price:
        predicted_n2 = sym_n2
    elif sign < 0 and predicted_n2 >= s1_node.price:
        predicted_n2 = sym_n2

    err_band = max(float(rf_model.last_mse ** 0.5) if rf_model.last_mse > 0 else 0.0, 0.0)
    return {
        "predicted_n2_price": predicted_n2,
        "predicted_n2_x": target_x,
        "sym_n2_price": sym_n2,
        "poly_rf_n2_price": rf_n2,
        "error_band": err_band,
        "rf_error_norm": float(rf_model.last_error_norm),
    }


def predict_pullback_s2(
    n2_node: Node,
    s1_node: Node,
    t2_math: SegmentMath,
    p1_math: SegmentMath,
    direction: Direction,
    retrace_ratio: float = 0.86,
) -> dict[str, Any]:
    """
    پس از تشکیل N2، اصلاح تا S2 (P2) را بر اساس تقارن P1 و قاعده هوک 86% محاسبه و پیش‌بینی می‌کند.
    """
    L2 = t2_math.length_y
    is_bullish_t2 = n2_node.price > s1_node.price
    retrace_sign = -1.0 if is_bullish_t2 else 1.0

    pred_s2_86 = float(n2_node.price + retrace_sign * retrace_ratio * L2)
    pred_s2_sym_p1 = float(n2_node.price + retrace_sign * p1_math.length_y)
    predicted_s2 = float(0.5 * pred_s2_86 + 0.5 * pred_s2_sym_p1)
    predicted_s2_x = float(n2_node.x_coord + p1_math.duration_x)

    return {
        "predicted_s2_price": predicted_s2,
        "predicted_s2_86": pred_s2_86,
        "predicted_s2_sym_p1": pred_s2_sym_p1,
        "predicted_s2_x": predicted_s2_x,
        "L2": float(L2),
    }


def predict_leg3_n3_zone(
    candles: list[Candle],
    z_node: Node,
    n1_node: Node,
    s1_node: Node,
    n2_node: Node,
    s2_node: Node,
    t1_math: SegmentMath,
    t2_math: SegmentMath,
    rf_model: RandomForestNDSModel,
    direction: Direction,
    atr: float,
) -> dict[str, Any]:
    """
    پس از تشکیل S2، حرکت T3 تا N3 (یا S3 در سناریوی معکوس) و محدوده دقیق N3 را محاسبه می‌کند.
    """
    sign = 1.0 if direction == Direction.SHORT else -1.0
    # میانگین طول حرکتی تقارن لگ ۱ و لگ ۲
    avg_leg_len = 0.5 * (t1_math.length_y + t2_math.length_y)
    avg_leg_dur = 0.5 * (t1_math.duration_x + t2_math.duration_x)

    target_x = float(s2_node.x_coord + avg_leg_dur)
    closes = np.array([c.close for c in candles], dtype=float)
    rf_n3 = float(rf_model.predict(np.array([target_x]), closes, candles)[0])
    sym_n3 = float(s2_node.price + sign * avg_leg_len)
    sym_n3_t2 = float(s2_node.price + sign * t2_math.length_y)

    # برآورد نهایی N3 با ترکیب تقارن و مدل چندجمله‌ای + RandomForest
    predicted_n3 = (
        float(0.45 * sym_n3 + 0.35 * sym_n3_t2 + 0.20 * rf_n3)
        if rf_model.trusted else float(0.5 * sym_n3 + 0.5 * sym_n3_t2)
    )
    rmse = math.sqrt(max(rf_model.last_mse, 0.0))
    zone_half_width = max(rmse, 0.25 * atr, 0.05 * avg_leg_len)

    n3_zone_low = float(predicted_n3 - zone_half_width)
    n3_zone_high = float(predicted_n3 + zone_half_width)
    distance_z_to_n3 = float(abs(predicted_n3 - z_node.price))
    projected_864 = float(predicted_n3 - sign * 0.864 * distance_z_to_n3)
    final_target = float(z_node.price + sign * 0.136 * distance_z_to_n3)

    return {
        "predicted_n3_price": predicted_n3,
        "predicted_n3_x": target_x,
        "n3_zone_low": n3_zone_low,
        "n3_zone_high": n3_zone_high,
        "zone_half_width": float(zone_half_width),
        "sym_n3_avg": sym_n3,
        "sym_n3_t2": sym_n3_t2,
        "poly_rf_n3_price": rf_n3,
        "distance_z_to_n3": distance_z_to_n3,
        "projected_864": projected_864,
        "final_target_z_to_terminal": final_target,
    }


def render_nds_analysis_chart(
    symbol: str,
    timeframe: str,
    candles: list[Candle],
    seq_state: NDSSequenceState,
    signal: NDSSignal,
    output_dir: str = "charts",
) -> str | None:
    """رسم تصویر کامل جزئیات تحلیل NDS، تقارن لگ ۱، پیش‌بینی‌های N2/S2 و محدوده N3."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except Exception as exc:
        logger.warning("matplotlib unavailable, skipping chart rendering: %s", exc)
        return None

    os.makedirs(output_dir, exist_ok=True)
    ts_tag = signal.timestamp.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"NDS_{symbol}_{timeframe}_{signal.direction.value}_{ts_tag}.png")

    closes = [c.close for c in candles]
    xs = list(range(len(candles)))

    fig, ax = plt.subplots(figsize=(13, 7), dpi=130)
    ax.set_facecolor("#0f172a")
    fig.patch.set_facecolor("#0f172a")
    ax.plot(xs, closes, color="#94a3b8", linewidth=1.2, alpha=0.85, label="Close Price")

    # نقاط واقعی Z, N1, S1, N2, S2
    nodes_pts = [
        ("Z", seq_state.z_node, "#38bdf8"),
        ("N1", seq_state.n1_node, "#22c55e"),
        ("S1", seq_state.s1_node, "#f59e0b"),
    ]
    if seq_state.n2_node is not None:
        nodes_pts.append(("N2", seq_state.n2_node, "#22c55e"))
    if seq_state.s2_node is not None:
        nodes_pts.append(("S2", seq_state.s2_node, "#f59e0b"))

    path_x = [n.x_coord for _, n, _ in nodes_pts]
    path_y = [n.price for _, n, _ in nodes_pts]
    ax.plot(path_x, path_y, color="#e2e8f0", linewidth=2.0, linestyle="-", label="Confirmed Structure")

    for label, node, color in nodes_pts:
        ax.scatter([node.x_coord], [node.price], color=color, s=75, zorder=5)
        ax.annotate(
            f"{label}\n{node.price:.2f}",
            (node.x_coord, node.price),
            textcoords="offset points",
            xytext=(0, 10 if node.kind == "HIGH" else -22),
            ha="center",
            color=color,
            fontsize=8.5,
            fontweight="bold",
        )

    # نمایش پیش‌بینی لگ ۲ (N2)
    if seq_state.leg2_prediction:
        p_n2 = seq_state.leg2_prediction
        ax.scatter([p_n2["predicted_n2_x"]], [p_n2["predicted_n2_price"]], marker="x", color="#a855f7", s=90, zorder=6, label="Pred N2 (Poly+RF)")
        ax.plot(
            [seq_state.s1_node.x_coord, p_n2["predicted_n2_x"]],
            [seq_state.s1_node.price, p_n2["predicted_n2_price"]],
            color="#a855f7", linestyle="--", linewidth=1.3, alpha=0.85,
        )

    # نمایش پیش‌بینی اصلاح S2
    if seq_state.s2_prediction and seq_state.n2_node:
        p_s2 = seq_state.s2_prediction
        ax.scatter([p_s2["predicted_s2_x"]], [p_s2["predicted_s2_price"]], marker="D", color="#fb923c", s=65, zorder=6, label="Pred S2 (Hook 86%)")

    # نمایش پیش‌بینی N3 و محدوده آن (Zone)
    if seq_state.n3_prediction and seq_state.s2_node:
        p_n3 = seq_state.n3_prediction
        n3_x = p_n3["predicted_n3_x"]
        n3_y = p_n3["predicted_n3_price"]
        z_low = p_n3["n3_zone_low"]
        z_high = p_n3["n3_zone_high"]

        ax.plot(
            [seq_state.s2_node.x_coord, n3_x],
            [seq_state.s2_node.price, n3_y],
            color="#ef4444", linestyle="--", linewidth=1.8, label="Pred T3 -> N3",
        )
        zone_left = min(seq_state.s2_node.x_coord, n3_x - 3)
        zone_width = max(6.0, (n3_x + 4) - zone_left)
        rect = Rectangle(
            (zone_left, z_low), zone_width, max(z_high - z_low, 1e-6),
            facecolor="#ef4444", edgecolor="#fca5a5", alpha=0.22, linewidth=1.4,
            label=f"N3 Zone [{z_low:.2f} - {z_high:.2f}]",
        )
        ax.add_patch(rect)
        ax.scatter([n3_x], [n3_y], color="#ef4444", s=95, zorder=7)
        ax.annotate(
            f"N3 Pred\n{n3_y:.2f}",
            (n3_x, n3_y),
            textcoords="offset points",
            xytext=(12, 6),
            color="#fca5a5",
            fontsize=9,
            fontweight="bold",
        )

    # خطوط ورود، حد ضرر و حد سود
    ax.axhline(signal.entry_price, color="#38bdf8", linestyle=":", linewidth=1.2, label=f"Entry: {signal.entry_price:.2f}")
    ax.axhline(signal.stop_loss, color="#f43f5e", linestyle=":", linewidth=1.2, label=f"SL: {signal.stop_loss:.2f}")
    ax.axhline(signal.take_profit_z, color="#10b981", linestyle="-.", linewidth=1.4, label=f"TP (86.4%): {signal.take_profit_z:.2f}")

    # کادر جزئیات ریاضی
    sym = seq_state.leg1_symmetry
    info_text = (
        f"NDS Analysis | {symbol} ({timeframe}) | {signal.direction.value}\n"
        f"T1 Length (L1): {sym['L1']:.4f} | P1 Retrace: {sym['P1_retrace_ratio']*100:.1f}%\n"
        f"Hook 86%: {sym['hook_86_price']:.4f} | Sym Tgt: {sym['sym_final_target']:.4f}\n"
        f"RF Error Norm: {signal.math_metrics.get('rf_error_norm', 0.0):.3f} | RR: {signal.risk_reward:.2f}"
    )
    ax.text(
        0.015, 0.97, info_text,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=8.5,
        color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#1e293b", edgecolor="#475569", alpha=0.9),
    )

    ax.set_title(f"NDS Sequential Analysis & N3 Zone — {symbol} {timeframe} ({signal.direction.value})", color="#f8fafc", fontsize=12)
    ax.set_xlabel("Candle Index", color="#cbd5e1")
    ax.set_ylabel("Price", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(True, color="#334155", alpha=0.4, linestyle="--")
    ax.legend(loc="lower left", fontsize=8, facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")

    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


class SignalSink(Protocol):
    async def send(self, signal: NDSSignal) -> None: ...


class NDSM30Bot:
    """
    موتور ترتیبی NDS:
    1. حرکت Z -> N1 و اصلاح به S1 -> محاسبه ریاضیات T1 و P1
    2. محاسبه تقارن لگ ۱ (قاعده 0.86 و تقارن زمانی/قیمتی)
    3. با چندجمله‌ای + رفع خطای RandomForest حرکت T2 -> N2 محاسبه و ذخیره می‌شود
    4. پس از تشکیل N2، اصلاح تا S2 (P2) محاسبه و پیش‌بینی می‌شود
    5. پس از تشکیل S2، حرکت T3 -> N3 و محدوده N3 محاسبه می‌شود
    6. سیگنال به همراه تصویر کل جزئیات تحلیل و محدوده N3 ارسال می‌شود
    """

    def __init__(self, cfg: NDSConfig, sinks: list[SignalSink]) -> None:
        self.cfg = cfg
        self.sinks = sinks
        self._signaled: dict[tuple[str, str, str], bool] = {}
        self.last_rejections: dict[str, str] = {}
        self._stream_htf: dict[tuple[str, str], list[Candle]] = {}
        self._stream_htf_node_detectors: dict[tuple[str, str], AdaptiveNodeDetector] = {}
        self._stream_last_eval: dict[tuple[str, str], datetime] = {}
        self._sequence_states: dict[tuple[str, str], NDSSequenceState] = {}
        self._rf_last_node_count: int = 0
        self._last_rf_train_bar_count: int = 0
        self.last_sizing_reason: str = "not_evaluated"
        self.last_sizing_details: dict[str, Any] = {}
        self.diagnostic_history: list[dict[str, Any]] = []
        # Forecast lifecycle: immutable forecasts, matured only by a future confirmed N3 node.
        self.forecast_history: list[dict[str, Any]] = []
        self._forecast_ids: set[str] = set()
        self._forecast_cycle_keys: set[str] = set()
        self._n3_residual_model: RandomForestRegressor | None = None
        self._n3_residual_feature_count: int = 0
        self._n3_residual_trained_samples: int = 0
        self._n3_residual_last_fit_count: int = 0
        self._n3_residual_min_samples: int = 12
        self._n3_residual_train_rows: list[dict[str, Any]] = []
        self.rf_model = RandomForestNDSModel(
            poly_degree=cfg.poly_degree,
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            min_training_samples=cfg.rf_min_training_samples,
            validation_fraction=cfg.rf_validation_fraction,
            random_state=cfg.rf_random_state,
            node_prominence_sigma=cfg.node_prominence_sigma,
            trust_error_norm_max=cfg.rf_trust_error_norm_max,
        )

        peak_from_dd = (
            cfg.account_balance / (1.0 - cfg.current_drawdown_pct)
            if 0.0 <= cfg.current_drawdown_pct < 1.0
            else cfg.account_balance
        )
        self.dva_engine = DVAARRiskEngine(
            DVAARConfig(
                account_balance=cfg.account_balance,
                peak_balance=max(peak_from_dd, cfg.account_balance + max(cfg.loss_to_recover, 0.0)),
                risk_per_trade_pct=cfg.risk_per_trade_pct,
                point_value_per_lot=cfg.point_value_per_lot,
                max_drawdown_pct=cfg.max_drawdown_pct,
                recovery_horizon_trades=cfg.recovery_horizon_trades,
            )
        )

    def calc_dva_position_size(
        self, entry: float, stop_loss: float, take_profit: float | None, atr: float, spread_price: float
    ) -> float:
        """DVA sizing with an exposed, precise rejection reason (no R/R gate)."""
        sigma_yz = None
        if atr > 0.0 and entry > 0.0 and self.cfg.tail_risk_atr_mult > 0.0:
            denom = (
                NormalDist().inv_cdf(1.0 - self.dva_engine.cfg.alpha_tail)
                * entry * math.sqrt(self.dva_engine.cfg.horizon_bars)
            )
            if denom > 0.0:
                sigma_yz = (atr * self.cfg.tail_risk_atr_mult) / denom
        sizing = self.dva_engine.size_trade(
            entry=entry, stop_loss=stop_loss, take_profit=take_profit,
            sigma_yz=sigma_yz, spread_price=spread_price,
            current_drawdown_pct=self.dva_engine.current_drawdown_pct,
            loss_to_recover=self.dva_engine.loss_to_recover,
        )
        self.last_sizing_reason = sizing.reason
        self.last_sizing_details = {
            "reason": sizing.reason, "base_risk": sizing.base_risk,
            "adr_risk": sizing.adr_risk, "total_risk": sizing.total_risk,
            "stop_distance": sizing.stop_distance, "raw_lot": sizing.raw_lot,
            "lot": sizing.lot, "drawdown_pct": sizing.drawdown_pct,
        }
        return float(sizing.lot)

    @staticmethod
    def _serialize_node(node: Node | None, label: str) -> dict[str, Any] | None:
        if node is None:
            return None
        return {
            "label": label,
            "kind": node.kind,
            "price": float(node.price),
            "index": int(round(node.x_coord)),
            "confirmed_index": int(node.confirmed_index),
            "pivot_timestamp": (node.pivot_timestamp or node.timestamp).isoformat(),
            "confirmed_timestamp": node.timestamp.isoformat(),
            "prominence": float(node.prominence),
            "derivative": float(node.derivative),
            "curvature": float(node.curvature),
        }

    @staticmethod
    def _n3_forecast_features(candles: list[Candle], seq: NDSSequenceState, pred: dict[str, Any], atr: float) -> list[float]:
        """Fixed-width features available strictly at forecast time."""
        close = float(candles[-1].close) if candles else 0.0
        scale = max(abs(close), 1e-9)
        closes = np.asarray([c.close for c in candles[-20:]], dtype=float)
        rets = np.diff(np.log(np.maximum(closes, 1e-12))) if closes.size > 1 else np.array([], dtype=float)
        vol = float(np.std(rets)) if rets.size > 1 else 0.0
        return [
            1.0 if seq.direction == Direction.LONG else -1.0,
            float(math.log(scale)),
            (float(pred.get("sym_n3_avg", close)) - close) / scale,
            (float(pred.get("sym_n3_t2", close)) - close) / scale,
            (float(pred.get("poly_rf_n3_price", close)) - close) / scale,
            float(atr) / scale,
            float(seq.t1_math.length_y) / scale,
            float(seq.t2_math.length_y if seq.t2_math else 0.0) / scale,
            float(seq.t1_math.duration_x),
            float(seq.t2_math.duration_x if seq.t2_math else 0.0),
            vol,
            float(len(candles)),
        ]

    def _fit_n3_residual_model(self) -> None:
        rows = self._n3_residual_train_rows
        if len(rows) < self._n3_residual_min_samples or len(rows) == self._n3_residual_last_fit_count:
            return
        X = np.asarray([r["features"] for r in rows], dtype=float)
        y = np.asarray([r["residual"] for r in rows], dtype=float)
        if X.ndim != 2 or not np.isfinite(X).all() or not np.isfinite(y).all():
            return
        # Chronological holdout; train only on matured historical forecast outcomes.
        split = max(8, int(len(rows) * 0.8))
        split = min(split, len(rows) - 2)
        model = RandomForestRegressor(
            n_estimators=100, max_depth=5, min_samples_leaf=2,
            random_state=self.cfg.rf_random_state, n_jobs=1, max_features="sqrt",
        )
        model.fit(X[:split], y[:split])
        self._n3_residual_model = model
        self._n3_residual_feature_count = int(X.shape[1])
        self._n3_residual_trained_samples = int(split)
        self._n3_residual_last_fit_count = len(rows)

    def _update_n3_forecast_monitor(
        self, symbol: str, candles: list[Candle], nodes: list[Node],
        seq: NDSSequenceState | None, atr: float,
    ) -> None:
        # First mature existing forecasts. A node is eligible only if both its pivot
        # and confirmation timestamps are later than the immutable forecast timestamp.
        consumed_actual_nodes: set[tuple[str, int, str]] = set()
        for row in self.forecast_history:
            if row.get("status") != "pending" or row.get("symbol") != symbol:
                continue
            future_bars = [c for c in candles if c.timestamp.isoformat() > row["forecast_timestamp"]]
            if future_bars:
                touched = any(c.high >= float(row["n3_zone_low"]) and c.low <= float(row["n3_zone_high"]) for c in future_bars)
                row["price_touch_status"] = "touched" if touched else "not_touched_yet"
            expected_kind = "HIGH" if row["direction"] == Direction.LONG.value else "LOW"
            eligible = [n for n in nodes if n.kind == expected_kind
                        and n.timestamp.isoformat() > row["forecast_timestamp"]
                        and (n.pivot_timestamp or n.timestamp).isoformat() > row["forecast_timestamp"]
                        and (n.timestamp.isoformat(), int(n.confirmed_index), n.kind) not in consumed_actual_nodes]
            if not eligible:
                continue
            actual = min(eligible, key=lambda n: (n.timestamp, n.confirmed_index))
            consumed_actual_nodes.add((actual.timestamp.isoformat(), int(actual.confirmed_index), actual.kind))
            actual_price = float(actual.price)
            row.update({
                "status": "matured", "actual_n3_price": actual_price,
                "actual_pivot_timestamp": (actual.pivot_timestamp or actual.timestamp).isoformat(),
                "actual_confirmed_timestamp": actual.timestamp.isoformat(),
                "actual_confirmed_index": int(actual.confirmed_index),
                "baseline_error": actual_price - float(row["baseline_price"]),
                "corrected_error": actual_price - float(row["rf_corrected_price"]),
            })
            for key, price_key in (("baseline", "baseline_price"), ("corrected", "rf_corrected_price")):
                err = actual_price - float(row[price_key])
                row[f"{key}_abs_error"] = abs(err)
                row[f"{key}_pct_error"] = abs(err) / max(abs(actual_price), 1e-12) * 100.0
            self._n3_residual_train_rows.append({
                "forecast_id": row["forecast_id"],
                "features": list(row["features"]),
                "residual": float(row["baseline_error"]),
                "direction": row["direction"],
            })
            if len(self._n3_residual_train_rows) > 5000:
                self._n3_residual_train_rows = self._n3_residual_train_rows[-5000:]
        self._fit_n3_residual_model()

        if seq is None or seq.n3_prediction is None or seq.s2_node is None:
            return
        p = seq.n3_prediction
        cycle_key = f"{symbol}|{seq.direction.value}|{seq.z_node.timestamp.isoformat()}|{seq.s2_node.timestamp.isoformat()}"
        if cycle_key in self._forecast_cycle_keys:
            return
        features = self._n3_forecast_features(candles, seq, p, atr)
        baseline = float(p["predicted_n3_price"])
        # RF predicts the residual from the baseline using only matured outcomes.
        correction = 0.0
        model = self._n3_residual_model
        if model is not None and self._n3_residual_trained_samples >= self._n3_residual_min_samples and len(features) == self._n3_residual_feature_count:
            correction = float(model.predict(np.asarray(features, dtype=float).reshape(1, -1))[0])
        corrected = baseline + correction
        forecast_id = uuid.uuid4().hex
        self.forecast_history.append({
            "forecast_id": forecast_id, "cycle_key": cycle_key, "symbol": symbol,
            "direction": seq.direction.value, "forecast_timestamp": candles[-1].timestamp.isoformat(),
            "forecast_bar_index": len(candles) - 1,
            "baseline_price": baseline, "rf_corrected_price": corrected,
            "engine_n3_price": float(p["predicted_n3_price"]),
            "rf_correction": correction, "rf_model_trained_samples": self._n3_residual_trained_samples,
            "features": features, "status": "pending",
            "n3_zone_low": float(p["n3_zone_low"]), "n3_zone_high": float(p["n3_zone_high"]),
            "price_touch_status": "not_evaluated",
        })
        # Apply the residual correction to the live N3 projection while preserving
        # the forecast record above as an immutable snapshot.
        half_width = float(p.get("zone_half_width", max(0.25 * atr, 1e-9)))
        sign = 1.0 if seq.direction == Direction.SHORT else -1.0
        p["predicted_n3_price"] = corrected
        p["n3_zone_low"] = float(corrected - half_width)
        p["n3_zone_high"] = float(corrected + half_width)
        p["distance_z_to_n3"] = float(abs(corrected - seq.z_node.price))
        p["projected_864"] = float(corrected - sign * 0.864 * p["distance_z_to_n3"])
        p["final_target_z_to_terminal"] = float(seq.z_node.price + sign * 0.136 * p["distance_z_to_n3"])
        self._forecast_ids.add(forecast_id)
        self._forecast_cycle_keys.add(cycle_key)
        if len(self.forecast_history) > 10000:
            self.forecast_history = self.forecast_history[-10000:]
            self._forecast_ids = {r["forecast_id"] for r in self.forecast_history}
            self._forecast_cycle_keys = {r["cycle_key"] for r in self.forecast_history}

    @staticmethod
    def _metric_summary(rows: list[dict[str, Any]], prefix: str) -> dict[str, float | int | None]:
        vals = [r for r in rows if r.get(f"{prefix}_abs_error") is not None]
        if not vals:
            return {"n": 0, "mae": None, "rmse": None, "mape": None}
        abs_err = np.asarray([float(r[f"{prefix}_abs_error"]) for r in vals])
        signed = np.asarray([float(r[f"{prefix}_error"]) for r in vals])
        pct = np.asarray([float(r[f"{prefix}_pct_error"]) for r in vals])
        return {"n": int(len(vals)), "mae": float(np.mean(abs_err)),
                "rmse": float(np.sqrt(np.mean(signed ** 2))), "mape": float(np.mean(pct))}

    def export_forecast_report(self, output_dir: str) -> dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        matured = [r for r in self.forecast_history if r.get("status") == "matured"]
        report: dict[str, Any] = {"forecast_count": len(self.forecast_history), "matured_count": len(matured),
            "pending_count": sum(r.get("status") == "pending" for r in self.forecast_history),
            "overall": {"baseline": self._metric_summary(matured, "baseline"),
                        "rf_corrected": self._metric_summary(matured, "corrected")}, "by_direction": {}}
        for direction in (Direction.LONG.value, Direction.SHORT.value):
            subset = [r for r in matured if r.get("direction") == direction]
            report["by_direction"][direction] = {
                "baseline": self._metric_summary(subset, "baseline"),
                "rf_corrected": self._metric_summary(subset, "corrected"),
            }
        paired = [r for r in matured if r.get("baseline_abs_error") is not None and r.get("corrected_abs_error") is not None]
        report["paired"] = {"n": len(paired),
            "baseline_mae": self._metric_summary(paired, "baseline")["mae"],
            "rf_corrected_mae": self._metric_summary(paired, "corrected")["mae"],
            "mae_improvement": (float(np.mean([r["baseline_abs_error"] - r["corrected_abs_error"] for r in paired])) if paired else None)}
        json_path = os.path.join(output_dir, "n3_forecast_report.json")
        csv_path = os.path.join(output_dir, "n3_forecast_history.csv")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        fields = sorted({k for r in self.forecast_history for k, v in r.items() if not isinstance(v, (list, dict))})
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in self.forecast_history:
                writer.writerow({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
        return {"json": json_path, "csv": csv_path}

    def _build_or_advance_sequence(
        self,
        symbol: str,
        htf_candles: list[Candle],
        htf_nodes: list[Node],
        atr: float,
    ) -> NDSSequenceState | None:
        """
        اجرای مرحله‌به‌مرحله دقیق توالی ریاضی NDS روی نودهای تاییدشده:
        Z -> N1 -> S1 -> [Leg1 Symmetry] -> [Pred T2->N2] -> N2 -> [Pred P2->S2] -> S2 -> [Pred T3->N3 Zone]
        """
        ordered = sorted(htf_nodes, key=lambda n: n.x_coord)
        if len(ordered) < 3:
            return None

        # ابتدا نودهای هم‌نوعِ متوالی را به اکستریم معتبرتر فشرده می‌کنیم؛
        # سپس تمام الگوها را بررسی می‌کنیم تا یک الگوی ناقصِ جدیدتر، چرخه کامل قبلی را نپوشاند.
        canonical: list[Node] = []
        for node in ordered:
            if canonical and canonical[-1].kind == node.kind:
                prev = canonical[-1]
                better = node.price > prev.price if node.kind == "HIGH" else node.price < prev.price
                if better:
                    canonical[-1] = node
            else:
                canonical.append(node)

        candidates: list[tuple[int, tuple[Direction, Node, Node, Node, Node | None, Node | None]]] = []
        for idx in range(len(canonical) - 2):
            z, n1, s1 = canonical[idx], canonical[idx + 1], canonical[idx + 2]
            if (z.kind == "LOW" and n1.kind == "HIGH" and s1.kind == "LOW"
                    and n1.price > z.price and s1.price < n1.price):
                n2 = canonical[idx + 3] if idx + 3 < len(canonical) and canonical[idx + 3].kind == "HIGH" and canonical[idx + 3].price > n1.price else None
                s2 = canonical[idx + 4] if n2 and idx + 4 < len(canonical) and canonical[idx + 4].kind == "LOW" and canonical[idx + 4].price < s1.price else None
                candidates.append((idx, (Direction.SHORT, z, n1, s1, n2, s2)))
            elif (z.kind == "HIGH" and n1.kind == "LOW" and s1.kind == "HIGH"
                    and n1.price < z.price and s1.price > n1.price):
                n2 = canonical[idx + 3] if idx + 3 < len(canonical) and canonical[idx + 3].kind == "LOW" and canonical[idx + 3].price < n1.price else None
                s2 = canonical[idx + 4] if n2 and idx + 4 < len(canonical) and canonical[idx + 4].kind == "HIGH" and canonical[idx + 4].price > s1.price else None
                candidates.append((idx, (Direction.LONG, z, n1, s1, n2, s2)))

        # اولویت با جدیدترین چرخه کامل است؛ اگر چرخه کاملی وجود ندارد، جدیدترین چرخه ناقص ادامه می‌یابد.
        complete = [item for item in candidates if item[1][4] is not None and item[1][5] is not None]
        chosen = complete[-1] if complete else (candidates[-1] if candidates else None)
        best_tuple = chosen[1] if chosen else None

        if best_tuple is None:
            return None

        direction, z_node, n1_node, s1_node, n2_node, s2_node = best_tuple
        seq_key = (symbol, self.cfg.trend_timeframe.upper())

        # گام ۱: ریاضیات حرکت T1 (Z->N1) و اصلاح P1 (N1->S1)
        t1_math = fit_segment_polynomial_with_error_correction("T1", htf_candles, z_node, n1_node, self.rf_model, self.cfg.poly_degree)
        p1_math = fit_segment_polynomial_with_error_correction("P1", htf_candles, n1_node, s1_node, self.rf_model, self.cfg.poly_degree)

        # گام ۲: محاسبه تقارن لگ ۱
        leg1_sym = compute_leg1_symmetry(z_node, n1_node, s1_node, t1_math, p1_math, self.cfg.hook_retrace_ratio)

        # گام ۳: با چندجمله‌ای و رفع خطای آن، حرکت T2 تا N2 محاسبه و به عنوان پیش‌بینی لگ ۲ ذخیره می‌شود
        leg2_pred = predict_leg2_n2(htf_candles, s1_node, leg1_sym, self.rf_model, direction)

        state = NDSSequenceState(
            direction=direction,
            z_node=z_node,
            n1_node=n1_node,
            s1_node=s1_node,
            t1_math=t1_math,
            p1_math=p1_math,
            leg1_symmetry=leg1_sym,
            leg2_prediction=leg2_pred,
            stage="N2_PREDICTED",
        )

        # گام ۴: پس از تشکیل N2، اصلاح تا S2 (P2) محاسبه و پیش‌بینی می‌شود
        if n2_node is not None:
            state.n2_node = n2_node
            state.t2_math = fit_segment_polynomial_with_error_correction("T2", htf_candles, s1_node, n2_node, self.rf_model, self.cfg.poly_degree)
            state.s2_prediction = predict_pullback_s2(n2_node, s1_node, state.t2_math, p1_math, direction, self.cfg.hook_retrace_ratio)
            state.stage = "S2_PREDICTED"

        # گام ۵: پس از تشکیل S2، حرکت T3 تا N3 و محدوده N3 محاسبه می‌شود
        if n2_node is not None and s2_node is not None and state.t2_math is not None:
            state.s2_node = s2_node
            state.p2_math = fit_segment_polynomial_with_error_correction("P2", htf_candles, n2_node, s2_node, self.rf_model, self.cfg.poly_degree)
            state.n3_prediction = predict_leg3_n3_zone(
                htf_candles, z_node, n1_node, s1_node, n2_node, s2_node,
                t1_math, state.t2_math, self.rf_model, direction, atr,
            )
            state.stage = "N3_PREDICTED"

        self._sequence_states[seq_key] = state
        return state

    def update_closed_candle(
        self,
        symbol: str,
        timeframe: str,
        candle: Candle,
        *,
        htf_candles: list[Candle] | None = None,
        evaluate: bool = True,
    ) -> list[NDSSignal] | None:
        htf_key = (symbol, self.cfg.trend_timeframe.upper())
        history = self._stream_htf.setdefault(htf_key, [])

        if htf_candles is not None:
            existing = {c.timestamp: c for c in history}
            for hc in htf_candles:
                existing[hc.timestamp] = hc
            self._stream_htf[htf_key] = [existing[t] for t in sorted(existing)]
        elif timeframe.upper() in ("30MIN", "M30", self.cfg.trend_timeframe.upper()):
            if history and candle.timestamp == history[-1].timestamp:
                return None
            if history and candle.timestamp < history[-1].timestamp:
                raise ValueError(f"Out-of-order {timeframe} candle for {symbol}")
            history.append(candle)

        htf_bars = self._stream_htf.get(htf_key, [])
        htf_det = self._stream_htf_node_detectors.setdefault(
            htf_key, AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma)
        )
        last_ts = htf_det.candles[-1].timestamp if htf_det.candles else None
        for hc in htf_bars:
            if last_ts is None or hc.timestamp > last_ts:
                htf_det.update(hc)
                last_ts = hc.timestamp

        self._stream_last_eval[htf_key] = candle.timestamp
        if not evaluate:
            return None

        return self.analyze_m30_nodes(symbol=symbol, htf_candles=htf_bars, htf_detector=htf_det)

    def _record_diagnostic(
        self, candles: list[Candle], nodes: list[Node], seq: NDSSequenceState | None,
        direction: str | None, rejection: str | None,
    ) -> None:
        row = {
            "timestamp": candles[-1].timestamp.isoformat() if candles else None,
            "bar_count": len(candles), "node_count": len(nodes),
            "high_count": sum(n.kind == "HIGH" for n in nodes),
            "low_count": sum(n.kind == "LOW" for n in nodes),
            "sequence_stage": seq.stage if seq else "waiting_z_n1_s1",
            "direction": direction, "rejection": rejection,
            "rf_trained_steps": self.rf_model.trained_steps,
            "rf_error_norm": self.rf_model.last_error_norm,
            "dva": getattr(self, "last_sizing_details", {}),
        }
        self.diagnostic_history.append(row)
        if len(self.diagnostic_history) > 5000:
            del self.diagnostic_history[:-5000]

    def analyze_m30_nodes(
        self,
        symbol: str,
        htf_candles: list[Candle],
        htf_detector: AdaptiveNodeDetector | None = None,
    ) -> list[NDSSignal] | None:
        if not htf_candles or len(htf_candles) < 3:
            return None

        if htf_detector is None:
            htf_detector = AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma)
            for c in htf_candles:
                htf_detector.update(c)

        htf_nodes = sorted(htf_detector.nodes, key=lambda n: n.x_coord)

        closes = np.array([c.close for c in htf_candles], dtype=float)
        t_idx = np.arange(len(closes), dtype=float)
        node_count = len(htf_nodes)

        # مدل RF باید پیش از نیاز به پیش‌بینی N3 گرم شود؛ در نسخه قبلی آموزش فقط
        # بعد از تکمیل N3 شروع می‌شد و عملاً در چرخه‌های ناقص هرگز آموزش نمی‌دید.
        rf_mse = self.rf_model.last_mse
        if len(closes) >= max(32, self.cfg.rf_min_training_samples + 8) and (
            self.rf_model.model is None
            or len(closes) - self._last_rf_train_bar_count >= max(6, int(self.cfg.rf_retrain_interval_bars))
        ):
            rf_mse = self.rf_model.train_step(t_idx, closes, candles=htf_candles)
            self._last_rf_train_bar_count = len(closes)
            self._rf_last_node_count = node_count

        atr = compute_atr(htf_candles)
        seq_state = self._build_or_advance_sequence(symbol, htf_candles, htf_nodes, atr)
        self._update_n3_forecast_monitor(symbol, htf_candles, htf_nodes, seq_state, atr)
        if seq_state is None or seq_state.n3_prediction is None:
            stage_info = seq_state.stage if seq_state else "waiting_z_n1_s1"
            self.last_rejections[Direction.LONG.value] = f"sequence_stage:{stage_info}"
            self.last_rejections[Direction.SHORT.value] = f"sequence_stage:{stage_info}"
            self._record_diagnostic(htf_candles, htf_nodes, seq_state, None, f"sequence_stage:{stage_info}")
            return None

        direction = seq_state.direction
        p_n3 = seq_state.n3_prediction
        self.last_rejections.pop(direction.value, None)
        dedupe_anchor = seq_state.s2_node.timestamp.isoformat() if seq_state.s2_node else seq_state.s1_node.timestamp.isoformat()
        if self.cfg.dedupe_signals:
            dedupe_key = (symbol, direction.value, dedupe_anchor)
            if dedupe_key in self._signaled:
                return None

        entry = float(htf_candles[-1].close)
        try:
            spread = max(float(_get_broker_spread_price(symbol)), 0.0)
        except Exception:
            spread = 0.0

        stop_buffer = max(float(atr) * max(self.cfg.stop_buffer_atr, 0.0), spread)
        if direction == Direction.SHORT:
            # SL همیشه باید بالای قیمت ورود باشد؛ ناحیه N3 ممکن است زیر قیمت جاری قرار گرفته باشد.
            stop = float(max(p_n3["n3_zone_high"], entry) + stop_buffer)
            target = float(p_n3["projected_864"] if self.cfg.m30_use_864_target else p_n3["final_target_z_to_terminal"])
            reward = entry - target - spread
        else:
            # SL همیشه باید پایین قیمت ورود باشد.
            stop = float(min(p_n3["n3_zone_low"], entry) - stop_buffer)
            target = float(p_n3["projected_864"] if self.cfg.m30_use_864_target else p_n3["final_target_z_to_terminal"])
            reward = target - entry - spread

        risk = abs(stop - entry) + spread
        rr = (reward / risk) if (risk > 0 and reward > 0) else 0.0
        lot = self.calc_dva_position_size(entry, stop, target, atr, spread)
        if lot <= 0:
            self.last_rejections[direction.value] = f"dva_{self.last_sizing_reason}"
            self._record_diagnostic(htf_candles, htf_nodes, seq_state, direction.value, self.last_rejections[direction.value])
            return None

        rf_trust_ok = self.rf_model.trusted

        chart_annotations: dict[str, Any] = {
            "sequence_stage": seq_state.stage,
            "direction": direction.value,
            "leg1_symmetry": seq_state.leg1_symmetry,
            "stored_leg2_prediction": seq_state.leg2_prediction,
            "stored_s2_prediction": seq_state.s2_prediction,
            "n3_prediction_and_zone": p_n3,
            "n3_forecast_monitor": next((r for r in reversed(self.forecast_history)
                if r.get("symbol") == symbol and r.get("cycle_key", "").endswith(seq_state.s2_node.timestamp.isoformat() if seq_state.s2_node else "__none__")), None),
            "nodes": {
                "Z": self._serialize_node(seq_state.z_node, "Z"),
                "N1": self._serialize_node(seq_state.n1_node, "N1"),
                "S1": self._serialize_node(seq_state.s1_node, "S1"),
                "N2": self._serialize_node(seq_state.n2_node, "N2"),
                "S2": self._serialize_node(seq_state.s2_node, "S2"),
            },
            "entry": {"timestamp": htf_candles[-1].timestamp.isoformat(), "price": entry},
            "stop_loss": {"price": stop},
            "take_profit": {"price": target},
        }

        signal = NDSSignal(
            symbol=symbol,
            timeframe=self.cfg.trend_timeframe,
            direction=direction,
            entry_price=entry,
            stop_loss=stop,
            take_profit_z=target,
            risk_reward=rr,
            lot_size=lot,
            cycle_polarity=CyclePolarity.NEGATIVE if direction == Direction.SHORT else CyclePolarity.POSITIVE,
            open_cycles=htf_detector.open_cycles,
            confirmations={
                "leg1_symmetry_calculated": True,
                "leg2_n2_predicted_and_stored": seq_state.leg2_prediction is not None,
                "s2_pullback_predicted": seq_state.s2_prediction is not None,
                "n3_zone_predicted": True,
                "random_forest_trust": bool(rf_trust_ok),
            },
            math_metrics={
                "t1_length": float(seq_state.t1_math.length_y),
                "p1_length": float(seq_state.p1_math.length_y),
                "p1_retrace_ratio": float(seq_state.leg1_symmetry["P1_retrace_ratio"]),
                "predicted_n2_price": float(seq_state.leg2_prediction["predicted_n2_price"]) if seq_state.leg2_prediction else 0.0,
                "predicted_s2_price": float(seq_state.s2_prediction["predicted_s2_price"]) if seq_state.s2_prediction else 0.0,
                "predicted_n3_price": float(p_n3["predicted_n3_price"]),
                "n3_zone_low": float(p_n3["n3_zone_low"]),
                "n3_zone_high": float(p_n3["n3_zone_high"]),
                "distance_z_to_n3": float(p_n3["distance_z_to_n3"]),
                "projected_864": float(p_n3["projected_864"]),
                "rf_mse": float(rf_mse),
                "rf_error_norm": float(self.rf_model.last_error_norm),
                "atr": float(atr),
                "spread_price": float(spread),
                "risk_price": float(risk),
                "reward_price": float(reward),
                "risk_reward": float(rr),
                "dva_lot_size": float(lot),
            },
            timestamp=htf_candles[-1].timestamp,
            notes=[
                f"[NDS] {direction.value} | Z={seq_state.z_node.price:.5f} -> N1={seq_state.n1_node.price:.5f} -> S1={seq_state.s1_node.price:.5f}",
                f"Leg1 Sym L1={seq_state.leg1_symmetry['L1']:.5f} | Pred N2={seq_state.leg2_prediction['predicted_n2_price']:.5f}" if seq_state.leg2_prediction else "",
                f"Pred S2={seq_state.s2_prediction['predicted_s2_price']:.5f}" if seq_state.s2_prediction else "",
                f"Pred N3={p_n3['predicted_n3_price']:.5f} | Zone=[{p_n3['n3_zone_low']:.5f}, {p_n3['n3_zone_high']:.5f}] | TP86.4%={p_n3['projected_864']:.5f}",
            ],
            chart_annotations=chart_annotations,
        )

        chart_path: str | None = None
        if self.cfg.render_signal_chart:
            chart_path = render_nds_analysis_chart(
                symbol=symbol,
                timeframe=self.cfg.trend_timeframe,
                candles=htf_candles,
                seq_state=seq_state,
                signal=signal,
                output_dir=self.cfg.chart_output_dir,
            )
        signal.chart_image_path = chart_path
        if chart_path:
            signal.chart_annotations["chart_image_path"] = chart_path

        self._record_diagnostic(htf_candles, htf_nodes, seq_state, direction.value, None)
        if self.cfg.dedupe_signals:
            if len(self._signaled) > 512:
                self._signaled.clear()
            self._signaled[(symbol, direction.value, dedupe_anchor)] = True

        return [signal]

    def save_runtime_state(self, file_path: str) -> None:
        def candle_dict(c: Candle) -> dict[str, Any]:
            return {
                "timestamp": c.timestamp.isoformat(),
                "open": c.open, "high": c.high, "low": c.low, "close": c.close, "volume": c.volume,
            }
        detector_states = {}
        for (sym, tf), det in self._stream_htf_node_detectors.items():
            detector_states[f"{sym}::{tf}"] = {
                "estimates": det.estimates, "nodes": [
                    {"index": n.index, "price": n.price, "timestamp": n.timestamp.isoformat(),
                     "kind": n.kind, "x_coord": n.x_coord, "y_coord": n.y_coord,
                     "pivot_timestamp": n.pivot_timestamp.isoformat() if n.pivot_timestamp else None,
                     "confirmed_index": n.confirmed_index, "prominence": n.prominence,
                     "derivative": n.derivative, "curvature": n.curvature}
                    for n in det.nodes
                ],
                "diff_count": det._diff_count, "diff_mean": det._diff_mean, "diff_m2": det._diff_m2,
                "pending": [det._pending_kind, det._pending_price, det._pending_x],
                "deferred": [det._deferred_kind, det._deferred_price, det._deferred_x],
            }
        payload = {
            "version": 12,
            "htf": {f"{s}::{t}": [candle_dict(c) for c in bars] for (s, t), bars in self._stream_htf.items()},
            "signaled": [[*k, bool(v)] for k, v in self._signaled.items()],
            "last_eval": {f"{s}::{t}": ts.isoformat() for (s, t), ts in self._stream_last_eval.items()},
            "rf_last_node_count": self._rf_last_node_count,
            "last_rf_train_bar_count": self._last_rf_train_bar_count,
            "detectors": detector_states,
            "last_rejections": self.last_rejections,
            "diagnostic_history": self.diagnostic_history[-5000:],
            "forecast_monitor_version": 1,
            "forecast_history": self.forecast_history[-10000:],
            "n3_residual_train_rows": self._n3_residual_train_rows[-5000:],
            "n3_residual_feature_count": self._n3_residual_feature_count,
            "n3_residual_trained_samples": self._n3_residual_trained_samples,
            "n3_residual_last_fit_count": self._n3_residual_last_fit_count,
        }
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        tmp = f"{file_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, file_path)
        self.rf_model.save_state(f"{file_path}.rf")
        import joblib
        residual_path = f"{file_path}.n3rf.joblib"
        residual_tmp = f"{residual_path}.tmp"
        joblib.dump({"model": self._n3_residual_model,
                     "feature_count": self._n3_residual_feature_count,
                     "trained_samples": self._n3_residual_trained_samples,
                     "last_fit_count": self._n3_residual_last_fit_count}, residual_tmp)
        os.replace(residual_tmp, residual_path)

    def load_runtime_state(self, file_path: str) -> bool:
        if not os.path.exists(file_path):
            return False
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.rf_model.load_state(f"{file_path}.rf")
        self.cfg.node_prominence_sigma = float(self.rf_model.node_prominence_sigma)

        def parse(rows: list[dict[str, Any]]) -> list[Candle]:
            return [
                Candle(
                    datetime.fromisoformat(x["timestamp"]),
                    float(x["open"]), float(x["high"]), float(x["low"]), float(x["close"]), float(x.get("volume", 0.0)),
                )
                for x in rows
            ]

        self._stream_htf, self._stream_htf_node_detectors = {}, {}
        for name, rows in payload.get("htf", {}).items():
            s, t = name.rsplit("::", 1)
            bars = parse(rows)
            self._stream_htf[(s, t)] = bars
            det = AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma)
            saved = payload.get("detectors", {}).get(name)
            if saved is not None:
                det.candles = list(bars)
                det.estimates = [tuple(x) if x is not None else None for x in saved.get("estimates", [])]
                det.nodes = [Node(
                    int(n["index"]), float(n["price"]), datetime.fromisoformat(n["timestamp"]),
                    str(n["kind"]), float(n.get("x_coord", 0.0)), float(n.get("y_coord", 0.0)),
                    datetime.fromisoformat(n["pivot_timestamp"]) if n.get("pivot_timestamp") else None,
                    int(n.get("confirmed_index", -1)), float(n.get("prominence", 0.0)),
                    float(n.get("derivative", 0.0)), float(n.get("curvature", 0.0)),
                ) for n in saved.get("nodes", [])]
                det._diff_count = int(saved.get("diff_count", 0))
                det._diff_mean = float(saved.get("diff_mean", 0.0))
                det._diff_m2 = float(saved.get("diff_m2", 0.0))
                pending = saved.get("pending", [None, None, None])
                deferred = saved.get("deferred", [None, None, None])
                det._pending_kind, det._pending_price, det._pending_x = pending
                det._deferred_kind, det._deferred_price, det._deferred_x = deferred
            else:
                # سازگاری با stateهای قدیمی: فقط در اولین مهاجرت replay انجام می‌شود.
                for b in bars:
                    det.update(b)
            self._stream_htf_node_detectors[(s, t)] = det
        self._signaled = {tuple(r[:3]): bool(r[3]) for r in payload.get("signaled", [])}
        self._stream_last_eval = {tuple(k.rsplit("::", 1)): datetime.fromisoformat(v) for k, v in payload.get("last_eval", {}).items()}
        self._rf_last_node_count = int(payload.get("rf_last_node_count", 0))
        self._last_rf_train_bar_count = int(payload.get("last_rf_train_bar_count", 0))
        self.last_rejections = dict(payload.get("last_rejections", {}))
        self.diagnostic_history = list(payload.get("diagnostic_history", []))[-5000:]
        self.forecast_history = list(payload.get("forecast_history", []))[-10000:]
        self._forecast_ids = {r.get("forecast_id") for r in self.forecast_history if r.get("forecast_id")}
        self._forecast_cycle_keys = {r.get("cycle_key") for r in self.forecast_history if r.get("cycle_key")}
        self._n3_residual_train_rows = list(payload.get("n3_residual_train_rows", []))[-5000:]
        self._n3_residual_feature_count = int(payload.get("n3_residual_feature_count", 0))
        self._n3_residual_trained_samples = int(payload.get("n3_residual_trained_samples", 0))
        self._n3_residual_last_fit_count = int(payload.get("n3_residual_last_fit_count", 0))
        residual_path = f"{file_path}.n3rf.joblib"
        if os.path.exists(residual_path):
            import joblib
            residual = joblib.load(residual_path)
            self._n3_residual_model = residual.get("model")
            self._n3_residual_feature_count = int(residual.get("feature_count", self._n3_residual_feature_count))
            self._n3_residual_trained_samples = int(residual.get("trained_samples", self._n3_residual_trained_samples))
            self._n3_residual_last_fit_count = int(residual.get("last_fit_count", self._n3_residual_last_fit_count))
        return True

    async def dispatch_signal(self, signal: NDSSignal) -> None:
        for sink in self.sinks:
            await sink.send(signal)