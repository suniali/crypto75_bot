from __future__ import annotations

import logging
import math
import json
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from statistics import NormalDist
from typing import Protocol,Any

from bot_app.services.mt5_service import _get_broker_spread_price
from nds_bot.dva_ar_engine import DVAARConfig, DVAARRiskEngine

logger = logging.getLogger(__name__)

class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class CyclePolarity(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


class HookType(str, Enum):
    TYPE_A = "TYPE_A"
    TYPE_B = "TYPE_B"

class CyclePhase(str, Enum):
    IDLE = "IDLE"
    CLOSED_AT_T = "CLOSED_AT_T"

@dataclass(frozen=True)
class HookGeometry:
    polarity: CyclePolarity
    hook_type: HookType
    origin: Node
    peaks_or_troughs: tuple[Node, Node, Node]
    counter_nodes: tuple[Node, Node, Node]
    terminal: Node
    start_x: float
    end_x: float
    geometry_score: float

@dataclass
class NDSCycleState:
    polarity: CyclePolarity
    phase: CyclePhase = CyclePhase.IDLE
    events: list[str] = field(default_factory=list)
    nodes: dict[str, Any] = field(default_factory=dict)
    hook_types: list[HookType] = field(default_factory=list)
    completed: bool = False
    closure_by_nodes: bool = False
    closure_by_864: bool = False

def _ordered_confirmed_nodes(candles: list[Candle], confirmed_nodes: list[Node] | None = None) -> list[Node]:
    if confirmed_nodes is None:
        highs, lows, _ = extract_nodes_and_open_cycles(candles)
        confirmed_nodes = highs + lows
    ordered = sorted(confirmed_nodes, key=lambda n: n.x_coord)
    result: list[Node] = []
    for node in ordered:
        if result and result[-1].x_coord == node.x_coord:
            result.pop()
            continue
        result.append(node)
    return result

def detect_hook_geometries(candles: list[Candle], confirmed_nodes: list[Node] | None = None) -> list[HookGeometry]:
    """Classify NDS hooks using numbered-node geometry; 86% is never a hard gate."""
    nodes = _ordered_confirmed_nodes(candles, confirmed_nodes)
    found: list[HookGeometry] = []
    for i in range(max(0, len(nodes) - 6)):
        w = nodes[i:i+7]
        kinds = [n.kind for n in w]
        if kinds == ["LOW","HIGH","LOW","HIGH","LOW","HIGH","LOW"]:
            polarity = CyclePolarity.POSITIVE
            origin, p1, s1, p2, s2, p3, s3 = w
            type_a = p1.price < p2.price < p3.price and s1.price < s2.price < s3.price
            type_b = p1.price < p2.price and p3.price <= p1.price and s1.price < s2.price < s3.price
            terminal = s3
            numbered = (p1,p2,p3); counters=(s1,s2,s3)
        elif kinds == ["HIGH","LOW","HIGH","LOW","HIGH","LOW","HIGH"]:
            polarity = CyclePolarity.NEGATIVE
            origin, p1, s1, p2, s2, p3, s3 = w
            type_a = p1.price > p2.price > p3.price and s1.price > s2.price > s3.price
            type_b = p1.price > p2.price and p3.price >= p1.price and s1.price > s2.price > s3.price
            terminal = s3  # terminal numbered peak 3; valley 3 is unnumbered in Type B.
            numbered = (p1,p2,p3); counters=(s1,s2,s3)
        else:
            continue
        if not (type_a or type_b): continue
        span = abs(terminal.price-origin.price)
        if span <= 0: continue
        score = float(np.mean([abs(numbered[1].price-numbered[0].price),
                               abs(numbered[2].price-numbered[1].price),
                               abs(counters[1].price-counters[0].price),
                               abs(counters[2].price-counters[1].price)]) / span)
        found.append(HookGeometry(polarity, HookType.TYPE_A if type_a else HookType.TYPE_B,
                                  origin, numbered, counters, terminal, origin.x_coord, w[-1].x_coord, score))
    deduped: list[HookGeometry] = []
    for h in found:
        if deduped and h.start_x <= deduped[-1].end_x:
            if h.end_x > deduped[-1].end_x: deduped[-1] = h
        else: deduped.append(h)
    return deduped

def _mirror_nodes(nodes: list[Node]) -> list[Node]:
    return [Node(
        n.index, -n.price, n.timestamp, "HIGH" if n.kind == "LOW" else "LOW",
        n.x_coord, -n.y_coord, n.pivot_timestamp, n.confirmed_index, n.prominence,
        -n.derivative, -n.curvature,
    ) for n in nodes]


def detect_full_nds_cycle(candles: list[Candle], confirmed_nodes: list[Node] | None = None) -> NDSCycleState | None:
    """Detect the source-defined Z-N1-S1-N2-S2-N3-S3 cycle from derivative nodes."""
    nodes = _ordered_confirmed_nodes(candles, confirmed_nodes)
    for i in range(len(nodes) - 7, -1, -1):
        w = nodes[i:i + 7]
        if [n.kind for n in w] != ["LOW", "HIGH", "LOW", "HIGH", "LOW", "HIGH", "LOW"]:
            continue
        z, n1, s1, n2, s2, n3, s3 = w
        if n1.price < n2.price < n3.price and s1.price < s2.price < s3.price:
            state = NDSCycleState(CyclePolarity.POSITIVE, phase=CyclePhase.CLOSED_AT_T)
            state.nodes = dict(zip(("Z", "N1", "S1", "N2", "S2", "N3", "S3"), w))
            state.events = ["Z", "N1", "S1", "N2", "S2", "N3", "S3"]
            state.completed = state.closure_by_nodes = True
            return state
    mirrored = [Candle(c.timestamp, -c.open, -c.low, -c.high, -c.close, c.volume) for c in candles]
    m_nodes = _ordered_confirmed_nodes(mirrored, _mirror_nodes(nodes))
    for i in range(len(m_nodes) - 7, -1, -1):
        w = m_nodes[i:i + 7]
        if [n.kind for n in w] != ["LOW", "HIGH", "LOW", "HIGH", "LOW", "HIGH", "LOW"]:
            continue
        z, n1, s1, n2, s2, n3, s3 = w
        if n1.price < n2.price < n3.price and s1.price < s2.price < s3.price:
            def back(node: Node) -> Node:
                return Node(node.index, -node.price, node.timestamp,
                            "HIGH" if node.kind == "LOW" else "LOW", node.x_coord, -node.y_coord)
            vals = [back(n) for n in w]
            state = NDSCycleState(CyclePolarity.NEGATIVE, phase=CyclePhase.CLOSED_AT_T)
            state.nodes = dict(zip(("Z", "N1", "S1", "N2", "S2", "N3", "S3"), vals))
            state.events = ["Z", "N1", "S1", "N2", "S2", "N3", "S3"]
            state.completed = state.closure_by_nodes = True
            return state
    return None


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
    timestamp: datetime  # first CLOSED candle on which this pivot is confirmed
    kind: str  # "HIGH" or "LOW"
    x_coord: float = 0.0  # estimated pivot candle index, not confirmation index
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


@dataclass
class NDSConfig:
    scalp_timeframe: str = "1Min"
    trend_timeframe: str = "30Min"
    # NDS V1.2 profiles: mtf_123flag = M30 third-leg context + M1 123Flag;
    # super_scalp = lower-timeframe hook/86.4/123Flag without mandatory HTF bias;
    # legacy_n_s = previous full-cycle implementation, retained only for comparison.
    setup_mode: str = "mtf_123flag"
    hook_864_tolerance_atr: float = 0.25  # engineering tolerance; source specifies 86.4%, not its error band
    flag_reversal_min_atr: float = 0.05   # causal closed-bar reversal threshold; engineering tolerance
    flag_stop_buffer_atr: float = 0.05    # place SL beyond F, not directly on the Flag pivot
    require_symmetry: bool = False        # source treats symmetry as approximate; report unless explicitly required
    require_hook_hook_rally: bool = False # conditional confirmation; not a universal gate
    m30_use_864_target: bool = True
    min_rr_math: float = 3.5   # اسلاید Nodal_Displacement_Sequencing_Algo: Ratio >= 3.5 (قبلاً 3.0)
    min_rr_strategy: float = 10.0
    # NDS Strategy V1.2 p.107 asks for a reward/risk ratio above 1:10 before entry.
    enforce_rr_1_to_10: bool = True

    max_symmetry_deviation: float = 0.075

    # --- قواعد منطبق بر جزوه NDS (فصل ۲ و ۳) ---
    # فلگ ستون ستاپ 123Flag است؛ بدون فلگ حد ضرر «پشت فلگ» معنا ندارد -> no setup = no trade
    require_flag: bool = True
    # از بین تأییدهای تقارن/سطح ۸۶.۴/هوک-هوک-رالی حداقل چند مورد (علاوه بر فلگ و سکانس ۱-۲-۳)
    # بین دو نود هم‌سمت باید حداقل یک نود مخالف باشد (ورود خریداران بین کف‌ها - Algorithmic_Trading_Framework §2.5)
    # فیلتر تایم‌فریم بالا: off | soft | strict  (جزوه: سوپر-اسکالپ نیازی به روند HTF ندارد؛ هم‌جهتی فقط اعتبار می‌دهد)
    htf_filter_mode: str = "soft"
    # حالت تارگت: flag_z (چک‌لیست سوپر-اسکالپ: TP روی نقطه Z فلگ) | open_nodes (نودهای ۱ و ۲ باز)
    tp_mode: str = "open_nodes"
    # گیت R:R (تابع _min_required_rr قبلاً هیچ‌جا صدا زده نمی‌شد)
    enforce_min_rr: bool = True
    # فاصلهٔ تراز تقریبی هوک؛ صرفاً تشخیصی و خارج از هسته تشخیص نود
    hook_min_room_atr_mult: float = 1.0
    # جلوگیری از صدور مجدد سیگنال برای همان N3
    dedupe_signals: bool = True
    # هم‌راستایی Random Forest با جهت معامله؛ پیش‌فرض فقط اطلاعاتی است.
    require_rf_alignment: bool = False
    # Y-axis Y1/Y2/Y3 corrections should retrace approximately 86.4% of each
    # preceding X-axis rally. Absolute ratio tolerance (e.g. 0.06 = +/- 6 pp).
    pullback_86_tolerance: float = 0.06
    # sl_mode: flag (روی F) | n3 (روی کمترین Valley از S1..S3)
    sl_mode: str = "flag"
    # تارگت «تقارن برداری»: P(N_{n+1}) = P_retracement + sgn(dP) * dP_impulsive
    # رژیم هرست (Fractal deck): 0.45<H<0.55 تصادفی -> کاهش/توقف پوزیشن (پیش‌فرض فقط اطلاعاتی)
    block_random_hurst_regime: bool = False
    hurst_random_band: tuple[float, float] = (0.45, 0.55)

    # مدل اصلاح خطای روند: چندجمله‌ای کمترین مربعات + RandomForestRegressor روی residualها
    # Degree is selected causally per fit by BIC (implementation heuristic).
    poly_degree: int | None = None
    # Adaptive node confirmation; early-entry reversal thresholds are ATR/fraction based.
    node_prominence_sigma: float = 3.0
    # A post-S3 pullback may trigger an early entry on the first closed candle
    # that turns back with the main NDS direction; no confirmed derivative node is required.
    early_reversal_min_pullback_atr: float = 0.20
    early_reversal_min_pullback_fraction: float = 0.08
    early_reversal_min_recovery_atr: float = 0.05
    early_reversal_min_recovery_fraction: float = 0.10
    early_reversal_min_close_location: float = 0.55
    rf_n_estimators: int = 120
    rf_max_depth: int | None = 6
    rf_min_samples_leaf: int = 3
    rf_min_training_samples: int = 24
    rf_validation_fraction: float = 0.20
    rf_random_state: int = 42
    rf_trust_error_norm_max: float = 0.50

    account_balance: float = 100.0
    risk_per_trade_pct: float = 0.01
    point_value_per_lot: float = 1.0

    # پارامترهای مدیریت ریسک DVA-AR
    current_drawdown_pct: float = 0.0
    max_drawdown_pct: float = 0.10
    loss_to_recover: float = 0.0
    recovery_horizon_trades: int = 5
    tail_risk_atr_mult: float = 0.15


@dataclass
class ScalpSignal:
    symbol: str
    timeframe: str
    direction: Direction
    entry_price: float
    stop_loss: float
    take_profit_z: float
    risk_reward: float
    lot_size: float
    cycle_polarity: CyclePolarity
    hook_type: HookType | None
    open_cycles: list[OpenCycleMarker]
    confirmations: dict[str, bool]
    math_metrics: dict[str, float]
    timestamp: datetime
    notes: list[str] = field(default_factory=list)
    chart_annotations: dict[str, Any] = field(default_factory=dict)


class RandomForestNDSModel:
    """Polynomial trend + Random Forest residual correction, following AI-NDS.Final.

    Baseline:
        T(x) = sum(alpha_d * x**d)
    Residual target:
        epsilon_t = y_t - T(x_t)
    Updated forecast:
        T_updated(x) = T(x) + RF(features_from_past_only)

    Each RF training row is built only from candles strictly before its target bar.
    Validation is chronological (no shuffled train/test split). The NSI proxy below
    uses differences between observed nodal displacements; the source documents do
    not operationally define S(.) or cycle lag k, so it is explicitly only a proxy.
    """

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

    def _poly_matrix(self, t_norm: np.ndarray) -> np.ndarray:
        return np.column_stack([t_norm ** d for d in range((self.poly_degree or 5) + 1)])

    def fit_least_squares(self, t_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
        """Fit the polynomial baseline with a numerically stable least-squares solve."""
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        y_arr = np.asarray(y_vals, dtype=float).reshape(-1)
        if t_arr.size != y_arr.size or t_arr.size == 0:
            raise ValueError("t_vals and y_vals must have the same non-zero length")
        if not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(y_arr)):
            raise ValueError("Polynomial training data must be finite")

        self._t0 = float(t_arr[0])
        self._span = max(float(t_arr[-1] - t_arr[0]), 1.0)
        self._feature_span = max(float(t_arr[-1] - t_arr[0]), 1.0)
        if self._adaptive_poly_degree or self.poly_degree is None:
            selected = _select_polynomial_degree(y_arr, min_degree=1, max_degree=None)
            if selected is None:
                raise ValueError("At least 2 finite observations are required for a polynomial fit")
            self.poly_degree = selected[1]
        degree = int(self.poly_degree)
        if t_arr.size < degree + 1:
            raise ValueError(f"Need at least {degree + 1} observations for configured degree-{degree} NDS fit")
        x = (t_arr - self._t0) / self._span
        design = np.column_stack([x ** d for d in range(degree + 1)])
        coef, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
        if degree < self.poly_degree:
            coef = np.pad(coef, (0, self.poly_degree - degree))
        self.alpha = coef
        return coef

    def _poly_predict(self, t_vals: np.ndarray, *, t0: float | None = None, span: float | None = None,
                      alpha: np.ndarray | None = None) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        coeff = self.alpha if alpha is None else alpha
        if coeff is None:
            return np.zeros(t_arr.size, dtype=float)
        origin = self._t0 if t0 is None else float(t0)
        scale = self._span if span is None else max(float(span), 1.0)
        norm = (t_arr - origin) / scale
        return self._poly_matrix(norm) @ coeff

    @staticmethod
    def _safe_log_return(prices: np.ndarray, lag: int) -> float:
        if prices.size <= lag:
            return 0.0
        a = float(prices[-1 - lag])
        b = float(prices[-1])
        if a <= 0.0 or b <= 0.0:
            return 0.0
        return float(np.log(b / a))

    def _feature_row(
        self,
        target_index: int,
        history_prices: np.ndarray,
        history_candles: list[Candle] | None,
        feature_span: float,
        node_snapshots: list[dict[str, Any]] | None = None,
        node_snapshot: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Create a fixed-width, past-only feature vector for target_index."""
        prices = np.asarray(history_prices, dtype=float).reshape(-1)
        prices = prices[np.isfinite(prices)]
        px = float(prices[-1]) if prices.size else 0.0
        scale = max(abs(px), 1e-9)
        returns = np.diff(np.log(np.maximum(prices, 1e-12))) if prices.size >= 2 else np.array([], dtype=float)
        history_size = max(int(prices.size), 1)
        # Horizons are data-size adaptive, not fixed 1/2/3/5/8/13-bar windows.
        lag_exponents = (0.10, 0.18, 0.26, 0.34, 0.42, 0.50)
        adaptive_lags = [max(1, int(round(history_size ** power))) for power in lag_exponents]
        feature_windows = [max(2, int(round(history_size ** power))) for power in (0.25, 0.40, 0.55)]

        feats: list[float] = [float(target_index / max(feature_span, 1.0))]
        for lag in adaptive_lags:
            feats.append(self._safe_log_return(prices, lag))
        for win in feature_windows:
            r = returns[-win:]
            feats.append(float(np.std(r)) if r.size >= 2 else 0.0)
            feats.append(float(np.mean(np.abs(r))) if r.size else 0.0)

        # Multi-scale price slopes, normalized to the current price.
        for win in feature_windows:
            w = prices[-win:]
            if w.size >= 2:
                x = np.arange(w.size, dtype=float)
                slope = float(np.polyfit(x, w, 1)[0])
                feats.append(slope / scale)
            else:
                feats.append(0.0)

        # Candle geometry / activity. The target candle is deliberately excluded.
        history_candles = history_candles or []
        activity_window = min(len(history_candles), max(1, int(math.ceil(math.sqrt(max(len(history_candles), 1))))))
        recent = history_candles[-activity_window:]
        if recent and px != 0.0:
            c = recent[-1]
            candle_range = max(float(c.high - c.low), 0.0)
            feats.extend([
                candle_range / scale,
                (float(c.close - c.open)) / scale,
                (float(c.high - max(c.open, c.close))) / scale,
                (float(min(c.open, c.close) - c.low)) / scale,
            ])
            vols = np.asarray([max(float(x.volume), 0.0) for x in recent], dtype=float)
            med_vol = float(np.median(vols)) if vols.size else 0.0
            volume_window = max(1, int(math.ceil(math.sqrt(max(vols.size, 1)))))
            feats.append(float(c.volume / med_vol) if med_vol > 0 else 0.0)
            feats.append(float(np.mean(vols[-volume_window:]) / med_vol) if med_vol > 0 else 0.0)
        else:
            feats.extend([0.0] * 6)

        # Nodal features use the complete causal prefix. Snapshots are precomputed
        # once for the full input stream, avoiding a full node extraction per row.
        snapshot: dict[str, Any] | None = node_snapshot
        if snapshot is None and node_snapshots is not None and target_index > 0 and target_index - 1 < len(node_snapshots):
            snapshot = node_snapshots[target_index - 1]
        elif snapshot is None and history_candles:
            snap_list = _build_causal_node_snapshots(history_candles)
            snapshot = snap_list[-1] if snap_list else None
        snapshot = snapshot or {}
        latest_price = px if px != 0.0 else 1.0
        latest_high = snapshot.get("latest_high")
        previous_high = snapshot.get("previous_high")
        latest_low = snapshot.get("latest_low")
        previous_low = snapshot.get("previous_low")
        high_count = int(snapshot.get("high_count", 0))
        low_count = int(snapshot.get("low_count", 0))
        latest_nodes = snapshot.get("latest_nodes", ())
        feats.append((latest_price - latest_high.price) / scale if latest_high else 0.0)
        feats.append((latest_price - latest_low.price) / scale if latest_low else 0.0)
        feats.append((latest_high.price - previous_high.price) / scale
                     if latest_high and previous_high else 0.0)
        feats.append((latest_low.price - previous_low.price) / scale
                     if latest_low and previous_low else 0.0)
        hist_len = max(len(history_candles or []), 1)
        feats.append((len(history_candles) - 1 - latest_high.x_coord) / hist_len
                     if latest_high and history_candles else 1.0)
        feats.append((len(history_candles) - 1 - latest_low.x_coord) / hist_len
                     if latest_low and history_candles else 1.0)
        nodal_deltas = np.diff([node.price for node in latest_nodes]) if len(latest_nodes) >= 2 else np.array([], dtype=float)
        feats.append(float(np.mean(np.abs(np.diff(nodal_deltas))) / scale)
                     if nodal_deltas.size >= 2 else 0.0)
        feats.append(float(high_count))
        feats.append(float(low_count))

        row = np.asarray(feats, dtype=float)
        row[~np.isfinite(row)] = 0.0
        return row

    def _feature_matrix(
        self,
        indices: list[int],
        y_vals: np.ndarray,
        candles: list[Candle] | None,
        feature_span: float,
        node_snapshots: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        rows = []
        for idx in indices:
            hist_prices = np.asarray(y_vals[:idx], dtype=float)
            hist_candles = candles[:idx] if candles is not None else None
            rows.append(self._feature_row(idx, hist_prices, hist_candles, feature_span, node_snapshots))
        if not rows:
            return np.empty((0, self.feature_count or 0), dtype=float)
        return np.vstack(rows)

    def fit_linear_segment_slope(self, t_seg: np.ndarray, y_seg: np.ndarray) -> tuple[float, float]:
        """Linear segment fit retained for the piecewise continuity diagnostic."""
        if len(t_seg) < 2:
            val = float(y_seg[0]) if len(y_seg) else 0.0
            return val, 0.0
        span = max(float(t_seg[-1] - t_seg[0]), 1e-9)
        t_norm = (np.asarray(t_seg, dtype=float) - float(t_seg[0])) / span
        slope, intercept = np.polyfit(t_norm, np.asarray(y_seg, dtype=float), 1)
        return float(intercept), float(slope)

    def train_step(self, t_vals: np.ndarray, y_vals: np.ndarray,
                   candles: list[Candle] | None = None) -> float:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        y_arr = np.asarray(y_vals, dtype=float).reshape(-1)
        n = min(t_arr.size, y_arr.size)
        if n < 4:
            self.model = None
            self.alpha = None
            self.last_mse = 0.0
            self.last_error_norm = float("inf")
            return self.last_mse
        t_arr = t_arr[:n]
        y_arr = y_arr[:n]
        candle_data = candles[:n] if candles is not None else None
        if not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(y_arr)):
            raise ValueError("Random Forest training data must be finite")

        # Chronological holdout: residual model is trained only on the earlier part.
        split = int(np.floor(n * (1.0 - self.validation_fraction)))
        split = min(max(split, (self.poly_degree or 5) + 3), n - 1)
        train_indices = list(range(1, split))
        val_indices = list(range(split, n))
        self._feature_span = max(float(t_arr[-1] - t_arr[0]), 1.0)

        if len(train_indices) < self.min_training_samples or len(val_indices) < 2:
            # Keep a deterministic polynomial-only fallback; RF is not trusted yet.
            self.fit_least_squares(t_arr, y_arr)
            self.model = None
            self.last_mse = 0.0
            self.last_error_norm = float("inf")
            self.validation_samples = len(val_indices)
            self.trained_steps += 1
            return self.last_mse

        # Fit baseline on the training prefix only for validation.
        t_train = t_arr[:split]
        y_train = y_arr[:split]
        val_alpha = self._least_squares_coefficients(t_train, y_train)
        val_t0 = float(t_train[0])
        val_span = max(float(t_train[-1] - t_train[0]), 1.0)
        baseline_train = self._poly_values(t_train, val_alpha, val_t0, val_span)
        residual_train = y_train - baseline_train

        node_snapshots = _build_causal_node_snapshots(
            candle_data, node_prominence_sigma=self.node_prominence_sigma
        ) if candle_data else None
        X_train = self._feature_matrix(train_indices, y_arr, candle_data, self._feature_span, node_snapshots)
        X_val = self._feature_matrix(val_indices, y_arr, candle_data, self._feature_span, node_snapshots)
        self.feature_count = int(X_train.shape[1]) if X_train.ndim == 2 else 0
        if X_train.shape[0] < self.min_training_samples:
            self.fit_least_squares(t_arr, y_arr)
            self.model = None
            self.last_mse = 0.0
            self.last_error_norm = float("inf")
            self.validation_samples = len(val_indices)
            return self.last_mse

        residual_targets = residual_train[1:split]
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=1,
            max_features=1.0,
        )
        self.model.fit(X_train, residual_targets)

        baseline_val = self._poly_values(t_arr[val_indices], val_alpha, val_t0, val_span)
        corrected_val = baseline_val + self.model.predict(X_val)
        errors = y_arr[val_indices] - corrected_val
        self.last_mse = float(np.mean(errors ** 2))
        validation_scale = max(float(np.std(y_arr[val_indices])), 1e-9)
        self.last_error_norm = float(np.sqrt(self.last_mse) / validation_scale)
        self.validation_samples = len(val_indices)

        # Refit the deployed baseline and RF residual-corrector on the full window.
        self.fit_least_squares(t_arr, y_arr)
        baseline_all = self._poly_predict(t_arr)
        residual_all = y_arr - baseline_all
        all_indices = list(range(1, n))
        X_all = self._feature_matrix(all_indices, y_arr, candle_data, self._feature_span, node_snapshots)
        final_model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=1,
            max_features=1.0,
        )
        final_model.fit(X_all, residual_all[1:])
        self.model = final_model
        self.trained_steps += 1
        return self.last_mse

    def _least_squares_coefficients(self, t_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
        t = np.asarray(t_vals, dtype=float).reshape(-1)
        y = np.asarray(y_vals, dtype=float).reshape(-1)
        origin = float(t[0])
        span = max(float(t[-1] - t[0]), 1.0)
        if self._adaptive_poly_degree or self.poly_degree is None:
            selected = _select_polynomial_degree(y, min_degree=1, max_degree=None)
            if selected is None:
                raise ValueError("At least 2 finite observations are required for a polynomial fit")
            self.poly_degree = selected[1]
        degree = int(self.poly_degree)
        if len(t) < degree + 1:
            raise ValueError(f"Need at least {degree + 1} observations for configured degree-{degree} NDS fit")
        tn = (t - origin) / span
        design = np.column_stack([tn ** d for d in range(degree + 1)])
        coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        if degree < self.poly_degree:
            coef = np.pad(coef, (0, self.poly_degree - degree))
        return coef

    def _poly_values(self, t_vals: np.ndarray, alpha: np.ndarray, t0: float, span: float) -> np.ndarray:
        t = np.asarray(t_vals, dtype=float).reshape(-1)
        tn = (t - t0) / max(float(span), 1.0)
        return self._poly_matrix(tn) @ alpha

    def predict(self, t_vals: np.ndarray, y_vals: np.ndarray | None = None,
                candles: list[Candle] | None = None,
                node_snapshot: dict[str, Any] | None = None) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
        if t_arr.size == 0:
            return np.array([], dtype=float)
        if self.alpha is None:
            if y_vals is not None and len(y_vals):
                self.fit_least_squares(np.arange(len(y_vals), dtype=float), np.asarray(y_vals, dtype=float))
            else:
                return np.zeros(t_arr.size, dtype=float)
        base = self._poly_predict(t_arr)
        if self.model is None or y_vals is None or len(y_vals) == 0:
            return base
        y_arr = np.asarray(y_vals, dtype=float).reshape(-1)
        candle_data = candles if candles is not None else None
        node_snapshots = _build_causal_node_snapshots(
            candle_data, node_prominence_sigma=self.node_prominence_sigma
        ) if candle_data and node_snapshot is None else None
        features = np.vstack([
            self._feature_row(int(round(t)), y_arr, candle_data, self._feature_span, node_snapshots, node_snapshot)
            for t in t_arr
        ])
        return base + self.model.predict(features)

    def save_state(self, file_path: str) -> None:
        """Persist the fitted Random Forest and polynomial baseline using joblib.

        Only load model files produced by a trusted local process: joblib uses pickle
        internally and loading an untrusted artifact can execute code.
        """
        import os
        import joblib

        target_path = file_path if file_path.endswith(".joblib") else f"{file_path}.joblib"
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
        joblib.dump({
            "poly_degree": self.poly_degree,
            "adaptive_poly_degree": self._adaptive_poly_degree,
            "alpha": self.alpha,
            "model": self.model,
            "last_mse": self.last_mse,
            "last_error_norm": self.last_error_norm,
            "trained_steps": self.trained_steps,
            "validation_samples": self.validation_samples,
            "feature_count": self.feature_count,
            "t0": self._t0,
            "span": self._span,
            "feature_span": self._feature_span,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "min_training_samples": self.min_training_samples,
            "validation_fraction": self.validation_fraction,
            "random_state": self.random_state,
            "node_prominence_sigma": self.node_prominence_sigma,
        }, target_path)

    def load_state(self, file_path: str) -> bool:
        import os
        import joblib

        target_path = file_path if file_path.endswith(".joblib") else f"{file_path}.joblib"
        if not os.path.exists(target_path):
            return False
        state = joblib.load(target_path)
        saved_degree = state.get("poly_degree", self.poly_degree)
        self.poly_degree = None if saved_degree is None else int(saved_degree)
        self._adaptive_poly_degree = bool(state.get("adaptive_poly_degree", self.poly_degree is None))
        self.alpha = state.get("alpha")
        self.model = state.get("model")
        self.last_mse = float(state.get("last_mse", 0.0))
        self.last_error_norm = float(state.get("last_error_norm", float("inf")))
        self.trained_steps = int(state.get("trained_steps", 0))
        self.validation_samples = int(state.get("validation_samples", 0))
        self.feature_count = int(state.get("feature_count", 0))
        self.n_estimators = int(state.get("n_estimators", self.n_estimators))
        self.max_depth = state.get("max_depth", self.max_depth)
        self.min_samples_leaf = int(state.get("min_samples_leaf", self.min_samples_leaf))
        self.min_training_samples = int(state.get("min_training_samples", self.min_training_samples))
        self.validation_fraction = float(state.get("validation_fraction", self.validation_fraction))
        self.random_state = int(state.get("random_state", self.random_state))
        self.node_prominence_sigma = float(state.get("node_prominence_sigma", self.node_prominence_sigma))
        self._t0 = float(state.get("t0", 0.0))
        self._span = float(state.get("span", 1.0))
        self._feature_span = float(state.get("feature_span", 1.0))
        return True



def evaluate_piecewise_trend_pullback_continuity(
    candles: list[Candle],
    nodes: list[Node],
    model: RandomForestNDSModel,
) -> tuple[bool, float, list[float]]:
    """Fit local polynomial pieces and test adjacent endpoint continuity.

    This is an approximate numerical check of the T_i/P_i boundary equalities
    stated in NDS ALL. The source does not prescribe a noise tolerance; the
    implementation uses one quarter of the standard deviation of close changes.
    """
    if len(nodes) < 3 or len(candles) < 4:
        return False, 0.0, []

    closes = np.asarray([c.close for c in candles], dtype=float)
    slopes: list[float] = []
    segment_end_vals: list[float] = []
    segment_start_vals: list[float] = []

    node_indices = [
        int(np.clip(round(nd.x_coord), 0, len(candles) - 1))
        for nd in nodes
    ]
    for k in range(len(node_indices) - 1):
        i_start, i_end = sorted((node_indices[k], node_indices[k + 1]))
        if i_end - i_start < 1:
            continue
        y_seg = closes[i_start:i_end + 1]
        if y_seg.size < 2 or not np.all(np.isfinite(y_seg)):
            continue
        t_norm = np.linspace(0.0, 1.0, y_seg.size)
        # Fit in a Chebyshev basis on a scaled [0, 1] domain. This is
        # substantially better conditioned than the power-basis Vandermonde
        # fit used by np.polyfit, especially for higher polynomial degrees.
        requested_degree = model.poly_degree
        if requested_degree is None:
            requested_degree = min(3, y_seg.size - 1)
        degree = min(max(int(requested_degree), 1), y_seg.size - 1)
        fitted = np.polynomial.Chebyshev.fit(
            t_norm, y_seg, degree, domain=[0.0, 1.0]
        )
        segment_start_vals.append(float(fitted(0.0)))
        segment_end_vals.append(float(fitted(1.0)))
        slopes.append(
            float(fitted.deriv()(0.5) / max(i_end - i_start, 1))
        )

    if len(segment_end_vals) < 2:
        return False, 0.0, slopes

    gaps = [
        abs(segment_end_vals[j] - segment_start_vals[j + 1])
        for j in range(len(segment_end_vals) - 1)
    ]
    mean_gap = float(np.mean(gaps))
    close_changes = np.diff(closes)
    noise_scale = float(np.std(close_changes)) if close_changes.size else 0.0
    tolerance = max(0.25 * noise_scale, 1e-8)
    return mean_gap <= tolerance, mean_gap, slopes


def compute_recursive_fractal_and_p_model(
    candles: list[Candle],
    base_timeframe_minutes: float = 1.0,
    confirmed_nodes: list[Node] | None = None,
) -> dict[str, float]:
    """Return documented scale levels plus an explicitly heuristic scalar P proxy.

    The factor-of-three timeframe scaling and equal T/3 decomposition are taken
    from NDS ALL. The 25%/25%/50% allocation is a code-specific assumption.
    Hook totals follow the later NDS ALL expression (1.14*H); the 2019 cycle
    notes instead define net cycle movement as 0.14*R. Those versions differ.
    """
    closes = np.array([c.close for c in candles], dtype=float)
    total_move = abs(float(closes[-1] - closes[0])) if len(closes) >= 2 else 0.0
    h1_init = total_move * 0.25
    h2_init = total_move * 0.25
    trend_t = total_move * 0.50

    h1_total = 0.14 * h1_init + h1_init
    h2_total = 0.14 * h2_init + h2_init
    p_model_total = h1_total + h2_total + trend_t

    tau_l1 = base_timeframe_minutes / 3.0
    tau_l2 = base_timeframe_minutes / 9.0
    tau_l3 = base_timeframe_minutes / 27.0

    # NSI proxy from actual alternating nodal displacements, not every candle close.
    # AI-NDS.Final leaves the symmetry operator S(.) and lag k unspecified; this
    # metric therefore remains an explicitly approximate first-difference proxy.
    if confirmed_nodes is None:
        node_highs, node_lows, _ = extract_nodes_and_open_cycles(candles)
        confirmed_nodes = node_highs + node_lows
    ordered_nodes = sorted(confirmed_nodes, key=lambda node: node.x_coord)
    clean_nodes: list[Node] = []
    for node in ordered_nodes:
        if clean_nodes and node.x_coord == clean_nodes[-1].x_coord:
            clean_nodes.pop()
            continue
        clean_nodes.append(node)
    node_displacements = np.diff([node.price for node in clean_nodes]) if len(clean_nodes) >= 2 else np.array([])
    nsi = (float(np.mean(np.abs(np.diff(node_displacements))))
           if node_displacements.size >= 2 else 0.0)

    # سکانس Y و Y + K% برای K = 1, 2, 3
    y_base = float(closes[-1]) if len(closes) else 0.0
    y_plus_1pct = y_base * 1.01
    y_plus_2pct = y_base * 1.02
    y_plus_3pct = y_base * 1.03

    return {
        "fractal_tau_1": tau_l1,
        "fractal_tau_2": tau_l2,
        "fractal_tau_3": tau_l3,
        "trend_part_1_of_3": trend_t / 3.0,
        "trend_part_2_of_3": trend_t / 3.0,
        "trend_part_3_of_3": trend_t / 3.0,
        "hook1_total": h1_total,
        "hook2_total": h2_total,
        "P_combined_model": p_model_total,
        "P_combined_model_is_proxy": 1.0,
        "nodal_symmetry_index_nsi": nsi,
        "nodal_symmetry_index_is_proxy": 1.0,
        "y_plus_1pct": y_plus_1pct,
        "y_plus_2pct": y_plus_2pct,
        "y_plus_3pct": y_plus_3pct,
    }


def compute_dynamic_scan_count(candles: list[Candle], cfg: NDSConfig) -> int:
    """Deprecated compatibility helper: NDS analysis always sees full available history."""
    return len(candles)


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


def estimate_hurst_exponent_dfa(series: np.ndarray) -> float:
    n = len(series)
    if n < 8:
        return 0.5
    y = np.cumsum(series - np.mean(series))
    scales: list[int] = []
    scale = 2
    while scale < max(3, n // 2):
        scales.append(scale)
        scale *= 2
    if len(scales) < 2:
        return 0.5

    log_s: list[float] = []
    log_f: list[float] = []
    for s in scales:
        num_seg = n // s
        flucts: list[float] = []
        for idx in range(num_seg):
            seg = y[idx * s : (idx + 1) * s]
            t = np.arange(s, dtype=float)
            slope, intercept = np.polyfit(t, seg, 1)
            flucts.append(float(np.sqrt(np.mean((seg - (slope * t + intercept)) ** 2))))
        if flucts and np.mean(flucts) > 0:
            log_s.append(math.log(s))
            log_f.append(math.log(float(np.mean(flucts))))

    if len(log_s) < 2:
        return 0.5
    h_val, _ = np.polyfit(np.array(log_s), np.array(log_f), 1)
    return float(np.clip(h_val, 0.0, 1.0))


@dataclass
class KalmanLegEstimator:
    state_est: float = 0.0
    error_cov: float = 1.0
    prev_error: float = 0.0

    def update(self, observed_leg: float, atr: float, hurst_h: float) -> tuple[float, float, float]:
        scale_ref = atr if atr > 0 else max(abs(observed_leg) * 0.1, 1e-6)
        q_t = max(scale_ref * (0.05 + abs(hurst_h - 0.5)), 1e-9)
        r_t = max(scale_ref * (0.30 if hurst_h >= 0.5 else 0.15), 1e-9)

        pred_state = self.state_est if self.state_est > 0 else observed_leg
        pred_cov = self.error_cov + q_t

        innovation = observed_leg - pred_state
        kalman_gain = pred_cov / (pred_cov + r_t) if (pred_cov + r_t) > 0 else 0.0
        if innovation * self.prev_error > 0:
            kalman_gain = min(1.0, kalman_gain * 1.15)

        updated = pred_state + kalman_gain * innovation
        self.error_cov = (1.0 - kalman_gain) * pred_cov
        self.state_est = updated
        self.prev_error = innovation
        sym_dev = abs(observed_leg - updated) / max(abs(updated), 1e-9)
        return updated, kalman_gain, sym_dev


def _select_polynomial_degree(values: np.ndarray, min_degree: int = 1,
                              max_degree: int | None = None) -> tuple[np.ndarray, int] | None:
    """Select an ordinary positive integer polynomial degree using causal BIC.

    Every integer order in the feasible range is eligible; no divisibility rule
    or 3k-only fallback is applied. Candidates leave at least one residual
    degree of freedom and are rejected when the design matrix is rank deficient.
    """
    y = np.asarray(values, dtype=float).reshape(-1)
    n = int(y.size)
    if n < 4 or not np.all(np.isfinite(y)):
        return None
    lower = max(1, int(min_degree))
    upper = n - 2
    if max_degree is not None:
        upper = min(upper, int(max_degree))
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
            # Floor near machine precision so an exact low-order polynomial is
            # not rewarded for fitting floating-point round-off with needless
            # higher orders. This is numerical regularization, not a degree cap.
            numerical_floor = np.finfo(float).eps * max(float(np.dot(y, y)), 1.0)
            rss = max(float(np.dot(residual, residual)), numerical_floor)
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
    """Choose causal, data-adaptive fit lengths without a fixed lookback ceiling.

    `values` may be only the recent tail of the stream. `total_available` keeps the
    scale tied to the complete history, while `global_volatility` is an online
    Welford estimate so each incoming candle does not rescan all prior returns.
    """
    y = np.asarray(values[:end_index + 1], dtype=float)
    available = int(total_available if total_available is not None else y.size)
    if available < 7 or y.size < 7:
        return []
    diffs = np.diff(y)
    if diffs.size >= 4:
        recent_n = min(diffs.size, max(3, int(math.ceil(math.sqrt(available)))))
        recent = diffs[-recent_n:]
        recent_med = float(np.median(np.abs(recent - np.median(recent))))
        if global_volatility is None:
            global_scale = float(np.median(np.abs(diffs - np.median(diffs))))
        else:
            global_scale = float(global_volatility)
        if global_scale > 1e-12 and recent_med > 1e-12:
            regime_scale = float(np.clip(math.sqrt(global_scale / recent_med), 0.65, 1.65))
        else:
            regime_scale = 1.0
    else:
        regime_scale = 1.0
    base = int(round(math.sqrt(available) * regime_scale))
    base = min(available, max(7, base))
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
    """Causal adaptive-scale first/second polynomial derivatives at a right edge."""
    arr = np.asarray(values, dtype=float)
    if end_index < 0 or end_index >= arr.size:
        return None
    lengths = [int(window)] if window is not None else _adaptive_derivative_windows(
        arr, end_index, total_available=total_available, global_volatility=global_volatility
    )
    estimates: list[tuple[float, float]] = []
    for length in lengths:
        start = end_index - length + 1
        if start < 0 or length < 7:
            continue
        y = arr[start:end_index + 1]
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
    """Append-only derivative node detector with adaptive prominence confirmation.

    A derivative reversal creates a *candidate* pivot. The pivot becomes a confirmed
    N/S node only after price reverses from it by a volatility-scaled amount. This
    prevents ordinary bar noise and small oscillations from being promoted to market
    movements. Confirmation is delayed until a closed candle and is never backdated
    as an available signal; `x_coord` stores the estimated pivot, `timestamp` stores
    when the pivot became knowable.
    """
    def __init__(
        self,
        polynomial_degree: int | None = None,
        derivative_window: int | None = None,
        prominence_sigma: float = 3.0,
    ):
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
            # In very smooth data the robust local-noise estimate can be zero.
            # The global online scale is a conservative fallback, not a fixed price unit.
            robust_sigma = min(max(global_vol * 0.25, 0.0), max(global_vol, 0.0))
        # A logarithmic scale adapts with history without making the threshold grow
        # as n**1/4 (which suppressed ordinary but meaningful swings in long histories).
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
        # Largest adaptive fit is <= about 2.23*sqrt(history); keep a small margin.
        tail_size = min(total_available, max(7, int(math.ceil(2.35 * math.sqrt(total_available))) + 2))
        tail_candles = self.candles[-tail_size:]
        closes = np.fromiter((c.close for c in tail_candles), dtype=float, count=len(tail_candles))
        global_vol = math.sqrt(max(self._diff_m2 / max(self._diff_count, 1), 0.0))
        fit = _local_polynomial_slope(
            closes, len(closes) - 1, self.polynomial_degree, self.derivative_window,
            total_available=total_available, global_volatility=global_vol,
        )
        self.estimates.append(fit)

        # A pending pivot may extend before it is confirmed. An opposite candidate is
        # held as deferred state until the prior pivot has earned confirmation; this
        # prevents small intermediate reversals from erasing a larger real movement.
        def _extend_candidate(kind: str | None, price: float | None, x_coord: float | None):
            if kind == "HIGH" and price is not None and candle.high > price:
                return float(candle.high), float(i)
            if kind == "LOW" and price is not None and candle.low < price:
                return float(candle.low), float(i)
            return price, x_coord

        self._pending_price, self._pending_x = _extend_candidate(
            self._pending_kind, self._pending_price, self._pending_x
        )
        self._deferred_price, self._deferred_x = _extend_candidate(
            self._deferred_kind, self._deferred_price, self._deferred_x
        )

        if fit is not None and len(self.estimates) >= 2:
            prev = self.estimates[-2]
            if prev is not None:
                d0, _ = prev
                d1, curvature = fit
                kind = None
                if d0 > 0.0 and d1 <= 0.0 and curvature < 0.0:
                    kind = "HIGH"
                elif d0 < 0.0 and d1 >= 0.0 and curvature > 0.0:
                    kind = "LOW"
                if kind is not None:
                    denom = abs(d0) + abs(d1)
                    frac = abs(d0) / denom if denom > 1e-15 else 0.5
                    x_root = float((i - 1) + frac)
                    # The derivative root is continuous; the executable chart pivot is
                    # the true OHLC extreme in its local bracket, not the rounded root bar.
                    left = max(0, int(math.floor(x_root)) - 1)
                    right = min(i, int(math.ceil(x_root)) + 1)
                    bracket = self.candles[left:right + 1]
                    if kind == "HIGH":
                        offset = max(range(len(bracket)), key=lambda j: bracket[j].high)
                        price = float(bracket[offset].high)
                    else:
                        offset = min(range(len(bracket)), key=lambda j: bracket[j].low)
                        price = float(bracket[offset].low)
                    pivot_i = left + int(offset)
                    x_root = float(pivot_i)
                    if self._pending_kind is None:
                        self._pending_kind, self._pending_price, self._pending_x = kind, price, x_root
                    elif kind == self._pending_kind:
                        improves = price > float(self._pending_price) if kind == "HIGH" else price < float(self._pending_price)
                        if improves:
                            self._pending_price, self._pending_x = price, x_root
                        # A renewed candidate on the pending side invalidates a minor
                        # deferred counter-swing that did not itself earn confirmation.
                        if self._deferred_kind is not None:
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
                        # Candidate returned to the pending side after a deferred
                        # counter-swing; keep only the newest meaningful extreme.
                        self._pending_kind, self._pending_price, self._pending_x = kind, price, x_root
                        self._deferred_kind = self._deferred_price = self._deferred_x = None

        if self._pending_kind is None or self._pending_price is None or self._pending_x is None:
            return
        threshold = self._prominence_threshold(closes, total_available, global_vol)
        if self._pending_kind == "HIGH":
            reversal = float(self._pending_price - candle.close)
        else:
            reversal = float(candle.close - self._pending_price)
        if reversal + 1e-12 < threshold:
            return

        pivot_i = min(max(int(round(float(self._pending_x))), 0), len(self.candles) - 1)
        pivot_bar = self.candles[pivot_i]
        prominence = float(reversal)
        slope_now = float(fit[0]) if fit is not None else 0.0
        curvature_now = float(fit[1]) if fit is not None else 0.0
        self.nodes.append(Node(
            len(self.nodes) + 1,
            float(self._pending_price),
            candle.timestamp,
            self._pending_kind,
            float(pivot_i),
            float(self._pending_price),
            pivot_bar.timestamp,
            int(i),
            prominence,
            slope_now,
            curvature_now,
        ))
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
            result.append(OpenCycleMarker(polarity, a, b,
                float(project_864_retracement(a.price, b.price, polarity)), False, "OPEN"))
        return result

    def snapshot(self) -> dict[str, Any]:
        highs = self.highs
        lows = self.lows
        return {
            "latest_high": highs[-1] if highs else None,
            "previous_high": highs[-2] if len(highs) >= 2 else None,
            "latest_low": lows[-1] if lows else None,
            "previous_low": lows[-2] if len(lows) >= 2 else None,
            "high_count": len(highs), "low_count": len(lows),
            "latest_nodes": tuple(self.nodes[-3:]),
        }

def _build_causal_node_snapshots(
    candles: list[Candle] | None,
    polynomial_degree: int | None = None,
    derivative_window: int | None = None,
    node_prominence_sigma: float = 3.0,
) -> list[dict[str, Any]]:
    """One causal detector replay producing one feature snapshot per closed candle."""
    if not candles:
        return []
    detector = AdaptiveNodeDetector(polynomial_degree, derivative_window, node_prominence_sigma)
    snapshots: list[dict[str, Any]] = []
    for candle in candles:
        detector.update(candle)
        snapshots.append(detector.snapshot())
    return snapshots


def extract_nodes_and_open_cycles(
    candles: list[Candle],
    polynomial_degree: int | None = None,
    derivative_window: int | None = None,
    node_prominence_sigma: float = 3.0,
) -> tuple[list[Node], list[Node], list[OpenCycleMarker]]:
    """Batch wrapper around the same append-only detector used by update_closed_candle."""
    detector = AdaptiveNodeDetector(polynomial_degree, derivative_window, node_prominence_sigma)
    for candle in candles:
        detector.update(candle)
    return detector.highs, detector.lows, detector.open_cycles


def numbered_chain(
    candles: list[Candle], highs: list[Node], lows: list[Node],
    min_retrace: float = 0.0, require_between: bool = True,
) -> dict[str, Any] | None:
    """Return the latest canonical bullish N1-S1-N2-S2-N3-S3 sequence.

    N nodes are successive polynomial-derivative maxima; S nodes are the
    intervening minima. NDS sequencing requires N3>N2>N1 and S3>S2>S1.
    min_retrace is retained for API compatibility but intentionally unused:
    no 38.2% threshold is specified by the source documents.
    """
    merged = sorted(highs + lows, key=lambda n: n.x_coord)
    for i in range(len(merged) - 6, -1, -1):
        w = merged[i:i + 6]
        if [n.kind for n in w] != ["HIGH", "LOW", "HIGH", "LOW", "HIGH", "LOW"]:
            continue
        n1, s1, n2, s2, n3, s3 = w
        if not (n1.price < n2.price < n3.price and s1.price < s2.price < s3.price):
            continue
        if require_between and not all(w[j].x_coord < w[j+1].x_coord for j in range(5)):
            continue
        z_candidates = [n for n in lows if n.x_coord < n1.x_coord]
        z = z_candidates[-1] if z_candidates else None
        if z is None:
            continue
        return {
            "z": z, "n1": n1, "s1": s1, "n2": n2, "s2": s2,
            "n3": n3, "s3": s3, "T": float(z.price),
            "P1": float(s1.price), "P2": float(s2.price),
            "P3": float(s3.price),
        }
    return None


def htf_sequencing_bias(candles: list[Candle], highs: list[Node], lows: list[Node], min_retrace: float = 0.0,
                        confirmed_nodes: list[Node] | None = None) -> Direction | None:
    """HTF bias from the same N/S derivative-node sequence used on LTF."""
    bullish = numbered_chain(candles, highs, lows, 0.0, True)
    mirrored = [Candle(c.timestamp, -c.open, -c.low, -c.high, -c.close, c.volume) for c in candles]
    mirrored_nodes = _mirror_nodes(confirmed_nodes) if confirmed_nodes is not None else None
    if mirrored_nodes is not None:
        mh = [n for n in mirrored_nodes if n.kind == "HIGH"]
        ml = [n for n in mirrored_nodes if n.kind == "LOW"]
    else:
        mh, ml, _ = extract_nodes_and_open_cycles(mirrored)
    bearish = numbered_chain(mirrored, mh, ml, 0.0, True)
    if bullish and not bearish:
        return Direction.LONG
    if bearish and not bullish:
        return Direction.SHORT
    if bullish and bearish:
        return Direction.LONG if bullish["s3"].x_coord > bearish["s3"].x_coord else Direction.SHORT
    return None


def extract_htf_trend_context(
    htf_candles: list[Candle] | None,
    min_retrace: float = 0.0,
    confirmed_nodes: list[Node] | None = None,
) -> tuple[list[Node], list[Node], list[OpenCycleMarker], Direction | None]:
    """گره‌ها، سایکل‌های باز و جهت روند HTF (مثل 30Min) با روش سکانس شماره‌گذاری‌شده."""
    if not htf_candles or len(htf_candles) < 2:
        return [], [], [], None
    if confirmed_nodes is None:
        htf_highs, htf_lows, htf_open_cycles = extract_nodes_and_open_cycles(htf_candles)
        confirmed_nodes = htf_highs + htf_lows
    else:
        htf_highs = [n for n in confirmed_nodes if n.kind == "HIGH"]
        htf_lows = [n for n in confirmed_nodes if n.kind == "LOW"]
        ordered = sorted(confirmed_nodes, key=lambda n: n.x_coord)
        htf_open_cycles = []
        for a, b in zip(ordered, ordered[1:]):
            if a.kind == "LOW" and b.kind == "HIGH" and b.price > a.price:
                pol = CyclePolarity.POSITIVE
            elif a.kind == "HIGH" and b.kind == "LOW" and b.price < a.price:
                pol = CyclePolarity.NEGATIVE
            else:
                continue
            htf_open_cycles.append(OpenCycleMarker(pol, a, b, project_864_retracement(a.price, b.price, pol), False, "OPEN"))
    return htf_highs, htf_lows, htf_open_cycles, htf_sequencing_bias(
        htf_candles, htf_highs, htf_lows, 0.0, confirmed_nodes=confirmed_nodes)


def detect_flag_and_waist(
    candles: list[Candle],
    node3: Node,
    direction: Direction,
    cfg: NDSConfig,
) -> tuple[bool, float, float]:
    if len(candles) < 3:
        return False, 0.0, 0.0

    for c in reversed(candles[-3:]):
        if direction == Direction.LONG and c.low < node3.price:
            return True, c.low, (c.high + c.low) / 2.0
        if direction == Direction.SHORT and c.high > node3.price:
            return True, c.high, (c.high + c.low) / 2.0
    return False, 0.0, 0.0


@dataclass(frozen=True)
class FlagInfo:
    ok: bool
    f_price: float = 0.0      # نقطه F: اکسترمم اسپایک (حد ضرر پشت آن)
    z_price: float = 0.0      # نقطه Z: ابتدای اسپایک؛ تارگت اول «حتمی» فلگ
    index: int = -1           # اندیس کندل شروع اسپایک


def detect_flag_z(candles: list[Candle], node3: Node, direction: Direction, cfg: NDSConfig) -> FlagInfo:
    """
    تشخیص هندسی Flag با عبور قیمت از N3 در سه کندل آخر.
    این پیاده‌سازی شرط یا آستانه حجمی اعمال نمی‌کند؛ TP اول = Z و SL دقیقاً پشت F است.
    """
    n = len(candles)
    if n < 3:
        return FlagInfo(False)
    n3_idx = int(node3.x_coord)
    is_long = direction == Direction.LONG

    def _breach(c: Candle) -> bool:
        return c.low < node3.price if is_long else c.high > node3.price

    spike_idx = -1
    for i in range(n - 1, max(n3_idx, n - 4), -1):
        c = candles[i]
        if _breach(c):
            spike_idx = i
        elif spike_idx != -1:
            break
    if spike_idx == -1:
        return FlagInfo(False)

    spike = candles[spike_idx:]
    corr = candles[n3_idx:spike_idx] or [candles[n3_idx]]
    if is_long:
        f_price = min(c.low for c in spike)
        z_price = max(c.high for c in corr)
    else:
        f_price = max(c.high for c in spike)
        z_price = min(c.low for c in corr)
    return FlagInfo(True, float(f_price), float(z_price), spike_idx)


# ---------------------------------------------------------------------------
# NDS Strategy V1.2: distinguish the M30 third-leg context from the M1 123Flag.
# The 123Flag is NOT the full Z-N1-S1-N2-S2-N3-S3 cycle.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SwingPoint:
    """An intra-leg price extreme used for geometry; not a confirmed NDS node."""
    index: int
    timestamp: datetime
    price: float
    kind: str
    volume: float = 0.0


@dataclass(frozen=True)
class M30ThirdLeg:
    direction: Direction
    t: Node
    n1: Node
    s1: Node | None
    n2: Node
    s2: Node | None
    n3: Node
    projected_864: float
    current_price: float
    active: bool
    available_at: datetime


@dataclass(frozen=True)
class NDS123Flag:
    direction: Direction
    hook_start: Node | None
    hook_end: Node
    # X-axis rally sequence: X1, X2, X3. F is the separately confirmed Flag.
    node1: Node
    node2: Node
    node3: Node
    flag: Node
    # The second, independent 1-2-3 is the Y/price-axis correction sequence.
    # Keep the legacy field names for compatibility with MTF partial-exit code,
    # but in Super-Scalping these are Y1/Y2/Y3, never unconfirmed wick extrema.
    pullback1: Node  # Y1: confirmed correction endpoint after X1
    pullback2: Node  # Y2: confirmed correction endpoint after X2
    z: Node          # Y3: confirmed correction endpoint after X3 / local Z
    hook_864: float | None
    # X-axis: three impulsive/rally legs ending at numbered nodes 1, 2, 3.
    legs: tuple[float, float, float]
    # Y-axis: three corrective legs following X1/X2/X3 and their retracement ratios.
    corrections: tuple[float, float, float]
    correction_ratios: tuple[float, float, float]
    correction_ratio_max_error: float
    rally_time_lengths: tuple[float, float, float]
    correction_time_lengths: tuple[float, float, float]
    leg_symmetry_error: float
    node_symmetry_error: float
    support_symmetry_error: float
    time_symmetry_error: float
    node3_symmetry_projection: float
    support3_symmetry_projection: float
    symmetry_ok: bool
    hook_hook_rally: bool | None
    flag_volume_ratio: float | None
    flag_low_volume_spike: bool | None

    @property
    def x_axis_123_nodes(self) -> tuple[Node, Node, Node]:
        """The independent X/time-axis sequence: rally endpoints X1, X2, X3."""
        return (self.node1, self.node2, self.node3)

    @property
    def y_axis_123_nodes(self) -> tuple[Node, Node, Node]:
        """The independent Y/price-axis sequence: correction endpoints Y1, Y2, Y3."""
        return (self.pullback1, self.pullback2, self.z)


def _pivot_time(node: Node) -> datetime:
    return node.pivot_timestamp or node.timestamp


def _latest_node_windows(nodes: list[Node], size: int) -> list[list[Node]]:
    ordered = sorted(nodes, key=lambda n: (n.x_coord, n.confirmed_index))
    return [ordered[i:i + size] for i in range(max(0, len(ordered) - size + 1))]


def _swing_extreme(candles: list[Candle], start_x: float, end_x: float, kind: str) -> SwingPoint | None:
    """Find an OHLC extreme between two confirmed numbered nodes (geometry only)."""
    lo = max(0, int(math.floor(min(start_x, end_x))) + 1)
    hi = min(len(candles) - 1, int(math.ceil(max(start_x, end_x))) - 1)
    if hi < lo:
        return None
    indices = range(lo, hi + 1)
    if kind == "LOW":
        idx = min(indices, key=lambda i: candles[i].low)
        price = float(candles[idx].low)
    else:
        idx = max(indices, key=lambda i: candles[i].high)
        price = float(candles[idx].high)
    c = candles[idx]
    return SwingPoint(idx, c.timestamp, price, kind, float(c.volume))


def _mean_positive(values: list[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0]
    return float(np.mean(vals)) if vals else 0.0


def detect_m30_third_leg_context(
    htf_candles: list[Candle] | None,
    confirmed_nodes: list[Node] | None,
    *,
    tolerance: float = 1e-9,
) -> M30ThirdLeg | None:
    """M30 trend context from the three numbered same-polarity nodes.

    Source rules (NDS Strategy V1.2 pp.67-68, 109): a bearish Hook numbers
    alternating confirmed nodes N1-S1-N2-S2-N3, with N1<N2<N3 and
    S1>S2. The bullish structure is the price mirror. The third same-side
    node defines the higher-timeframe region searched on M1 (p.109).

    This implementation also requires a completed M30 candle to have moved
    away from N3 and remain before the projected 86.4% Hook completion level.
    That active-corridor check is an execution mapping; the cited source
    defines the 86.4% relationship but not this exact boolean gate. The
    projected level is an expected S3/target, not a confirmed reversal node.
    """
    if not htf_candles or not confirmed_nodes or len(htf_candles) < 3:
        return None
    ordered = sorted(confirmed_nodes, key=lambda n: n.x_coord)
    highs = [n for n in ordered if n.kind == "HIGH"]
    lows = [n for n in ordered if n.kind == "LOW"]
    current = htf_candles[-1]
    last_price = float(current.close)

    # Bearish: last three confirmed HIGH nodes increase in price (N3>N2>N1).
    for i in range(len(highs) - 3, -1, -1):
        n1, n2, n3 = highs[i:i + 3]
        if not (n1.x_coord < n2.x_coord < n3.x_coord and
                n1.price + tolerance < n2.price and n2.price + tolerance < n3.price):
            continue
        # T is the latest confirmed LOW preceding N1. The alternating
        # S1/S2 are separately confirmed reversal nodes, not raw wick minima.
        prior_lows = [n for n in lows if n.x_coord < n1.x_coord]
        if not prior_lows:
            continue
        t = prior_lows[-1]
        s1s = [n for n in lows if n1.x_coord < n.x_coord < n2.x_coord
               and n.confirmed_index <= len(htf_candles) - 1]
        s2s = [n for n in lows if n2.x_coord < n.x_coord < n3.x_coord
               and n.confirmed_index <= len(htf_candles) - 1]
        # Number S1/S2 only as a valid chronological pair. Selecting the
        # strongest low independently in each interval can let an unnumbered
        # counter-swing hide a valid N1-S1-N2-S2-N3 sequence.
        valid_pairs = [(a, b) for a in s1s for b in s2s
                       if a.x_coord < b.x_coord and a.price > b.price + tolerance]
        if not valid_pairs:
            continue
        s1, s2 = max(valid_pairs, key=lambda pair: (
            float(pair[0].prominence) + float(pair[1].prominence),
            min(float(pair[0].prominence), float(pair[1].prominence)),
            pair[0].x_coord, pair[1].x_coord,
        ))
        if len(htf_candles) - 1 < n3.confirmed_index or current.timestamp < n3.timestamp:
            continue
        hook_range = n3.price - t.price
        if hook_range <= tolerance:
            continue
        projected = float(n3.price - 0.864 * hook_range)
        # N3 confirmation opens the M1 search window. Crossing N3 or 86.4%
        # is not an invalidation: 86.4% is a target/checklist level, not a search stop.
        return M30ThirdLeg(Direction.SHORT, t, n1, s1, n2, s2, n3,
                           projected, last_price, True, n3.timestamp + timedelta(minutes=30))

    # Bullish mirror: last three confirmed LOW nodes decrease in price (S3<S2<S1).
    for i in range(len(lows) - 3, -1, -1):
        s1, s2, s3 = lows[i:i + 3]
        if not (s1.x_coord < s2.x_coord < s3.x_coord and
                s1.price > s2.price + tolerance and s2.price > s3.price + tolerance):
            continue
        prior_highs = [n for n in highs if n.x_coord < s1.x_coord]
        if not prior_highs:
            continue
        t = prior_highs[-1]
        n1s = [n for n in highs if s1.x_coord < n.x_coord < s2.x_coord
               and n.confirmed_index <= len(htf_candles) - 1]
        n2s = [n for n in highs if s2.x_coord < n.x_coord < s3.x_coord
               and n.confirmed_index <= len(htf_candles) - 1]
        valid_pairs = [(a, b) for a in n1s for b in n2s
                       if a.x_coord < b.x_coord and a.price < b.price - tolerance]
        if not valid_pairs:
            continue
        n1, n2 = max(valid_pairs, key=lambda pair: (
            float(pair[0].prominence) + float(pair[1].prominence),
            min(float(pair[0].prominence), float(pair[1].prominence)),
            pair[0].x_coord, pair[1].x_coord,
        ))
        if len(htf_candles) - 1 < s3.confirmed_index or current.timestamp < s3.timestamp:
            continue
        hook_range = t.price - s3.price
        if hook_range <= tolerance:
            continue
        projected = float(s3.price + 0.864 * hook_range)
        # Keep the LTF search active even if price has crossed the projected target.
        return M30ThirdLeg(Direction.LONG, t, n1 or s1, s1, n2 or s2, s2, s3,
                           projected, last_price, True, s3.timestamp + timedelta(minutes=30))
    return None


def _detect_hook_hook_rally(nodes: list[Node], start_x: float, direction: Direction) -> bool | None:
    """Return None: the source names Hook-Hook-Rally but does not define a numerical recognizer.

    We deliberately do not infer HHR from a mere count of alternating high/low pairs.
    A later source-defined structural recognizer can replace this diagnostic without
    changing the mandatory 123Flag entry gates.
    """
    _ = nodes, start_x, direction
    return None


def detect_123flag_sequence(
    candles: list[Candle],
    confirmed_nodes: list[Node],
    direction: Direction,
    *,
    atr: float,
    hook_864_tolerance_atr: float = 0.25,
    symmetry_tolerance: float = 0.075,
    reversal_min_atr: float = 0.05,
    require_hook_864: bool = True,
    pullback_86_tolerance: float = 0.06,
) -> tuple[NDS123Flag | None, str]:
    """Detect the *two-axis* Super-Scalping 123 structure plus Flag F.

    For a SHORT counter-trend hook, the X-axis is the three rally sequence
    (T->X1, Y1->X2, Y2->X3), where X1<X2<X3 in price. The Y-axis is a
    separate sequence of three confirmed corrective nodes Y1/Y2/Y3 after
    those rallies. Each Y node must close its own preceding rally by about
    86.4 percent: (Xk-Yk)/(Xk-start_k) ~= 0.864. Since each cycle retains
    roughly 13.6 percent of its rally, Y1<Y2<Y3 in price. Both axes must be
    numbered in chronological order; one axis cannot substitute for the other.

    F is a further confirmed HIGH after X3/Y3 and, for Super-Scalping, must
    also lie near the open Hook H0->T 86.4% level. The source does not give a
    numeric tolerance, so pullback_86_tolerance is an explicit engineering
    parameter (default +/- 6 percentage points). LONG is the price mirror.

    Entry is available only after the closed candle confirms F and turns away
    from it. Pivot time is distinct from confirmation/entry time.
    """
    if len(candles) < 12 or not confirmed_nodes:
        return None, "insufficient_history_for_123flag"
    if direction == Direction.LONG:
        mirrored_candles = [Candle(c.timestamp, -c.open, -c.low, -c.high, -c.close, c.volume)
                            for c in candles]
        mirrored_nodes = _mirror_nodes(confirmed_nodes)
        pattern, reason = detect_123flag_sequence(
            mirrored_candles, mirrored_nodes, Direction.SHORT, atr=atr,
            hook_864_tolerance_atr=hook_864_tolerance_atr,
            symmetry_tolerance=symmetry_tolerance,
            reversal_min_atr=reversal_min_atr,
            require_hook_864=require_hook_864,
            pullback_86_tolerance=pullback_86_tolerance,
        )
        if pattern is None:
            return None, reason
        def unmirror_node(n: Node) -> Node:
            return Node(n.index, -n.price, n.timestamp,
                        "HIGH" if n.kind == "LOW" else "LOW", n.x_coord, -n.y_coord,
                        n.pivot_timestamp, n.confirmed_index, n.prominence,
                        -n.derivative, -n.curvature)
        return NDS123Flag(
            Direction.LONG, (unmirror_node(pattern.hook_start) if pattern.hook_start is not None else None), unmirror_node(pattern.hook_end),
            unmirror_node(pattern.node1), unmirror_node(pattern.node2),
            unmirror_node(pattern.node3), unmirror_node(pattern.flag),
            unmirror_node(pattern.pullback1), unmirror_node(pattern.pullback2),
            unmirror_node(pattern.z), (-pattern.hook_864 if pattern.hook_864 is not None else None),
            pattern.legs, pattern.corrections, pattern.correction_ratios,
            pattern.correction_ratio_max_error, pattern.rally_time_lengths,
            pattern.correction_time_lengths, pattern.leg_symmetry_error,
            pattern.node_symmetry_error, pattern.support_symmetry_error,
            pattern.time_symmetry_error, -pattern.node3_symmetry_projection,
            -pattern.support3_symmetry_projection,
            pattern.symmetry_ok, pattern.hook_hook_rally,
            pattern.flag_volume_ratio, pattern.flag_low_volume_spike,
        ), "ok"

    ordered = sorted(confirmed_nodes, key=lambda n: (n.x_coord, n.confirmed_index))
    high_nodes = [n for n in ordered if n.kind == "HIGH"]
    low_nodes = [n for n in ordered if n.kind == "LOW"]
    last_index = len(candles) - 1
    if not high_nodes or high_nodes[-1].confirmed_index != last_index:
        return None, "no_flag_high_confirmed_on_current_closed_bar"
    flag = high_nodes[-1]
    # Require three X-axis rally highs plus a separate later Flag F. The
    # independent Y-axis correction sequence is selected below from confirmed LOW nodes.
    if len(high_nodes) < 4:
        return None, "insufficient_numbered_high_nodes_1_2_3_F"

    chosen = None
    # Keep independent diagnostics for each axis; a missing X sequence must not
    # be reported as a failed Y/86.4 sequence (and vice versa).
    x_axis_sequence_found = False
    y_axis_sequence_found = False
    y_axis_ratio_failed = False
    open_hook_candidate_found = False
    hook_864_mismatch = False

    # Scan recent triplets before F. X1/X2/X3 must be chronological higher highs.
    # A preceding confirmed HIGH->LOW pair defines the open Hook H0->T.
    for j in range(len(high_nodes) - 4, max(-1, len(high_nodes) - 13), -1):
        n1, n2, n3 = high_nodes[j:j + 3]
        if not (n1.x_coord < n2.x_coord < n3.x_coord < flag.x_coord):
            continue
        if not (n1.price < n2.price < n3.price < flag.price):
            continue
        x_axis_sequence_found = True
        t_candidates = [n for n in low_nodes if n.x_coord < n1.x_coord]
        if not t_candidates:
            continue
        t = t_candidates[-1]
        h0_candidates = [n for n in high_nodes if n.x_coord < t.x_coord]
        h0 = h0_candidates[-1] if h0_candidates else None
        if h0 is not None and not (h0.x_coord < t.x_coord < n1.x_coord):
            h0 = None
        level_864 = None
        hook_range = None
        if h0 is not None:
            hook_range = h0.price - t.price
            if hook_range > 0:
                level_864 = float(t.price + 0.864 * hook_range)
                open_hook_candidate_found = True
        # The MTF Day-Trading checklist enters a 123Flag at F without making
        # the 86.4% Hook intersection a mandatory gate. The Super-Scalping
        # checklist explicitly requires the open Hook and its 86.4% level.
        if require_hook_864:
            if h0 is None or level_864 is None or hook_range is None:
                continue
            tolerance = max(float(atr) * max(float(hook_864_tolerance_atr), 0.0), hook_range * 0.005)
            if abs(flag.price - level_864) > tolerance:
                hook_864_mismatch = True
                continue
        # Y1/Y2/Y3 must be real, derivative-confirmed LOW nodes in the three
        # intervals between numbered HIGH nodes. Raw OHLC minima are not nodes.
        def confirmed_y_nodes_between(start_x: float, end_x: float) -> list[Node]:
            return [n for n in low_nodes if start_x < n.x_coord < end_x
                    and n.confirmed_index <= last_index]

        y1_candidates = confirmed_y_nodes_between(n1.x_coord, n2.x_coord)
        y2_candidates = confirmed_y_nodes_between(n2.x_coord, n3.x_coord)
        y3_candidates = confirmed_y_nodes_between(n3.x_coord, flag.x_coord)
        # Y-axis sequence: three independent, derivative-confirmed correction
        # nodes. For an upward corrective hook, the 86.4% giveback leaves 13.6%
        # of each rally, therefore the numbered correction nodes rise: Y1<Y2<Y3.
        # This is intentionally distinct from the X-axis rally highs X1<X2<X3.
        valid_y_axis_sequences = []
        for y1 in y1_candidates:
            for y2 in y2_candidates:
                for y3 in y3_candidates:
                    if not (y1.x_coord < y2.x_coord < y3.x_coord and
                            y1.price < y2.price < y3.price):
                        continue
                    # Y1/Y2/Y3 are an independent chronological price-axis sequence.
                    y_axis_sequence_found = True
                    r1 = float(n1.price - t.price)
                    r2 = float(n2.price - y1.price)
                    r3 = float(n3.price - y2.price)
                    c1 = float(n1.price - y1.price)
                    c2 = float(n2.price - y2.price)
                    c3 = float(n3.price - y3.price)
                    if min(r1, r2, r3, c1, c2, c3) <= 0:
                        continue
                    ratios = (c1 / r1, c2 / r2, c3 / r3)
                    if any(not math.isfinite(v) or v >= 1.0 or v <= 0.0 for v in ratios):
                        continue
                    max_ratio_error = max(abs(v - 0.864) for v in ratios)
                    # The Y-axis 1-2-3 is explicitly an 86.4%-correction sequence
                    # in the Super-Scalping schematic. MTF Day-Trading retains
                    # the same Y-axis nodes but reports ratio fit diagnostically.
                    if require_hook_864 and max_ratio_error > max(float(pullback_86_tolerance), 0.0):
                        y_axis_ratio_failed = True
                        continue
                    valid_y_axis_sequences.append((y1, y2, y3, ratios, max_ratio_error,
                                                    (r1, r2, r3), (c1, c2, c3)))
        if not valid_y_axis_sequences:
            continue
        # Prefer Y-axis correction ratios closest to 86.4%; prominence is a
        # tie-breaker, never a way for a wick or wrong sequence to become a node.
        y1_node, y2_node, y3_node, correction_ratios, correction_ratio_error, rally_lengths, correction_lengths = max(
            valid_y_axis_sequences,
            key=lambda row: (
                -row[4],
                sum(float(n.prominence) for n in row[:3]),
                min(float(n.prominence) for n in row[:3]),
                row[0].x_coord, row[1].x_coord, row[2].x_coord,
            ),
        )
        chosen = (h0, t, n1, n2, n3, flag, y1_node, y2_node, y3_node, level_864,
                  rally_lengths, correction_lengths, correction_ratios, correction_ratio_error)
        break
    if chosen is None:
        if not x_axis_sequence_found:
            return None, "x_axis_123_rally_nodes_not_sequenced"
        if require_hook_864 and hook_864_mismatch:
            return None, "no_open_hook_864_intersection_for_123flag"
        if require_hook_864 and not open_hook_candidate_found:
            return None, "open_hook_h0_t_not_found_for_123flag"
        if not y_axis_sequence_found:
            return None, "y_axis_123_correction_nodes_not_sequenced"
        if require_hook_864 and y_axis_ratio_failed:
            return None, "y_axis_123_corrections_not_near_86_4"
        return None, "no_dual_axis_123flag_x_or_y_sequence"

    (h0, t, n1, n2, n3, flag, y1_node, y2_node, y3_node, level_864, rally_lengths,
     correction_lengths, correction_ratios, correction_ratio_error) = chosen
    current, previous = candles[-1], candles[-2]
    reversal = (current.close < current.open and current.close < previous.close
                and flag.price - current.close >= max(float(atr) * max(reversal_min_atr, 0.0), 0.0))
    if not reversal:
        return None, "waiting_for_flag_closed_bar_reversal"

    # Symmetry is computed on both axes: X-axis rally price/time lengths and
    # Y-axis correction price/time lengths, plus node-to-node price spacing.
    leg1, leg2, leg3 = map(float, rally_lengths)
    cor1, cor2, cor3 = map(float, correction_lengths)
    if min(leg1, leg2, leg3, cor1, cor2, cor3) <= 0:
        return None, "invalid_dual_axis_123_rally_or_correction_leg"
    leg_errors = [abs(leg2 - leg1) / max(abs(leg1), 1e-12),
                  abs(leg3 - leg2) / max(abs(leg2), 1e-12)]
    correction_leg_errors = [abs(cor2 - cor1) / max(abs(cor1), 1e-12),
                             abs(cor3 - cor2) / max(abs(cor2), 1e-12)]
    node_gap1 = float(n2.price - n1.price)
    node_gap2 = float(n3.price - n2.price)
    node_error = abs(node_gap2 - node_gap1) / max(abs(node_gap1), abs(node_gap2), 1e-12)
    support_gap1 = float(y2_node.price - y1_node.price)
    support_gap2 = float(y3_node.price - y2_node.price)
    support_error = abs(support_gap2 - support_gap1) / max(abs(support_gap1), abs(support_gap2), 1e-12)
    rally_time_lengths = (float(n1.x_coord - t.x_coord),
                          float(n2.x_coord - y1_node.x_coord),
                          float(n3.x_coord - y2_node.x_coord))
    correction_time_lengths = (float(y1_node.x_coord - n1.x_coord),
                               float(y2_node.x_coord - n2.x_coord),
                               float(y3_node.x_coord - n3.x_coord))
    x_time_errors = [abs(rally_time_lengths[1] - rally_time_lengths[0]) / max(abs(rally_time_lengths[0]), 1.0),
                      abs(rally_time_lengths[2] - rally_time_lengths[1]) / max(abs(rally_time_lengths[1]), 1.0)]
    y_time_errors = [abs(correction_time_lengths[1] - correction_time_lengths[0]) / max(abs(correction_time_lengths[0]), 1.0),
                      abs(correction_time_lengths[2] - correction_time_lengths[1]) / max(abs(correction_time_lengths[1]), 1.0)]
    time_error = max(x_time_errors + y_time_errors)
    projection = float(n2.price + node_gap1)
    support_projection = float(y3_node.price + support_gap2)
    max_error = max(leg_errors + correction_leg_errors + [node_error, support_error, time_error])
    symmetry_ok = max_error <= max(float(symmetry_tolerance), 0.0)

    flag_i = int(round(flag.x_coord))
    volume_window = [float(c.volume) for c in candles[max(0, flag_i - 5):flag_i] if c.volume > 0]
    baseline_volume = float(np.median(volume_window)) if volume_window else 0.0
    flag_volume_ratio = (float(candles[flag_i].volume) / baseline_volume
                         if baseline_volume > 0 and candles[flag_i].volume >= 0 else None)
    low_volume_spike = bool(flag_volume_ratio is not None and flag_volume_ratio < 1.0)

    # HHR is explicitly unassessed unless a dedicated recognizer can prove it.
    hhr = None  # Deliberately excluded from the user's requested checklist gates.
    return NDS123Flag(
        Direction.SHORT, h0, t, n1, n2, n3, flag, y1_node, y2_node, y3_node, level_864,
        (leg1, leg2, leg3), (cor1, cor2, cor3), tuple(float(v) for v in correction_ratios),
        float(correction_ratio_error), rally_time_lengths, correction_time_lengths,
        float(max(leg_errors + correction_leg_errors)), float(node_error),
        float(support_error), float(time_error), projection, support_projection,
        bool(symmetry_ok), hhr,
        flag_volume_ratio, low_volume_spike,
    ), "ok"


class SignalSink(Protocol):
    async def send(self, signal: ScalpSignal) -> None: ...


class ConsoleSignalSink:
    async def send(self, signal: ScalpSignal) -> None:
        print(
            f"[NDS 1M SCALP + RF] {signal.symbol} -> {signal.direction.value} | "
            f"Entry={signal.entry_price:.5f}, SL={signal.stop_loss:.5f}, TP={signal.take_profit_z:.5f}, "
            f"R:R={signal.risk_reward:.2f}, Lot={signal.lot_size:.2f}"
        )


class NDSSuperScalpBot:
    def __init__(self, cfg: NDSConfig, sinks: list[SignalSink]) -> None:
        self.cfg = cfg
        self.sinks = sinks
        # Kalman به‌ازای (نماد، جهت) تا بین نمادها/سمت‌ها نشت نکند
        self._kalman: dict[tuple[str, str], KalmanLegEstimator] = {}
        self._kalman_cache: dict[tuple[str, str], tuple[Any, float, float]] = {}
        self._signaled: dict[tuple[str, str, str], bool] = {}
        self.last_rejections: dict[str, str] = {}
        # Append-only, per-stream histories shared by live and backtest callers.
        self._stream_ltf: dict[tuple[str, str], list[Candle]] = {}
        self._stream_htf: dict[tuple[str, str], list[Candle]] = {}
        self._stream_node_detectors: dict[tuple[str, str], AdaptiveNodeDetector] = {}
        self._stream_htf_node_detectors: dict[tuple[str, str], AdaptiveNodeDetector] = {}
        self._stream_last_eval: dict[tuple[str, str], datetime] = {}
        self._setup_lifecycle: dict[str, Any] = {}
        self._n3_forecasts: dict[str, Any] = {}
        self._n3_rf_samples: list[dict[str, Any]] = []
        self._n3_rf_model: RandomForestRegressor | None = None
        self._123f_lifecycle: dict[str, Any] = {}
        self._rf_last_node_signature: tuple[Any, ...] | None = None
        self._rf_last_node_count: int = 0
        self.rf_model = RandomForestNDSModel(
            poly_degree=cfg.poly_degree,
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            min_training_samples=cfg.rf_min_training_samples,
            validation_fraction=cfg.rf_validation_fraction,
            random_state=cfg.rf_random_state,
            node_prominence_sigma=cfg.node_prominence_sigma,
        )
        peak_from_drawdown = (
            cfg.account_balance / (1.0 - cfg.current_drawdown_pct)
            if 0.0 <= cfg.current_drawdown_pct < 1.0
            else cfg.account_balance
        )
        peak_balance = max(peak_from_drawdown, cfg.account_balance + max(cfg.loss_to_recover, 0.0))
        self.dva_engine = DVAARRiskEngine(
            DVAARConfig(
                account_balance=cfg.account_balance,
                peak_balance=peak_balance,
                risk_per_trade_pct=cfg.risk_per_trade_pct,
                point_value_per_lot=cfg.point_value_per_lot,
                max_drawdown_pct=cfg.max_drawdown_pct,
                recovery_horizon_trades=cfg.recovery_horizon_trades,
            )
        )

    def sync_runtime_state(
        self,
        *,
        account_balance: float | None = None,
        peak_balance: float | None = None,
        current_drawdown_pct: float | None = None,
        max_drawdown_pct: float | None = None,
        loss_to_recover: float | None = None,
        recovery_horizon_trades: int | None = None,
        point_value_per_lot: float | None = None,
        risk_per_trade_pct: float | None = None,
    ) -> None:
        if account_balance is not None:
            self.cfg.account_balance = float(account_balance)
        if current_drawdown_pct is not None:
            self.cfg.current_drawdown_pct = float(current_drawdown_pct)
        if max_drawdown_pct is not None:
            self.cfg.max_drawdown_pct = float(max_drawdown_pct)
        if loss_to_recover is not None:
            self.cfg.loss_to_recover = float(loss_to_recover)
        if recovery_horizon_trades is not None:
            self.cfg.recovery_horizon_trades = int(recovery_horizon_trades)
        if point_value_per_lot is not None:
            self.cfg.point_value_per_lot = float(point_value_per_lot)
        if risk_per_trade_pct is not None:
            self.cfg.risk_per_trade_pct = float(risk_per_trade_pct)

        self.dva_engine.sync_state(
            account_balance=account_balance,
            peak_balance=peak_balance,
            current_drawdown_pct=current_drawdown_pct,
            max_drawdown_pct=max_drawdown_pct,
            loss_to_recover=loss_to_recover,
            recovery_horizon_trades=recovery_horizon_trades,
            point_value_per_lot=point_value_per_lot,
            risk_per_trade_pct=risk_per_trade_pct,
        )

    def calc_dva_position_size(
        self,
        entry: float,
        stop_loss: float,
        take_profit: float | None = None,
        atr: float = 0.0,
        spread_price: float = 0.0,
        current_drawdown_pct: float | None = None,
        max_drawdown_pct: float | None = None,
        loss_to_recover: float | None = None,
        recovery_horizon_trades: int | None = None,
    ) -> float:
        cur_dd = (
            self.dva_engine.current_drawdown_pct
            if current_drawdown_pct is None
            else float(current_drawdown_pct)
        )
        if max_drawdown_pct is not None:
            self.dva_engine.cfg.max_drawdown_pct = float(max_drawdown_pct)
        if recovery_horizon_trades is not None:
            self.dva_engine.cfg.recovery_horizon_trades = int(recovery_horizon_trades)
        max_dd = self.dva_engine.cfg.max_drawdown_pct
        if max_dd > 0 and cur_dd >= max_dd:
            return 0.0

        sigma_yz = None
        if atr > 0.0 and entry > 0.0 and self.cfg.tail_risk_atr_mult > 0.0:
            z_score = NormalDist().inv_cdf(1.0 - self.dva_engine.cfg.alpha_tail)
            denominator = z_score * entry * math.sqrt(self.dva_engine.cfg.horizon_bars)
            if denominator > 0.0:
                sigma_yz = (atr * self.cfg.tail_risk_atr_mult) / denominator

        return self.dva_engine.calculate_position_size(
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            sigma_yz=sigma_yz,
            spread_price=spread_price,
            current_drawdown_pct=cur_dd,
            loss_to_recover=(
                self.dva_engine.loss_to_recover
                if loss_to_recover is None
                else float(loss_to_recover)
            ),
        )

    def _build_dva_metrics(
        self,
        entry: float,
        stop_loss: float,
        take_profit: float | None,
        atr: float,
        spread_price: float,
        lot: float,
    ) -> dict[str, float]:
        stop_dist = abs(entry - stop_loss)
        vol_ref = atr if atr > 0 else max(stop_dist, 1e-9)
        vol_scale = float(np.clip(stop_dist / max(vol_ref, 1e-9), 0.25, 1.5))

        target_proximity_scale = 1.0
        if take_profit is not None:
            total_move = abs(take_profit - entry)
            if total_move > 0:
                midpoint = entry + (take_profit - entry) * 0.5
                if (take_profit > entry and entry >= midpoint) or (take_profit < entry and entry <= midpoint):
                    target_proximity_scale = 0.5
                else:
                    dist_to_target = abs(take_profit - entry)
                    gain_ratio = float(
                        np.clip(1.0 - (dist_to_target / max(total_move + stop_dist, 1e-9)), 0.0, 0.85)
                    )
                    target_proximity_scale = max(0.25, 1.0 - gain_ratio)

        risk_amount = (
            self.dva_engine.calculate_risk_amount()
            * vol_scale
            * target_proximity_scale
        )
        risk_cfg = self.dva_engine.cfg
        current_dd = float(self.dva_engine.current_drawdown_pct)
        _, _, risk_locked = self.dva_engine.risk_budget()
        cb_active = 1.0 if risk_locked and risk_cfg.circuit_breaker_mode == "full" else 0.0

        return {
            "dva_account_balance": float(risk_cfg.account_balance),
            "dva_risk_per_trade_pct": float(risk_cfg.risk_per_trade_pct),
            "dva_point_value_per_lot": float(risk_cfg.point_value_per_lot),
            "dva_spread_price": float(max(spread_price, 0.0)),
            "dva_vol_scale": vol_scale,
            "dva_target_proximity_scale": target_proximity_scale,
            "dva_risk_amount": float(risk_amount),
            "dva_current_drawdown_pct": current_dd,
            "dva_max_drawdown_pct": float(risk_cfg.max_drawdown_pct),
            "dva_loss_to_recover": float(self.dva_engine.loss_to_recover),
            "dva_recovery_horizon": float(risk_cfg.recovery_horizon_trades),
            "dva_circuit_breaker_active": cb_active,
            "dva_lot_size": float(lot),
        }

    def _min_required_rr(self) -> float:
        return self.cfg.min_rr_strategy if self.cfg.enforce_rr_1_to_10 else self.cfg.min_rr_math

    def _rej(self, direction: Direction, reason: str) -> None:
        """دلیل رد شدن آخرین ارزیابی هر جهت (برای دیباگ/نمایش)؛ همیشه None برمی‌گرداند."""
        self.last_rejections[direction.value] = reason
        return None

    def _evaluate_long_setup(self, **kw: Any) -> ScalpSignal | None:
        """سازگاری با نسخه قبل؛ منطق LONG و SHORT اکنون در یک تابع مشترک است (تقارن ساختاری)."""
        return self._evaluate_setup(Direction.LONG, **kw)

    def _evaluate_short_setup(self, **kw: Any) -> ScalpSignal | None:
        return self._evaluate_setup(Direction.SHORT, **kw)

    def _kalman_leg(
        self, symbol: str, direction: Direction, n3: Node, leg2: float, atr: float, hurst_h: float
    ) -> tuple[float, float]:
        """Kalman به‌ازای (نماد، جهت) و فقط یک‌بار برای هر N3 جدید آپدیت می‌شود (قبلاً در هر فراخوانی و بین نمادها مشترک بود)."""
        key = (symbol, direction.value)
        cached = self._kalman_cache.get(key)
        if cached is not None and cached[0] == n3.timestamp:
            return cached[1], cached[2]
        est = self._kalman.setdefault(key, KalmanLegEstimator())
        updated, gain, _ = est.update(leg2, atr, hurst_h)
        self._kalman_cache[key] = (n3.timestamp, updated, gain)
        return updated, gain

    # ------------------------------------------------------------------
    # The V1.2 MTF/123Flag path is implemented in _evaluate_v12_123flag.
    # The older polynomial full-cycle entry path below remains available only
    # for legacy comparison; it is not the M30->M1 123Flag strategy.
    # ------------------------------------------------------------------
    def _long_core(self, cm: list[Candle], atr: float, confirmed_nodes: list[Node] | None = None) -> tuple[dict[str, Any] | None, str]:
        """Bullish NDS setup built on canonical N1-S1-N2-S2-N3-S3 nodes.

        The bearish setup is the exact price-mirrored equivalent in _evaluate_setup.
        38.2% and 86.4% are not used to qualify/number nodes. The 86% hook ratio
        is retained only as a geometry diagnostic from the NDS hook material.
        """
        cfg = self.cfg
        if confirmed_nodes is None:
            highs_m, lows_m, _ = extract_nodes_and_open_cycles(cm, node_prominence_sigma=cfg.node_prominence_sigma)
            confirmed_nodes = highs_m + lows_m
        else:
            highs_m = [n for n in confirmed_nodes if n.kind == "HIGH"]
            lows_m = [n for n in confirmed_nodes if n.kind == "LOW"]
        chain = numbered_chain(cm, highs_m, lows_m, 0.0, True)
        if chain is None:
            return None, "no_confirmed_nds_n_s_sequence"

        n1, n2, n3 = chain["n1"], chain["n2"], chain["n3"]
        s1, s2, s3 = chain["s1"], chain["s2"], chain["s3"]
        z_price = float(chain["z"].price)
        leg1 = n1.price - z_price
        leg2 = n2.price - s1.price
        leg3 = n3.price - s2.price
        if min(leg1, leg2, leg3) <= 0:
            return None, "invalid_nds_trend_pullback_legs"

        # NDS hook gives back approximately 86% of its initial displacement.
        # This is a geometric reference, not a node qualification condition.
        hook_level = s3.price + (1.0 - 0.86) * (n3.price - s3.price)

        # Early pullback-reversal entry:
        # After S3, price must make a positive displacement, pull back by a
        # volatility/significance threshold, and then show a bullish turn in the
        # latest CLOSED candle (the mirrored SHORT path uses the same logic).
        # This deliberately replaces waiting for a later derivative-confirmed LOW
        # node, whose confirmation inherently arrives after the reversal starts.
        s3i = int(round(s3.x_coord))
        after = cm[s3i + 1:]
        if len(after) < 2:
            return None, "waiting_for_post_s3_displacement"
        hi_rel = max(range(len(after)), key=lambda i: after[i].high)
        hi_idx = s3i + 1 + hi_rel
        last = len(cm) - 1
        if hi_idx >= last:
            return None, "waiting_for_post_s3_pullback"
        h1 = float(cm[hi_idx].high)
        rally = h1 - s3.price
        if rally <= 0:
            return None, "no_positive_displacement_after_s3"

        post_peak = cm[hi_idx + 1:]
        if not post_peak:
            return None, "waiting_for_post_s3_pullback"
        p_rel = min(range(len(post_peak)), key=lambda i: post_peak[i].low)
        p_idx = hi_idx + 1 + p_rel
        p_low = float(post_peak[p_rel].low)
        if p_low <= float(s3.price):
            return None, "post_s3_pullback_broke_s3"

        pullback_depth = h1 - p_low
        min_pullback_depth = max(
            max(float(atr), 0.0) * max(float(cfg.early_reversal_min_pullback_atr), 0.0),
            rally * max(float(cfg.early_reversal_min_pullback_fraction), 0.0),
        )
        if pullback_depth < min_pullback_depth:
            return None, "waiting_for_meaningful_post_s3_pullback"

        current_bar = cm[-1]
        previous_bar = cm[-2]
        recovery = float(current_bar.close) - p_low
        min_recovery = max(
            max(float(atr), 0.0) * max(float(cfg.early_reversal_min_recovery_atr), 0.0),
            pullback_depth * max(float(cfg.early_reversal_min_recovery_fraction), 0.0),
        )
        current_range = max(float(current_bar.high - current_bar.low), 1e-12)
        close_location = (float(current_bar.close) - float(current_bar.low)) / current_range
        reversal_started = (
            float(current_bar.close) > float(current_bar.open)
            and float(current_bar.close) > float(previous_bar.close)
            and close_location >= float(cfg.early_reversal_min_close_location)
            and recovery >= min_recovery
        )
        if not reversal_started:
            return None, "waiting_for_early_pullback_reversal"

        # `p_low` is a developing pullback extreme, not a derivative-confirmed node.
        # The signal is timestamped at the latest closed candle; no future bar is read.
        pullback_confirmed = False
        pullback_recovery = recovery

        # Flag is detected geometrically; no undocumented numeric volume threshold.
        flag_info = detect_flag_z(cm, n3, Direction.LONG, cfg)
        flag_ok = bool(flag_info.ok)
        flag_f = float(flag_info.f_price) if flag_ok else p_low
        flag_z = float(flag_info.z_price) if flag_ok else h1
        flag_idx = int(flag_info.index) if flag_ok else p_idx
        hook_geometries = [h for h in detect_hook_geometries(cm, confirmed_nodes) if h.polarity == CyclePolarity.POSITIVE]
        active_hook = hook_geometries[-1] if hook_geometries else None
        return {
            "n1": n1, "n2": n2, "n3": n3, "s1": s1, "s2": s2, "s3": s3,
            "T": z_price, "P1": float(s1.price), "P2": float(s2.price),
            "p2_idx": int(round(s2.x_coord)),
            "leg1": float(leg1), "leg2": float(leg2), "leg3": float(leg3),
            "sym2_ok": abs(leg2 - leg1) / max(leg1, 1e-9) <= cfg.max_symmetry_deviation,
            "sym3_ok": abs(leg3 - leg2) / max(leg2, 1e-9) <= cfg.max_symmetry_deviation,
            "hook_level": float(hook_level), "h1": h1, "h1_idx": hi_idx,
            "rally": rally, "p_low": p_low, "p_idx": p_idx,
            "pullback_depth": pullback_depth,
            "pullback_recovery": pullback_recovery,
            "pullback_confirmed": pullback_confirmed,
            "reversal_timestamp": current_bar.timestamp,
            "retr": (h1 - p_low) / rally, "flag_ok": flag_ok,
            "flag_f": flag_f, "flag_idx": flag_idx, "z": flag_z,
            "hook_type": active_hook.hook_type.value if active_hook else None,
            "hook_geometry": active_hook, "highs_m": highs_m, "lows_m": lows_m,
        }, "ok"

    def _evaluate_setup(
        self,
        direction: Direction,
        *,
        symbol: str,
        timeframe: str,
        active_candles: list[Candle],
        highs: list[Node],
        lows: list[Node],
        open_cycles: list[OpenCycleMarker],
        active_open_cycles: list[OpenCycleMarker],
        entry_price: float,
        atr: float,
        hurst_h: float,
        fractal_d: float,
        rf_mse: float,
        rf_proj_next: float,
        rf_trust_ok: bool,
        is_continuous: bool,
        continuity_gap: float,
        segment_slopes: list[float],
        fractal_p_metrics: dict[str, float],
        htf_bias: Direction | None,
        seq_trend: Direction | None,
        seq_info: dict[str, float | str],
        scan_n: int,
        htf_highs: list[Node],
        htf_lows: list[Node],
        htf_open_cycles: list[OpenCycleMarker],
        full_cycle_state: NDSCycleState | None = None,
        confirmed_nodes: list[Node] | None = None,
    ) -> ScalpSignal | None:
        cfg = self.cfg
        is_long = direction == Direction.LONG
        sg = 1.0 if is_long else -1.0
        opposite = Direction.SHORT if is_long else Direction.LONG

        # فیلتر HTF (strict: فقط وقتی بایاس صراحتاً مخالف است)
        htf_aligned = (htf_bias == direction) if cfg.htf_filter_mode != "off" else False
        if cfg.htf_filter_mode == "strict" and htf_bias != direction:
            return self._rej(direction, "htf_conflict")
        lo_b, hi_b = cfg.hurst_random_band
        if cfg.block_random_hurst_regime and lo_b < hurst_h < hi_b:
            return self._rej(direction, "hurst_random_regime")

        # SHORT = آینهٔ LONG: قیمت‌ها منفی می‌شوند و هسته فقط یک بار (برای LONG) نوشته شده است
        cm = active_candles if is_long else [
            Candle(c.timestamp, -c.open, -c.low, -c.high, -c.close, c.volume) for c in active_candles
        ]
        mirrored_nodes = _mirror_nodes(confirmed_nodes) if (not is_long and confirmed_nodes is not None) else confirmed_nodes
        core, why = self._long_core(cm, atr, mirrored_nodes)
        if core is None:
            return self._rej(direction, why)
        px = lambda v: sg * float(v)            # تبدیل قیمتِ فضای آینه‌ای به قیمت واقعی

        n1, n2, n3 = core["n1"], core["n2"], core["n3"]
        flag_ok = bool(core["flag_ok"])
        if cfg.require_flag and not flag_ok:
            return self._rej(direction, "no_flag")

        entry_m = cm[-1].close
        p_low, h1, z_m = core["p_low"], core["h1"], core["z"]
        flag_f_m, flag_idx = core["flag_f"], int(core["flag_idx"])
        leg1, leg2, leg3 = core["leg1"], core["leg2"], core["leg3"]
        sym_ok = bool(core["sym2_ok"] and core["sym3_ok"])
        hook_m = core["hook_level"]
        hook_ok = (hook_m - entry_m) >= max(cfg.hook_min_room_atr_mult * atr, 1e-9)
        rf_aligned = (sg * (rf_proj_next - entry_price) >= 0.0) and rf_trust_ok
        kalman_l, kalman_k = self._kalman_leg(symbol, direction, n3, leg3, atr, hurst_h)

        confirmations = {
            "flag_f": flag_ok,
            "full_cycle_detected": bool(full_cycle_state and full_cycle_state.completed),
            "sequencing_123": True,
            "pullback_node_sequence": bool(core.get("pullback_confirmed", False)),
            "early_pullback_reversal": True,
            "pullback_86_proximity": abs(float(core["retr"]) - 0.86) <= cfg.pullback_86_tolerance,
            "symmetry": sym_ok,
            "hook_86_approximate": bool(hook_ok),
            "n1_n6_s1_s6_seq": seq_trend == direction,
            "random_forest_alignment": bool(rf_aligned),
            "piecewise_continuity": bool(is_continuous),
            "htf_aligned": bool(htf_aligned),
        }
        # 86% hook proximity is informational only; node sequencing leads.
        # Only explicit setup requirements gate execution. Symmetry
        # remain diagnostics; no unsupported 7.5% leg-equality threshold is used.
        checklist_ok = (flag_ok or not cfg.require_flag)
        rf_alignment_required = cfg.require_rf_alignment
        if rf_alignment_required and not rf_aligned:
            checklist_ok = False
        if not checklist_ok:
            return self._rej(direction, "confirmations_insufficient")

        # SL / اسپرد (آینه‌ای): پشت F یا پشت کمترین Valley؛ بدون بافر ATR افزوده.
        spread_price = max(float(_get_broker_spread_price(symbol)), 0.0)
        base_m = min(core["s1"].price, core["s2"].price, core["s3"].price) if cfg.sl_mode == "n3" else flag_f_m
        sl_m = base_m
        risk = (entry_m - sl_m) + spread_price
        if entry_m - sl_m <= 0 or risk <= 0:
            return self._rej(direction, "price_beyond_stop")

        raw_targets: dict[str, float | None] = {
            "flag_z": z_m if flag_ok else None,
            "open_node_1": n1.price,
            "open_node_2": n2.price,
            "open_node_3": n3.price,
            "hook_86": hook_m,
        }
        targets_m = {k: float(v) for k, v in raw_targets.items() if v is not None and (v - entry_m) - spread_price > 0}
        tp_key = {"flag_z": "flag_z", "open_nodes": "open_node_3", "hook_86": "hook_86"}.get(cfg.tp_mode, "open_node_3")
        if tp_key not in targets_m:
            return self._rej(direction, "no_target_on_profit_side")
        tp_m = targets_m[tp_key]
        reward = (tp_m - entry_m) - spread_price
        if reward <= 0:
            return self._rej(direction, "reward_after_spread_non_positive")
        rr = reward / risk
        if cfg.enforce_min_rr and rr < self._min_required_rr():
            return self._rej(direction, f"rr_below_minimum ({rr:.2f} < {self._min_required_rr():.1f})")

        entry_real, sl_real, tp_real = px(entry_m), px(sl_m), px(tp_m)
        sl_eff = entry_real - sg * risk
        lot = self.calc_dva_position_size(
            entry=entry_real, stop_loss=sl_eff, take_profit=tp_real, atr=atr, spread_price=spread_price
        )
        if lot <= 0.0:
            logger.info("[NDS 1M SCALP + RF] DVA-AR circuit breaker active (lot=0) -> signal suppressed.")
            return self._rej(direction, "dva_circuit_breaker")

        real_nodes = highs if is_long else lows
        metrics: dict[str, float] = {
            "atr": atr, "hurst_h": hurst_h, "fractal_d": fractal_d,
            "level_86": px(hook_m),
            "kalman_leg_est": kalman_l, "kalman_gain": kalman_k,
            "leg1": leg1, "leg2": leg2, "leg3": leg3,
            "leg2_over_leg1": leg2 / leg1, "leg3_over_leg2": leg3 / leg2,
            "pullback_retracement": float(core["retr"]),
            "pullback_depth": float(core["pullback_depth"]),
            "pullback_depth_atr": float(core["pullback_depth"]) / max(float(atr), 1e-12),
            "pullback_recovery": float(core["pullback_recovery"]),
            "pullback_recovery_atr": float(core["pullback_recovery"]) / max(float(atr), 1e-12),
            "pullback_node_confirmed": 1.0 if core.get("pullback_confirmed") else 0.0,
            "early_pullback_reversal": 1.0,
            "nds_cycle_phase_code": float(list(CyclePhase).index(full_cycle_state.phase)) if full_cycle_state else 0.0,
            "pullback_86_is_approximate": 1.0,
            "hook_geometry_type_a": 1.0 if core.get("hook_type") == HookType.TYPE_A.value else 0.0,
            "hook_geometry_type_b": 1.0 if core.get("hook_type") == HookType.TYPE_B.value else 0.0,
            "rally_size": float(core["rally"]),
            "random_forest_mse": rf_mse, "random_forest_proj_next": rf_proj_next,
            "random_forest_error_norm": self.rf_model.last_error_norm,
            "continuity_gap": continuity_gap, "segment_slopes_count": float(len(segment_slopes)),
            "ns_sequence_n_count": float(len(highs[-6:])), "ns_sequence_s_count": float(len(lows[-6:])),
            "n1_n6_s1_s6_aligned": 1.0 if seq_trend == direction else 0.0,
            "htf_aligned": 1.0 if htf_aligned else 0.0,
            "htf_high_nodes_count": float(len(htf_highs)), "htf_low_nodes_count": float(len(htf_lows)),
            "htf_open_cycles_count": float(len(htf_open_cycles)),
            "flag_z": px(z_m) if flag_ok else 0.0, "flag_f": px(flag_f_m) if flag_ok else 0.0,
            "dva_lot_size": float(lot),
        }
        metrics.update(fractal_p_metrics)
        metrics.update(
            self._build_dva_metrics(
                entry=entry_real, stop_loss=sl_eff, take_profit=tp_real, atr=atr, spread_price=spread_price, lot=lot
            )
        )

        ts = lambda i: active_candles[int(i)].timestamp.isoformat()
        chart_annotations: dict[str, Any] = {
            "start_Z": {"timestamp": ts(max(int(n1.x_coord) - 1, 0)), "price": px(core["T"]), "label": "Z (start of NDS cycle)"},
            "node_1": {"timestamp": n1.timestamp.isoformat(), "price": px(n1.price), "label": "Node 1"},
            "node_2": {"timestamp": n2.timestamp.isoformat(), "price": px(n2.price), "label": "Node 2"},
            "node_3": {"timestamp": n3.timestamp.isoformat(), "price": px(n3.price), "label": "Node 3"},
            "rally_peak": {"timestamp": ts(core["h1_idx"]), "price": px(h1), "label": "Rally peak (after N3)"},
            "pullback_low": {"timestamp": ts(core["p_idx"]), "price": px(p_low), "retracement": float(core["retr"]),
                             "node_confirmed": bool(core.get("pullback_confirmed")),
                             "label": "Developing pullback low (early reversal; not a confirmed node)"},
            "pullback_reversal": {"timestamp": core["reversal_timestamp"].isoformat(),
                                  "price": px(entry_m), "detected": True,
                                  "label": "First closed-bar reversal trigger"},
            "flag": {
                "timestamp": ts(flag_idx), "price": px(flag_f_m), "z": px(z_m), "waist": px(z_m),
                "detected": flag_ok, "label": "Flag (F)" if flag_ok else "Unconfirmed flag candidate",
            },
            "hook_86": {"timestamp": ts(len(active_candles) - 1), "price": px(hook_m), "detected": bool(hook_ok),
                         "label": "Hook 86% (S3→N3)"},
            "symmetry_box": {
                "x_start": float(core["p2_idx"]), "x_end": float(n3.x_coord),
                "y_low": float(min(px(core["P2"]), px(core["P2"] - leg2))),
                "y_high": float(max(px(core["P2"]), px(core["P2"] - leg2))),
                "leg1": float(leg1), "leg2": float(leg2), "leg3": float(leg3),
                "kalman_leg_est": float(kalman_l),
                "label": "NDS trend/pullback leg geometry (diagnostic)",
            },
            "targets": {k: px(v) for k, v in sorted(targets_m.items(), key=lambda kv: abs(kv[1] - entry_m))},
            "primary_target": tp_key,
        }
        side = "توالی N/S صعودی" if is_long else "توالی N/S نزولی"
        notes = [
            f"[سکانس ۱-۲-۳] {side} (N1,N2 نودهای مشتق‌محور): N1={px(n1.price):.5f} N2={px(n2.price):.5f} N3={px(n3.price):.5f}؛ شروع حرکت T={px(core['T']):.5f}.",
            f"[تقارن لگ‌ها] leg1={leg1:.5f} leg2={leg2:.5f} (within ±{cfg.max_symmetry_deviation:.1%}: {'✓' if core['sym2_ok'] else '✗'}) leg3={leg3:.5f} (within ±{cfg.max_symmetry_deviation:.1%}: {'✓' if core['sym3_ok'] else '✗'}).",
            f"[هوک ۸۶٪] از N3 به سمت S3؛ سطح هندسی تقریبی {px(hook_m):.5f}.",
            f"[ورود زودهنگام] پس از حرکت از S3 تا {px(h1):.5f}، اصلاح تا {px(p_low):.5f} و برگشت در کندل بسته‌شدهٔ فعلی شناسایی شد؛ این کف هنوز نود مشتق‌محور تأییدشده نیست (عمق اصلاح={core['pullback_depth']:.5f}، بازیابی={core['pullback_recovery']:.5f}، نسبت اصلاح={core['retr']:.0%}).",
            (f"[فلگ هندسی Z→F] عبور قیمت از N3؛ F={px(flag_f_m):.5f}، Z={px(z_m):.5f}." if flag_ok else "[فلگ هندسی Z→F] عبور قیمت از N3 تأیید نشد."),
            f"[روند HTF] bias={htf_bias.value if htf_bias else 'N/A'} ({'هم‌جهت' if htf_aligned else 'هم‌جهت نیست/نامشخص'}), mode={cfg.htf_filter_mode}.",
            f"[R:R] risk={risk:.5f} reward={reward:.5f} -> {rr:.2f} (حداقل {self._min_required_rr():.1f}); TP={tp_key}.",
            f"[چرخه NDS] فاز={full_cycle_state.phase.value if full_cycle_state else 'UNDETECTED'}؛ تکمیل با توالی Z-N1-S1-N2-S2-N3-S3.",
            f"[رژیم هرست] H={hurst_h:.2f}; Dynamic scan={scan_n}.",
            f"DVA-AR: lot={lot:.2f}, dd={cfg.current_drawdown_pct:.2%}/{cfg.max_drawdown_pct:.2%}, recover={cfg.loss_to_recover:.2f}.",
        ]
        return ScalpSignal(
            symbol=symbol, timeframe=timeframe, direction=direction,
            entry_price=entry_real, stop_loss=sl_real, take_profit_z=tp_real, risk_reward=rr, lot_size=lot,
            cycle_polarity=CyclePolarity.POSITIVE if is_long else CyclePolarity.NEGATIVE,
            hook_type=HookType(core["hook_type"]) if core.get("hook_type") else None,
            open_cycles=open_cycles, confirmations=confirmations, math_metrics=metrics,
            timestamp=active_candles[-1].timestamp, notes=notes, chart_annotations=chart_annotations,
        )

    @staticmethod
    def _n3_feature_vector(closes: list[float], degree: int, horizon: int, atr: float) -> list[float]:
        arr = np.asarray(closes, dtype=float)
        tail = arr[-min(len(arr), max(8, int(math.ceil(math.sqrt(len(arr)))) * 2)):]
        diffs = np.diff(tail) if tail.size > 1 else np.asarray([0.0])
        span = max(float(np.ptp(tail)) if tail.size else 0.0, 1e-9)
        slope = float(np.polyfit(np.arange(tail.size), tail, 1)[0]) if tail.size > 1 else 0.0
        return [float(degree), float(horizon), float(atr), float(slope / span),
                float(np.std(diffs) / span), float((tail[-1] - tail[0]) / span)]

    def _update_n3_forecast_lifecycle(
        self, symbol: str, timeframe: str, htf_candles: list[Candle], htf_nodes: list[Node]
    ) -> None:
        """Causal N2-break -> polynomial N3 forecast -> matured outcome/RF correction.

        A forecast is immutable once emitted. RF is trained only from forecasts whose
        corresponding third same-side node has subsequently become confirmed.
        """
        if len(htf_candles) < 8:
            return
        closes = [float(c.close) for c in htf_candles]
        highs = sorted([n for n in htf_nodes if n.kind == 'HIGH'], key=lambda n: n.x_coord)
        lows = sorted([n for n in htf_nodes if n.kind == 'LOW'], key=lambda n: n.x_coord)
        atr = compute_atr(htf_candles)
        for kind, nodes, breakout in (
            ('HIGH', highs, closes[-1] > (highs[-1].price if highs else float('inf'))),
            ('LOW', lows, closes[-1] < (lows[-1].price if lows else -float('inf'))),
        ):
            if len(nodes) < 2:
                continue
            n1, n2 = nodes[-2], nodes[-1]
            key = f'{symbol}::{timeframe.upper()}::{kind}'
            state = self._n3_forecasts.setdefault(key, {'state':'waiting_n2_break','last_n2_id':None,'history':[]})
            n2_id = f'{n2.timestamp.isoformat()}::{n2.x_coord:.6f}::{n2.price:.10f}'
            active = state.get('active_forecast')
            # Mature a forecast only when a later same-kind node has been confirmed.
            if active and active.get('state') in ('predicted','price_reached'):
                later = [n for n in nodes if n.x_coord > float(active['n2_x']) and n.confirmed_index >= int(active['forecast_bar'])]
                if later:
                    actual = later[0]
                    error = float(actual.price - active['predicted_price'])
                    sample = {'features':active['features'],'residual':error,
                              'forecast_id':active['forecast_id'],'matured_at':actual.timestamp.isoformat()}
                    if not any(x.get('forecast_id') == sample['forecast_id'] for x in self._n3_rf_samples):
                        self._n3_rf_samples.append(sample)
                    active.update({'state':'n3_confirmed','actual_n3_price':float(actual.price),
                                   'actual_confirmation_timestamp':actual.timestamp.isoformat(),
                                   'outcome_error':error})
                    # RF only sees matured forecast errors; chronological order is preserved.
                    if len(self._n3_rf_samples) >= 8:
                        X=np.asarray([x['features'] for x in self._n3_rf_samples],dtype=float)
                        y=np.asarray([x['residual'] for x in self._n3_rf_samples],dtype=float)
                        model=RandomForestRegressor(n_estimators=self.cfg.rf_n_estimators,
                            max_depth=self.cfg.rf_max_depth,min_samples_leaf=self.cfg.rf_min_samples_leaf,
                            random_state=self.cfg.rf_random_state,n_jobs=1)
                        model.fit(X,y)
                        self._n3_rf_model=model
            # Price crossing the forecast is a separate state from node confirmation.
            if active and active.get('state') == 'predicted':
                reached = (htf_candles[-1].high >= active['predicted_price'] if kind == 'HIGH'
                           else htf_candles[-1].low <= active['predicted_price'])
                if reached:
                    active.update({'state':'price_reached', 'price_reached_at':htf_candles[-1].timestamp.isoformat()})
            # Do not retrigger the same N2. Trigger is the first closed-bar break beyond N2.
            if state.get('last_n2_id') == n2_id or not breakout:
                continue
            # Require the N2 node itself to have been available before the break candle.
            if n2.confirmed_index >= len(htf_candles)-1:
                continue
            horizon = max(1, int(round(abs(n2.x_coord - n1.x_coord))))
            selected = _select_polynomial_degree(np.asarray(closes,dtype=float), min_degree=3, max_degree=None)
            if selected is None:
                state.update({'state':'waiting_for_polynomial_history','last_n2_id':n2_id})
                continue
            _, degree = selected
            # Fit using only the close history available at this N2-break event.
            y=np.asarray(closes,dtype=float); x=np.linspace(-1.0,0.0,len(y))
            design=np.vander(x,N=degree+1,increasing=False)
            coef,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
            if rank < degree+1:
                state.update({'state':'waiting_for_full_rank_fit','last_n2_id':n2_id})
                continue
            x_future=horizon / max(len(y)-1,1)
            baseline=float(np.polyval(coef,x_future))
            features=self._n3_feature_vector(closes,degree,horizon,atr)
            correction=0.0
            if self._n3_rf_model is not None:
                correction=float(self._n3_rf_model.predict(np.asarray([features],dtype=float))[0])
            predicted=baseline+correction
            if not math.isfinite(predicted):
                state.update({'state':'forecast_rejected_nonfinite','last_n2_id':n2_id})
                continue
            # Forecast event key is deterministic, so restart/replay cannot duplicate it.
            forecast_id=f'{key}::{n2_id}::{htf_candles[-1].timestamp.isoformat()}'
            state['active_forecast']={'forecast_id':forecast_id,'state':'predicted','direction':'LONG' if kind=='HIGH' else 'SHORT',
                'node_kind':kind,'n1_x':float(n1.x_coord),'n2_x':float(n2.x_coord),'n2_price':float(n2.price),
                'forecast_bar':len(htf_candles)-1,'forecast_timestamp':htf_candles[-1].timestamp.isoformat(),
                'predicted_price':float(predicted),'polynomial_baseline':float(baseline),
                'rf_correction':float(correction),'polynomial_degree':int(degree),'fit_window':len(y),
                'horizon_bars':horizon,'features':features,'rf_samples_at_forecast':len(self._n3_rf_samples)}
            state.update({'state':'n3_predicted','last_n2_id':n2_id})

    @staticmethod
    def _123f_stage_from_reason(reason: str) -> str:
        text=str(reason or '')
        if 'insufficient_history' in text or 'insufficient_numbered' in text: return 'numbering'
        if 'x_axis' in text: return 'x_axis_sequence'
        if 'y_axis' in text: return 'y_axis_sequence'
        if 'hook_864' in text or 'open_hook' in text: return 'hook_86_4_check'
        if 'reversal' in text: return 'waiting_for_flag_reversal'
        if 'symmetry' in text: return 'symmetry_check'
        if 'flag' in text: return 'waiting_for_F'
        return 'searching'

    @staticmethod
    def _123f_node_event_id(node: Node) -> str:
        """Stable identity for a confirmed node event across replay/restart."""
        pivot = node.pivot_timestamp.isoformat() if node.pivot_timestamp else node.timestamp.isoformat()
        return (f"{node.kind}|{pivot}|{node.timestamp.isoformat()}|"
                f"{float(node.x_coord):.8f}|{float(node.price):.10f}|{int(node.confirmed_index)}")

    def _update_123f_lifecycle(self, symbol: str, timeframe: str, candles: list[Candle], nodes: list[Node]) -> None:
        """Consume newly-confirmed node events once and advance persistent 123F state.

        The numeric 1-2-3-F recognizer remains the single source of pattern truth.
        Full-history recognition is invoked only when a *new confirmed node event*
        arrives, never on every ordinary candle. Candidate/event ledgers are append-only
        and survive runtime checkpoints.
        """
        key = f'{symbol}::{timeframe.upper()}'
        state = self._123f_lifecycle.setdefault(key, {
            'schema_version': 2, 'state': 'searching', 'stage': 'waiting_for_nodes',
            'last_processed': None, 'last_processed_index': -1,
            'processed_event_ids': [], 'node_events': [], 'candidates': {},
            'events': [], 'signals': {}, 'last_reason': 'waiting_for_nodes',
        })
        if not candles:
            return

        # Migrate older lifecycle snapshots without dropping their progress fields.
        state.setdefault('schema_version', 2)
        state.setdefault('processed_event_ids', [])
        state.setdefault('node_events', [])
        state.setdefault('events', [])
        state.setdefault('signals', {})
        state.setdefault('candidates', {})
        processed = set(state['processed_event_ids'])
        ordered = sorted(nodes, key=lambda n: (n.confirmed_index, n.x_coord, n.kind))
        fresh = []
        for node in ordered:
            if node.confirmed_index < 0 or node.confirmed_index >= len(candles):
                continue
            event_id = self._123f_node_event_id(node)
            if event_id in processed:
                continue
            processed.add(event_id)
            fresh.append((event_id, node))
            state['node_events'].append({
                'id': event_id, 'kind': node.kind, 'pivot_x': float(node.x_coord),
                'price': float(node.price), 'pivot_timestamp': (node.pivot_timestamp or node.timestamp).isoformat(),
                'confirmed_at': node.timestamp.isoformat(), 'confirmed_index': int(node.confirmed_index),
            })
            state['events'].append({'type': 'node_confirmed', 'id': event_id,
                                    'kind': node.kind, 'at': node.timestamp.isoformat()})

        state['processed_event_ids'] = sorted(processed)
        state['last_processed'] = candles[-1].timestamp.isoformat()
        state['last_processed_index'] = len(candles) - 1
        if not fresh:
            # No structural event: keep the current candidate and stage untouched.
            return

        # Keep X/time-axis HIGH and Y/price-axis LOW ledgers independent.
        all_highs = [n for n in ordered if n.kind == 'HIGH']
        all_lows = [n for n in ordered if n.kind == 'LOW']
        previous = state.get('candidates', {})
        candidates = dict(previous)
        def latest_monotonic_triplet(rows: list[Node], *, rising: bool) -> list[Node] | None:
            # Preserve the numeric three-node sequence; do not merge X and Y axes.
            for i in range(len(rows) - 3, -1, -1):
                triplet = rows[i:i + 3]
                if not (triplet[0].x_coord < triplet[1].x_coord < triplet[2].x_coord):
                    continue
                prices = [float(n.price) for n in triplet]
                valid = (prices[0] < prices[1] < prices[2]) if rising else (prices[0] > prices[1] > prices[2])
                if valid:
                    return triplet
            return None

        # Direction-specific axis mapping. SHORT uses HIGHs for X and LOWs for Y;
        # LONG is the exact mirrored geometry: LOWs for X and HIGHs for Y.
        short_x = latest_monotonic_triplet(all_highs, rising=True)
        short_y = latest_monotonic_triplet(all_lows, rising=True)
        long_x = latest_monotonic_triplet(all_lows, rising=False)
        long_y = latest_monotonic_triplet(all_highs, rising=False)
        candidates.update({
            'x_axis_high_count': len(all_highs),
            'y_axis_low_count': len(all_lows),
            'latest_x_nodes': [{'x': float(n.x_coord), 'price': float(n.price),
                                'confirmed_at': n.timestamp.isoformat(), 'event_id': self._123f_node_event_id(n)}
                               for n in all_highs[-4:]],
            'latest_y_nodes': [{'x': float(n.x_coord), 'price': float(n.price),
                                'confirmed_at': n.timestamp.isoformat(), 'event_id': self._123f_node_event_id(n)}
                               for n in all_lows[-4:]],
            'short_x_axis_candidate_123': ([self._123f_node_event_id(n) for n in short_x] if short_x else None),
            'short_y_axis_candidate_123': ([self._123f_node_event_id(n) for n in short_y] if short_y else None),
            'long_x_axis_candidate_123': ([self._123f_node_event_id(n) for n in long_x] if long_x else None),
            'long_y_axis_candidate_123': ([self._123f_node_event_id(n) for n in long_y] if long_y else None),
            'short_flag_f_waiting': bool(short_x and short_y),
            'long_flag_f_waiting': bool(long_x and long_y),
        })

        atr = compute_atr(candles)
        # F is a confirmed HIGH for SHORT and a confirmed LOW for LONG (the
        # LONG detector mirrors prices internally). Never run both directions
        # from a HIGH-only trigger: that silently starves LONG completion.
        fresh_high = any(n.kind == 'HIGH' and n.confirmed_index == len(candles) - 1 for _, n in fresh)
        fresh_low = any(n.kind == 'LOW' and n.confirmed_index == len(candles) - 1 for _, n in fresh)
        detect_kwargs = dict(
            atr=atr,
            symmetry_tolerance=self.cfg.max_symmetry_deviation,
            reversal_min_atr=self.cfg.flag_reversal_min_atr,
            require_hook_864=(str(self.cfg.setup_mode).lower() == 'super_scalp'),
            pullback_86_tolerance=self.cfg.pullback_86_tolerance,
        )
        completed = dict(candidates.get('completed_patterns', {}))
        outcomes = []
        if fresh_high:
            pattern, reason = detect_123flag_sequence(candles, nodes, Direction.SHORT, **detect_kwargs)
            candidates['short_stage'] = 'completed' if pattern else self._123f_stage_from_reason(reason)
            candidates['short_last_reason'] = reason
            outcomes.append(('SHORT', pattern, reason))
        if fresh_low:
            pattern, reason = detect_123flag_sequence(candles, nodes, Direction.LONG, **detect_kwargs)
            candidates['long_stage'] = 'completed' if pattern else self._123f_stage_from_reason(reason)
            candidates['long_last_reason'] = reason
            outcomes.append(('LONG', pattern, reason))
        candidates['hook_hook_rally_required'] = False
        for direction, pattern, reason in outcomes:
            if pattern is not None:
                pattern_id = f"{direction}|{self._123f_node_event_id(pattern.flag)}"
                if pattern_id not in completed:
                    completed[pattern_id] = {
                        'direction': direction, 'flag_event_id': self._123f_node_event_id(pattern.flag),
                        'completed_at': candles[-1].timestamp.isoformat(),
                        'x_axis_ids': [self._123f_node_event_id(n) for n in pattern.x_axis_123_nodes],
                        'y_axis_ids': [self._123f_node_event_id(n) for n in pattern.y_axis_123_nodes],
                    }
                    state['events'].append({'type': '123f_completed', 'pattern_id': pattern_id,
                                            'at': candles[-1].timestamp.isoformat()})
        candidates['completed_patterns'] = completed
        is_completed = bool(completed)
        state['state'] = 'completed' if is_completed else 'searching'
        if is_completed:
            state['stage'] = 'completed'
            state['last_reason'] = 'ok'
        elif outcomes:
            state['stage'] = candidates.get('short_stage' if fresh_high else 'long_stage', 'searching')
            state['last_reason'] = ';'.join(f'{d}:{r}' for d, _, r in outcomes)
        else:
            # Keep each direction's independent candidate/stage while the other
            # axis advances; a LOW cannot erase SHORT progress and vice versa.
            if fresh_low:
                candidates['long_stage'] = candidates.get('long_stage', 'y_axis_sequence')
                state['stage'] = 'long_y_axis_sequence'
            if fresh_high:
                candidates['short_stage'] = candidates.get('short_stage', 'x_axis_sequence')
                state['stage'] = 'short_x_axis_sequence'
            state['last_reason'] = 'new_confirmed_node_event'

        state['candidates'] = candidates
        # Bound diagnostic event growth; the de-duplication ledger remains complete.
        if len(state['events']) > 20000:
            state['events'] = state['events'][-20000:]

    def update_closed_candle(
        self,
        symbol: str,
        timeframe: str,
        candle: Candle,
        *,
        htf_candles: list[Candle] | None = None,
        evaluate: bool = True,
    ) -> list[ScalpSignal] | None:
        """Append one newly closed LTF bar and run the canonical live/backtest path.

        Duplicate timestamps are idempotent (no second decision); out-of-order bars
        are rejected because silently sorting them would conceal data revisions.
        `htf_candles` is a snapshot of *completed* HTF bars only; snapshots are merged
        by timestamp, preserving all available history rather than a fixed tail.
        """
        key = (symbol, timeframe.upper())
        history = self._stream_ltf.setdefault(key, [])
        if history:
            last_ts = history[-1].timestamp
            if candle.timestamp == last_ts:
                return None
            if candle.timestamp < last_ts:
                raise ValueError(
                    f"Out-of-order {timeframe} candle for {symbol}: "
                    f"{candle.timestamp.isoformat()} < {last_ts.isoformat()}"
                )
        history.append(candle)
        detector = self._stream_node_detectors.setdefault(
            key, AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma))
        detector.update(candle)

        if htf_candles is not None:
            htf_key = (symbol, self.cfg.trend_timeframe.upper())
            existing = {c.timestamp: c for c in self._stream_htf.get(htf_key, [])}
            for hc in htf_candles:
                existing[hc.timestamp] = hc
            self._stream_htf[htf_key] = [existing[t] for t in sorted(existing)]
            htf_detector = self._stream_htf_node_detectors.setdefault(
                htf_key, AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma))
            last_htf_ts = htf_detector.candles[-1].timestamp if htf_detector.candles else None
            for hc in self._stream_htf[htf_key]:
                if last_htf_ts is None or hc.timestamp > last_htf_ts:
                    htf_detector.update(hc)
                    last_htf_ts = hc.timestamp
        htf_key = (symbol, self.cfg.trend_timeframe.upper())
        htf_history = self._stream_htf.get(htf_key, [])
        htf_detector = self._stream_htf_node_detectors.get(htf_key)
        if htf_history and htf_detector is not None:
            self._update_n3_forecast_lifecycle(symbol, self.cfg.trend_timeframe, htf_history, htf_detector.nodes)
        self._update_123f_lifecycle(symbol, timeframe, history, detector.nodes)
        self._stream_last_eval[key] = candle.timestamp
        if not evaluate:
            return None
        return self.analyze_timeframe(
            symbol=symbol,
            timeframe=timeframe,
            ltf_candles=history,
            htf_candles=htf_history,
            _node_detector=detector,
            _htf_node_detector=self._stream_htf_node_detectors.get(htf_key),
        )

    def seed_stream(
        self,
        symbol: str,
        timeframe: str,
        ltf_history: list[Candle],
        *,
        htf_history: list[Candle] | None = None,
        evaluate_last: bool = True,
    ) -> list[ScalpSignal] | None:
        """Replay ordered closed bars through the canonical update path.

        When ``evaluate_last`` is true, each historical LTF close is evaluated to
        reconstruct the same RF/Kalman/de-duplication state as a candle-by-candle
        backtest, but only signals from the final bar are returned to the caller.
        Earlier historical signals are therefore never re-dispatched during a
        first live bootstrap. With ``evaluate_last=False`` this is a state-only seed.
        """
        key = (symbol, timeframe.upper())
        if key in self._stream_ltf and self._stream_ltf[key]:
            raise ValueError(f"Stream {symbol}/{timeframe} is already initialized")

        def _validate_order(rows: list[Candle], label: str) -> None:
            previous: datetime | None = None
            for bar in rows:
                if previous is not None and bar.timestamp <= previous:
                    raise ValueError(f"{label} must be strictly chronological without duplicates")
                previous = bar.timestamp

        _validate_order(ltf_history, "ltf_history")
        htf_rows = list(htf_history or [])
        _validate_order(htf_rows, "htf_history")
        if not ltf_history:
            return None

        def _duration_seconds(tf: str) -> int:
            token = str(tf).strip().upper()
            if token.endswith("SECONDS"):
                return max(1, int(token[:-7]))
            if token.endswith("SECOND"):
                return max(1, int(token[:-6]))
            if token.endswith("SECS"):
                return max(1, int(token[:-4]))
            if token.endswith("SEC"):
                return max(1, int(token[:-3]))
            if token.endswith("MINUTES"):
                return max(1, int(token[:-7])) * 60
            if token.endswith("MINUTE"):
                return max(1, int(token[:-6])) * 60
            if token.endswith("MINS"):
                return max(1, int(token[:-4])) * 60
            if token.endswith("MIN"):
                return max(1, int(token[:-3])) * 60
            if token.endswith("S") and token[:-1].isdigit():
                return max(1, int(token[:-1]))
            if token.startswith("M") and token[1:].isdigit():
                return max(1, int(token[1:])) * 60
            if token.startswith("H") and token[1:].isdigit():
                return max(1, int(token[1:])) * 3600
            if token.startswith("D") and token[1:].isdigit():
                return max(1, int(token[1:])) * 86400
            if token.endswith("H") and token[:-1].isdigit():
                return max(1, int(token[:-1])) * 3600
            if token.endswith("D") and token[:-1].isdigit():
                return max(1, int(token[:-1])) * 86400
            raise ValueError(f"Unsupported HTF timeframe label: {tf!r}")

        htf_seconds = _duration_seconds(self.cfg.trend_timeframe)
        htf_cursor = 0
        last_signals: list[ScalpSignal] | None = None
        for ltf_bar in ltf_history:
            # HTF bars are available only after their close boundary, exactly as
            # in the live task and the historical backtester.
            htf_end = htf_cursor
            while htf_end < len(htf_rows):
                closes_at = htf_rows[htf_end].timestamp.timestamp() + htf_seconds
                if closes_at > ltf_bar.timestamp.timestamp():
                    break
                htf_end += 1
            newly_closed_htf = htf_rows[htf_cursor:htf_end]
            htf_cursor = htf_end
            last_signals = self.update_closed_candle(
                symbol=symbol,
                timeframe=timeframe,
                candle=ltf_bar,
                htf_candles=newly_closed_htf,
                evaluate=evaluate_last,
            )

        return last_signals if evaluate_last else None

    def save_runtime_state(self, file_path: str) -> None:
        """Persist closed-bar histories, signal de-duplication, Kalman and RF state.

        Runtime state is JSON (human-inspectable); the RF estimator is stored as a
        separate trusted-local joblib artifact at `<file_path>.rf.joblib`.
        """
        def candle_dict(c: Candle) -> dict[str, Any]:
            return {"timestamp": c.timestamp.isoformat(), "open": c.open, "high": c.high,
                    "low": c.low, "close": c.close, "volume": c.volume}
        payload = {
            "version": 5,
            "setup_lifecycle": getattr(self, "_setup_lifecycle", {}),
            "n3_forecasts": self._n3_forecasts,
            "n3_rf_samples": self._n3_rf_samples,
            "123f_lifecycle": self._123f_lifecycle,
            "ltf": {f"{sym}::{tf}": [candle_dict(c) for c in bars]
                    for (sym, tf), bars in self._stream_ltf.items()},
            "htf": {f"{sym}::{tf}": [candle_dict(c) for c in bars]
                    for (sym, tf), bars in self._stream_htf.items()},
            "signaled": [[*k, bool(v)] for k, v in self._signaled.items()],
            "kalman": {f"{sym}::{side}": {"state_est": v.state_est, "error_cov": v.error_cov,
                        "prev_error": v.prev_error} for (sym, side), v in self._kalman.items()},
            "kalman_cache": {f"{sym}::{side}": [
                cache[0].isoformat() if hasattr(cache[0], "isoformat") else cache[0],
                cache[1], cache[2],
            ] for (sym, side), cache in self._kalman_cache.items()},
            "last_eval": {f"{sym}::{tf}": ts.isoformat()
                          for (sym, tf), ts in self._stream_last_eval.items()},
            "rf_node_signature": self._rf_last_node_signature,
            "rf_last_node_count": self._rf_last_node_count,
        }
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        tmp_path = f"{file_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, file_path)
        self.rf_model.save_state(f"{file_path}.rf")

    def load_runtime_state(self, file_path: str) -> bool:
        """Restore a runtime checkpoint; returns False when no checkpoint exists."""
        if not os.path.exists(file_path):
            return False
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("version") not in (2, 3, 4, 5):
            raise ValueError("Unsupported NDS runtime-state version")
        self.rf_model.load_state(f"{file_path}.rf")
        # The stored model's feature history must use the same node-confirmation rule.
        self.cfg.node_prominence_sigma = float(self.rf_model.node_prominence_sigma)
        def parse_candles(rows: list[dict[str, Any]]) -> list[Candle]:
            out = [Candle(datetime.fromisoformat(x["timestamp"]), float(x["open"]),
                          float(x["high"]), float(x["low"]), float(x["close"]),
                          float(x.get("volume", 0.0))) for x in rows]
            if any(out[i].timestamp >= out[i + 1].timestamp for i in range(len(out) - 1)):
                raise ValueError("Saved runtime candles are not strictly chronological")
            return out
        self._stream_ltf = {}
        self._stream_htf = {}
        self._stream_node_detectors = {}
        self._stream_htf_node_detectors = {}
        for name, rows in payload.get("ltf", {}).items():
            sym, tf = name.rsplit("::", 1)
            bars = parse_candles(rows)
            self._stream_ltf[(sym, tf)] = bars
            detector = AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma)
            for bar in bars:
                detector.update(bar)
            self._stream_node_detectors[(sym, tf)] = detector
        for name, rows in payload.get("htf", {}).items():
            sym, tf = name.rsplit("::", 1)
            bars = parse_candles(rows)
            self._stream_htf[(sym, tf)] = bars
            detector = AdaptiveNodeDetector(self.cfg.poly_degree, prominence_sigma=self.cfg.node_prominence_sigma)
            for bar in bars:
                detector.update(bar)
            self._stream_htf_node_detectors[(sym, tf)] = detector
        self._signaled = {tuple(row[:3]): bool(row[3]) for row in payload.get("signaled", [])}
        self._kalman = {}
        for name, row in payload.get("kalman", {}).items():
            sym, side = name.rsplit("::", 1)
            self._kalman[(sym, side)] = KalmanLegEstimator(
                float(row["state_est"]), float(row["error_cov"]), float(row["prev_error"]))
        self._kalman_cache = {}
        for name, row in payload.get("kalman_cache", {}).items():
            sym, side = name.rsplit("::", 1)
            ts = datetime.fromisoformat(row[0]) if isinstance(row[0], str) else row[0]
            self._kalman_cache[(sym, side)] = (ts, float(row[1]), float(row[2]))
        self._setup_lifecycle = payload.get("setup_lifecycle", {})
        self._n3_forecasts = payload.get("n3_forecasts", {})
        self._n3_rf_samples = payload.get("n3_rf_samples", [])
        self._123f_lifecycle = payload.get("123f_lifecycle", {})
        self._n3_rf_model = None
        if len(self._n3_rf_samples) >= 8:
            X=np.asarray([x["features"] for x in self._n3_rf_samples],dtype=float)
            y=np.asarray([x["residual"] for x in self._n3_rf_samples],dtype=float)
            self._n3_rf_model=RandomForestRegressor(n_estimators=self.cfg.rf_n_estimators,
                max_depth=self.cfg.rf_max_depth,min_samples_leaf=self.cfg.rf_min_samples_leaf,
                random_state=self.cfg.rf_random_state,n_jobs=1).fit(X,y)
        self._rf_last_node_signature = tuple(payload["rf_node_signature"]) if payload.get("rf_node_signature") else None
        self._rf_last_node_count = int(payload.get("rf_last_node_count", 0))
        self._stream_last_eval = {}
        for name, value in payload.get("last_eval", {}).items():
            sym, tf = name.rsplit("::", 1)
            self._stream_last_eval[(sym, tf)] = datetime.fromisoformat(value)
        return True

    def _evaluate_v12_123flag(
        self,
        direction: Direction,
        *,
        symbol: str,
        timeframe: str,
        ltf_candles: list[Candle],
        ltf_nodes: list[Node],
        ltf_open_cycles: list[OpenCycleMarker],
        htf_candles: list[Candle] | None,
        htf_nodes: list[Node],
        atr: float,
        rf_proj_next: float,
        rf_trust_ok: bool,
        hurst_h: float,
        fractal_d: float,
        rf_mse: float,
        is_continuous: bool,
        continuity_gap: float,
        segment_slopes: list[float],
        full_cycle_state: NDSCycleState | None,
        fractal_p_metrics: dict[str, float],
    ) -> ScalpSignal | None:
        """NDS V1.2 entry: M30 directional third-node context + M1 four-node 123Flag."""
        profile = str(self.cfg.setup_mode).lower()
        if profile not in {"mtf_123flag", "super_scalp"}:
            return self._rej(direction, "unsupported_setup_mode")
        context = detect_m30_third_leg_context(htf_candles, htf_nodes) if htf_candles and htf_nodes else None
        if profile == "mtf_123flag":
            if context is None:
                return self._rej(direction, "no_m30_three_node_direction_context")
            if context.direction != direction:
                return self._rej(direction, "m30_direction_not_aligned")

        pattern, reason = detect_123flag_sequence(
            ltf_candles, ltf_nodes, direction, atr=atr,
            hook_864_tolerance_atr=self.cfg.hook_864_tolerance_atr,
            symmetry_tolerance=self.cfg.max_symmetry_deviation,
            reversal_min_atr=self.cfg.flag_reversal_min_atr,
            require_hook_864=(profile == "super_scalp"),
            pullback_86_tolerance=self.cfg.pullback_86_tolerance,
        )
        if pattern is None:
            return self._rej(direction, reason)
        if profile == "mtf_123flag" and context is not None:
            # The numbered 1-2-3-F M1 setup, rather than the older Hook origin,
            # must be formed after M30 N3 becomes knowable and inside its mapped zone.
            # Node.timestamp is the opening timestamp of the confirming bar, so
            # add one minute to obtain the first instant the M1 node is available.
            m1_node1_available_at = pattern.node1.timestamp + timedelta(minutes=1)
            if m1_node1_available_at <= context.available_at:
                return self._rej(direction, "m1_123flag_precedes_m30_n3_availability")
            # The actual M1 entry price must also remain inside the mapped M30
            # third-leg price corridor. This is the price-axis counterpart of
            # dissecting the marked M30 N3 area on the lower timeframe.
            # The N3 region starts the M1 search; its projected 86.4% level and
            # later price excursions do not terminate an unfinished 123F candidate.
        if self.cfg.require_symmetry and not pattern.symmetry_ok:
            return self._rej(direction, "price_time_symmetry_confirmation_missing")

        entry = float(ltf_candles[-1].close)
        flag_price = float(pattern.flag.price)
        z_price = float(pattern.z.price)
        try:
            spread = max(float(_get_broker_spread_price(symbol)), 0.0)
        except Exception:
            spread = 0.0
        stop_buffer = max(float(atr) * max(self.cfg.flag_stop_buffer_atr, 0.0), spread)
        if direction == Direction.SHORT:
            stop = flag_price + stop_buffer
            if not (stop > entry and z_price < entry):
                return self._rej(direction, "invalid_short_flag_entry_stop_or_z")
            super_reward = entry - z_price - spread
        else:
            stop = flag_price - stop_buffer
            if not (stop < entry and z_price > entry):
                return self._rej(direction, "invalid_long_flag_entry_stop_or_z")
            super_reward = z_price - entry - spread
        risk = abs(stop - entry) + spread
        if risk <= 0 or super_reward <= 0:
            return self._rej(direction, "flag_z_not_on_profit_side_after_spread")

        if profile == "mtf_123flag":
            assert context is not None
            target = float(context.projected_864) if self.cfg.m30_use_864_target else (
                float(context.s2.price) if context.s2 is not None else float(context.projected_864)
            )
            if direction == Direction.SHORT and not (target < entry):
                return self._rej(direction, "m30_final_target_not_below_entry")
            if direction == Direction.LONG and not (target > entry):
                return self._rej(direction, "m30_final_target_not_above_entry")
            # NDS V1.2 Day-Trading checklist: scale out at open nodes 2 and 1;
            # the higher-timeframe projected third-node target is the final exit.
            partials = [float(pattern.pullback1.price), float(pattern.pullback2.price)]
            partials = [p for p in partials if (p < entry if direction == Direction.SHORT else p > entry)]
            primary_tp = target
            reward = (entry - target - spread) if direction == Direction.SHORT else (target - entry - spread)
            target_name = "M30_86.4_projected_final_target"
        else:
            # Super-Scalping checklist (V1.2 p.114): local TP at Z.
            primary_tp, reward, partials = z_price, super_reward, []
            target_name = "M1_flag_Z"

        if reward <= 0:
            return self._rej(direction, "target_after_spread_non_positive")
        rr = reward / risk
        if self.cfg.enforce_min_rr and rr < self._min_required_rr():
            return self._rej(direction, f"rr_below_minimum ({rr:.2f} < {self._min_required_rr():.1f})")

        effective_sl = stop
        lot = self.calc_dva_position_size(entry, effective_sl, primary_tp, atr, spread)
        if lot <= 0:
            return self._rej(direction, "dva_circuit_breaker")

        m30_aligned = bool(context and context.direction == direction)
        confirmations = {
            "m30_three_node_direction": bool(context and context.active and m30_aligned),
            "m30_n3_zone_confirmed": bool(context and context.available_at < (ltf_candles[-1].timestamp + timedelta(minutes=1))),
            "open_hook_h0_t": bool(pattern.hook_start is not None and pattern.hook_end is not None),
            "x_axis_123_rally_nodes": bool(pattern.node1.x_coord < pattern.node2.x_coord < pattern.node3.x_coord and
                                             pattern.node1.price < pattern.node2.price < pattern.node3.price) if direction == Direction.SHORT else
                                             bool(pattern.node1.x_coord < pattern.node2.x_coord < pattern.node3.x_coord and
                                                  pattern.node1.price > pattern.node2.price > pattern.node3.price),
            "y_axis_123_correction_nodes": bool(pattern.pullback1.x_coord < pattern.pullback2.x_coord < pattern.z.x_coord and
                                                  pattern.pullback1.price < pattern.pullback2.price < pattern.z.price) if direction == Direction.SHORT else
                                                  bool(pattern.pullback1.x_coord < pattern.pullback2.x_coord < pattern.z.x_coord and
                                                       pattern.pullback1.price > pattern.pullback2.price > pattern.z.price),
            "x_axis_rally_sequence_1_2_3": True,
            "y_axis_correction_sequence_1_2_3": True,
            "y_axis_each_correction_near_86_4": bool(pattern.correction_ratio_max_error <= self.cfg.pullback_86_tolerance),
            "fourth_flag_F_confirmed_on_closed_bar": True,
            "hook_86_4_intersection": bool(pattern.hook_864 is not None and
                abs(pattern.flag.price - pattern.hook_864) <= max(float(atr) * max(self.cfg.hook_864_tolerance_atr, 0.0),
                    abs(pattern.hook_start.price - pattern.hook_end.price) * 0.005)),
            "leg_price_symmetry": pattern.leg_symmetry_error <= self.cfg.max_symmetry_deviation,
            "node_price_symmetry": pattern.node_symmetry_error <= self.cfg.max_symmetry_deviation,
            "time_symmetry": pattern.time_symmetry_error <= self.cfg.max_symmetry_deviation,
            "symmetry_overall": pattern.symmetry_ok,
            "hook_hook_rally": pattern.hook_hook_rally is True,
            "low_volume_spike_at_flag": pattern.flag_low_volume_spike is True,
            "random_forest_alignment": bool(((1.0 if direction == Direction.LONG else -1.0) *
                                             (rf_proj_next - entry) >= 0.0) and rf_trust_ok),
            "piecewise_continuity": bool(is_continuous),
            "full_nds_cycle": bool(full_cycle_state and full_cycle_state.completed),
        }

        def ann(node_or_swing: Node | SwingPoint | None, label: str) -> dict[str, Any] | None:
            if node_or_swing is None:
                return None
            if isinstance(node_or_swing, Node):
                pivot_ts = _pivot_time(node_or_swing)
                return {
                    "timestamp": pivot_ts.isoformat(),
                    "confirmed_timestamp": node_or_swing.timestamp.isoformat(),
                    "price": float(node_or_swing.price),
                    "index": int(round(node_or_swing.x_coord)),
                    "confirmed_index": int(node_or_swing.confirmed_index),
                    "kind": node_or_swing.kind,
                    "label": label,
                    "is_confirmed_node": True,
                }
            return {
                "timestamp": node_or_swing.timestamp.isoformat(),
                "price": float(node_or_swing.price),
                "index": int(node_or_swing.index),
                "kind": node_or_swing.kind,
                "label": label,
                "is_confirmed_node": False,
            }

        chart_annotations: dict[str, Any] = {
            "setup_mode": profile,
            "hook_start": ann(pattern.hook_start, "Open Hook H0"),
            "hook_end": ann(pattern.hook_end, "Open Hook T"),
            "node_1": ann(pattern.node1, "123Flag Node 1"),
            "x_1": ann(pattern.node1, "X1 — rally node 1"),
            "y_1": ann(pattern.pullback1, "Y1 — correction node 1 (~86.4% of X1 rally)"),
            "x_2": ann(pattern.node2, "X2 — rally node 2"),
            "y_2": ann(pattern.pullback2, "Y2 — correction node 2 (~86.4% of X2 rally)"),
            "x_3": ann(pattern.node3, "X3 — rally node 3"),
            "y_3": ann(pattern.z, "Y3 — correction node 3 (~86.4% of X3 rally) / Z"),
            # Backward-compatible aliases used by existing chart consumers.
            "node_1": ann(pattern.node1, "X1 — rally node 1"),
            "pullback_1": ann(pattern.pullback1, "Y1 — correction node 1"),
            "node_2": ann(pattern.node2, "X2 — rally node 2"),
            "pullback_2": ann(pattern.pullback2, "Y2 — correction node 2"),
            "node_3": ann(pattern.node3, "X3 — rally node 3"),
            "z": ann(pattern.z, "Y3 — correction node 3 / Z"),
            "x_axis_123": [ann(n, f"X{i} Rally") for i, n in enumerate(pattern.x_axis_123_nodes, 1)],
            "y_axis_123": [ann(n, f"Y{i} Correction") for i, n in enumerate(pattern.y_axis_123_nodes, 1)],
            "axis_geometry": {
                "x_rally_nodes": [ann(n, f"X{i}") for i, n in enumerate(pattern.x_axis_123_nodes, 1)],
                "y_correction_nodes": [ann(n, f"Y{i}") for i, n in enumerate(pattern.y_axis_123_nodes, 1)],
                "x_rally_lengths": list(pattern.legs),
                "y_correction_lengths": list(pattern.corrections),
                "y_correction_ratios": list(pattern.correction_ratios),
                "y_correction_ratio_errors": [abs(float(r) - 0.864) for r in pattern.correction_ratios],
                "y_target_ratio": 0.864,
                "y_ratio_tolerance": float(self.cfg.pullback_86_tolerance),
                "y_axis_123_passed": bool(pattern.correction_ratio_max_error <= self.cfg.pullback_86_tolerance),
            },
            "flag": ann(pattern.flag, "123Flag Node F / entry reference"),
            "entry": {"timestamp": ltf_candles[-1].timestamp.isoformat(), "price": entry,
                      "label": "Entry on closed-bar F reversal confirmation"},
            "stop_loss": {"price": stop, "label": "Stop beyond Flag F"},
            "take_profit": {"price": primary_tp, "label": target_name},
            "hook_864": {"price": pattern.hook_864, "label": "86.4% retracement of open Hook H0-T",
                         "mandatory": profile == "super_scalp",
                         "matched": bool(pattern.hook_864 is not None and abs(pattern.flag.price - pattern.hook_864) <= max(float(atr) * max(self.cfg.hook_864_tolerance_atr, 0.0), abs(pattern.hook_start.price - pattern.hook_end.price) * 0.005))},
            "symmetry": {
                "legs": list(pattern.legs),
                "leg_price_error": pattern.leg_symmetry_error,
                "node_price_error": pattern.node_symmetry_error,
                "support_price_error": pattern.support_symmetry_error,
                "time_error": pattern.time_symmetry_error,
                "node3_symmetry_projection": pattern.node3_symmetry_projection,
                "support3_symmetry_projection": pattern.support3_symmetry_projection,
                "approximate": True,
            },
            "flag_volume": {
                "ratio_to_preceding_median": pattern.flag_volume_ratio,
                "low_volume_spike": pattern.flag_low_volume_spike,
                "mandatory": False,
            },
            "partial_targets": [
                {"price": p, "fraction": 1.0 / 3.0,
                 "label": f"M1 partial at confirmed Y-axis node Y{i+1}"}
                for i, p in enumerate(partials)
            ],
            "m30": None,
        }
        if context:
            if direction == Direction.SHORT:
                m30_labels = {
                    "T": ann(context.t, "M30 Hook origin T"),
                    "N1": ann(context.n1, "M30 N1"),
                    "S1": ann(context.s1, "M30 intermediate pullback S1") if context.s1 else None,
                    "N2": ann(context.n2, "M30 N2"),
                    "S2": ann(context.s2, "M30 intermediate pullback S2") if context.s2 else None,
                    "N3": ann(context.n3, "M30 N3 / third-node reference"),
                }
            else:
                m30_labels = {
                    "T": ann(context.t, "M30 Hook origin T"),
                    "S1": ann(context.s1, "M30 S1"),
                    "N1": ann(context.n1, "M30 intermediate rally N1") if context.n1 else None,
                    "S2": ann(context.s2, "M30 S2"),
                    "N2": ann(context.n2, "M30 intermediate rally N2") if context.n2 else None,
                    "S3": ann(context.n3, "M30 S3 / third-node reference"),
                }
            chart_annotations["m30"] = {
                **m30_labels,
                "projected_864": {"price": context.projected_864,
                                  "label": "M30 projected 86.4% third-leg objective"},
                "current_price": context.current_price,
                "third_leg_direction": context.direction.value,
                "available_at": context.available_at.isoformat(),
            }

        metrics = {
            "hook_start": float(pattern.hook_start.price) if pattern.hook_start else float("nan"), "hook_end": float(pattern.hook_end.price),
            "node1": float(pattern.node1.price), "node2": float(pattern.node2.price),
            "node3": float(pattern.node3.price), "flag_f": float(pattern.flag.price),
            "pullback1": float(pattern.pullback1.price), "pullback2": float(pattern.pullback2.price),
            "flag_z": float(pattern.z.price), "hook_864": float(pattern.hook_864) if pattern.hook_864 is not None else float("nan"),
            "x_rally_1": pattern.legs[0], "x_rally_2": pattern.legs[1], "x_rally_3": pattern.legs[2],
            "y_correction_1": pattern.corrections[0], "y_correction_2": pattern.corrections[1],
            "y_correction_3": pattern.corrections[2],
            "y_correction_ratio_1": pattern.correction_ratios[0],
            "y_correction_ratio_2": pattern.correction_ratios[1],
            "y_correction_ratio_3": pattern.correction_ratios[2],
            "y_correction_ratio_max_error": pattern.correction_ratio_max_error,
            "x_rally_time_1": pattern.rally_time_lengths[0],
            "x_rally_time_2": pattern.rally_time_lengths[1],
            "x_rally_time_3": pattern.rally_time_lengths[2],
            "y_correction_time_1": pattern.correction_time_lengths[0],
            "y_correction_time_2": pattern.correction_time_lengths[1],
            "y_correction_time_3": pattern.correction_time_lengths[2],
            "leg1": pattern.legs[0], "leg2": pattern.legs[1], "leg3": pattern.legs[2],
            "leg_price_symmetry_error": pattern.leg_symmetry_error,
            "node_price_symmetry_error": pattern.node_symmetry_error,
            "support_price_symmetry_error": pattern.support_symmetry_error,
            "time_symmetry_error": pattern.time_symmetry_error,
            "node3_symmetry_projection": pattern.node3_symmetry_projection,
            "support3_symmetry_projection": pattern.support3_symmetry_projection,
            "symmetry_ok": float(pattern.symmetry_ok),
            "hook_hook_rally_assessed": float(pattern.hook_hook_rally is not None),
            "hook_hook_rally": float(pattern.hook_hook_rally is True),
            "flag_volume_ratio": float(pattern.flag_volume_ratio or 0.0),
            "flag_low_volume_spike": float(pattern.flag_low_volume_spike is True),
            "atr": float(atr), "hurst_h": float(hurst_h), "fractal_d": float(fractal_d),
            "rf_mse": float(rf_mse), "rf_proj_next": float(rf_proj_next),
            "rf_error_norm": float(self.rf_model.last_error_norm),
            "spread_price": float(spread), "risk_price": float(risk),
            "reward_price": float(reward), "risk_reward": float(rr),
            "dva_lot_size": float(lot), "continuity_gap": float(continuity_gap),
            "segment_slopes_count": float(len(segment_slopes)),
            "ltf_confirmed_node_count": float(len(ltf_nodes)),
            "htf_confirmed_node_count": float(len(htf_nodes)),
        }
        metrics.update(fractal_p_metrics)
        notes = [
            "[NDS Super-Scalp dual axes] X-axis 1-2-3 = three confirmed rally nodes; Y-axis 1-2-3 = three separately confirmed correction nodes. Both sequences are mandatory; raw OHLC extremes are not substituted for nodes.",
            (f"[Y-axis 86.4%] correction/rally ratios={pattern.correction_ratios[0]:.3f}, {pattern.correction_ratios[1]:.3f}, {pattern.correction_ratios[2]:.3f}; target=0.864; tolerance=+/-{self.cfg.pullback_86_tolerance:.3f}.") ,
            (f"[Open Hook] H0={pattern.hook_start.price:.5f} -> T={pattern.hook_end.price:.5f}; 86.4%={pattern.hook_864:.5f}; "
             f"86.4% gate={'required' if profile == 'super_scalp' else 'diagnostic only'}.") if pattern.hook_start is not None and pattern.hook_864 is not None
            else "[Open Hook] H0/T یا سطح 86.4% برای این ستاپ محاسبه نشد.",
            f"[X-axis rallies] X1={pattern.node1.price:.5f}, X2={pattern.node2.price:.5f}, X3={pattern.node3.price:.5f}; F={pattern.flag.price:.5f}.",
            f"[Y-axis corrections] Y1={pattern.pullback1.price:.5f}, Y2={pattern.pullback2.price:.5f}, Y3/Z={pattern.z.price:.5f}.",
            f"[Symmetry] X-rally price={pattern.leg_symmetry_error:.2%}; X-node gaps={pattern.node_symmetry_error:.2%}; Y-node gaps={pattern.support_symmetry_error:.2%}; X/Y time={pattern.time_symmetry_error:.2%}; approximate only.",
            f"[Flag volume] ratio={pattern.flag_volume_ratio}; low-volume spike={pattern.flag_low_volume_spike}; informational only.",
            f"[Entry/SL/TP] entry={entry:.5f}, SL={stop:.5f}, TP={primary_tp:.5f}, RR={rr:.2f}.",
        ]
        if context:
            if context.direction == Direction.SHORT:
                notes.append(f"[M30] SHORT third leg: N1={context.n1.price:.5f}, N2={context.n2.price:.5f}, N3={context.n3.price:.5f}; third-leg 86.4% objective={context.projected_864:.5f}.")
            else:
                notes.append(f"[M30] LONG third leg: S1={context.s1.price if context.s1 else float('nan'):.5f}, S2={context.s2.price if context.s2 else float('nan'):.5f}, S3={context.n3.price:.5f}; third-leg 86.4% objective={context.projected_864:.5f}.")
        return ScalpSignal(
            symbol=symbol, timeframe=timeframe, direction=direction,
            entry_price=entry, stop_loss=stop, take_profit_z=primary_tp,
            risk_reward=rr, lot_size=lot,
            cycle_polarity=CyclePolarity.NEGATIVE if direction == Direction.SHORT else CyclePolarity.POSITIVE,
            hook_type=None, open_cycles=ltf_open_cycles,
            confirmations=confirmations, math_metrics=metrics,
            timestamp=ltf_candles[-1].timestamp, notes=notes,
            chart_annotations=chart_annotations,
        )

    def analyze_timeframe(
        self,
        symbol: str,
        timeframe: str,
        ltf_candles: list[Candle],
        htf_candles: list[Candle] | None = None,
        _node_detector: AdaptiveNodeDetector | None = None,
        _htf_node_detector: AdaptiveNodeDetector | None = None,
    ) -> list[ScalpSignal] | None:
        if timeframe.upper() not in ("1MIN", "M1", self.cfg.scalp_timeframe.upper()):
            logger.warning(f"[NDS 1M SCALP + RF] Unsupported timeframe '{timeframe}' for symbol {symbol}.")
            return None
        if not ltf_candles:
            logger.warning(f"[NDS 1M SCALP + RF] No LTF candles provided for symbol {symbol}.")
            return None

        # No trailing scan cap: analyze the entire available causal history.
        scan_n = len(ltf_candles)
        active_candles = ltf_candles
        atr = compute_atr(active_candles)
        # UNSPECIFIED_IN_SKILLS: استفاده از ATR در مهارت‌ها صرفاً برای فیلتر نویز/کالمن آمده و در تشخیص سایکل/نود محدودیت ثابت ایجاد نمی‌کند.
        # if atr <= 0:
        #     logger.warning(f"[NDS 1M SCALP + RF] ATR is zero or negative for symbol {symbol}.")
        #     return None

        if _node_detector is not None:
            highs, lows, open_cycles = _node_detector.highs, _node_detector.lows, _node_detector.open_cycles
        else:
            highs, lows, open_cycles = extract_nodes_and_open_cycles(active_candles, node_prominence_sigma=self.cfg.node_prominence_sigma)
        confirmed_nodes = sorted(highs + lows, key=lambda n: n.x_coord)
        closes = np.array([c.close for c in active_candles], dtype=float)
        t_idx = np.arange(len(closes), dtype=float)

        node_signature = (
            len(highs), len(lows),
            (highs[-1].timestamp.isoformat(), round(highs[-1].price, 10)) if highs else None,
            (lows[-1].timestamp.isoformat(), round(lows[-1].price, 10)) if lows else None,
        )
        node_count = len(highs) + len(lows)
        # Refit residual RF after a full six-node N/S block has accrued, rather
        # than rebuilding a forest on every candle or every individual pivot.
        # The LS polynomial baseline is still refreshed on each closed candle.
        should_retrain_rf = (
            self.rf_model.model is None
            or self.rf_model.trained_steps == 0
            or node_count - self._rf_last_node_count >= 6
        )
        if should_retrain_rf:
            rf_mse = self.rf_model.train_step(t_idx, closes, candles=active_candles)
            self._rf_last_node_signature = node_signature
            self._rf_last_node_count = node_count
        else:
            self.rf_model.fit_least_squares(t_idx, closes)
            rf_mse = self.rf_model.last_mse
        rf_proj_next = float(self.rf_model.predict(
            np.array([float(len(closes))], dtype=float), closes, candles=active_candles,
            node_snapshot=(_node_detector.snapshot() if _node_detector is not None else None)
        )[0])
        rf_trust_ok = self.rf_model.last_error_norm <= self.cfg.rf_trust_error_norm_max

        log_returns = np.diff(np.log(np.maximum(closes, 1e-12))) if len(closes) >= 2 else np.array([], dtype=float)
        hurst_h = estimate_hurst_exponent_dfa(log_returns)
        fractal_d = 2.0 - hurst_h

        all_nodes_sorted = sorted(highs + lows, key=lambda nd: nd.x_coord)
        is_continuous, continuity_gap, segment_slopes = evaluate_piecewise_trend_pullback_continuity(
            active_candles, all_nodes_sorted, self.rf_model
        )
        fractal_p_metrics = compute_recursive_fractal_and_p_model(
            active_candles, base_timeframe_minutes=1.0, confirmed_nodes=confirmed_nodes)

        full_cycle_state = detect_full_nds_cycle(active_candles, confirmed_nodes=confirmed_nodes)

        htf_bias: Direction | None = None
        seq_trend: Direction | None = None
        seq_info: dict[str, float | str] = {"sequence_stage": "NONE", "expected_next": "NONE"}
        htf_nodes = (_htf_node_detector.nodes if _htf_node_detector is not None else None)
        htf_highs, htf_lows, htf_open_cycles, htf_bias = extract_htf_trend_context(
            htf_candles, 0.0, confirmed_nodes=htf_nodes)
        if self.cfg.htf_filter_mode == "off":
            htf_bias = None
            seq_trend, seq_info = None, {"sequence_stage": "DISABLED", "expected_next": "NONE"}
        else:
            seq_trend = htf_bias
            chain_htf = numbered_chain(htf_candles or [], htf_highs, htf_lows, 0.0, True)
            if chain_htf is None:
                seq_info = {"sequence_stage": "INCOMPLETE", "expected_next": "N1/S1"}
            else:
                seq_info = {"sequence_stage": "N3/S3", "expected_next": "N4",
                            "n1": float(chain_htf["n1"].price), "n2": float(chain_htf["n2"].price),
                            "n3": float(chain_htf["n3"].price), "s1": float(chain_htf["s1"].price),
                            "s2": float(chain_htf["s2"].price), "s3": float(chain_htf["s3"].price)}

        entry_price = active_candles[-1].close
        active_open_cycles = [oc for oc in open_cycles if not oc.is_closed]

        common_kwargs = dict(
            symbol=symbol,
            timeframe=timeframe,
            active_candles=active_candles,
            highs=highs,
            lows=lows,
            open_cycles=open_cycles,
            active_open_cycles=active_open_cycles,
            entry_price=entry_price,
            atr=atr,
            hurst_h=hurst_h,
            fractal_d=fractal_d,
            rf_mse=rf_mse,
            rf_proj_next=rf_proj_next,
            rf_trust_ok=rf_trust_ok,
            is_continuous=is_continuous,
            continuity_gap=continuity_gap,
            segment_slopes=segment_slopes,
            fractal_p_metrics=fractal_p_metrics,
            htf_bias=htf_bias,
            seq_trend=seq_trend,
            seq_info=seq_info,
            scan_n=scan_n,
            htf_highs=htf_highs,
            htf_lows=htf_lows,
            htf_open_cycles=htf_open_cycles,
            full_cycle_state=full_cycle_state,
            confirmed_nodes=confirmed_nodes,
        )

        signals: list[ScalpSignal] = []
        if str(self.cfg.setup_mode).lower() in {"mtf_123flag", "super_scalp"}:
            # Strategy V1.2: separate M30 context from the M1 123Flag sequence.
            # LONG/SHORT are evaluated symmetrically; no legacy full-cycle helper
            # is called in these profiles.
            for direction in (Direction.LONG, Direction.SHORT):
                sig = self._evaluate_v12_123flag(
                    direction, symbol=symbol, timeframe=timeframe,
                    ltf_candles=active_candles, ltf_nodes=confirmed_nodes,
                    ltf_open_cycles=open_cycles, htf_candles=htf_candles or [],
                    htf_nodes=list(htf_nodes or []), atr=atr,
                    rf_proj_next=rf_proj_next, rf_trust_ok=rf_trust_ok,
                    hurst_h=hurst_h, fractal_d=fractal_d, rf_mse=rf_mse,
                    is_continuous=is_continuous, continuity_gap=continuity_gap,
                    segment_slopes=segment_slopes, full_cycle_state=full_cycle_state,
                    fractal_p_metrics=fractal_p_metrics,
                )
                if sig is not None:
                    signals.append(sig)
        else:
            for direction in (Direction.LONG, Direction.SHORT):
                sig = self._evaluate_setup(direction, **common_kwargs)
                if sig is not None:
                    signals.append(sig)

        # دو سیگنال هم‌زمان خلاف هم (مثلاً رنج منبسط): با روند HTF حل می‌شود، وگرنه ستاپ مبهم = معامله نکن
        if len(signals) == 2:
            # In MTF 123Flag the M30 context already makes only one direction eligible.
            # In Super-Scalp the HTF is informational, so do not silently let it
            # override a genuinely two-sided lower-timeframe pattern.
            if str(self.cfg.setup_mode).lower() == "legacy_n_s":
                aligned = [s for s in signals if s.direction == htf_bias]
                if len(aligned) == 1:
                    signals = aligned
                else:
                    logger.info("[NDS 1M SCALP + RF] LONG and SHORT setups both valid and unresolved -> no trade.")
                    signals = []
            else:
                logger.info("[NDS 1M SCALP + RF] Two-sided 123Flag ambiguity -> no trade.")
                signals = []

        if self.cfg.dedupe_signals:
            fresh: list[ScalpSignal] = []
            for s in signals:
                identity = s.chart_annotations.get("flag", {}).get("timestamp") or s.chart_annotations.get("node_3", {}).get("timestamp")
                key = (symbol, s.direction.value, identity)
                if key in self._signaled:
                    continue
                if len(self._signaled) > 512:
                    self._signaled.clear()
                self._signaled[key] = True
                fresh.append(s)
            signals = fresh

        return signals if signals else None

    async def dispatch_signal(self, signal: ScalpSignal) -> None:
        for sink in self.sinks:
            await sink.send(signal)