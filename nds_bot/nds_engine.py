from __future__ import annotations

import logging
import math
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from dataclasses import dataclass, field
from datetime import datetime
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

def _ordered_confirmed_nodes(candles: list[Candle]) -> list[Node]:
    highs, lows, _ = extract_nodes_and_open_cycles(candles)
    ordered = sorted(highs + lows, key=lambda n: n.x_coord)
    result: list[Node] = []
    for node in ordered:
        if result and result[-1].x_coord == node.x_coord:
            result.pop()
            continue
        result.append(node)
    return result

def detect_hook_geometries(candles: list[Candle]) -> list[HookGeometry]:
    """Classify NDS hooks using numbered-node geometry; 86% is never a hard gate."""
    nodes = _ordered_confirmed_nodes(candles)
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

def detect_full_nds_cycle(candles: list[Candle]) -> NDSCycleState | None:
    """Detect the source-defined Z-N1-S1-N2-S2-N3-S3 cycle from derivative nodes."""
    nodes = _ordered_confirmed_nodes(candles)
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
    m_nodes = _ordered_confirmed_nodes(mirrored)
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
    timestamp: datetime
    kind: str  # "HIGH" or "LOW"
    x_coord: float = 0.0
    y_coord: float = 0.0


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
    min_rr_math: float = 3.5   # اسلاید Nodal_Displacement_Sequencing_Algo: Ratio >= 3.5 (قبلاً 3.0)
    min_rr_strategy: float = 10.0
    enforce_rr_1_to_10: bool = False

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
    # نسبت اصلاح 86% فقط شاخص تشخیصی هوک است؛ شرط شناسایی یا شماره‌گذاری نود نیست.
    pullback_86_tolerance: float = 0.06
    # sl_mode: flag (روی F) | n3 (روی کمترین Valley از S1..S3)
    sl_mode: str = "flag"
    # تارگت «تقارن برداری»: P(N_{n+1}) = P_retracement + sgn(dP) * dP_impulsive
    # رژیم هرست (Fractal deck): 0.45<H<0.55 تصادفی -> کاهش/توقف پوزیشن (پیش‌فرض فقط اطلاعاتی)
    block_random_hurst_regime: bool = False
    hurst_random_band: tuple[float, float] = (0.45, 0.55)

    # مدل اصلاح خطای روند: چندجمله‌ای کمترین مربعات + RandomForestRegressor روی residualها
    poly_degree: int = 3
    rf_n_estimators: int = 120
    rf_max_depth: int | None = 6
    rf_min_samples_leaf: int = 3
    rf_min_training_samples: int = 24
    rf_validation_fraction: float = 0.20
    rf_random_state: int = 42
    rf_trust_error_norm_max: float = 0.50
    # Refit cadence: 1 preserves per-analysis training; larger values reuse the last RF model.
    rf_retrain_interval: int = 10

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

    FEATURE_WINDOW = 64

    def __init__(
        self,
        poly_degree: int = 3,
        n_estimators: int = 120,
        max_depth: int | None = 6,
        min_samples_leaf: int = 3,
        min_training_samples: int = 24,
        validation_fraction: float = 0.20,
        random_state: int = 42,
    ) -> None:
        self.poly_degree = max(1, int(poly_degree))
        self.n_estimators = max(10, int(n_estimators))
        self.max_depth = max_depth
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.min_training_samples = max(8, int(min_training_samples))
        self.validation_fraction = float(np.clip(validation_fraction, 0.10, 0.40))
        self.random_state = int(random_state)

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
        return np.column_stack([t_norm ** d for d in range(self.poly_degree + 1)])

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
        degree = min(self.poly_degree, max(0, t_arr.size - 1))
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
    ) -> np.ndarray:
        """Create a fixed-width, past-only feature vector for target_index."""
        prices = np.asarray(history_prices, dtype=float).reshape(-1)
        prices = prices[np.isfinite(prices)]
        px = float(prices[-1]) if prices.size else 0.0
        scale = max(abs(px), 1e-9)
        returns = np.diff(np.log(np.maximum(prices, 1e-12))) if prices.size >= 2 else np.array([], dtype=float)

        feats: list[float] = [float(target_index / max(feature_span, 1.0))]
        for lag in (1, 2, 3, 5, 8, 13):
            feats.append(self._safe_log_return(prices, lag))
        for win in (5, 10, 20):
            r = returns[-win:]
            feats.append(float(np.std(r)) if r.size >= 2 else 0.0)
            feats.append(float(np.mean(np.abs(r))) if r.size else 0.0)

        # Short-term price slope, normalized to the current price.
        for win in (5, 10, 20):
            w = prices[-win:]
            if w.size >= 2:
                x = np.arange(w.size, dtype=float)
                slope = float(np.polyfit(x, w, 1)[0])
                feats.append(slope / scale)
            else:
                feats.append(0.0)

        # Candle geometry / activity. The target candle is deliberately excluded.
        recent = (history_candles or [])[-20:]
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
            feats.append(float(c.volume / med_vol) if med_vol > 0 else 0.0)
            feats.append(float(np.mean(vols[-5:]) / med_vol) if med_vol > 0 else 0.0)
        else:
            feats.extend([0.0] * 6)

        # Nodal displacement features. Pivots are extracted from history only,
        # so the target bar cannot confirm its own pivot (no look-ahead).
        highs: list[Node] = []
        lows: list[Node] = []
        if history_candles and len(history_candles) >= 3:
            pivot_window = history_candles[-self.FEATURE_WINDOW:]
            pivot_offset = len(history_candles) - len(pivot_window)
            highs, lows, _ = extract_nodes_and_open_cycles(pivot_window)
        latest_price = px if px != 0.0 else 1.0
        latest_high = highs[-1] if highs else None
        latest_low = lows[-1] if lows else None
        feats.append((latest_price - latest_high.price) / scale if latest_high else 0.0)
        feats.append((latest_price - latest_low.price) / scale if latest_low else 0.0)
        feats.append((highs[-1].price - highs[-2].price) / scale if len(highs) >= 2 else 0.0)
        feats.append((lows[-1].price - lows[-2].price) / scale if len(lows) >= 2 else 0.0)
        hist_len = max(len(history_candles or []), 1)
        feats.append((len(history_candles) - 1 - (pivot_offset + latest_high.x_coord)) / hist_len
                     if latest_high and history_candles else 1.0)
        feats.append((len(history_candles) - 1 - (pivot_offset + latest_low.x_coord)) / hist_len
                     if latest_low and history_candles else 1.0)

        # Approximate NSI: variation in successive signed node displacements.
        all_nodes = sorted(highs + lows, key=lambda node: node.x_coord)
        nodal_deltas = np.diff([node.price for node in all_nodes]) if len(all_nodes) >= 2 else np.array([], dtype=float)
        feats.append(float(np.mean(np.abs(np.diff(nodal_deltas))) / scale)
                     if nodal_deltas.size >= 2 else 0.0)
        feats.append(float(len(highs)))
        feats.append(float(len(lows)))

        row = np.asarray(feats, dtype=float)
        row[~np.isfinite(row)] = 0.0
        return row

    def _feature_matrix(
        self,
        indices: list[int],
        y_vals: np.ndarray,
        candles: list[Candle] | None,
        feature_span: float,
    ) -> np.ndarray:
        rows = []
        for idx in indices:
            hist_prices = np.asarray(y_vals[:idx], dtype=float)
            hist_candles = candles[:idx] if candles is not None else None
            rows.append(self._feature_row(idx, hist_prices, hist_candles, feature_span))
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
        if n < 3:
            self.model = None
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
        split = min(max(split, self.poly_degree + 3), n - 1)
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

        X_train = self._feature_matrix(train_indices, y_arr, candle_data, self._feature_span)
        X_val = self._feature_matrix(val_indices, y_arr, candle_data, self._feature_span)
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
        X_all = self._feature_matrix(all_indices, y_arr, candle_data, self._feature_span)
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
        degree = min(self.poly_degree, max(0, len(t) - 1))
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
                candles: list[Candle] | None = None) -> np.ndarray:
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
        features = np.vstack([
            self._feature_row(int(round(t)), y_arr, candle_data, self._feature_span)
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
        }, target_path)

    def load_state(self, file_path: str) -> bool:
        import os
        import joblib

        target_path = file_path if file_path.endswith(".joblib") else f"{file_path}.joblib"
        if not os.path.exists(target_path):
            return False
        state = joblib.load(target_path)
        self.poly_degree = int(state.get("poly_degree", self.poly_degree))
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
        degree = min(model.poly_degree, y_seg.size - 1)
        coeffs = np.polyfit(t_norm, y_seg, degree)
        segment_start_vals.append(float(np.polyval(coeffs, 0.0)))
        segment_end_vals.append(float(np.polyval(coeffs, 1.0)))
        derivative = np.polyder(coeffs)
        slopes.append(float(np.polyval(derivative, 0.5) / max(i_end - i_start, 1)))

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
    node_highs, node_lows, _ = extract_nodes_and_open_cycles(candles)
    ordered_nodes = sorted(node_highs + node_lows, key=lambda node: node.x_coord)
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
    trs = [
        max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )
        for i in range(1, len(candles))
    ]
    recent_atr = float(np.mean(trs[-10:])) if trs else 0.0
    base_atr = float(np.mean(trs)) if trs else 0.0
    vol_arr = np.array([c.volume for c in candles], dtype=float)
    recent_vol = float(np.mean(vol_arr[-10:])) if len(vol_arr) >= 10 else float(np.mean(vol_arr))
    base_vol = float(np.mean(vol_arr)) if len(vol_arr) > 0 else 1.0

    vol_factor = (recent_atr / base_atr) if base_atr > 0 else 1.0
    activity_factor = (recent_vol / base_vol) if base_vol > 0 else 1.0
    combined = max(0.25, (vol_factor + activity_factor) / 2.0)

    safe_combined = max(float(combined), 1e-9)
    dyn_count = max(1, int(round(len(candles) / safe_combined)))
    return min(len(candles), dyn_count)


def compute_atr(candles: list[Candle], period: int = 14) -> float:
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
    eff_period = min(period, len(trs))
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
    scales = [s for s in (2, 4, 8, 16, 32) if s < max(3, n // 2)]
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


def _local_polynomial_slope(values: np.ndarray, end_index: int, degree: int, window: int) -> tuple[float, float] | None:
    """Causal least-squares polynomial derivative at the right edge of a window."""
    start = end_index - window + 1
    if start < 0:
        return None
    y = np.asarray(values[start:end_index + 1], dtype=float)
    if len(y) != window or not np.all(np.isfinite(y)):
        return None
    x = np.linspace(-1.0, 0.0, window)
    try:
        coeff = np.polyfit(x, y, min(degree, window - 1))
        scale = float(max(window - 1, 1))
        d1 = np.polyder(coeff, 1)
        d2 = np.polyder(coeff, 2) if len(coeff) > 2 else np.array([0.0])
        return float(np.polyval(d1, 0.0) / scale), float(np.polyval(d2, 0.0) / (scale * scale))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None


def extract_nodes_and_open_cycles(
    candles: list[Candle], polynomial_degree: int = 3, derivative_window: int = 9
) -> tuple[list[Node], list[Node], list[OpenCycleMarker]]:
    """Detect NDS nodes from derivative sign changes of a causal polynomial fit.

    NDS ALL defines trend and pullback legs as polynomial functions and states
    that their derivatives reveal nodes. A node is emitted when the fitted first
    derivative changes sign; the second derivative classifies local max/min.
    Only closed observations up to the confirmation bar are used. The source
    does not prescribe polynomial degree/window/noise threshold; defaults are
    implementation parameters, not NDS constants.
    """
    if len(candles) < 6:
        return [], [], []
    degree = max(2, int(polynomial_degree))
    window = max(int(derivative_window), degree + 2)
    closes = np.asarray([c.close for c in candles], dtype=float)
    if len(closes) < window + 1:
        return [], [], []

    estimates: list[tuple[int, float, float]] = []
    for i in range(window - 1, len(closes)):
        fit = _local_polynomial_slope(closes, i, degree, window)
        if fit is not None:
            estimates.append((i, fit[0], fit[1]))

    nodes: list[Node] = []
    for (i0, d0, _), (i1, d1, curvature) in zip(estimates, estimates[1:]):
        if i1 != i0 + 1:
            continue
        if d0 > 0.0 and d1 <= 0.0 and curvature < 0.0:
            kind = "HIGH"
        elif d0 < 0.0 and d1 >= 0.0 and curvature > 0.0:
            kind = "LOW"
        else:
            continue
        # First causal confirmation is at i1; node is interpolated between
        # the two slope estimates and mapped to the nearest observed OHLC bar.
        denom = abs(d0) + abs(d1)
        frac = abs(d0) / denom if denom > 1e-15 else 0.5
        x_root = float(i0 + frac)
        bar_i = min(max(int(round(x_root)), 0), len(candles) - 1)
        price = float(candles[bar_i].high if kind == "HIGH" else candles[bar_i].low)
        if nodes and nodes[-1].kind == kind:
            old = nodes[-1]
            improves = price > old.price if kind == "HIGH" else price < old.price
            if improves:
                nodes[-1] = Node(old.index, price, candles[bar_i].timestamp, kind, x_root, price)
            continue
        nodes.append(Node(len(nodes) + 1, price, candles[bar_i].timestamp, kind, x_root, price))

    highs = [n for n in nodes if n.kind == "HIGH"]
    lows = [n for n in nodes if n.kind == "LOW"]
    open_cycles: list[OpenCycleMarker] = []
    for a, b in zip(nodes, nodes[1:]):
        if a.kind == "LOW" and b.kind == "HIGH" and b.price > a.price:
            polarity = CyclePolarity.POSITIVE
        elif a.kind == "HIGH" and b.kind == "LOW" and b.price < a.price:
            polarity = CyclePolarity.NEGATIVE
        else:
            continue
        target = project_864_retracement(a.price, b.price, polarity)
        open_cycles.append(OpenCycleMarker(polarity, a, b, float(target), False, "OPEN"))
    return highs, lows, open_cycles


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


def htf_sequencing_bias(candles: list[Candle], highs: list[Node], lows: list[Node], min_retrace: float = 0.0) -> Direction | None:
    """HTF bias from the same N/S derivative-node sequence used on LTF."""
    bullish = numbered_chain(candles, highs, lows, 0.0, True)
    mirrored = [Candle(c.timestamp, -c.open, -c.low, -c.high, -c.close, c.volume) for c in candles]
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
) -> tuple[list[Node], list[Node], list[OpenCycleMarker], Direction | None]:
    """گره‌ها، سایکل‌های باز و جهت روند HTF (مثل 30Min) با روش سکانس شماره‌گذاری‌شده."""
    if not htf_candles or len(htf_candles) < 2:
        return [], [], [], None
    htf_highs, htf_lows, htf_open_cycles = extract_nodes_and_open_cycles(htf_candles)
    return htf_highs, htf_lows, htf_open_cycles, htf_sequencing_bias(htf_candles, htf_highs, htf_lows, 0.0)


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
    f_price: float = 0.0      # نقطه F: اکسترمم اسپایک کم‌حجم (حد ضرر پشت آن)
    z_price: float = 0.0      # نقطه Z: ابتدای اسپایک؛ تارگت اول «حتمی» فلگ
    index: int = -1           # اندیس کندل شروع اسپایک


def detect_flag_z(candles: list[Candle], node3: Node, direction: Direction, cfg: NDSConfig) -> FlagInfo:
    """
    تشخیص هندسی Flag با عبور قیمت از N3 در سه کندل آخر.
    هیچ نسبت عددی حجم یا شرط حجمیِ اختراعی اعمال نمی‌شود؛ اسناد، آستانه عددی
    اجرایی برای «حجم پایین» مشخص نکرده‌اند. TP اول = Z و SL دقیقاً پشت F است.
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
        self._rf_analysis_calls = 0
        self.last_rejections: dict[str, str] = {}
        self.rf_model = RandomForestNDSModel(
            poly_degree=cfg.poly_degree,
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            min_training_samples=cfg.rf_min_training_samples,
            validation_fraction=cfg.rf_validation_fraction,
            random_state=cfg.rf_random_state,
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
    # منطق نهایی ستاپ (LONG به‌صورت هسته؛ SHORT با آینه‌کردن قیمت ها -> تقارن ساختاری کامل)
    #   ۱) سکانس شماره‌گذاری‌شدهٔ ۱-۲-۳ (N1,N2 نودهای مشتق‌محور؛ N3 به‌محض تشکیل)
    #   ۲) لگ‌ها: leg1=T→N1 ، leg2=اوج اصلاح N1→N2 (حداقل leg1) ، leg3=اوج اصلاح N2→N3 (تقریباً leg2، می‌تواند کمتر باشد)
    #   ۳) هوک: تراز ۸۶٪ از ابتدای ریزش (T) تا انتهای N3  [جزوه ص ۴۱: هوک همواره در نقطه ۳ بسته می‌شود]
    #   ۴) ورود: بعد از N3 یک حرکت صعودی (R) رخ می‌دهد، سپس اصلاح ≈۸۶٪ خودِ R (هوک کوچک/«nd») و پس از اتمام اصلاح، ورود
    # ------------------------------------------------------------------
    def _long_core(self, cm: list[Candle], atr: float) -> tuple[dict[str, Any] | None, str]:
        """Bullish NDS setup built on canonical N1-S1-N2-S2-N3-S3 nodes.

        The bearish setup is the exact price-mirrored equivalent in _evaluate_setup.
        38.2% and 86.4% are not used to qualify/number nodes. The 86% hook ratio
        is retained only as a geometry diagnostic from the NDS hook material.
        """
        cfg = self.cfg
        highs_m, lows_m, _ = extract_nodes_and_open_cycles(cm)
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

        # The completed S3 must be followed by a new positive displacement and
        # a derivative-confirmed pullback node before a continuation entry.
        s3i = int(round(s3.x_coord))
        after = cm[s3i + 1:]
        if len(after) < 3:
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
        pullbacks = [nd for nd in lows_m if nd.x_coord > hi_idx and nd.price > s3.price]
        if not pullbacks:
            return None, "no_derivative_confirmed_pullback_after_rally"
        pullback_node = min(pullbacks, key=lambda nd: nd.price)
        p_idx = int(round(pullback_node.x_coord))
        p_low = float(pullback_node.price)
        if p_idx >= last:
            return None, "pullback_not_confirmed_by_later_closed_bar"

        # Flag is detected geometrically; no undocumented numeric volume threshold.
        flag_info = detect_flag_z(cm, n3, Direction.LONG, cfg)
        flag_ok = bool(flag_info.ok)
        flag_f = float(flag_info.f_price) if flag_ok else p_low
        flag_z = float(flag_info.z_price) if flag_ok else h1
        flag_idx = int(flag_info.index) if flag_ok else p_idx
        hook_geometries = [h for h in detect_hook_geometries(cm) if h.polarity == CyclePolarity.POSITIVE]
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
        core, why = self._long_core(cm, atr)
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
            "pullback_node_sequence": True,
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
                             "node_confirmed": True, "label": "Confirmed pullback node (86% approximate)"},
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
            f"[ورود] حرکت بعد از N3 تا {px(h1):.5f}؛ نود اصلاحی تأییدشده در {px(p_low):.5f}؛ نسبت اصلاح {core['retr']:.0%} تقریبی است و اولویت با سکانس نودهاست.",
            (f"[فلگ Z→F] اسپایک کم‌حجمِ عبوری از N3؛ F={px(flag_f_m):.5f}، Z={px(z_m):.5f}." if flag_ok else "[فلگ Z→F] اسپایک کم‌حجم عبوری از N3 تأیید نشد."),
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

    def analyze_timeframe(
        self,
        symbol: str,
        timeframe: str,
        ltf_candles: list[Candle],
        htf_candles: list[Candle] | None = None,
    ) -> list[ScalpSignal] | None:
        if timeframe.upper() not in ("1MIN", "M1", self.cfg.scalp_timeframe.upper()):
            logger.warning(f"[NDS 1M SCALP + RF] Unsupported timeframe '{timeframe}' for symbol {symbol}.")
            return None
        if not ltf_candles:
            logger.warning(f"[NDS 1M SCALP + RF] No LTF candles provided for symbol {symbol}.")
            return None

        scan_n = compute_dynamic_scan_count(ltf_candles, self.cfg)
        active_candles = ltf_candles[-scan_n:]
        atr = compute_atr(active_candles)
        # UNSPECIFIED_IN_SKILLS: استفاده از ATR در مهارت‌ها صرفاً برای فیلتر نویز/کالمن آمده و در تشخیص سایکل/نود محدودیت ثابت ایجاد نمی‌کند.
        # if atr <= 0:
        #     logger.warning(f"[NDS 1M SCALP + RF] ATR is zero or negative for symbol {symbol}.")
        #     return None

        highs, lows, open_cycles = extract_nodes_and_open_cycles(active_candles)
        closes = np.array([c.close for c in active_candles], dtype=float)
        t_idx = np.arange(len(closes), dtype=float)

        self._rf_analysis_calls += 1
        rf_interval = max(1, int(self.cfg.rf_retrain_interval))
        if self.rf_model.model is None or (self._rf_analysis_calls - 1) % rf_interval == 0:
            # Walk-forward refit: only candles available at this analysis point are used.
            rf_mse = self.rf_model.train_step(t_idx, closes, candles=active_candles)
        else:
            # Reuse the fitted RF and its matching polynomial baseline together.
            # Updating only the baseline would change the residual definition the
            # RF was trained to correct, creating an inconsistent hybrid model.
            rf_mse = self.rf_model.last_mse
        rf_proj_next = float(self.rf_model.predict(
            np.array([float(len(closes))], dtype=float), closes, candles=active_candles
        )[0])
        rf_trust_ok = self.rf_model.last_error_norm <= self.cfg.rf_trust_error_norm_max

        log_returns = np.diff(np.log(np.maximum(closes, 1e-12))) if len(closes) >= 2 else np.array([], dtype=float)
        hurst_h = estimate_hurst_exponent_dfa(log_returns)
        fractal_d = 2.0 - hurst_h

        all_nodes_sorted = sorted(highs + lows, key=lambda nd: nd.x_coord)
        is_continuous, continuity_gap, segment_slopes = evaluate_piecewise_trend_pullback_continuity(
            active_candles, all_nodes_sorted, self.rf_model
        )
        fractal_p_metrics = compute_recursive_fractal_and_p_model(active_candles, base_timeframe_minutes=1.0)
        
        full_cycle_state = detect_full_nds_cycle(active_candles)

        htf_bias: Direction | None = None
        seq_trend: Direction | None = None
        seq_info: dict[str, float | str] = {"sequence_stage": "NONE", "expected_next": "NONE"}
        htf_highs, htf_lows, htf_open_cycles, htf_bias = extract_htf_trend_context(htf_candles, 0.0)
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
        )

        signals: list[ScalpSignal] = []
        for direction in (Direction.LONG, Direction.SHORT):
            sig = self._evaluate_setup(
                direction, **common_kwargs
            )
            if sig is not None:
                signals.append(sig)

        # دو سیگنال هم‌زمان خلاف هم (مثلاً رنج منبسط): با روند HTF حل می‌شود، وگرنه ستاپ مبهم = معامله نکن
        if len(signals) == 2:
            aligned = [s for s in signals if s.direction == htf_bias]
            if len(aligned) == 1:
                signals = aligned
            else:
                logger.info("[NDS 1M SCALP + RF] LONG and SHORT setups both valid and unresolved -> no trade.")
                signals = []

        if self.cfg.dedupe_signals:
            fresh: list[ScalpSignal] = []
            for s in signals:
                key = (symbol, s.direction.value, s.chart_annotations["node_3"]["timestamp"])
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