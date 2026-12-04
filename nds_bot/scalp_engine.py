from __future__ import annotations

import os
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol

import decouple
import numpy as np

from bot_app.services.mt5_service import _get_broker_spread_price
from nds_bot.dva_ar_engine import DVAARConfig, DVAARRiskEngine

logger = logging.getLogger(__name__)
SEND_TELEGRAM_SIGNALS = decouple.config("SEND_TELEGRAM_SIGNALS", cast=bool, default=False)


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class CyclePolarity(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


class HookType(str, Enum):
    TYPE_A = "TYPE_A"
    TYPE_B = "TYPE_B"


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
class FlagPattern:
    detected: bool
    is_bullish_flag: bool
    start_idx: int
    end_idx: int
    high_price: float
    low_price: float
    waist_price: float
    anchor_node: Node | None = None


@dataclass(frozen=True)
class MacroHook:
    label: str
    polarity: CyclePolarity
    hook_high: Node
    hook_low: Node
    target_864: float
    amplitude: float


@dataclass(frozen=True)
class OpenCycleMarker:
    polarity: CyclePolarity
    start_node: Node
    extreme_node: Node
    target_864: float
    is_closed: bool


@dataclass
class NDSConfig:
    scalp_timeframe: str = "1Min"
    trend_timeframe: str = "30Min"
    use_heikin_ashi: bool = True

    retracement_864: float = 0.864
    retracement_math_86: float = 0.86
    displacement_atr_mult: float = 1.5
    min_rr_math: float = 3.0
    require_all_five_confirmations: bool = True

    # فیلترهای جلوگیری از نودشماری روی لگ‌های میانی
    min_swing_atr_mult: float = 1.1
    min_leg_bars: int = 3
    swing_pivot_window: int = 2
    max_bars_since_node3: int = 12

    low_volume_ratio_max: float = 0.92
    level_tolerance_pct: float = 0.012
    max_symmetry_deviation: float = 0.25
    volatility_volume_window_enabled: bool = True

    poly_degree: int = 3
    nn_hidden_dim: int = 8
    nn_learning_rate: float = 0.01

    account_balance: float = 100.0
    risk_per_trade_pct: float = 0.01
    point_value_per_lot: float = 1.0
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


def convert_to_heikin_ashi(candles: list[Candle]) -> list[Candle]:
    if not candles:
        return []
    ha_candles: list[Candle] = []
    prev_open = (candles[0].open + candles[0].close) / 2.0
    prev_close = (candles[0].open + candles[0].high + candles[0].low + candles[0].close) / 4.0

    for idx, c in enumerate(candles):
        ha_close = (c.open + c.high + c.low + c.close) / 4.0
        ha_open = (c.open + c.close) / 2.0 if idx == 0 else (prev_open + prev_close) / 2.0
        ha_high = max(c.high, ha_open, ha_close)
        ha_low = min(c.low, ha_open, ha_close)
        ha_candles.append(
            Candle(
                timestamp=c.timestamp,
                open=ha_open,
                high=ha_high,
                low=ha_low,
                close=ha_close,
                volume=c.volume,
            )
        )
        prev_open = ha_open
        prev_close = ha_close
    return ha_candles


class HybridNeuralNDSModel:
    def __init__(self, poly_degree: int = 3, hidden_dim: int = 8, learning_rate: float = 0.01) -> None:
        self.poly_degree = poly_degree
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        rng = np.random.default_rng(42)
        self.alpha: np.ndarray | None = None
        self.w1 = rng.normal(0.0, 0.1, size=(1, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim), dtype=float)
        self.w2 = rng.normal(0.0, 0.1, size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1), dtype=float)
        self.last_mse: float = 0.0
        self.last_error_norm: float = 0.0
        self.trained_steps: int = 0

    def _poly_matrix(self, t_norm: np.ndarray) -> np.ndarray:
        return np.column_stack([t_norm ** d for d in range(self.poly_degree + 1)])

    def fit_least_squares(self, t_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
        if len(t_arr) <= self.poly_degree:
            self.alpha = np.array([float(np.mean(y_arr)) if len(y_arr) else 0.0] + [0.0] * self.poly_degree)
            return self.alpha
        span = max(float(t_arr[-1] - t_arr[0]), 1e-9)
        t_norm = (t_arr - t_arr[0]) / span
        x_mat = self._poly_matrix(t_norm)
        alpha_hat, _, _, _ = np.linalg.lstsq(x_mat, y_arr, rcond=None)
        self.alpha = alpha_hat
        return self.alpha

    def _forward_nn(self, t_col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z1 = t_col @ self.w1 + self.b1
        a1 = np.tanh(z1)
        out = a1 @ self.w2 + self.b2
        return out.reshape(-1), a1

    def predict(self, t_vals: np.ndarray, y_vals: np.ndarray | None = None) -> np.ndarray:
        t_arr = np.asarray(t_vals, dtype=float)
        if len(t_arr) == 0:
            return np.array([], dtype=float)
        if self.alpha is None and y_vals is not None and len(y_vals) > 0:
            self.fit_least_squares(t_arr, np.asarray(y_vals, dtype=float))
        elif self.alpha is None:
            self.alpha = np.array([float(t_arr[-1])] + [0.0] * self.poly_degree)

        span = max(float(t_arr[-1] - t_arr[0]), 1e-9)
        t_norm = (t_arr - t_arr[0]) / span
        poly_pred = self._poly_matrix(t_norm) @ self.alpha  # type: ignore[operator]
        nn_pred, _ = self._forward_nn(t_norm.reshape(-1, 1))
        return poly_pred + nn_pred

    def train_step(self, t_vals: np.ndarray, y_vals: np.ndarray) -> float:
        t_arr = np.asarray(t_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
        m = len(t_arr)
        if m < 2:
            return self.last_mse

        self.fit_least_squares(t_arr, y_arr)
        span = max(float(t_arr[-1] - t_arr[0]), 1e-9)
        t_norm = (t_arr - t_arr[0]) / span
        t_col = t_norm.reshape(-1, 1)

        poly_pred = self._poly_matrix(t_norm) @ self.alpha  # type: ignore[operator]
        nn_pred, a1 = self._forward_nn(t_col)
        y_hat = poly_pred + nn_pred

        err = y_arr - y_hat
        mse = float(np.mean(err ** 2))

        d_yhat = (-2.0 / m) * err.reshape(-1, 1)
        grad_w2 = a1.T @ d_yhat
        grad_b2 = np.sum(d_yhat, axis=0, keepdims=True)
        d_a1 = d_yhat @ self.w2.T
        d_z1 = d_a1 * (1.0 - a1 ** 2)
        grad_w1 = t_col.T @ d_z1
        grad_b1 = np.sum(d_z1, axis=0, keepdims=True)

        self.w2 -= self.learning_rate * grad_w2
        self.b2 -= self.learning_rate * grad_b2
        self.w1 -= self.learning_rate * grad_w1
        self.b1 -= self.learning_rate * grad_b1

        self.last_mse = mse
        scale = max(float(np.std(y_arr)), 1e-9)
        self.last_error_norm = float(np.sqrt(mse)) / scale
        self.trained_steps += 1
        return mse
    
    def save_state(self, filepath: str) -> bool:
        try:
            target_path = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
            parent_dir = os.path.dirname(target_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            np.savez(
                target_path,
                poly_degree=np.array([int(self.poly_degree)], dtype=np.int64),
                hidden_dim=np.array([int(self.hidden_dim)], dtype=np.int64),
                learning_rate=np.array([float(self.learning_rate)], dtype=np.float64),
                alpha=np.array([], dtype=np.float64) if self.alpha is None else np.asarray(self.alpha, dtype=np.float64),
                has_alpha=np.array([1 if self.alpha is not None else 0], dtype=np.int64),
                w1=np.asarray(self.w1, dtype=np.float64),
                b1=np.asarray(self.b1, dtype=np.float64),
                w2=np.asarray(self.w2, dtype=np.float64),
                b2=np.asarray(self.b2, dtype=np.float64),
                last_mse=np.array([float(self.last_mse)], dtype=np.float64),
                last_error_norm=np.array([float(self.last_error_norm)], dtype=np.float64),
                trained_steps=np.array([int(self.trained_steps)], dtype=np.int64),
            )
            return True
        except Exception as exc:
            logger.exception("Failed saving HybridNeuralNDSModel state to %s: %s", filepath, exc)
            return False

    def load_state(self, filepath: str) -> bool:
        try:
            target_path = filepath if os.path.exists(filepath) else (f"{filepath}.npz" if os.path.exists(f"{filepath}.npz") else "")
            if not target_path:
                return False
            with np.load(target_path, allow_pickle=True) as data:
                if "poly_degree" in data:
                    self.poly_degree = int(np.asarray(data["poly_degree"]).reshape(-1)[0])
                if "hidden_dim" in data:
                    self.hidden_dim = int(np.asarray(data["hidden_dim"]).reshape(-1)[0])
                if "learning_rate" in data:
                    self.learning_rate = float(np.asarray(data["learning_rate"]).reshape(-1)[0])
                has_alpha = int(np.asarray(data["has_alpha"]).reshape(-1)[0]) if "has_alpha" in data else 1
                if has_alpha == 1 and "alpha" in data and np.asarray(data["alpha"]).size > 0:
                    self.alpha = np.asarray(data["alpha"], dtype=np.float64)
                else:
                    self.alpha = None
                if "w1" in data:
                    self.w1 = np.asarray(data["w1"], dtype=np.float64)
                if "b1" in data:
                    self.b1 = np.asarray(data["b1"], dtype=np.float64)
                if "w2" in data:
                    self.w2 = np.asarray(data["w2"], dtype=np.float64)
                if "b2" in data:
                    self.b2 = np.asarray(data["b2"], dtype=np.float64)
                if "last_mse" in data:
                    self.last_mse = float(np.asarray(data["last_mse"]).reshape(-1)[0])
                if "last_error_norm" in data:
                    self.last_error_norm = float(np.asarray(data["last_error_norm"]).reshape(-1)[0])
                if "trained_steps" in data:
                    self.trained_steps = int(np.asarray(data["trained_steps"]).reshape(-1)[0])
            return True
        except Exception as exc:
            logger.exception("Failed loading HybridNeuralNDSModel state from %s: %s", filepath, exc)
            return False

def find_polynomial_exp_turning_points_z(prices: np.ndarray) -> list[tuple[int, float, str]]:
    n = len(prices)
    if n < 5:
        return []
    x = np.linspace(0.0, 1.0, n)
    deg = min(4, n - 1)
    poly_coeffs = np.polyfit(x, prices, deg=deg)
    poly_vals = np.polyval(poly_coeffs, x)

    shifted = np.maximum(prices - poly_vals + abs(float(np.min(prices - poly_vals))) + 1e-6, 1e-6)
    k_est, c_log = np.polyfit(x, np.log(shifted), 1)
    c_est = math.exp(float(c_log))
    y_model = poly_vals + c_est * np.exp(float(k_est) * x)

    dx = x[1] - x[0]
    first_deriv = np.gradient(y_model, dx)
    second_deriv = np.gradient(first_deriv, dx)

    turning_points: list[tuple[int, float, str]] = []
    for i in range(1, n - 1):
        if first_deriv[i - 1] * first_deriv[i + 1] <= 0:
            if second_deriv[i] > 0:
                turning_points.append((i, float(prices[i]), "LOCAL_MIN_Z"))
            elif second_deriv[i] < 0:
                turning_points.append((i, float(prices[i]), "LOCAL_MAX_Z"))
    return turning_points


def compute_fractal_nsi_and_y_dimensions(
    candles: list[Candle],
    base_timeframe_minutes: float = 1.0,
) -> dict[str, float]:
    closes = np.array([c.close for c in candles], dtype=float)
    displacements = np.diff(closes) if len(closes) >= 2 else np.array([0.0])
    nsi = float(np.mean(np.abs(displacements[1:] - displacements[:-1]))) if len(displacements) >= 2 else 0.0
    y_base = float(closes[-1]) if len(closes) else 0.0
    return {
        "fractal_f0_min": base_timeframe_minutes / 6.0,
        "fractal_f1_min": base_timeframe_minutes / 2.0,
        "fractal_f2_min": base_timeframe_minutes,
        "nodal_symmetry_index_nsi": nsi,
        "y_dim_base": y_base,
        "y_plus_1pct": y_base * 1.01,
        "y_plus_2pct": y_base * 1.02,
        "y_plus_3pct": y_base * 1.03,
    }


def compute_dynamic_scan_count(candles: list[Candle]) -> int:
    n_total = len(candles)
    if n_total <= 150:
        return n_total

    trs = [
        max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )
        for i in range(1, n_total)
    ]
    recent_atr = float(np.mean(trs[-14:])) if trs else 0.0
    base_atr = float(np.mean(trs)) if trs else 0.0
    vol_arr = np.array([c.volume for c in candles], dtype=float)
    recent_vol = float(np.mean(vol_arr[-14:])) if len(vol_arr) >= 14 else float(np.mean(vol_arr))
    base_vol = float(np.mean(vol_arr)) if len(vol_arr) > 0 else 1.0

    vol_factor = (recent_atr / base_atr) if base_atr > 0 else 1.0
    activity_factor = (recent_vol / base_vol) if base_vol > 0 else 1.0
    combined = np.clip((vol_factor + activity_factor) / 2.0, 0.75, 1.5)
    dyn_count = int(round(n_total / float(combined)))
    return max(min(n_total, 150), min(n_total, dyn_count))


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


def project_864_retracement(
    start_price: float,
    extreme_price: float,
    polarity: CyclePolarity,
    ratio: float = 0.864,
) -> float:
    move = abs(extreme_price - start_price)
    if polarity == CyclePolarity.POSITIVE:
        return extreme_price - ratio * move
    return extreme_price + ratio * move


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

    def update(self, observed_leg: float, atr: float, hurst_h: float) -> tuple[float, float, float, float]:
        scale_ref = atr if atr > 0 else max(abs(observed_leg) * 0.1, 1e-6)
        error_persistent = self.prev_error != 0.0
        q_mult = 0.08 if error_persistent else 0.04
        r_mult = 0.15 if error_persistent else (0.30 if hurst_h >= 0.5 else 0.20)

        q_t = max(scale_ref * (q_mult + abs(hurst_h - 0.5)), 1e-9)
        r_t = max(scale_ref * r_mult, 1e-9)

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
        conf_delta = 1.96 * math.sqrt(max(self.error_cov, 0.0))
        return updated, kalman_gain, sym_dev, conf_delta


def extract_structural_nodes_no_mid_leg_noise(
    candles: list[Candle],
    atr: float,
    pivot_window: int = 2,
    min_swing_atr_mult: float = 1.1,
    min_leg_bars: int = 3,
) -> tuple[list[Node], list[Node], list[Node], list[OpenCycleMarker]]:
    """
    استخراج نودهای ساختاری سقف و کف با جلوگیری از نودشماری روی لگ‌های میانی:
    - ابتدا پیوت‌های محلی استخراج می‌شوند.
    - سپس فقط تغییرات متناوب سقف و کف که هم از نظر تعداد کندل (`>= min_leg_bars`)
      و هم از نظر دامنه (`>= min_swing_atr_mult * atr`) معنادار باشند به عنوان گره ثبت می‌شوند
      تا لگ‌های میانیِ ریز یا پولبک‌های بین‌موجی نود شمرده نشوند.
    """
    n_candles = len(candles)
    w = max(1, min(pivot_window, (n_candles - 1) // 4)) if n_candles >= 5 else 1
    if n_candles < 2 * w + 1:
        return [], [], [], []

    min_swing_dist = max(atr * min_swing_atr_mult, 1e-9)
    raw_pivots: list[Node] = []

    for i in range(w, n_candles - w):
        c = candles[i]
        left_slice = candles[i - w : i]
        right_slice = candles[i + 1 : i + w + 1]

        is_high = all(c.high > x.high for x in left_slice) and all(c.high >= x.high for x in right_slice)
        is_low = all(c.low < x.low for x in left_slice) and all(c.low <= x.low for x in right_slice)

        if is_high and is_low:
            if c.close >= c.open:
                raw_pivots.append(Node(0, c.high, c.timestamp, "HIGH", float(i), float(c.high)))
            else:
                raw_pivots.append(Node(0, c.low, c.timestamp, "LOW", float(i), float(c.low)))
        elif is_high:
            raw_pivots.append(Node(0, c.high, c.timestamp, "HIGH", float(i), float(c.high)))
        elif is_low:
            raw_pivots.append(Node(0, c.low, c.timestamp, "LOW", float(i), float(c.low)))

    structural_alt: list[Node] = []
    for p in raw_pivots:
        if not structural_alt:
            structural_alt.append(p)
            continue

        prev = structural_alt[-1]
        if p.kind == prev.kind:
            # اگر هم‌نوع باشند، فقط در صورت سقف بالاتر یا کف پایین‌تر با فاصله معنادار به‌روز می‌شوند
            if p.kind == "HIGH" and p.price >= prev.price:
                structural_alt[-1] = p
            elif p.kind == "LOW" and p.price <= prev.price:
                structural_alt[-1] = p
            continue

        # جلوگیری از نودشماری روی لگ‌های میانی: دامنه حرکت و فاصله کندلی باید معنادار باشد
        bar_gap = int(round(p.x_coord - prev.x_coord))
        price_dist = abs(p.price - prev.price)
        if bar_gap >= min_leg_bars and price_dist >= min_swing_dist:
            structural_alt.append(p)
        else:
            # اگر پیوت جدید اکسترمم بهتری در همان جهت قبلی بسازد، نود قبلی را اصلاح می‌کنیم
            if len(structural_alt) >= 2:
                before_prev = structural_alt[-2]
                if before_prev.kind == p.kind:
                    if p.kind == "HIGH" and p.price > before_prev.price:
                        structural_alt[-2] = p
                    elif p.kind == "LOW" and p.price < before_prev.price:
                        structural_alt[-2] = p

    highs: list[Node] = []
    lows: list[Node] = []
    numbered_alt: list[Node] = []
    for idx, node in enumerate(structural_alt, start=1):
        n_copy = Node(idx, node.price, node.timestamp, node.kind, node.x_coord, node.y_coord)
        numbered_alt.append(n_copy)
        if n_copy.kind == "HIGH":
            highs.append(Node(len(highs) + 1, n_copy.price, n_copy.timestamp, "HIGH", n_copy.x_coord, n_copy.y_coord))
        else:
            lows.append(Node(len(lows) + 1, n_copy.price, n_copy.timestamp, "LOW", n_copy.x_coord, n_copy.y_coord))

    open_cycles: list[OpenCycleMarker] = []
    for i in range(len(numbered_alt) - 1):
        a = numbered_alt[i]
        b = numbered_alt[i + 1]
        if a.kind == "HIGH" and b.kind == "LOW" and b.price < a.price:
            t864 = project_864_retracement(a.price, b.price, CyclePolarity.NEGATIVE, 0.864)
            is_closed = any(x.x_coord > b.x_coord and x.kind == "HIGH" and x.price >= t864 for x in numbered_alt)
            open_cycles.append(OpenCycleMarker(CyclePolarity.NEGATIVE, a, b, t864, is_closed))
        elif a.kind == "LOW" and b.kind == "HIGH" and b.price > a.price:
            t864 = project_864_retracement(a.price, b.price, CyclePolarity.POSITIVE, 0.864)
            is_closed = any(x.x_coord > b.x_coord and x.kind == "LOW" and x.price <= t864 for x in numbered_alt)
            open_cycles.append(OpenCycleMarker(CyclePolarity.POSITIVE, a, b, t864, is_closed))

    return numbered_alt, highs, lows, open_cycles


def lock_terminal_node3_before_flag(
    candles: list[Candle],
    nodes: list[Node],
    direction: Direction,
    atr: float,
) -> tuple[Node, Node, Node] | None:
    """
    قفل کردن نود ۳ دقیقاً روی سقف/کف نهایی پیش از شکست الگوی Flag:
    - در SHORT: نود ۳ روی بالاترین سقف واقعی پیش از کندل آخر / ناحیه Flag قرار می‌گیرد.
    - در LONG: نود ۳ روی پایین‌ترین کف واقعی پیش از کندل آخر / ناحیه Flag قرار می‌گیرد.
    """
    if len(nodes) < 3 or len(candles) < 5:
        return None

    n1, n2, n3 = nodes[-3], nodes[-2], nodes[-1]
    lookback_start = max(int(round(n2.x_coord)) + 1, len(candles) - 7)
    pre_break_slice = candles[lookback_start:-1]
    if not pre_break_slice:
        return n1, n2, n3

    if direction == Direction.SHORT:
        peak_idx_rel = int(np.argmax([c.high for c in pre_break_slice]))
        peak_idx = lookback_start + peak_idx_rel
        peak_c = candles[peak_idx]
        if peak_c.high >= n3.price and peak_c.high > n2.price and peak_idx > int(round(n2.x_coord)):
            n3_locked = Node(n3.index, peak_c.high, peak_c.timestamp, "HIGH", float(peak_idx), float(peak_c.high))
            return n1, n2, n3_locked
        return n1, n2, n3

    trough_idx_rel = int(np.argmin([c.low for c in pre_break_slice]))
    trough_idx = lookback_start + trough_idx_rel
    trough_c = candles[trough_idx]
    if trough_c.low <= n3.price and trough_c.low < n2.price and trough_idx > int(round(n2.x_coord)):
        n3_locked = Node(n3.index, trough_c.low, trough_c.timestamp, "LOW", float(trough_idx), float(trough_c.low))
        return n1, n2, n3_locked
    return n1, n2, n3


def detect_macro_hook(
    alternating_nodes: list[Node],
    node3: Node,
    direction: Direction,
    retracement_864: float,
) -> MacroHook | None:
    """شناسایی هوک بزرگ ساختاری (H1- برای SHORT یا H1+ برای LONG) پیش از گره ۳."""
    best_hook: MacroHook | None = None
    best_amp = 0.0

    for i in range(len(alternating_nodes) - 1):
        a = alternating_nodes[i]
        b = alternating_nodes[i + 1]
        if b.x_coord >= node3.x_coord:
            break

        if direction == Direction.SHORT and a.kind == "HIGH" and b.kind == "LOW" and a.price > b.price:
            amp = a.price - b.price
            if amp > best_amp:
                best_amp = amp
                t864 = project_864_retracement(a.price, b.price, CyclePolarity.NEGATIVE, retracement_864)
                best_hook = MacroHook("H1-", CyclePolarity.NEGATIVE, a, b, t864, amp)

        elif direction == Direction.LONG and a.kind == "LOW" and b.kind == "HIGH" and b.price > a.price:
            amp = b.price - a.price
            if amp > best_amp:
                best_amp = amp
                t864 = project_864_retracement(a.price, b.price, CyclePolarity.POSITIVE, retracement_864)
                best_hook = MacroHook("H1+", CyclePolarity.POSITIVE, b, a, t864, amp)

    return best_hook


def detect_flag_and_entry_e(
    candles: list[Candle],
    node3: Node,
    direction: Direction,
    cfg: NDSConfig,
    atr: float = 0.0,
) -> tuple[FlagPattern, float, bool]:
    if len(candles) < 5:
        empty = FlagPattern(False, direction == Direction.LONG, 0, 0, 0.0, 0.0, 0.0, node3)
        return empty, 0.0, False

    last_c = candles[-1]
    n3_idx = int(round(node3.x_coord))
    start_idx = max(1, min(n3_idx, len(candles) - 5))
    flag_zone = candles[start_idx:-1] if len(candles[start_idx:-1]) >= 1 else candles[-4:-1]

    f_high = max(c.high for c in flag_zone)
    f_low = min(c.low for c in flag_zone)
    f_waist = (f_high + f_low) / 2.0

    vol_slice = candles[-25:]
    avg_vol = float(np.mean([c.volume for c in vol_slice])) if vol_slice else 0.0
    min_zone_vol = min(c.volume for c in flag_zone)
    low_vol_ok = True if avg_vol <= 0 else (min_zone_vol <= avg_vol * cfg.low_volume_ratio_max)
    compact_ok = (atr <= 0.0) or ((f_high - f_low) <= 2.4 * atr)

    if direction == Direction.SHORT:
        near_n3 = abs(f_high - node3.price) <= max(atr * 1.3, abs(node3.price) * cfg.level_tolerance_pct)
        flag_ok = bool(near_n3 and low_vol_ok and compact_ok)
        e_triggered = bool(
            (last_c.close < f_waist or last_c.close < f_low)
            and (last_c.close <= last_c.open or last_c.low < f_low)
        )
        pattern = FlagPattern(flag_ok, False, start_idx, len(candles) - 2, f_high, f_low, f_waist, node3)
        return pattern, last_c.close, e_triggered

    near_n3 = abs(f_low - node3.price) <= max(atr * 1.3, abs(node3.price) * cfg.level_tolerance_pct)
    flag_ok = bool(near_n3 and low_vol_ok and compact_ok)
    e_triggered = bool(
        (last_c.close > f_waist or last_c.close > f_high)
        and (last_c.close >= last_c.open or last_c.high > f_high)
    )
    pattern = FlagPattern(flag_ok, True, start_idx, len(candles) - 2, f_high, f_low, f_waist, node3)
    return pattern, last_c.close, e_triggered


def validate_123_and_displacement(
    nodes_123: tuple[Node, Node, Node],
    highs: list[Node],
    lows: list[Node],
    direction: Direction,
    atr: float,
    displacement_atr_mult: float,
    y_dims: dict[str, float],
) -> tuple[bool, bool, float]:
    n1, n2, n3 = nodes_123
    dims_valid = (
        y_dims.get("y_dim_base", 0.0) > 0.0
        and y_dims.get("y_plus_3pct", 0.0) > y_dims.get("y_plus_2pct", 0.0) > y_dims.get("y_plus_1pct", 0.0)
    )

    if direction == Direction.SHORT:
        seq_ok = bool((n3.price > n2.price > n1.price) and (n1.x_coord < n2.x_coord < n3.x_coord) and dims_valid)
        base_low = min(l.price for l in lows[-3:]) if lows else n1.price
        disp = abs(n3.price - base_low)
    else:
        seq_ok = bool((n3.price < n2.price < n1.price) and (n1.x_coord < n2.x_coord < n3.x_coord) and dims_valid)
        base_high = max(h.price for h in highs[-3:]) if highs else n1.price
        disp = abs(base_high - n3.price)

    disp_ok = (atr > 0.0) and (disp >= displacement_atr_mult * atr)
    return seq_ok, bool(seq_ok and disp_ok), disp


def validate_symmetry_approx(
    primary_nodes: list[Node],
    secondary_nodes: list[Node],
    kalman_sym_dev: float,
    max_sym_dev: float,
    retracement_86: float,
) -> tuple[bool, float]:
    if len(primary_nodes) < 3 or len(secondary_nodes) < 2:
        return True, 1.0

    leg_1 = max(abs(primary_nodes[-2].price - secondary_nodes[-2].price), 1e-9)
    leg_2 = abs(primary_nodes[-1].price - secondary_nodes[-1].price)
    ratio = leg_2 / leg_1

    sym_ok = (
        abs(ratio - 1.0) <= max_sym_dev
        or abs(ratio - retracement_86) <= 0.22
        or abs(1.0 / max(ratio, 1e-9) - retracement_86) <= 0.22
    )
    kalman_ok = kalman_sym_dev <= max_sym_dev * 1.25
    return bool(sym_ok and kalman_ok), ratio


class SignalSink(Protocol):
    async def send(self, signal: ScalpSignal) -> None: ...


class ConsoleSignalSink:
    async def send(self, signal: ScalpSignal) -> None:
        print(
            f"[NDS 1M SUPER-SCALP] {signal.symbol} -> {signal.direction.value} | "
            f"Entry={signal.entry_price:.5f}, SL={signal.stop_loss:.5f}, TP={signal.take_profit_z:.5f}, "
            f"R:R={signal.risk_reward:.2f}, Lot={signal.lot_size:.2f}"
        )


class NDSSuperScalpBot:
    def __init__(self, cfg: NDSConfig, sinks: list[SignalSink]) -> None:
        cfg.scalp_timeframe = "1Min"
        self.cfg = cfg
        self.send_telegram_signal = SEND_TELEGRAM_SIGNALS
        self.sinks = sinks
        self.kalman_short = KalmanLegEstimator()
        self.kalman_long = KalmanLegEstimator()
        self.hybrid_nn = HybridNeuralNDSModel(
            poly_degree=cfg.poly_degree,
            hidden_dim=cfg.nn_hidden_dim,
            learning_rate=cfg.nn_learning_rate,
        )
        self.dva_engine = DVAARRiskEngine(
            DVAARConfig(
                account_balance=cfg.account_balance,
                risk_per_trade_pct=cfg.risk_per_trade_pct,
                point_value_per_lot=cfg.point_value_per_lot,
                current_drawdown_pct=cfg.current_drawdown_pct,
                max_drawdown_pct=cfg.max_drawdown_pct,
                loss_to_recover=cfg.loss_to_recover,
                recovery_horizon_trades=cfg.recovery_horizon_trades,
                tail_risk_atr_mult=cfg.tail_risk_atr_mult,
            )
        )

    def sync_runtime_state(
        self,
        *,
        account_balance: float | None = None,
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
        cur_dd = self.dva_engine.cfg.current_drawdown_pct if current_drawdown_pct is None else current_drawdown_pct
        max_dd = self.dva_engine.cfg.max_drawdown_pct if max_drawdown_pct is None else max_drawdown_pct
        if max_dd > 0 and cur_dd >= max_dd:
            return 0.0

        lot = self.dva_engine.calculate_position_size(
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr,
            spread_price=spread_price,
            current_drawdown_pct=current_drawdown_pct,
            max_drawdown_pct=max_drawdown_pct,
            loss_to_recover=loss_to_recover,
            recovery_horizon_trades=recovery_horizon_trades,
        )
        if lot <= 0.0 and abs(entry - stop_loss) > 0:
            return 0.01
        return lot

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

        risk_amount = self.dva_engine.calculate_risk_amount(
            vol_scale=vol_scale,
            target_proximity_scale=target_proximity_scale,
        )
        cb_active = 1.0 if (
            self.cfg.max_drawdown_pct > 0 and self.cfg.current_drawdown_pct >= self.cfg.max_drawdown_pct
        ) else 0.0

        return {
            "dva_account_balance": float(self.cfg.account_balance),
            "dva_risk_per_trade_pct": float(self.cfg.risk_per_trade_pct),
            "dva_point_value_per_lot": float(self.cfg.point_value_per_lot),
            "dva_spread_price": float(max(spread_price, 0.0)),
            "dva_vol_scale": vol_scale,
            "dva_target_proximity_scale": target_proximity_scale,
            "dva_risk_amount": float(risk_amount),
            "dva_current_drawdown_pct": float(self.cfg.current_drawdown_pct),
            "dva_max_drawdown_pct": float(self.cfg.max_drawdown_pct),
            "dva_loss_to_recover": float(self.cfg.loss_to_recover),
            "dva_recovery_horizon": float(self.cfg.recovery_horizon_trades),
            "dva_circuit_breaker_active": cb_active,
            "dva_lot_size": float(lot),
        }

    def build_full_chart_annotations(
        self,
        *,
        direction: Direction,
        macro_hook: MacroHook | None,
        nodes_123: tuple[Node, Node, Node],
        secondary_nodes: list[Node],
        flag_pat: FlagPattern,
        level_864: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        timestamp: datetime,
    ) -> dict[str, Any]:
        n1, n2, n3 = nodes_123
        hook_label = macro_hook.label if macro_hook else ("H1-" if direction == Direction.SHORT else "H1+")
        h2_label = "H2-" if direction == Direction.SHORT else "H2+"

        # نقطه شروع هوک دوم (H2): کف/سقف میانیِ قبل از نود 3 یا انتهای هوک اول
        if secondary_nodes:
            h2_start = secondary_nodes[-1]
        elif macro_hook:
            h2_start = macro_hook.hook_low if direction == Direction.SHORT else macro_hook.hook_high
        else:
            h2_start = n1

        # ساخت باکس‌های تقارن (1- Nodes Symmetry, 2- Legs Symmetry) مطابق شماتیک
        symmetry_boxes: list[dict[str, Any]] = [
            {
                "label": "Nodes Symmetry (N1->N2)",
                "start_index": int(round(n1.x_coord)),
                "end_index": int(round(n2.x_coord)),
                "low": float(min(n1.price, n2.price)),
                "high": float(max(n1.price, n2.price)),
                "color": "#ffd166",
            },
            {
                "label": "Nodes Symmetry (N2->N3)",
                "start_index": int(round(n2.x_coord)),
                "end_index": int(round(n3.x_coord)),
                "low": float(min(n2.price, n3.price)),
                "high": float(max(n2.price, n3.price)),
                "color": "#ffd166",
            },
        ]

        if len(secondary_nodes) >= 2:
            s_prev, s_last = secondary_nodes[-2], secondary_nodes[-1]
            symmetry_boxes.append(
                {
                    "label": "Legs Symmetry",
                    "start_index": int(round(min(s_prev.x_coord, n2.x_coord))),
                    "end_index": int(round(max(s_last.x_coord, n3.x_coord))),
                    "low": float(min(s_prev.price, s_last.price)),
                    "high": float(max(n2.price, n3.price)),
                    "color": "#a855f7",
                }
            )

        return {
            "macro_hook": (
                {
                    "label": hook_label,
                    "polarity": macro_hook.polarity.value,
                    "high": {
                        "timestamp": macro_hook.hook_high.timestamp.isoformat(),
                        "index": int(round(macro_hook.hook_high.x_coord)),
                        "price": float(macro_hook.hook_high.price),
                    },
                    "low": {
                        "timestamp": macro_hook.hook_low.timestamp.isoformat(),
                        "index": int(round(macro_hook.hook_low.x_coord)),
                        "price": float(macro_hook.hook_low.price),
                    },
                    "amplitude": float(macro_hook.amplitude),
                    "target_864": float(macro_hook.target_864),
                }
                if macro_hook
                else None
            ),
            "hook_2": {
                "label": h2_label,
                "start": {
                    "timestamp": h2_start.timestamp.isoformat(),
                    "index": int(round(h2_start.x_coord)),
                    "price": float(h2_start.price),
                },
                "end": {
                    "timestamp": n3.timestamp.isoformat(),
                    "index": int(round(n3.x_coord)),
                    "price": float(n3.price),
                },
            },
            "symmetry_boxes": symmetry_boxes,
            "nodes_123": [
                {
                    "node": "1",
                    "label": "1",
                    "timestamp": n1.timestamp.isoformat(),
                    "index": int(round(n1.x_coord)),
                    "price": float(n1.price),
                    "kind": n1.kind,
                },
                {
                    "node": "2",
                    "label": "2",
                    "timestamp": n2.timestamp.isoformat(),
                    "index": int(round(n2.x_coord)),
                    "price": float(n2.price),
                    "kind": n2.kind,
                },
                {
                    "node": "3",
                    "label": "3",
                    "timestamp": n3.timestamp.isoformat(),
                    "index": int(round(n3.x_coord)),
                    "price": float(n3.price),
                    "kind": n3.kind,
                },
            ],
            "flag_zone": {
                "detected": bool(flag_pat.detected),
                "label": "Flag",
                "start_index": int(flag_pat.start_idx),
                "end_index": int(flag_pat.end_idx),
                "high": float(flag_pat.high_price),
                "low": float(flag_pat.low_price),
                "waist": float(flag_pat.waist_price),
            },
            "levels": {
                "hook_864": float(level_864),
                "entry": float(entry_price),
                "stop_loss": float(stop_loss),
                "tp": float(take_profit),
            },
            "timestamp": timestamp.isoformat(),
        }

    def _evaluate_short_setup(
        self,
        symbol: str,
        active_candles: list[Candle],
        alternating_nodes: list[Node],
        highs: list[Node],
        lows: list[Node],
        open_cycles: list[OpenCycleMarker],
        atr: float,
        hurst_h: float,
        fractal_d: float,
        nn_mse: float,
        nn_proj_next: float,
        nn_trust_ok: bool,
        z_target_from_poly_exp: float | None,
        fractal_nsi_metrics: dict[str, float],
        scan_n: int,
        htf_context_count: int,
    ) -> ScalpSignal | None:
        locked_123 = lock_terminal_node3_before_flag(active_candles, highs, Direction.SHORT, atr)
        if not locked_123:
            return None

        n1, n2, n3 = locked_123
        if (len(active_candles) - 1) - int(round(n3.x_coord)) > self.cfg.max_bars_since_node3:
            return None

        seq_ok, micro_math_ok, disp_val = validate_123_and_displacement(
            (n1, n2, n3), highs, lows, Direction.SHORT, atr, self.cfg.displacement_atr_mult, fractal_nsi_metrics
        )
        macro_hook = detect_macro_hook(alternating_nodes, n3, Direction.SHORT, self.cfg.retracement_864)
        hhrr_ok = macro_hook is not None
        level_864 = macro_hook.target_864 if macro_hook else 0.0
        near_864 = bool(
            macro_hook
            and abs(n3.price - level_864) / max(abs(level_864), 1e-9) <= self.cfg.level_tolerance_pct
        )

        flag_pat, entry_e, e_triggered = detect_flag_and_entry_e(
            active_candles, n3, Direction.SHORT, self.cfg, atr=atr
        )

        leg2 = abs(n3.price - n2.price)
        kalman_l, kalman_k, sym_dev, conf_delta = self.kalman_short.update(leg2, atr, hurst_h)
        sym_ok, ratio_legs = validate_symmetry_approx(
            highs, lows, sym_dev, self.cfg.max_symmetry_deviation, self.cfg.retracement_math_86
        )

        hook_type_cls = HookType.TYPE_A if (hhrr_ok and near_864) else HookType.TYPE_B
        nn_aligned = (nn_proj_next <= entry_e) and nn_trust_ok

        confirmations = {
            "flag_f": flag_pat.detected,
            "entry_e_break": e_triggered,
            "sequencing_123": seq_ok,
            "hook_864": near_864,
            "symmetry": sym_ok,
            "hhrr_hook_context": hhrr_ok,
            "micro_123_displacement_1_5_atr": micro_math_ok,
            "hybrid_nn_alignment": nn_aligned,
        }

        core_count = sum(
            1
            for k in ("flag_f", "sequencing_123", "hook_864", "symmetry", "hhrr_hook_context")
            if confirmations[k]
        )
        all_five_ok = (core_count == 5) if self.cfg.require_all_five_confirmations else (core_count >= 4)
        if not (all_five_ok and e_triggered and micro_math_ok):
            return None

        hook_low_price = macro_hook.hook_low.price if macro_hook else lows[-1].price
        retracement_86_drop = project_864_retracement(
            hook_low_price, n3.price, CyclePolarity.POSITIVE, self.cfg.retracement_math_86
        )
        node2_target = float(n2.price)
        tp_candidates = [
            lvl
            for lvl in (
                node2_target,
                retracement_86_drop,
                hook_low_price,
                z_target_from_poly_exp if z_target_from_poly_exp is not None else 0.0,
            )
            if 0.0 < lvl < entry_e
        ]
        if not tp_candidates:
            return None
        tp_price = float(tp_candidates[0])

        raw_sl = flag_pat.high_price if (flag_pat.detected and flag_pat.high_price > entry_e) else n3.price
        spread_price = _get_broker_spread_price(symbol)
        eff_spread = max(float(spread_price), 0.0)
        effective_sl = raw_sl + eff_spread
        if effective_sl <= entry_e or tp_price >= entry_e:
            return None

        risk = effective_sl - entry_e
        reward = entry_e - tp_price
        rr = (reward / risk) if risk > 0 else 0.0
        if rr <= self.cfg.min_rr_math:
            return None

        lot = self.calc_dva_position_size(
            entry=entry_e,
            stop_loss=effective_sl,
            take_profit=tp_price,
            atr=atr,
            spread_price=eff_spread,
        )
        if lot <= 0.0:
            return None

        metrics = {
            "atr": atr,
            "hurst_h": hurst_h,
            "fractal_d": fractal_d,
            "level_864": level_864,
            "level_860": retracement_86_drop,
            "flag_waist": flag_pat.waist_price,
            "macro_hook_amp": macro_hook.amplitude if macro_hook else 0.0,
            "z_poly_exp_target": float(z_target_from_poly_exp if z_target_from_poly_exp is not None else tp_price),
            "kalman_leg_est": kalman_l,
            "kalman_gain": kalman_k,
            "kalman_conf_delta": conf_delta,
            "symmetry_deviation_st": sym_dev,
            "leg_ratio_l3_l2": ratio_legs,
            "displacement_magnitude": disp_val,
            "displacement_atr_ratio": (disp_val / atr) if atr > 0 else 0.0,
            "hybrid_nn_mse": nn_mse,
            "hybrid_nn_proj_next": nn_proj_next,
            "hybrid_nn_error_norm": self.hybrid_nn.last_error_norm,
            "htf_context_candles": float(htf_context_count),
        }
        metrics.update(
            self._build_dva_metrics(
                entry=entry_e,
                stop_loss=effective_sl,
                take_profit=tp_price,
                atr=atr,
                spread_price=eff_spread,
                lot=lot,
            )
        )
        metrics.update(fractal_nsi_metrics)

        chart_annotations = self.build_full_chart_annotations(
            direction=Direction.SHORT,
            macro_hook=macro_hook,
            nodes_123=(n1, n2, n3),
            secondary_nodes=lows,
            flag_pat=flag_pat,
            level_864=level_864,
            entry_price=entry_e,
            stop_loss=effective_sl,
            take_profit=tp_price,
            timestamp=active_candles[-1].timestamp,
        )

        return ScalpSignal(
            symbol=symbol,
            timeframe="1Min",
            direction=Direction.SHORT,
            entry_price=entry_e,
            stop_loss=effective_sl,
            take_profit_z=tp_price,
            risk_reward=rr,
            lot_size=lot,
            cycle_polarity=CyclePolarity.NEGATIVE,
            hook_type=hook_type_cls,
            open_cycles=open_cycles,
            confirmations=confirmations,
            math_metrics=metrics,
            timestamp=active_candles[-1].timestamp,
            notes=[
                f"1Min Super-Scalp SHORT (Terminal Node 3 locked before Flag, H1- -> H2- @ 86.40%, scan={scan_n}).",
                f"R:R={rr:.2f} (>3.0), Disp={disp_val:.5f} (>=1.5*ATR), H={hurst_h:.3f}, D={fractal_d:.3f}.",
            ],
            chart_annotations=chart_annotations,
        )

    def _evaluate_long_setup(
        self,
        symbol: str,
        active_candles: list[Candle],
        alternating_nodes: list[Node],
        highs: list[Node],
        lows: list[Node],
        open_cycles: list[OpenCycleMarker],
        atr: float,
        hurst_h: float,
        fractal_d: float,
        nn_mse: float,
        nn_proj_next: float,
        nn_trust_ok: bool,
        z_target_from_poly_exp: float | None,
        fractal_nsi_metrics: dict[str, float],
        scan_n: int,
        htf_context_count: int,
    ) -> ScalpSignal | None:
        locked_123 = lock_terminal_node3_before_flag(active_candles, lows, Direction.LONG, atr)
        if not locked_123:
            return None

        n1, n2, n3 = locked_123
        if (len(active_candles) - 1) - int(round(n3.x_coord)) > self.cfg.max_bars_since_node3:
            return None

        seq_ok, micro_math_ok, disp_val = validate_123_and_displacement(
            (n1, n2, n3), highs, lows, Direction.LONG, atr, self.cfg.displacement_atr_mult, fractal_nsi_metrics
        )
        macro_hook = detect_macro_hook(alternating_nodes, n3, Direction.LONG, self.cfg.retracement_864)
        hhrr_ok = macro_hook is not None
        level_864 = macro_hook.target_864 if macro_hook else 0.0
        near_864 = bool(
            macro_hook
            and abs(n3.price - level_864) / max(abs(level_864), 1e-9) <= self.cfg.level_tolerance_pct
        )

        flag_pat, entry_e, e_triggered = detect_flag_and_entry_e(
            active_candles, n3, Direction.LONG, self.cfg, atr=atr
        )

        leg2 = abs(n2.price - n3.price)
        kalman_l, kalman_k, sym_dev, conf_delta = self.kalman_long.update(leg2, atr, hurst_h)
        sym_ok, ratio_legs = validate_symmetry_approx(
            lows, highs, sym_dev, self.cfg.max_symmetry_deviation, self.cfg.retracement_math_86
        )

        hook_type_cls = HookType.TYPE_A if (hhrr_ok and near_864) else HookType.TYPE_B
        nn_aligned = (nn_proj_next >= entry_e) and nn_trust_ok

        confirmations = {
            "flag_f": flag_pat.detected,
            "entry_e_break": e_triggered,
            "sequencing_123": seq_ok,
            "hook_864": near_864,
            "symmetry": sym_ok,
            "hhrr_hook_context": hhrr_ok,
            "micro_123_displacement_1_5_atr": micro_math_ok,
            "hybrid_nn_alignment": nn_aligned,
        }

        core_count = sum(
            1
            for k in ("flag_f", "sequencing_123", "hook_864", "symmetry", "hhrr_hook_context")
            if confirmations[k]
        )
        all_five_ok = (core_count == 5) if self.cfg.require_all_five_confirmations else (core_count >= 4)
        if not (all_five_ok and e_triggered and micro_math_ok):
            return None

        hook_high_price = macro_hook.hook_high.price if macro_hook else highs[-1].price
        retracement_86_rally = project_864_retracement(
            hook_high_price, n3.price, CyclePolarity.NEGATIVE, self.cfg.retracement_math_86
        )
        node2_target = float(n2.price)
        tp_candidates = [
            lvl
            for lvl in (
                node2_target,
                retracement_86_rally,
                hook_high_price,
                z_target_from_poly_exp if z_target_from_poly_exp is not None else 0.0,
            )
            if lvl > entry_e
        ]
        if not tp_candidates:
            return None
        tp_price = float(tp_candidates[0])

        raw_sl = flag_pat.low_price if (flag_pat.detected and flag_pat.low_price < entry_e) else n3.price
        spread_price = _get_broker_spread_price(symbol)
        effective_entry = entry_e + max(float(spread_price), 0.0)
        if raw_sl >= effective_entry or tp_price <= effective_entry:
            return None

        risk = effective_entry - raw_sl
        reward = tp_price - effective_entry
        rr = (reward / risk) if risk > 0 else 0.0
        if rr <= self.cfg.min_rr_math:
            return None

        lot = self.calc_dva_position_size(
            entry=effective_entry,
            stop_loss=raw_sl,
            take_profit=tp_price,
            atr=atr,
            spread_price=spread_price,
        )
        if lot <= 0.0:
            return None

        metrics = {
            "atr": atr,
            "hurst_h": hurst_h,
            "fractal_d": fractal_d,
            "level_864": level_864,
            "level_860": retracement_86_rally,
            "flag_waist": flag_pat.waist_price,
            "macro_hook_amp": macro_hook.amplitude if macro_hook else 0.0,
            "z_poly_exp_target": float(z_target_from_poly_exp if z_target_from_poly_exp is not None else tp_price),
            "kalman_leg_est": kalman_l,
            "kalman_gain": kalman_k,
            "kalman_conf_delta": conf_delta,
            "symmetry_deviation_st": sym_dev,
            "leg_ratio_l3_l2": ratio_legs,
            "displacement_magnitude": disp_val,
            "displacement_atr_ratio": (disp_val / atr) if atr > 0 else 0.0,
            "hybrid_nn_mse": nn_mse,
            "hybrid_nn_proj_next": nn_proj_next,
            "hybrid_nn_error_norm": self.hybrid_nn.last_error_norm,
            "htf_context_candles": float(htf_context_count),
        }
        metrics.update(
            self._build_dva_metrics(
                entry=effective_entry,
                stop_loss=raw_sl,
                take_profit=tp_price,
                atr=atr,
                spread_price=spread_price,
                lot=lot,
            )
        )
        metrics.update(fractal_nsi_metrics)

        chart_annotations = self.build_full_chart_annotations(
            direction=Direction.LONG,
            macro_hook=macro_hook,
            nodes_123=(n1, n2, n3),
            secondary_nodes=highs,
            flag_pat=flag_pat,
            level_864=level_864,
            entry_price=effective_entry,
            stop_loss=raw_sl,
            take_profit=tp_price,
            timestamp=active_candles[-1].timestamp,
        )

        return ScalpSignal(
            symbol=symbol,
            timeframe="1Min",
            direction=Direction.LONG,
            entry_price=effective_entry,
            stop_loss=raw_sl,
            take_profit_z=tp_price,
            risk_reward=rr,
            lot_size=lot,
            cycle_polarity=CyclePolarity.POSITIVE,
            hook_type=hook_type_cls,
            open_cycles=open_cycles,
            confirmations=confirmations,
            math_metrics=metrics,
            timestamp=active_candles[-1].timestamp,
            notes=[
                f"1Min Super-Scalp LONG (Terminal Node 3 locked before Flag, H1+ -> H2+ @ 86.40%, scan={scan_n}).",
                f"R:R={rr:.2f} (>3.0), Disp={disp_val:.5f} (>=1.5*ATR), H={hurst_h:.3f}, D={fractal_d:.3f}.",
            ],
            chart_annotations=chart_annotations,
        )

    def analyze_timeframe(
        self,
        symbol: str,
        timeframe: str,
        ltf_candles: list[Candle],
        htf_candles: list[Candle] | None = None,
    ) -> list[ScalpSignal] | None:
        if timeframe.upper() not in ("1MIN", "M1"):
            logger.warning(f"[NDS 1M SUPER-SCALP] Rejected timeframe '{timeframe}'. Only '1Min' is allowed.")
            return None
        if not ltf_candles or len(ltf_candles) < 8:
            logger.warning(f"[NDS 1M SUPER-SCALP] Insufficient 1Min candles for symbol {symbol}.")
            return None

        scan_n = compute_dynamic_scan_count(ltf_candles)
        raw_slice = ltf_candles[-scan_n:]
        active_candles = convert_to_heikin_ashi(raw_slice) if self.cfg.use_heikin_ashi else raw_slice

        atr = compute_atr(active_candles)
        if atr <= 0.0:
            return None

        alternating_nodes, highs, lows, open_cycles = extract_structural_nodes_no_mid_leg_noise(
            active_candles,
            atr=atr,
            pivot_window=self.cfg.swing_pivot_window,
            min_swing_atr_mult=self.cfg.min_swing_atr_mult,
            min_leg_bars=self.cfg.min_leg_bars,
        )
        closes = np.array([c.close for c in active_candles], dtype=float)
        t_idx = np.arange(len(closes), dtype=float)

        nn_mse = self.hybrid_nn.train_step(t_idx, closes)
        nn_proj_next = float(self.hybrid_nn.predict(np.array([float(len(closes))], dtype=float), closes)[0])
        nn_trust_ok = self.hybrid_nn.last_error_norm <= 0.65

        z_turning_points = find_polynomial_exp_turning_points_z(closes)
        z_target_from_poly_exp = z_turning_points[-1][1] if z_turning_points else None

        hurst_h = estimate_hurst_exponent_dfa(closes)
        fractal_d = 2.0 - hurst_h
        fractal_nsi_metrics = compute_fractal_nsi_and_y_dimensions(active_candles, base_timeframe_minutes=1.0)
        htf_count = len(htf_candles) if htf_candles else 0

        common_kwargs = dict(
            symbol=symbol,
            active_candles=active_candles,
            alternating_nodes=alternating_nodes,
            highs=highs,
            lows=lows,
            open_cycles=open_cycles,
            atr=atr,
            hurst_h=hurst_h,
            fractal_d=fractal_d,
            nn_mse=nn_mse,
            nn_proj_next=nn_proj_next,
            nn_trust_ok=nn_trust_ok,
            z_target_from_poly_exp=z_target_from_poly_exp,
            fractal_nsi_metrics=fractal_nsi_metrics,
            scan_n=scan_n,
            htf_context_count=htf_count,
        )

        short_sig = self._evaluate_short_setup(**common_kwargs)
        long_sig = self._evaluate_long_setup(**common_kwargs)

        if short_sig is not None and long_sig is not None:
            return [short_sig if short_sig.risk_reward >= long_sig.risk_reward else long_sig]
        if short_sig is not None:
            return [short_sig]
        if long_sig is not None:
            return [long_sig]
        return None

    async def dispatch_signal(self, signal: ScalpSignal) -> None:
        for sink in self.sinks:
            await sink.send(signal)