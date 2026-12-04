from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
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
class OpenCycleMarker:
    polarity: CyclePolarity
    start_node: Node
    extreme_node: Node
    target_864: float
    is_closed: bool


@dataclass
class NDSConfig:
    # تایم‌فریم انحصاری سوپر-اسکلپ روی ۱ دقیقه قفل است
    scalp_timeframe: str = "1Min"
    trend_timeframe: str = "30Min"
    use_heikin_ashi: bool = True

    # ثابت‌های nds-super-scalping-setup و nds-mathematics
    retracement_864: float = 0.864
    retracement_math_86: float = 0.86
    displacement_atr_mult: float = 1.5
    min_rr_math: float = 3.0
    require_all_five_confirmations: bool = True

    # پارامترهای تشخیص دقیق Flag، تقارن و آستانه 86.4% مطابق شماتیک
    low_volume_ratio_max: float = 0.85
    level_tolerance_pct: float = 0.0035  # 0.35% تلورانس دقیق روی آستانه 86.40%
    max_symmetry_deviation: float = 0.12
    swing_pivot_window: int = 2
    volatility_volume_window_enabled: bool = True

    # پارامترهای مدل ترکیبی چندجمله‌ای (Least Squares) + شبکه عصبی (Backpropagation)
    poly_degree: int = 3
    nn_hidden_dim: int = 8
    nn_learning_rate: float = 0.01

    # مدیریت ریسک و سرمایه DVA-AR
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
    """تبدیل کندل‌های استاندارد به Heikin-Ashi مطابق چارت شماتیک 1Min Heikin-Ashi."""
    if not candles:
        return []
    ha_candles: list[Candle] = []
    prev_ha_open = (candles[0].open + candles[0].close) / 2.0
    prev_ha_close = (candles[0].open + candles[0].high + candles[0].low + candles[0].close) / 4.0

    for idx, c in enumerate(candles):
        ha_close = (c.open + c.high + c.low + c.close) / 4.0
        ha_open = (c.open + c.close) / 2.0 if idx == 0 else (prev_ha_open + prev_ha_close) / 2.0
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
        prev_ha_open = ha_open
        prev_ha_close = ha_close
    return ha_candles


class HybridNeuralNDSModel:
    """
    مدل ترکیبی چندجمله‌ای (Least Squares) + شبکه عصبی با پس‌انتشار خطا (Backpropagation)
    برای تخمین خطای باقیمانده epsilon_t مطابق nds-mathematics.
    """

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

    def save_state(self, file_path: str) -> None:
        import os

        target_path = file_path if file_path.endswith(".npz") else f"{file_path}.npz"
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
        alpha_arr = np.asarray(self.alpha, dtype=float) if self.alpha is not None else np.array([], dtype=float)
        has_alpha = np.array([1 if self.alpha is not None else 0], dtype=np.int64)

        np.savez_compressed(
            target_path,
            poly_degree=np.array([self.poly_degree], dtype=np.int64),
            hidden_dim=np.array([self.hidden_dim], dtype=np.int64),
            learning_rate=np.array([self.learning_rate], dtype=float),
            has_alpha=has_alpha,
            alpha=alpha_arr,
            w1=np.asarray(self.w1, dtype=float),
            b1=np.asarray(self.b1, dtype=float),
            w2=np.asarray(self.w2, dtype=float),
            b2=np.asarray(self.b2, dtype=float),
            last_mse=np.array([self.last_mse], dtype=float),
            last_error_norm=np.array([self.last_error_norm], dtype=float),
            trained_steps=np.array([self.trained_steps], dtype=np.int64),
        )

    def load_state(self, file_path: str) -> bool:
        import os

        target_path = file_path if file_path.endswith(".npz") else f"{file_path}.npz"
        if not os.path.exists(target_path):
            return False

        with np.load(target_path, allow_pickle=False) as data:
            if "poly_degree" in data and len(data["poly_degree"]) > 0:
                self.poly_degree = int(data["poly_degree"][0])
            if "hidden_dim" in data and len(data["hidden_dim"]) > 0:
                self.hidden_dim = int(data["hidden_dim"][0])
            if "learning_rate" in data and len(data["learning_rate"]) > 0:
                self.learning_rate = float(data["learning_rate"][0])

            has_alpha = bool(data["has_alpha"][0]) if "has_alpha" in data and len(data["has_alpha"]) > 0 else True
            if "alpha" in data and has_alpha and data["alpha"].size > 0:
                self.alpha = np.asarray(data["alpha"], dtype=float)
            elif not has_alpha:
                self.alpha = None

            self.w1 = np.asarray(data["w1"], dtype=float)
            self.b1 = np.asarray(data["b1"], dtype=float)
            self.w2 = np.asarray(data["w2"], dtype=float)
            self.b2 = np.asarray(data["b2"], dtype=float)
            self.last_mse = float(data["last_mse"][0]) if "last_mse" in data and len(data["last_mse"]) > 0 else 0.0
            self.last_error_norm = (
                float(data["last_error_norm"][0])
                if "last_error_norm" in data and len(data["last_error_norm"]) > 0
                else 0.0
            )
            self.trained_steps = int(data["trained_steps"][0]) if "trained_steps" in data and len(data["trained_steps"]) > 0 else 0
        return True


def find_polynomial_exp_turning_points_z(prices: np.ndarray) -> list[tuple[int, float, str]]:
    """
    استخراج نقاط بازگشت Z از مدل چندجمله‌ای درجه ۳ یا ۴ + جمله نمایی y(x) = P_n(x) + c * exp(k * x)
    با شرط dy/dx = 0 و آزمون مشتق دوم d^2y/dx^2.
    """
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
    """محاسبه ابعاد Y و Y + K% (K = 1, 2, 3)، شاخص تقارن گره (NSI) و مقیاس فرکتالی."""
    closes = np.array([c.close for c in candles], dtype=float)
    displacements = np.diff(closes) if len(closes) >= 2 else np.array([0.0])
    if len(displacements) >= 2:
        nsi = float(np.mean(np.abs(displacements[1:] - displacements[:-1])))
    else:
        nsi = 0.0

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
    """حفظ پنجره کافی کندل برای دیدن H1 -> H2 -> 1-2-3 -> Flag (حداقل ۱۲۰ کندل)."""
    n_total = len(candles)
    if n_total <= 120:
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
    return max(min(n_total, 120), min(n_total, dyn_count))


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
    """
    محاسبه دقیق سطح 86.4% هوک:
    - در هوک منفی (H1-): از سقف مرجع تا کف موج اصلی، بازگشت 86.4% به سمت بالا سطح مقاومت 86.40% را می‌سازد.
    - در هوک مثبت (H1+): از کف مرجع تا سقف موج اصلی، بازگشت 86.4% به سمت پایین سطح حمایت 86.40% را می‌سازد.
    """
    move = abs(extreme_price - start_price)
    if polarity == CyclePolarity.POSITIVE:
        return extreme_price - ratio * move
    return extreme_price + ratio * move


def estimate_hurst_exponent_dfa(series: np.ndarray) -> float:
    """تخمین نمای هرست H با روش DFA و بعد فرکتالی D = 2 - H."""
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
    """فیلتر کالمن مستقل برای تخمین طول نهفته هندسی لگ L* و خطای تقارن S_t."""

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


def extract_nodes_and_open_cycles(
    candles: list[Candle],
    pivot_window: int = 2,
) -> tuple[list[Node], list[Node], list[OpenCycleMarker]]:
    """
    استخراج گره‌های ساختاری سقف و کف (بدون نویز تک‌کندلی) و سایکل‌های باز بر اساس تراز 86.4%:
    - سایکل منفی (H1-): از یک سقف (Start High) تا یک کف (Extreme Low) و بازگشت 86.4% به بالا.
    - سایکل مثبت (H1+): از یک کف (Start Low) تا یک سقف (Extreme High) و بازگشت 86.4% به پایین.
    """
    highs: list[Node] = []
    lows: list[Node] = []
    n_candles = len(candles)
    w = max(1, min(pivot_window, (n_candles - 1) // 4)) if n_candles >= 5 else 1
    if n_candles < 2 * w + 1:
        return highs, lows, []

    def _is_same_level(p1: float, p2: float) -> bool:
        denom = max(abs(p1), abs(p2), 1e-9)
        return abs(p1 - p2) / denom <= 1e-5

    for i in range(w, n_candles - w):
        c = candles[i]
        left_slice = candles[i - w : i]
        right_slice = candles[i + 1 : i + w + 1]

        is_swing_high = all(c.high > x.high for x in left_slice) and all(c.high >= x.high for x in right_slice)
        is_swing_low = all(c.low < x.low for x in left_slice) and all(c.low <= x.low for x in right_slice)

        if is_swing_high:
            if not highs:
                highs.append(Node(1, c.high, c.timestamp, "HIGH", float(i), float(c.high)))
            elif _is_same_level(c.high, highs[-1].price):
                if c.high > highs[-1].price:
                    highs[-1] = Node(highs[-1].index, c.high, c.timestamp, "HIGH", float(i), float(c.high))
            else:
                highs.append(Node(len(highs) + 1, c.high, c.timestamp, "HIGH", float(i), float(c.high)))

        if is_swing_low:
            if not lows:
                lows.append(Node(1, c.low, c.timestamp, "LOW", float(i), float(c.low)))
            elif _is_same_level(c.low, lows[-1].price):
                if c.low < lows[-1].price:
                    lows[-1] = Node(lows[-1].index, c.low, c.timestamp, "LOW", float(i), float(c.low))
            else:
                lows.append(Node(len(lows) + 1, c.low, c.timestamp, "LOW", float(i), float(c.low)))

    open_cycles: list[OpenCycleMarker] = []

    # سایکل‌های منفی (H1-): از یک سقف به کف بعدی -> تراز 86.4% مقاومت بالاتر از کف است
    for h_node in highs[-4:]:
        subsequent_lows = [l for l in lows if l.x_coord > h_node.x_coord and l.price < h_node.price]
        if subsequent_lows:
            lowest_node = min(subsequent_lows, key=lambda n: n.price)
            t864 = project_864_retracement(h_node.price, lowest_node.price, CyclePolarity.NEGATIVE, 0.864)
            is_closed = any(h2.x_coord > lowest_node.x_coord and h2.price >= t864 for h2 in highs)
            open_cycles.append(OpenCycleMarker(CyclePolarity.NEGATIVE, h_node, lowest_node, t864, is_closed))

    # سایکل‌های مثبت (H1+): از یک کف به سقف بعدی -> تراز 86.4% حمایت پایین‌تر از سقف است
    for l_node in lows[-4:]:
        subsequent_highs = [h for h in highs if h.x_coord > l_node.x_coord and h.price > l_node.price]
        if subsequent_highs:
            highest_node = max(subsequent_highs, key=lambda n: n.price)
            t864 = project_864_retracement(l_node.price, highest_node.price, CyclePolarity.POSITIVE, 0.864)
            is_closed = any(l2.x_coord > highest_node.x_coord and l2.price <= t864 for l2 in lows)
            open_cycles.append(OpenCycleMarker(CyclePolarity.POSITIVE, l_node, highest_node, t864, is_closed))

    return highs, lows, open_cycles


def detect_flag_and_entry_e(
    candles: list[Candle],
    node3: Node,
    direction: Direction,
    cfg: NDSConfig,
    atr: float = 0.0,
) -> tuple[bool, float, float, float, bool]:
    """
    تشخیص الگوی Flag (F) در راس گره ۳ (با افت حجم و فشردگی/استراحت کندل‌ها) و شکست نقطه ورود `e`:
    - در SHORT: Flag در سقف گره ۳ تشکیل می‌شود (حد ضرر بالای بیشترین سقف پرچم) و نقطه ورود `e` با
      بسته شدن/شکست نزولی زیر کمر/کف پرچم تایید می‌شود.
    - در LONG: Flag در کف گره ۳ تشکیل می‌شود (حد ضرر زیر کمترین کف پرچم) و نقطه ورود `e` با
      بسته شدن/شکست صعودی بالای کمر/سقف پرچم تایید می‌شود.
    """
    if len(candles) < 5:
        return False, 0.0, 0.0, 0.0, False

    last_c = candles[-1]
    node3_idx = int(round(node3.x_coord))
    start_scan = max(1, min(node3_idx, len(candles) - 5))
    flag_zone = candles[start_scan:-1]
    if not flag_zone:
        flag_zone = candles[-4:-1]

    avg_vol = float(np.mean([c.volume for c in candles[-25:]]))
    flag_high = max(c.high for c in flag_zone)
    flag_low = min(c.low for c in flag_zone)
    flag_waist = (flag_high + flag_low) / 2.0

    # بررسی افت حجم (Low Volume Spike / Exhaustion) در ناحیه Flag
    min_zone_vol = min(c.volume for c in flag_zone)
    low_vol_ok = True if avg_vol <= 0 else (min_zone_vol <= avg_vol * cfg.low_volume_ratio_max)

    # پرچم باید نزدیک گره ۳ باشد (نه خیلی دور از سقف/کف ۳)
    zone_span = flag_high - flag_low
    compact_flag = (atr <= 0.0) or (zone_span <= 2.2 * atr)

    if direction == Direction.SHORT:
        near_n3 = abs(flag_high - node3.price) <= max(atr * 1.2, abs(node3.price) * cfg.level_tolerance_pct)
        flag_ok = bool(near_n3 and low_vol_ok and compact_flag)
        # شکست نزولی از پرچم (نقطه ورود e)
        e_triggered = bool(
            (last_c.close < flag_waist or last_c.close < flag_low)
            and (last_c.close <= last_c.open or last_c.low < flag_low)
        )
        return flag_ok, flag_high, flag_waist, last_c.close, e_triggered

    near_n3 = abs(flag_low - node3.price) <= max(atr * 1.2, abs(node3.price) * cfg.level_tolerance_pct)
    flag_ok = bool(near_n3 and low_vol_ok and compact_flag)
    # شکست صعودی از پرچم (نقطه ورود e)
    e_triggered = bool(
        (last_c.close > flag_waist or last_c.close > flag_high)
        and (last_c.close >= last_c.open or last_c.high > flag_high)
    )
    return flag_ok, flag_low, flag_waist, last_c.close, e_triggered


def validate_123_sequencing_and_displacement(
    highs: list[Node],
    lows: list[Node],
    direction: Direction,
    atr: float,
    displacement_atr_mult: float,
    y_dims: dict[str, float],
) -> tuple[bool, bool, float]:
    """
    اعتبارسنجی توالی گره‌های 1-2-3 در ابعاد Y و Y+K% و جابه‌جایی موج >= 1.5 * ATR.
    - در SHORT: سقف‌های صعودی 1 -> 2 -> 3 به سمت آستانه 86.4% و کف‌های متناظر صعودی 1 -> 2.
    - در LONG: کف‌های نزولی 1 -> 2 -> 3 به سمت آستانه 86.4% و سقف‌های متناظر نزولی 1 -> 2.
    """
    if len(highs) < 3 or len(lows) < 3:
        return False, False, 0.0

    dims_valid = (
        y_dims.get("y_dim_base", 0.0) > 0.0
        and y_dims.get("y_plus_3pct", 0.0) > y_dims.get("y_plus_2pct", 0.0) > y_dims.get("y_plus_1pct", 0.0)
    )

    if direction == Direction.SHORT:
        n1, n2, n3 = highs[-3], highs[-2], highs[-1]
        seq_123_ok = (n3.price > n2.price > n1.price) and (n1.x_coord < n2.x_coord < n3.x_coord) and dims_valid
        # کل جابه‌جایی موج ۱-۲-۳ از کف پایه تا راس گره ۳
        base_low = min(l.price for l in lows[-3:])
        disp = abs(n3.price - base_low)
        disp_ok = (atr > 0.0) and (disp >= displacement_atr_mult * atr)
        return seq_123_ok, bool(seq_123_ok and disp_ok), disp

    n1, n2, n3 = lows[-3], lows[-2], lows[-1]
    seq_123_ok = (n3.price < n2.price < n1.price) and (n1.x_coord < n2.x_coord < n3.x_coord) and dims_valid
    base_high = max(h.price for h in highs[-3:])
    disp = abs(base_high - n3.price)
    disp_ok = (atr > 0.0) and (disp >= displacement_atr_mult * atr)
    return seq_123_ok, bool(seq_123_ok and disp_ok), disp


def validate_3node_symmetry(
    primary_nodes: list[Node],
    secondary_nodes: list[Node],
    kalman_sym_dev: float,
    max_sym_dev: float,
    retracement_86: float,
) -> tuple[bool, float]:
    """
    بررسی دوگانه تقارن مطابق شماتیک (Symmetry: 1- Legs, 2- Nodes):
    - 1- Legs Symmetry: تناسب طول لگ‌های حرکتی (L1 ~ L2 یا نسبت 86%).
    - 2- Nodes Symmetry: هم‌ترازی و تقارن باکس‌های فاصله گره‌ها (Nodes Symmetry) + فیلتر کالمن S_t.
    """
    if len(primary_nodes) < 3 or len(secondary_nodes) < 2:
        return False, 0.0

    # 1) Legs Symmetry: طول لگ‌های متوالی بین سقف‌ها و کف‌ها
    leg_a = abs(primary_nodes[-2].price - secondary_nodes[-2].price)
    leg_b = abs(primary_nodes[-1].price - secondary_nodes[-1].price)
    step_12 = abs(primary_nodes[-2].price - primary_nodes[-3].price)
    step_23 = abs(primary_nodes[-1].price - primary_nodes[-2].price)

    if leg_a <= 1e-9 or step_12 <= 1e-9:
        return False, 0.0

    ratio_legs = leg_b / leg_a
    ratio_steps = step_23 / step_12

    legs_sym_ok = (
        abs(ratio_legs - 1.0) <= max_sym_dev * 1.5
        or abs(ratio_legs - retracement_86) <= 0.14
        or abs(1.0 / max(ratio_legs, 1e-9) - retracement_86) <= 0.14
    )

    # 2) Nodes Symmetry: تقارن گام‌های بین نودهای ۱->۲ و ۲->۳ (باکس‌های آبی/طلایی روی شماتیک)
    nodes_sym_ok = (
        abs(ratio_steps - 1.0) <= max_sym_dev * 1.5
        or abs(ratio_steps - retracement_86) <= 0.16
    )

    kalman_ok = kalman_sym_dev <= max_sym_dev * 1.5
    return bool((legs_sym_ok or nodes_sym_ok) and kalman_ok), ratio_legs


def find_matching_hhrr_hook_and_864(
    highs: list[Node],
    lows: list[Node],
    node3: Node,
    direction: Direction,
    open_cycles: list[OpenCycleMarker],
    tolerance_pct: float,
) -> tuple[bool, bool, float, HookType | None, OpenCycleMarker | None]:
    """
    تطابق دقیق شماتیک H1 -> H2 -> 86.40%:
    - در SHORT: وجود سایکل منفی H1- (سقف به کف) که تراز بازگشتی 86.40% آن دقیقاً روی راس گره ۳ (H2-) قرار می‌گیرد.
    - در LONG: وجود سایکل مثبت H1+ (کف به سقف) که تراز بازگشتی 86.40% آن دقیقاً روی کف گره ۳ (H2+) قرار می‌گیرد.
    """
    target_polarity = CyclePolarity.NEGATIVE if direction == Direction.SHORT else CyclePolarity.POSITIVE
    candidate_cycles = [
        oc
        for oc in open_cycles
        if oc.polarity == target_polarity and oc.extreme_node.x_coord < node3.x_coord
    ]

    best_cycle: OpenCycleMarker | None = None
    best_err = float("inf")

    for oc in candidate_cycles:
        err = abs(node3.price - oc.target_864) / max(abs(oc.target_864), 1e-9)
        if err < best_err:
            best_err = err
            best_cycle = oc

    if best_cycle is None:
        return False, False, 0.0, None, None

    near_864 = best_err <= tolerance_pct

    # بررسی ساختار Hook-Hook-Rally (هوک اول H1 به هوک دوم H2 روی گره ۳)
    if direction == Direction.SHORT:
        has_h1_to_h2 = (
            best_cycle.start_node.x_coord < best_cycle.extreme_node.x_coord < node3.x_coord
            and len(highs) >= 3
            and highs[-1].price > highs[-2].price > highs[-3].price
        )
    else:
        has_h1_to_h2 = (
            best_cycle.start_node.x_coord < best_cycle.extreme_node.x_coord < node3.x_coord
            and len(lows) >= 3
            and lows[-1].price < lows[-2].price < lows[-3].price
        )

    hook_type = HookType.TYPE_A if (has_h1_to_h2 and near_864) else HookType.TYPE_B
    return near_864, has_h1_to_h2, best_cycle.target_864, hook_type, best_cycle


class SignalSink(Protocol):
    async def send(self, signal: ScalpSignal) -> None: ...


class ConsoleSignalSink:
    async def send(self, signal: ScalpSignal) -> None:
        print(
            f"[NDS 1M SUPER-SCALP (e)] {signal.symbol} -> {signal.direction.value} | "
            f"Entry(e)={signal.entry_price:.5f}, SL={signal.stop_loss:.5f}, TP(Z)={signal.take_profit_z:.5f}, "
            f"R:R={signal.risk_reward:.2f}, Lot={signal.lot_size:.2f}"
        )


class NDSSuperScalpBot:
    def __init__(self, cfg: NDSConfig, sinks: list[SignalSink]) -> None:
        cfg.scalp_timeframe = "1Min"
        self.cfg = cfg
        self.send_telegram_signal = SEND_TELEGRAM_SIGNALS
        self.sinks = sinks
        # فیلتر کالمن مجزا برای هر جهت تا وضعیت SHORT و LONG با هم تداخل نداشته باشند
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

    def _evaluate_short_setup(
        self,
        symbol: str,
        timeframe: str,
        active_candles: list[Candle],
        highs: list[Node],
        lows: list[Node],
        open_cycles: list[OpenCycleMarker],
        current_price: float,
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
        if len(highs) < 3 or len(lows) < 2:
            return None

        n1, n2, n3 = highs[-3], highs[-2], highs[-1]
        if not (n3.price > n2.price > n1.price):
            return None

        # گره ۳ باید نزدیک انتهای چارت باشد تا ورود به موقع روی Flag انجام شود
        if (len(active_candles) - 1) - int(round(n3.x_coord)) > 8:
            return None

        leg2 = abs(n3.price - n2.price)

        # 1. Flag (F) در قله گره ۳ و نقطه ورود `e` پس از شکست نزولی پرچم
        flag_ok, flag_high_sl, flag_waist, entry_e, e_triggered = detect_flag_and_entry_e(
            active_candles, n3, Direction.SHORT, self.cfg, atr=atr
        )

        # 2. Sequencing of 123 Nodes + Displacement >= 1.5 * ATR
        seq_123_ok, micro_math_ok, disp_val = validate_123_sequencing_and_displacement(
            highs, lows, Direction.SHORT, atr, self.cfg.displacement_atr_mult, fractal_nsi_metrics
        )

        # 3. 86.4% Hook Level و 5. Hook-Hook-Rally (H1- -> H2- -> 86.40%)
        near_864, hhrr_ok, level_864, hook_type_cls, matched_cycle = find_matching_hhrr_hook_and_864(
            highs, lows, n3, Direction.SHORT, open_cycles, self.cfg.level_tolerance_pct
        )

        # 4. Symmetry (1- Legs, 2- Nodes) + فیلتر کالمن S_t
        kalman_l, kalman_k, sym_dev, conf_delta = self.kalman_short.update(leg2, atr, hurst_h)
        sym_ok, ratio_legs = validate_3node_symmetry(
            highs, lows, sym_dev, self.cfg.max_symmetry_deviation, self.cfg.retracement_math_86
        )

        nn_aligned = (nn_proj_next <= entry_e) and nn_trust_ok

        confirmations = {
            "flag_f": flag_ok,
            "entry_e_break": e_triggered,
            "sequencing_123": seq_123_ok,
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

        # حد سود (TP / Point Z): کف موج مرجع H1- یا بازگشت ۸۶٪ از صعود اخیر
        cycle_extreme_low = matched_cycle.extreme_node.price if matched_cycle else lows[-1].price
        retracement_86_drop = project_864_retracement(
            cycle_extreme_low, n3.price, CyclePolarity.POSITIVE, self.cfg.retracement_math_86
        )
        tp_candidates = [
            lvl
            for lvl in (
                retracement_86_drop,
                cycle_extreme_low,
                z_target_from_poly_exp if z_target_from_poly_exp is not None else 0.0,
            )
            if 0.0 < lvl < entry_e
        ]
        if not tp_candidates:
            return None
        tp_price = float(tp_candidates[0])

        # حد ضرر (Stop Loss): دقیقاً بالای راس Flag / گره ۳ مطابق شماتیک
        stop_loss = flag_high_sl if (flag_ok and flag_high_sl > entry_e) else n3.price
        spread_price = _get_broker_spread_price(symbol)
        eff_spread = max(float(spread_price), 0.0)
        effective_sl = stop_loss + eff_spread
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
            "flag_waist": flag_waist,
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

        chart_annotations = {
            "h1_hook": (
                {
                    "start_ts": matched_cycle.start_node.timestamp.isoformat(),
                    "start_price": float(matched_cycle.start_node.price),
                    "extreme_ts": matched_cycle.extreme_node.timestamp.isoformat(),
                    "extreme_price": float(matched_cycle.extreme_node.price),
                    "label": "H1-",
                }
                if matched_cycle
                else {}
            ),
            "node_1": {"timestamp": n1.timestamp.isoformat(), "price": float(n1.price), "label": "1"},
            "node_2": {"timestamp": n2.timestamp.isoformat(), "price": float(n2.price), "label": "2"},
            "node_3": {"timestamp": n3.timestamp.isoformat(), "price": float(n3.price), "label": "3 (H2-)"},
            "entry_e": {"timestamp": active_candles[-1].timestamp.isoformat(), "price": float(entry_e), "label": "e (SHORT)"},
            "stop_loss": {"timestamp": active_candles[-1].timestamp.isoformat(), "price": float(effective_sl), "label": "Stop Loss"},
            "tp1": {"timestamp": active_candles[-1].timestamp.isoformat(), "price": float(tp_price), "label": "TP"},
            "flag": {
                "timestamp": active_candles[-1].timestamp.isoformat(),
                "price": float(flag_high_sl),
                "waist": float(flag_waist),
                "detected": True,
                "label": "Flag",
            },
            "hook_864": {
                "timestamp": active_candles[-1].timestamp.isoformat(),
                "price": float(level_864),
                "detected": True,
                "label": "86.40%",
            },
        }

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
                f"1Min Super-Scalp SHORT (H1- -> H2- @ 86.40%, 1-2-3 Flag breakdown, scan={scan_n}).",
                f"R:R={rr:.2f} (>3.0), Disp={disp_val:.5f} (>=1.5*ATR), H={hurst_h:.3f}, D={fractal_d:.3f}.",
            ],
            chart_annotations=chart_annotations,
        )

    def _evaluate_long_setup(
        self,
        symbol: str,
        timeframe: str,
        active_candles: list[Candle],
        highs: list[Node],
        lows: list[Node],
        open_cycles: list[OpenCycleMarker],
        current_price: float,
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
        if len(lows) < 3 or len(highs) < 2:
            return None

        n1, n2, n3 = lows[-3], lows[-2], lows[-1]
        if not (n3.price < n2.price < n1.price):
            return None

        if (len(active_candles) - 1) - int(round(n3.x_coord)) > 8:
            return None

        leg2 = abs(n2.price - n3.price)

        # 1. Flag (F) در کف گره ۳ و نقطه ورود `e` پس از شکست صعودی پرچم
        flag_ok, flag_low_sl, flag_waist, entry_e, e_triggered = detect_flag_and_entry_e(
            active_candles, n3, Direction.LONG, self.cfg, atr=atr
        )

        # 2. Sequencing of 123 Nodes + Displacement >= 1.5 * ATR
        seq_123_ok, micro_math_ok, disp_val = validate_123_sequencing_and_displacement(
            highs, lows, Direction.LONG, atr, self.cfg.displacement_atr_mult, fractal_nsi_metrics
        )

        # 3. 86.4% Hook Level و 5. Hook-Hook-Rally (H1+ -> H2+ -> 86.40%)
        near_864, hhrr_ok, level_864, hook_type_cls, matched_cycle = find_matching_hhrr_hook_and_864(
            highs, lows, n3, Direction.LONG, open_cycles, self.cfg.level_tolerance_pct
        )

        # 4. Symmetry (1- Legs, 2- Nodes) + فیلتر کالمن S_t
        kalman_l, kalman_k, sym_dev, conf_delta = self.kalman_long.update(leg2, atr, hurst_h)
        sym_ok, ratio_legs = validate_3node_symmetry(
            lows, highs, sym_dev, self.cfg.max_symmetry_deviation, self.cfg.retracement_math_86
        )

        nn_aligned = (nn_proj_next >= entry_e) and nn_trust_ok

        confirmations = {
            "flag_f": flag_ok,
            "entry_e_break": e_triggered,
            "sequencing_123": seq_123_ok,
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

        # حد سود (TP / Point Z): سقف موج مرجع H1+ یا بازگشت ۸۶٪ از ریزش اخیر
        cycle_extreme_high = matched_cycle.extreme_node.price if matched_cycle else highs[-1].price
        retracement_86_rally = project_864_retracement(
            cycle_extreme_high, n3.price, CyclePolarity.NEGATIVE, self.cfg.retracement_math_86
        )
        tp_candidates = [
            lvl
            for lvl in (
                retracement_86_rally,
                cycle_extreme_high,
                z_target_from_poly_exp if z_target_from_poly_exp is not None else 0.0,
            )
            if lvl > entry_e
        ]
        if not tp_candidates:
            return None
        tp_price = float(tp_candidates[0])

        # حد ضرر (Stop Loss): دقیقاً زیر راس Flag / گره ۳ مطابق شماتیک
        stop_loss = flag_low_sl if (flag_ok and flag_low_sl < entry_e) else n3.price
        spread_price = _get_broker_spread_price(symbol)
        effective_entry = entry_e + max(float(spread_price), 0.0)
        if stop_loss >= effective_entry or tp_price <= effective_entry:
            return None

        risk = effective_entry - stop_loss
        reward = tp_price - effective_entry
        rr = (reward / risk) if risk > 0 else 0.0
        if rr <= self.cfg.min_rr_math:
            return None

        lot = self.calc_dva_position_size(
            entry=effective_entry,
            stop_loss=stop_loss,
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
            "flag_waist": flag_waist,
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
                stop_loss=stop_loss,
                take_profit=tp_price,
                atr=atr,
                spread_price=spread_price,
                lot=lot,
            )
        )
        metrics.update(fractal_nsi_metrics)

        chart_annotations = {
            "h1_hook": (
                {
                    "start_ts": matched_cycle.start_node.timestamp.isoformat(),
                    "start_price": float(matched_cycle.start_node.price),
                    "extreme_ts": matched_cycle.extreme_node.timestamp.isoformat(),
                    "extreme_price": float(matched_cycle.extreme_node.price),
                    "label": "H1+",
                }
                if matched_cycle
                else {}
            ),
            "node_1": {"timestamp": n1.timestamp.isoformat(), "price": float(n1.price), "label": "1"},
            "node_2": {"timestamp": n2.timestamp.isoformat(), "price": float(n2.price), "label": "2"},
            "node_3": {"timestamp": n3.timestamp.isoformat(), "price": float(n3.price), "label": "3 (H2+)"},
            "entry_e": {"timestamp": active_candles[-1].timestamp.isoformat(), "price": float(entry_e), "label": "e (LONG)"},
            "stop_loss": {"timestamp": active_candles[-1].timestamp.isoformat(), "price": float(stop_loss), "label": "Stop Loss"},
            "tp1": {"timestamp": active_candles[-1].timestamp.isoformat(), "price": float(tp_price), "label": "TP"},
            "flag": {
                "timestamp": active_candles[-1].timestamp.isoformat(),
                "price": float(flag_low_sl),
                "waist": float(flag_waist),
                "detected": True,
                "label": "Flag",
            },
            "hook_864": {
                "timestamp": active_candles[-1].timestamp.isoformat(),
                "price": float(level_864),
                "detected": True,
                "label": "86.40%",
            },
        }

        return ScalpSignal(
            symbol=symbol,
            timeframe="1Min",
            direction=Direction.LONG,
            entry_price=effective_entry,
            stop_loss=stop_loss,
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
                f"1Min Super-Scalp LONG (H1+ -> H2+ @ 86.40%, 1-2-3 Flag breakout, scan={scan_n}).",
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

        highs, lows, open_cycles = extract_nodes_and_open_cycles(
            active_candles, pivot_window=self.cfg.swing_pivot_window
        )
        closes = np.array([c.close for c in active_candles], dtype=float)
        t_idx = np.arange(len(closes), dtype=float)

        nn_mse = self.hybrid_nn.train_step(t_idx, closes)
        nn_proj_next = float(self.hybrid_nn.predict(np.array([float(len(closes))], dtype=float), closes)[0])
        nn_trust_ok = self.hybrid_nn.last_error_norm <= 0.5

        z_turning_points = find_polynomial_exp_turning_points_z(closes)
        z_target_from_poly_exp = z_turning_points[-1][1] if z_turning_points else None

        hurst_h = estimate_hurst_exponent_dfa(closes)
        fractal_d = 2.0 - hurst_h
        fractal_nsi_metrics = compute_fractal_nsi_and_y_dimensions(active_candles, base_timeframe_minutes=1.0)

        current_price = active_candles[-1].close
        htf_count = len(htf_candles) if htf_candles else 0

        common_kwargs = dict(
            symbol=symbol,
            timeframe="1Min",
            active_candles=active_candles,
            highs=highs,
            lows=lows,
            open_cycles=open_cycles,
            current_price=current_price,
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