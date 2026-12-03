from __future__ import annotations

import decouple
import logging
import math
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Protocol,Any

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
    scalp_timeframe: str = "1Min"
    trend_timeframe: str = "30Min"
    retracement_864: float = 0.864
    displacement_atr_mult: float = 1.5
    min_rr_math: float = 3.0
    min_rr_strategy: float = 10.0
    enforce_rr_1_to_10: bool = False
    require_all_five_confirmations: bool = False

    low_volume_ratio_max: float = 0.6
    level_tolerance_pct: float = 0.02
    max_symmetry_deviation: float = 0.075
    volatility_volume_window_enabled: bool = True # بازه تحلیل بدون سقف و کف ثابتِ تعداد کندل؛ وابسته به نوسان و حجم بازار

    # پارامترهای مدل ترکیبی چندجمله‌ای (Least Squares) + شبکه عصبی (Backpropagation)
    poly_degree: int = 3
    nn_hidden_dim: int = 8
    nn_learning_rate: float = 0.01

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


class HybridNeuralNDSModel:
    """
    مدل ترکیبی چندجمله‌ای (Least Squares) + شبکه عصبی با پس‌انتشار خطا (Backpropagation):
    T_hat(t; theta) = alpha_0 + alpha_1*t + ... + alpha_n*t^n + NN(t; theta)
    e_i = y_i - T_hat_i(t; theta)
    L(theta) = (1/m) * sum(e_i^2)
    theta <- theta - eta * (dL / dtheta)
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
        """برازش کمترین مربعات روی نقاط داده‌شده: alpha_hat = (X^T X)^(-1) X^T y."""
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

    def fit_linear_segment_slope(self, t_seg: np.ndarray, y_seg: np.ndarray) -> tuple[float, float]:
        """
        تابع شیب خط / چندجمله‌ای درجه ۱ برای بخش‌های روند/پولبک:
        f(t) = a0 + a1 * t -> بازگشت (intercept a0, slope a1).
        """
        if len(t_seg) < 2:
            val = float(y_seg[0]) if len(y_seg) else 0.0
            return val, 0.0
        span = max(float(t_seg[-1] - t_seg[0]), 1e-9)
        t_norm = (np.asarray(t_seg, dtype=float) - float(t_seg[0])) / span
        slope, intercept = np.polyfit(t_norm, np.asarray(y_seg, dtype=float), 1)
        return float(intercept), float(slope)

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
        """ذخیره خودکار ضرایب چندجمله‌ای و وزن‌های شبکه عصبی در فرمت باینری .npz."""
        import os

        target_path = file_path if file_path.endswith(".npz") else f"{file_path}.npz"
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)

        alpha_arr = (
            np.asarray(self.alpha, dtype=float)
            if self.alpha is not None
            else np.array([], dtype=float)
        )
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
        """لود خودکار وضعیت ذخیره‌شده مدل از فایل .npz در صورت وجود."""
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
            self.trained_steps = (
                int(data["trained_steps"][0])
                if "trained_steps" in data and len(data["trained_steps"]) > 0
                else 0
            )
        return True


def find_polynomial_exp_turning_points_z(prices: np.ndarray) -> list[tuple[int, float, str]]:
    """
    حفظ‌شده از نسخه قبلی:
    استخراج نقاط بازگشت Z از مدل چندجمله‌ای + جمله نمایی y(x) = P_n(x) + c * exp(k * x)
    با dy/dx = 0 و آزمون مشتق دوم d^2y/dx^2.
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


def evaluate_piecewise_trend_pullback_continuity(
    candles: list[Candle],
    nodes: list[Node],
    model: HybridNeuralNDSModel,
) -> tuple[bool, float, list[float]]:
    """
    برازش توابع روند T_i(t) و پولبک P_i(t) بین نودهای متوالی با روش کمترین مربعات،
    بررسی قید پیوستگی (پایان هر بخش با شروع بخش بعدی هم‌خوان باشد) و استخراج شیب‌ها.
    """
    if len(nodes) < 3 or len(candles) < 4:
        return False, 0.0, []

    closes = np.array([c.close for c in candles], dtype=float)
    slopes: list[float] = []
    segment_end_vals: list[float] = []
    segment_start_vals: list[float] = []

    # نگاشت تقریبی ایندکس هر نود در آرایه کندل‌ها
    node_indices: list[int] = []
    for nd in nodes:
        best_i = min(
            range(len(candles)),
            key=lambda idx: abs((candles[idx].timestamp - nd.timestamp).total_seconds()),
        )
        node_indices.append(best_i)

    for k in range(len(node_indices) - 1):
        i_start = min(node_indices[k], node_indices[k + 1])
        i_end = max(node_indices[k], node_indices[k + 1])
        if i_end - i_start < 1:
            continue
        t_seg = np.arange(i_start, i_end + 1, dtype=float)
        y_seg = closes[i_start : i_end + 1]
        intercept, slope = model.fit_linear_segment_slope(t_seg, y_seg)
        slopes.append(slope)
        segment_start_vals.append(float(intercept))
        segment_end_vals.append(float(intercept + slope))

    if len(segment_end_vals) < 2:
        return False, 0.0, slopes

    continuity_gaps = [
        abs(segment_end_vals[j] - segment_start_vals[j + 1])
        for j in range(len(segment_end_vals) - 1)
    ]
    mean_gap = float(np.mean(continuity_gaps))
    is_continuous = mean_gap <= max(float(np.std(closes)) * 0.5, 1e-6)
    return is_continuous, mean_gap, slopes


def compute_recursive_fractal_and_p_model(
    candles: list[Candle],
    base_timeframe_minutes: float = 1.0,
) -> dict[str, float]:
    """
    - مقیاس‌گذاری فرکتالی با ضریب 3: tau_i = tau/3, tau_ij = tau/3^2, tau_ijk = tau/3^3
    - تقسیم بازگشتی روند به 3 بخش (T/3 + T/3 + T/3) و دو هوک H1, H2 با 86% بازگشت و 14% باقیمانده:
      H_i = 0.14 * H_{i,initial} + H_{i,initial}
      P(t) = H_1 + H_2 + T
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

    # شاخص تقارن نود (NSI) روی جابه‌جایی‌های متوالی
    displacements = np.diff(closes) if len(closes) >= 2 else np.array([0.0])
    if len(displacements) >= 2:
        nsi = float(np.mean(np.abs(displacements[1:] - displacements[:-1])))
    else:
        nsi = 0.0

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
        "nodal_symmetry_index_nsi": nsi,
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


def extract_nodes_and_open_cycles(candles: list[Candle]) -> tuple[list[Node], list[Node], list[OpenCycleMarker]]:
    """
    استخراج نودهای سقف و کف از اکسترمم کندل‌ها (با ادغام دابل‌تاپ/دابل‌باتم هم‌سطح به‌عنوان یک گره)
    و استخراج سایکل‌های باز بر اساس اولویت تکمیل توالی 1-2-3 و تراز مرجع تقریبی 86.4%.
    """
    highs: list[Node] = []
    lows: list[Node] = []
    n_candles = len(candles)
    if n_candles == 0:
        return highs, lows, []

    def _is_same_level(p1: float, p2: float) -> bool:
        denom = max(abs(p1), abs(p2), 1e-9)
        return abs(p1 - p2) / denom <= 1e-5

    for i in range(1, n_candles - 1):
        c = candles[i]
        prev_c = candles[i - 1]
        next_c = candles[i + 1]

        # سقف اکسترمم: بدون توجه به بدنه کندل و با ادغام سقف‌های دوتایی هم‌سطح در یک گره
        if c.high > prev_c.high and c.high >= next_c.high:
            if not highs:
                highs.append(
                    Node(
                        index=1,
                        price=c.high,
                        timestamp=c.timestamp,
                        kind="HIGH",
                        x_coord=float(i),
                        y_coord=float(c.high),
                    )
                )
            elif _is_same_level(c.high, highs[-1].price):
                # سقف دوتایی هم‌سطح: یک گره واحد با حفظ بالاترین اکسترمم
                if c.high > highs[-1].price:
                    highs[-1] = Node(
                        index=highs[-1].index,
                        price=c.high,
                        timestamp=c.timestamp,
                        kind="HIGH",
                        x_coord=float(i),
                        y_coord=float(c.high),
                    )
            else:
                highs.append(
                    Node(
                        index=len(highs) + 1,
                        price=c.high,
                        timestamp=c.timestamp,
                        kind="HIGH",
                        x_coord=float(i),
                        y_coord=float(c.high),
                    )
                )

        # کف اکسترمم: بدون توجه به بدنه کندل و با ادغام کف‌های دوتایی هم‌سطح در یک گره
        if c.low < prev_c.low and c.low <= next_c.low:
            if not lows:
                lows.append(
                    Node(
                        index=1,
                        price=c.low,
                        timestamp=c.timestamp,
                        kind="LOW",
                        x_coord=float(i),
                        y_coord=float(c.low),
                    )
                )
            elif _is_same_level(c.low, lows[-1].price):
                # کف دوتایی هم‌سطح: یک گره واحد با حفظ پایین‌ترین اکسترمم
                if c.low < lows[-1].price:
                    lows[-1] = Node(
                        index=lows[-1].index,
                        price=c.low,
                        timestamp=c.timestamp,
                        kind="LOW",
                        x_coord=float(i),
                        y_coord=float(c.low),
                    )
            else:
                lows.append(
                    Node(
                        index=len(lows) + 1,
                        price=c.low,
                        timestamp=c.timestamp,
                        kind="LOW",
                        x_coord=float(i),
                        y_coord=float(c.low),
                    )
                )

    has_123_high_completed = (
        len(highs) >= 3
        and highs[-1].price > highs[-2].price > highs[-3].price
    )
    has_123_low_completed = (
        len(lows) >= 3
        and lows[-1].price < lows[-2].price < lows[-3].price
    )

    open_cycles: list[OpenCycleMarker] = []

    # ثبت سایکل‌ها و هوک‌های باز از زنجیره کف‌ها و سقف‌ها (اولویت با سکانس 1-2-3 و تقارن؛ 86.4% مرجع تقریبی)
    if lows:
        start_idx = max(0, len(lows) - 3)
        for idx in range(start_idx, len(lows) - 1):
            n_start = lows[idx]
            n_next = lows[idx + 1]
            if n_next.x_coord > n_start.x_coord:
                t864 = project_864_retracement(n_start.price, n_next.price, CyclePolarity.POSITIVE)
                is_closed = has_123_low_completed if n_next.price < n_start.price else has_123_high_completed
                open_cycles.append(
                    OpenCycleMarker(
                        polarity=CyclePolarity.POSITIVE,
                        start_node=n_start,
                        extreme_node=n_next,
                        target_864=t864,
                        is_closed=is_closed,
                    )
                )

    if highs:
        start_idx = max(0, len(highs) - 3)
        for idx in range(start_idx, len(highs) - 1):
            n_start = highs[idx]
            n_next = highs[idx + 1]
            if n_next.x_coord > n_start.x_coord:
                t864 = project_864_retracement(n_start.price, n_next.price, CyclePolarity.NEGATIVE)
                is_closed = has_123_high_completed if n_next.price > n_start.price else has_123_low_completed
                open_cycles.append(
                    OpenCycleMarker(
                        polarity=CyclePolarity.NEGATIVE,
                        start_node=n_start,
                        extreme_node=n_next,
                        target_864=t864,
                        is_closed=is_closed,
                    )
                )

    return highs, lows, open_cycles


def extract_htf_trend_context(
    htf_candles: list[Candle] | None,
) -> tuple[list[Node], list[Node], list[OpenCycleMarker], Direction | None]:
    """استخراج گره‌ها، سایکل‌های باز و جهت روند تایم‌فریم بالاتر (مانند 30Min) به‌صورت مستقل از تایم ورود."""
    if not htf_candles or len(htf_candles) < 2:
        return [], [], [], None

    htf_highs, htf_lows, htf_open_cycles = extract_nodes_and_open_cycles(htf_candles)
    htf_bias: Direction | None = (
        Direction.LONG if htf_candles[-1].close >= htf_candles[-2].close else Direction.SHORT
    )
    return htf_highs, htf_lows, htf_open_cycles, htf_bias

def detect_flag_and_waist(
    candles: list[Candle],
    node3: Node,
    direction: Direction,
    cfg: NDSConfig,
    atr: float = 0.0,
) -> tuple[bool, float, float]:
    """
    تشخیص Flag (F) و کمر پرچم با رعایت قیدهای nds-trading-strategy:
    - حجم پایین (Low Volume Spike)
    - عبور واقعی از نود 3 (نه برابری هم‌سطح بدون اسپایک)
    """
    if len(candles) < 3:
        return False, 0.0, 0.0

    avg_vol = float(np.mean([c.volume for c in candles]))
    min_spike = max(atr * 0.1, abs(node3.price) * 1e-5)

    for c in reversed(candles[-3:]):
        low_vol = avg_vol > 0 and c.volume <= avg_vol * cfg.low_volume_ratio_max
        if direction == Direction.LONG and (node3.price - c.low) >= min_spike and low_vol:
            return True, c.low, (c.high + c.low) / 2.0
        if direction == Direction.SHORT and (c.high - node3.price) >= min_spike and low_vol:
            return True, c.high, (c.high + c.low) / 2.0
    return False, 0.0, 0.0

def compute_nds_symmetry_projections(
    highs: list[Node],
    lows: list[Node],
    direction: Direction,
) -> dict[str, float]:
    """
    محاسبه فرمول‌های تقارن NDS مطابق مهارت‌های nds-trading-strategy و nds-mathematics:
    1. Reverse Symmetry: CD = AB (وقتی لگ اصلاحی قبلی موجود نیست)
    2. Expanding Corrective Symmetry: B2 = (B1 * A2) / A1
    3. Node Spacing Symmetry: مقایسه فاصله قیمتی و زمانی (1-2) با (2-3)
    """
    result: dict[str, float] = {
        "reverse_sym_target": 0.0,
        "expanding_b2_target": 0.0,
        "node_spacing_ratio": 1.0,
    }
    if len(highs) < 2 or len(lows) < 2:
        return result

    if direction == Direction.LONG:
        # موج تکانشی نزولی AB و اصلاح/گسترش: A1, B1, A2 -> B2 = (B1 * A2) / A1
        a1 = abs(highs[-2].price - lows[-2].price)
        b1 = abs(highs[-1].price - lows[-2].price)
        a2 = abs(highs[-1].price - lows[-1].price)
        if a1 > 1e-9:
            b2 = (b1 * a2) / a1
            result["expanding_b2_target"] = lows[-1].price + b2
        # Reverse Symmetry: CD = AB از آخرین کف (نود 3)
        ab_len = max(a1, a2)
        result["reverse_sym_target"] = lows[-1].price + ab_len
        if len(lows) >= 3:
            d12 = abs(lows[-2].price - lows[-3].price)
            d23 = abs(lows[-1].price - lows[-2].price)
            if d12 > 1e-9:
                result["node_spacing_ratio"] = d23 / d12
    else:
        a1 = abs(highs[-2].price - lows[-2].price)
        b1 = abs(highs[-2].price - lows[-1].price)
        a2 = abs(highs[-1].price - lows[-1].price)
        if a1 > 1e-9:
            b2 = (b1 * a2) / a1
            result["expanding_b2_target"] = highs[-1].price - b2
        ab_len = max(a1, a2)
        result["reverse_sym_target"] = highs[-1].price - ab_len
        if len(highs) >= 3:
            d12 = abs(highs[-2].price - highs[-3].price)
            d23 = abs(highs[-1].price - highs[-2].price)
            if d12 > 1e-9:
                result["node_spacing_ratio"] = d23 / d12

    return result


def classify_nds_hook_and_123flag_transition(
    highs: list[Node],
    lows: list[Node],
    direction: Direction,
    level_864: float,
    entry_price: float,
    tolerance_pct: float,
) -> tuple[HookType, bool]:
    """
    تشخیص دقیق هوک Type-A در مقابل Type-B و الگوی 123Flag-to-123Flag طبق nds-2024 و nds-123flag-entry-setup:
    - Type-A: تکمیل 3 نود متوالی و بسته شدن/واکنش نزدیک سطح 86.4% لگ T به 3
    - Type-B: توقف ساختار در نود 1 و 2 بدون تکمیل نود 3 یا دور از 86.4%
    - 123Flag-to-123Flag: وجود توالی مخالفِ متناظر قبل از شکل‌گیری 123Flag فعلی
    """
    near_864 = abs(entry_price - level_864) / max(abs(level_864), 1e-9) <= max(tolerance_pct, 0.03)
    if direction == Direction.LONG:
        has_3_lows = len(lows) >= 3 and lows[-1].price < lows[-2].price < lows[-3].price
        prior_bull_123 = len(highs) >= 3 and highs[-1].price > highs[-2].price > highs[-3].price
        hook_type = HookType.TYPE_A if (has_3_lows and near_864) else HookType.TYPE_B
        is_123_to_123 = bool(has_3_lows and prior_bull_123)
        return hook_type, is_123_to_123

    has_3_highs = len(highs) >= 3 and highs[-1].price > highs[-2].price > highs[-3].price
    prior_bear_123 = len(lows) >= 3 and lows[-1].price < lows[-2].price < lows[-3].price
    hook_type = HookType.TYPE_A if (has_3_highs and near_864) else HookType.TYPE_B
    is_123_to_123 = bool(has_3_highs and prior_bear_123)
    return hook_type, is_123_to_123


def validate_micro_123_alternating_and_displacement(
    highs: list[Node],
    lows: list[Node],
    direction: Direction,
    atr: float,
    displacement_atr_mult: float,
) -> tuple[bool, float]:
    """
    اعتبارسنجی ساختار متناوب 1-2-3 و شرط جابه‌جایی >= 1.5 * ATR مطابق nds-mathematics:
    - برای SHORT: HH3 > HH2 > HH1 و HL2 > HL1 (یا شکست کف میانی در ساختار نزولی LL3 < LL2 < LL1 و LH2 < LH1 < N3)
    - جابه‌جایی موج باید >= displacement_atr_mult * ATR باشد تا نویز کم‌انرژی فیلتر شود.
    """
    if len(highs) < 3 or len(lows) < 2:
        return False, 0.0

    if direction == Direction.LONG:
        # توالی کف‌های نزولی LL3 < LL2 < LL1 و سقف‌های نزولی LH2 < LH1 قبل از بازگشت
        ll_seq = lows[-1].price < lows[-2].price < lows[-3].price
        lh_seq = highs[-1].price < highs[-2].price
        disp = abs(highs[-2].price - lows[-1].price)
        disp_ok = (atr <= 0.0) or (disp >= displacement_atr_mult * atr)
        return bool(ll_seq and lh_seq and disp_ok), disp

    # برای SHORT: توالی سقف‌های صعودی HH3 > HH2 > HH1 و کف‌های صعودی HL2 > HL1 پیش از شکست
    hh_seq = highs[-1].price > highs[-2].price > highs[-3].price
    hl_seq = lows[-1].price > lows[-2].price
    disp = abs(highs[-1].price - lows[-2].price)
    disp_ok = (atr <= 0.0) or (disp >= displacement_atr_mult * atr)
    return bool(hh_seq and hl_seq and disp_ok), disp

class SignalSink(Protocol):
    async def send(self, signal: ScalpSignal) -> None: ...


class ConsoleSignalSink:
    async def send(self, signal: ScalpSignal) -> None:
        print(
            f"[NDS 1M SCALP + NN] {signal.symbol} -> {signal.direction.value} | "
            f"Entry={signal.entry_price:.5f}, SL={signal.stop_loss:.5f}, TP={signal.take_profit_z:.5f}, "
            f"R:R={signal.risk_reward:.2f}, Lot={signal.lot_size:.2f}"
        )


class NDSSuperScalpBot:
    def __init__(self, cfg: NDSConfig, sinks: list[SignalSink]) -> None:
        self.cfg = cfg
        self.send_telegram_signal = SEND_TELEGRAM_SIGNALS
        self.sinks = sinks
        self.kalman = KalmanLegEstimator()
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
        """همگام‌سازی تنظیمات ربات و انجین DVA-AR با آخرین وضعیت پروفایل/حساب."""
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
        cur_dd = (
            self.dva_engine.cfg.current_drawdown_pct
            if current_drawdown_pct is None
            else current_drawdown_pct
        )
        max_dd = (
            self.dva_engine.cfg.max_drawdown_pct
            if max_drawdown_pct is None
            else max_drawdown_pct
        )
        # اگر Circuit Breaker فعال است، واقعاً اجازه ورود ندهد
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

    def _min_required_rr(self) -> float:
        return self.cfg.min_rr_strategy if self.cfg.enforce_rr_1_to_10 else self.cfg.min_rr_math

    @staticmethod
    def detect_n1_n6_s1_s6_trend(candles: list[Candle]) -> tuple[Direction | None, dict[str, float | str]]:
        """
        تشخیص روند بر اساس توالی گره‌های N1..N6 و S1..S6:
        f(Z) = N1 -> S1 -> N2 -> S2 -> N3 -> S3 و سایکل دوم N4 -> S4 -> N5 -> S5 -> N6 -> S6.
        """
        info: dict[str, float | str] = {"sequence_stage": "NONE", "expected_next": "NONE"}
        if not candles or len(candles) < 6:
            logger.info("[NDS 1M SCALP + NN] Not enough candles for N/S trend detection.")
            return None, info

        highs, lows, _ = extract_nodes_and_open_cycles(candles)
        n_nodes = highs[-6:]
        s_nodes = lows[-6:]
        if len(n_nodes) < 2 or len(s_nodes) < 2:
            logger.info("[NDS 1M SCALP + NN] Not enough N/S nodes for trend detection.")
            return None, info

        n_prices = [nd.price for nd in n_nodes]
        s_prices = [nd.price for nd in s_nodes]
        last_is_n = n_nodes[-1].x_coord >= s_nodes[-1].x_coord

        n_idx = len(n_nodes)
        s_idx = len(s_nodes)
        info["sequence_stage"] = f"N{n_idx}/S{s_idx}"
        info["expected_next"] = f"S{n_idx}" if last_is_n else f"N{min(s_idx + 1, 6)}"

        higher_n = all(n_prices[i] > n_prices[i - 1] for i in range(1, len(n_prices)))
        higher_s = all(s_prices[i] > s_prices[i - 1] for i in range(1, len(s_prices)))
        if higher_n and higher_s:
            logger.info("[NDS 1M SCALP + NN] Detected LONG trend.")
            return Direction.LONG, info

        lower_n = all(n_prices[i] < n_prices[i - 1] for i in range(1, len(n_prices)))
        lower_s = all(s_prices[i] < s_prices[i - 1] for i in range(1, len(s_prices)))
        if lower_n and lower_s:
            logger.info("[NDS 1M SCALP + NN] Detected SHORT trend.")
            return Direction.SHORT, info

        logger.info("[NDS 1M SCALP + NN] No clear trend detected based on N/S nodes.")
        return None, info

    @staticmethod
    def detect_hhrr_trend_from_p_model(
        candles: list[Candle],
        highs: list[Node],
        lows: list[Node],
        fractal_p_metrics: dict[str, float],
    ) -> tuple[Direction | None, float]:
        """
        تشخیص جهت روند/رالی بعدی از سناریوی دو هوک پشت سر هم (HHRR) و فرمول ترکیبی P(t) = H1 + H2 + T:
        - H_i = 0.14 * H_{i,initial} + H_{i,initial}
        - T = T/3 + T/3 + T/3
        """
        p_total = float(fractal_p_metrics.get("P_combined_model", 0.0))
        if p_total <= 0.0 or len(candles) < 2:
            return None, p_total

        # بررسی وجود حداقل دو هوک/نود متوالی در کف‌ها یا سقف‌ها برای سناریوی دو هوک پشت سر هم
        has_two_low_hooks = len(lows) >= 2 and lows[-1].x_coord > lows[-2].x_coord
        has_two_high_hooks = len(highs) >= 2 and highs[-1].x_coord > highs[-2].x_coord

        net_move = float(candles[-1].close - candles[0].close)
        if has_two_low_hooks and net_move >= 0.0:
            return Direction.LONG, p_total
        if has_two_high_hooks and net_move < 0.0:
            return Direction.SHORT, p_total
        return None, p_total

    @staticmethod
    def _has_l1_l2_l3_symmetry(
        nodes: list[Node],
        max_sym_dev: float,
        retracement_864: float,
    ) -> bool:
        """بررسی تقارن لگ‌ها/گره‌ها (L1, L2, L3) و هم‌خوانی تقریبی با 86.4% طبق nds-mathematics."""
        if len(nodes) < 4:
            return False
        l1 = abs(nodes[-3].price - nodes[-4].price)
        l2 = abs(nodes[-2].price - nodes[-3].price)
        l3 = abs(nodes[-1].price - nodes[-2].price)
        if l1 <= 1e-9 or l2 <= 1e-9:
            return False

        dev_12 = abs(l2 - l1) / max(l1, 1e-9)
        dev_31 = abs(l3 - l1) / max(l1, 1e-9)
        ratio_32 = l3 / max(l2, 1e-9)
        near_864 = abs(ratio_32 - retracement_864) <= 0.15
        return bool((dev_12 <= max_sym_dev and dev_31 <= max_sym_dev * 1.5) or near_864)

    def _evaluate_long_setup(
        self,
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
        nn_mse: float,
        nn_proj_next: float,
        nn_trust_ok: bool,
        is_continuous: bool,
        continuity_gap: float,
        segment_slopes: list[float],
        fractal_p_metrics: dict[str, float],
        htf_bias: Direction | None,
        seq_trend: Direction | None,
        seq_info: dict[str, float | str],
        hhrr_p_direction: Direction | None,
        p_model_value: float,
        scan_n: int,
        htf_highs: list[Node],
        htf_lows: list[Node],
        htf_open_cycles: list[OpenCycleMarker],
        z_target_from_poly_exp: float | None = None
    ) -> ScalpSignal | None:
        # ستاپ LONG: تارگت بالای نود 1 و 2 باز یا کمر فلگ + ترکیب با مدل ترکیبی عصبی
        if len(lows) >= 3 and (
            htf_bias == Direction.LONG
            or seq_trend == Direction.LONG
            or hhrr_p_direction == Direction.LONG
        ):
            n1, n2, n3 = lows[-3], lows[-2], lows[-1]
            if n3.price < n2.price < n1.price:
                leg1 = abs(n1.price - n2.price)
                leg2 = abs(n2.price - n3.price)
                kalman_l, kalman_k, sym_dev = self.kalman.update(leg2, atr, hurst_h)
                sym_l123_ok = NDSSuperScalpBot._has_l1_l2_l3_symmetry(
                    lows, self.cfg.max_symmetry_deviation, self.cfg.retracement_864
                )
                sym_ok = bool(sym_dev <= self.cfg.max_symmetry_deviation or sym_l123_ok)

                flag_ok, flag_ext, flag_waist = detect_flag_and_waist(
                    active_candles, n3, Direction.LONG, self.cfg, atr=atr
                )
                micro_valid, disp_val = validate_micro_123_alternating_and_displacement(
                    highs, lows, Direction.LONG, atr, self.cfg.displacement_atr_mult
                )
                sym_proj = compute_nds_symmetry_projections(highs, lows, Direction.LONG)
                cycle_top = highs[-1].price if highs else active_candles[0].high
                level_864 = project_864_retracement(cycle_top, n3.price, CyclePolarity.NEGATIVE)
                near_864_approx = abs(entry_price - level_864) / max(level_864, 1e-9) <= self.cfg.level_tolerance_pct
                hook_type_cls, is_123_to_123 = classify_nds_hook_and_123flag_transition(
                    highs, lows, Direction.LONG, level_864, entry_price, self.cfg.level_tolerance_pct
                )

                nn_aligned_long = (nn_proj_next >= entry_price) and nn_trust_ok

                confirmations = {
                    "flag_f": flag_ok,
                    "sequencing_123": True,
                    "symmetry": sym_ok,
                    "hook_864": near_864_approx or bool(active_open_cycles),
                    "hhrr_hook_context": len(lows) >= 2,
                    "hhrr_p_trend": hhrr_p_direction == Direction.LONG,
                    "n1_n6_s1_s6_seq": seq_trend == Direction.LONG,
                    "hybrid_nn_alignment": nn_aligned_long,
                    "piecewise_continuity": is_continuous,
                    "micro_123_displacement": micro_valid,
                    "flag123_to_flag123": is_123_to_123
                }
                core_count = sum(
                    1
                    for k in ("flag_f", "sequencing_123", "symmetry", "hook_864", "hhrr_hook_context")
                    if confirmations[k]
                )
                checklist_ok = (
                    (core_count == 5 and nn_aligned_long)
                    if self.cfg.require_all_five_confirmations
                    else (core_count >= 3)
                )
                # and nn_aligned_long # with AI

                above_n1_n2 = max(n1.price, n2.price)
                long_tp_candidates: list[float] = []
                if flag_ok and flag_waist > entry_price:
                    long_tp_candidates.append(flag_waist)
                if above_n1_n2 > entry_price:
                    long_tp_candidates.append(above_n1_n2)
                if sym_proj["reverse_sym_target"] > entry_price:
                    long_tp_candidates.append(sym_proj["reverse_sym_target"])
                if sym_proj["expanding_b2_target"] > entry_price:
                    long_tp_candidates.append(sym_proj["expanding_b2_target"])
                if z_target_from_poly_exp is not None and z_target_from_poly_exp > entry_price:
                    long_tp_candidates.append(z_target_from_poly_exp)
                if nn_proj_next > entry_price:
                    long_tp_candidates.append(nn_proj_next)

                if not long_tp_candidates:
                    return None

                tp_price = (
                    float(flag_waist)
                    if (flag_ok and flag_waist > entry_price)
                    else float(np.mean(long_tp_candidates))
                )
                stop_loss = flag_ext if (flag_ok and flag_ext < entry_price) else n3.price
                spread_price = _get_broker_spread_price(symbol)
                effective_entry = entry_price + max(float(spread_price), 0.0)
                if stop_loss >= effective_entry or tp_price <= effective_entry:
                    return None

                risk = effective_entry - stop_loss
                reward = tp_price - effective_entry
                rr = (reward / risk) if risk > 0 else 0.0
                lot = self.calc_dva_position_size(
                    entry=effective_entry,
                    stop_loss=stop_loss,
                    take_profit=tp_price,
                    atr=atr,
                    spread_price=spread_price,
                )

                if checklist_ok and lot > 0.0 and risk > 0 and reward > 0 and tp_price > effective_entry:
                    metrics = {
                        "atr": atr,
                        "hurst_h": hurst_h,
                        "fractal_d": fractal_d,
                        "level_864": level_864,
                        "kalman_leg_est": kalman_l,
                        "kalman_gain": kalman_k,
                        "symmetry_deviation_st": sym_dev,
                        "hybrid_nn_mse": nn_mse,
                        "hybrid_nn_proj_next": nn_proj_next,
                        "hybrid_nn_error_norm": self.hybrid_nn.last_error_norm,
                        "continuity_gap": continuity_gap,
                        "segment_slopes_count": float(len(segment_slopes)),
                        "ns_sequence_n_count": float(len(highs[-6:])),  # گره های N پیدا شده در 6 کندل اخیر
                        "ns_sequence_s_count": float(len(lows[-6:])),   # گره های S پیدا شده در 6 کندل اخیر
                        "hhrr_p_model_value": p_model_value,
                        "hhrr_p_aligned": 1.0 if (hhrr_p_direction == Direction.LONG) else 0.0,
                        "n1_n6_s1_s6_aligned": 1.0 if (seq_trend == Direction.LONG) else 0.0,
                        "htf_high_nodes_count": float(len(htf_highs)),
                        "htf_low_nodes_count": float(len(htf_lows)),
                        "htf_open_cycles_count": float(len(htf_open_cycles)),
                        "dva_current_drawdown_pct": float(self.cfg.current_drawdown_pct),
                        "dva_max_drawdown_pct": float(self.cfg.max_drawdown_pct),
                        "dva_loss_to_recover": float(self.cfg.loss_to_recover),
                        "dva_recovery_horizon": float(self.cfg.recovery_horizon_trades),
                        "dva_circuit_breaker_active": 1.0 if (
                            self.cfg.max_drawdown_pct > 0 and self.cfg.current_drawdown_pct >= self.cfg.max_drawdown_pct
                        ) else 0.0,
                        "dva_lot_size": float(lot),
                        "displacement_magnitude": disp_val,
                        "reverse_sym_target": sym_proj["reverse_sym_target"],
                        "expanding_b2_target": sym_proj["expanding_b2_target"],
                        "node_spacing_ratio": sym_proj["node_spacing_ratio"],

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
                    metrics.update(fractal_p_metrics)

                    sym_x0 = float(n3.x_coord)
                    sym_x1 = float(
                        min(
                            float(max(len(active_candles) - 1, 0)),
                            float(n3.x_coord) + max(abs(float(n3.x_coord) - float(n2.x_coord)), 1.0),
                        )
                    )
                    chart_annotations = {
                        "node_1": {"timestamp": n1.timestamp.isoformat(), "price": float(n1.price), "label": "Node 1"},
                        "node_2": {"timestamp": n2.timestamp.isoformat(), "price": float(n2.price), "label": "Node 2"},
                        "node_3": {"timestamp": n3.timestamp.isoformat(), "price": float(n3.price), "label": "Node 3"},
                        "tp1": {
                            "timestamp": active_candles[-1].timestamp.isoformat(),
                            "price": float(above_n1_n2 if above_n1_n2 > entry_price else tp_price),
                            "label": "TP1",
                        },
                        "htf_30m_nodes": [
                            {"timestamp": nd.timestamp.isoformat(), "price": float(nd.price), "label": f"30m L{i+1}"}
                            for i, nd in enumerate(htf_lows[-3:])
                        ],
                        "flag": {
                            "timestamp": active_candles[-1].timestamp.isoformat(),
                            "price": float(flag_ext if flag_ok else n3.price),
                            "waist": float(flag_waist) if flag_ok else None,
                            "detected": bool(flag_ok),
                            "label": "Flag (F)" if flag_ok else "Node 3 / Zone",
                        },
                        "hook_864": {
                            "timestamp": active_candles[-1].timestamp.isoformat(),
                            "price": float(level_864),
                            "detected": bool(active_open_cycles),
                            "label": "Hook 86.4% (H)",
                        },
                        "symmetry_box": {
                            "x_start": sym_x0,
                            "x_end": sym_x1,
                            "y_low": float(min(n3.price, n3.price + kalman_l)),
                            "y_high": float(max(n3.price, n3.price + kalman_l)),
                            "leg1": float(leg1),
                            "leg2": float(leg2),
                            "kalman_leg_est": float(kalman_l),
                            "symmetry_deviation_st": float(sym_dev),
                            "label": "Symmetry Box (From N3)",
                        },
                    }
                    return ScalpSignal(
                        symbol=symbol,
                        timeframe=timeframe,
                        direction=Direction.LONG,
                        entry_price=entry_price,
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
                            f"Dynamic scan={scan_n}; LONG target above open 1-2 / flag waist refined by Hybrid LS+NN.",
                            f"HHRR + P(t) scenario: dir={hhrr_p_direction.value if hhrr_p_direction else 'NONE'}, P={p_model_value:.5f}.",
                            f"30Min HTF bias={htf_bias.value if htf_bias else 'N/A'} | N1-N6/S1-S6 stage={seq_info.get('sequence_stage', 'NONE')}, next={seq_info.get('expected_next', 'NONE')}.",
                            f"HTF nodes: highs={len(htf_highs)}, lows={len(htf_lows)}, open_cycles={len(htf_open_cycles)}.",
                            f"DVA-AR: lot={lot:.2f}, dd={self.cfg.current_drawdown_pct:.2%}/{self.cfg.max_drawdown_pct:.2%}, recover={self.cfg.loss_to_recover:.2f}.",
                        ],
                        chart_annotations=chart_annotations,
                    )

        return None

    def _evaluate_short_setup(
        self,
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
        nn_mse: float,
        nn_proj_next: float,
        nn_trust_ok: bool,
        z_target_from_poly_exp: float | None,
        is_continuous: bool,
        continuity_gap: float,
        segment_slopes: list[float],
        fractal_p_metrics: dict[str, float],
        htf_bias: Direction | None,
        seq_trend: Direction | None,
        seq_info: dict[str, float | str],
        hhrr_p_direction: Direction | None,
        p_model_value: float,
        scan_n: int,
        htf_highs: list[Node],
        htf_lows: list[Node],
        htf_open_cycles: list[OpenCycleMarker],
    ) -> ScalpSignal | None:
        # ستاپ SHORT: بستن سایکل مثبت باز + ترکیب نقطه بازگشت Z (چندجمله‌ای+نمایی) و 86.4% و مدل ترکیبی عصبی
        short_dir_ok = (
            htf_bias == Direction.SHORT
            or seq_trend == Direction.SHORT
            or hhrr_p_direction == Direction.SHORT
        )
        if len(highs) >= 3 and short_dir_ok:
            n1, n2, n3 = highs[-3], highs[-2], highs[-1]
            if n3.price > n2.price > n1.price:
                leg1 = abs(n2.price - n1.price)
                leg2 = abs(n3.price - n2.price)
                kalman_l, kalman_k, sym_dev = self.kalman.update(leg2, atr, hurst_h)
                sym_l123_ok = NDSSuperScalpBot._has_l1_l2_l3_symmetry(
                    highs, self.cfg.max_symmetry_deviation, self.cfg.retracement_864
                )
                sym_ok = bool(sym_dev <= self.cfg.max_symmetry_deviation or sym_l123_ok)

                flag_ok, flag_ext, flag_waist = detect_flag_and_waist(
                    active_candles, n3, Direction.SHORT, self.cfg, atr=atr
                )
                micro_valid, disp_val = validate_micro_123_alternating_and_displacement(
                    highs, lows, Direction.SHORT, atr, self.cfg.displacement_atr_mult
                )
                sym_proj = compute_nds_symmetry_projections(highs, lows, Direction.SHORT)
                cycle_base = lows[-1].price if lows else active_candles[0].low
                level_864 = project_864_retracement(cycle_base, n3.price, CyclePolarity.POSITIVE)
                # سطح 86.4% در NDS یک تراز تقریبی/مرجع است؛ عدم انطباق دقیق آن به تنهایی سیگنال را رد نمی‌کند.
                near_864_approx = abs(entry_price - level_864) / max(level_864, 1e-9) <= self.cfg.level_tolerance_pct
                hook_type_cls, is_123_to_123 = classify_nds_hook_and_123flag_transition(
                    highs, lows, Direction.SHORT, level_864, entry_price, self.cfg.level_tolerance_pct
                )

                nn_aligned_short = (nn_proj_next <= entry_price) and nn_trust_ok

                confirmations = {
                    "flag_f": flag_ok,
                    "sequencing_123": True,
                    "symmetry": sym_ok,
                    "hook_864": near_864_approx or bool(active_open_cycles),
                    "hhrr_hook_context": len(highs) >= 2,
                    "hybrid_nn_alignment": nn_aligned_short,
                    "hhrr_p_trend": hhrr_p_direction == Direction.SHORT,
                    "n1_n6_s1_s6_seq": seq_trend == Direction.SHORT,
                    "piecewise_continuity": is_continuous,
                    "micro_123_displacement": micro_valid,
                    "flag123_to_flag123": is_123_to_123,
                }
                core_count = sum(
                    1
                    for k in ("flag_f", "sequencing_123", "symmetry", "hook_864", "hhrr_hook_context")
                    if confirmations[k]
                )
                checklist_ok = (
                    (core_count == 5 and nn_aligned_short)
                    if self.cfg.require_all_five_confirmations
                    else (core_count >= 3)
                )

                # در اسکلپ، تارگت‌ها برای خروج سریع و منطقی تنظیم می‌شوند (بدون تحمیل R:R بالای دی‌ترد)
                short_tp_candidates: list[float] = []
                if flag_ok and flag_waist < entry_price:
                    short_tp_candidates.append(flag_waist)
                if level_864 < entry_price:
                    short_tp_candidates.append(level_864)
                if z_target_from_poly_exp is not None and z_target_from_poly_exp < entry_price:
                    short_tp_candidates.append(z_target_from_poly_exp)
                if 0.0 < sym_proj["reverse_sym_target"] < entry_price:
                    short_tp_candidates.append(sym_proj["reverse_sym_target"])
                if 0.0 < sym_proj["expanding_b2_target"] < entry_price:
                    short_tp_candidates.append(sym_proj["expanding_b2_target"])
                if nn_proj_next < entry_price:
                    short_tp_candidates.append(nn_proj_next)

                if not short_tp_candidates:
                    return None

                tp_price = (
                    float(flag_waist)
                    if (flag_ok and flag_waist < entry_price)
                    else float(np.mean(short_tp_candidates))
                )
                stop_loss = flag_ext if (flag_ok and flag_ext > entry_price) else n3.price
                spread_price = _get_broker_spread_price(symbol)
                eff_spread = max(float(spread_price), 0.0)
                effective_sl = stop_loss + eff_spread
                if effective_sl <= entry_price or tp_price >= entry_price:
                    return None

                risk = effective_sl - entry_price
                reward = entry_price - tp_price
                rr = (reward / risk) if risk > 0 else 0.0
                lot = self.calc_dva_position_size(
                    entry=entry_price,
                    stop_loss=effective_sl,
                    take_profit=tp_price,
                    atr=atr,
                    spread_price=eff_spread,
                )

                if checklist_ok and risk > 0 and reward > 0 and entry_price > tp_price:
                    metrics = {
                        "atr": atr,
                        "hurst_h": hurst_h,
                        "fractal_d": fractal_d,
                        "level_864": level_864,
                        "z_poly_exp_target": float(z_target_from_poly_exp if z_target_from_poly_exp is not None else level_864),
                        "kalman_leg_est": kalman_l,
                        "kalman_gain": kalman_k,
                        "symmetry_deviation_st": sym_dev,
                        "hybrid_nn_mse": nn_mse,
                        "hybrid_nn_proj_next": nn_proj_next,
                        "hybrid_nn_error_norm": self.hybrid_nn.last_error_norm,
                        "continuity_gap": continuity_gap,
                        "segment_slopes_count": float(len(segment_slopes)),
                        "ns_sequence_n_count": float(len(highs[-6:])),
                        "ns_sequence_s_count": float(len(lows[-6:])),
                        "hhrr_p_model_value": p_model_value,
                        "hhrr_p_aligned": 1.0 if (hhrr_p_direction == Direction.SHORT) else 0.0,
                        "n1_n6_s1_s6_aligned": 1.0 if (seq_trend == Direction.SHORT) else 0.0,
                        "htf_high_nodes_count": float(len(htf_highs)),
                        "htf_low_nodes_count": float(len(htf_lows)),
                        "htf_open_cycles_count": float(len(htf_open_cycles)),
                        "displacement_magnitude": disp_val,
                        "reverse_sym_target": sym_proj["reverse_sym_target"],
                        "expanding_b2_target": sym_proj["expanding_b2_target"],
                        "node_spacing_ratio": sym_proj["node_spacing_ratio"],
                        "dva_current_drawdown_pct": float(self.cfg.current_drawdown_pct),
                        "dva_max_drawdown_pct": float(self.cfg.max_drawdown_pct),
                        "dva_loss_to_recover": float(self.cfg.loss_to_recover),
                        "dva_recovery_horizon": float(self.cfg.recovery_horizon_trades),
                        "dva_circuit_breaker_active": 1.0 if (
                            self.cfg.max_drawdown_pct > 0 and self.cfg.current_drawdown_pct >= self.cfg.max_drawdown_pct
                        ) else 0.0,
                        "dva_lot_size": float(lot),
                    }
                    metrics.update(
                        self._build_dva_metrics(
                            entry=entry_price,
                            stop_loss=effective_sl,
                            take_profit=tp_price,
                            atr=atr,
                            spread_price=eff_spread,
                            lot=lot,
                        )
                    )
                    metrics.update(fractal_p_metrics)
                    chart_annotations = {
                        "node_1": {"timestamp": n1.timestamp.isoformat(), "price": float(n1.price), "label": "Node 1"},
                        "node_2": {"timestamp": n2.timestamp.isoformat(), "price": float(n2.price), "label": "Node 2"},
                        "node_3": {"timestamp": n3.timestamp.isoformat(), "price": float(n3.price), "label": "Node 3"},
                        "tp1": {
                            "timestamp": active_candles[-1].timestamp.isoformat(),
                            "price": float(level_864 if level_864 < entry_price else tp_price),
                            "label": "TP1",
                        },
                        "htf_30m_nodes": [
                            {"timestamp": nd.timestamp.isoformat(), "price": float(nd.price), "label": f"30m H{i+1}"}
                            for i, nd in enumerate(htf_highs[-3:])
                        ],
                        "flag": {
                            "timestamp": active_candles[-1].timestamp.isoformat(),
                            "price": float(flag_ext if flag_ok else n3.price),
                            "waist": float(flag_waist) if flag_ok else None,
                            "detected": bool(flag_ok),
                            "label": "Flag (F)" if flag_ok else "Node 3 / Zone",
                        },
                        "hook_864": {
                            "timestamp": active_candles[-1].timestamp.isoformat(),
                            "price": float(level_864),
                            "detected": bool(active_open_cycles),
                            "label": "Hook 86.4% (H)",
                        },
                        "symmetry_box": {
                            "x_start": float(n3.x_coord),
                            "x_end": float(min(len(active_candles) - 1, n3.x_coord + max(abs(n3.x_coord - n2.x_coord), 1.0))),
                            "y_low": float(min(n3.price - kalman_l, n3.price)),
                            "y_high": float(max(n3.price - kalman_l, n3.price)),
                            "leg1": float(leg1),
                            "leg2": float(leg2),
                            "kalman_leg_est": float(kalman_l),
                            "symmetry_deviation_st": float(sym_dev),
                            "label": "Symmetry Box (From N3)",
                        },
                    }
                    return ScalpSignal(
                        symbol=symbol,
                        timeframe=timeframe,
                        direction=Direction.SHORT,
                        entry_price=entry_price,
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
                            f"Dynamic scan={scan_n}; SHORT toward 86.4% + Z (poly+exp) + Hybrid LS+NN.",
                            f"HHRR + P(t) scenario: dir={hhrr_p_direction.value if hhrr_p_direction else 'NONE'}, P={p_model_value:.5f}.",
                            f"30Min HTF bias={htf_bias.value if htf_bias else 'N/A'} | N1-N6/S1-S6 stage={seq_info.get('sequence_stage', 'NONE')}, next={seq_info.get('expected_next', 'NONE')}.",
                            f"HTF nodes: highs={len(htf_highs)}, lows={len(htf_lows)}, open_cycles={len(htf_open_cycles)}.",
                            f"DVA-AR: lot={lot:.2f}, dd={self.cfg.current_drawdown_pct:.2%}/{self.cfg.max_drawdown_pct:.2%}, recover={self.cfg.loss_to_recover:.2f}.",
                        ],
                        chart_annotations=chart_annotations,
                    )
        return None
    
    def analyze_timeframe(
        self,
        symbol: str,
        timeframe: str,
        ltf_candles: list[Candle],
        htf_candles: list[Candle] | None = None,
    ) -> list[ScalpSignal] | None:
        if timeframe.upper() not in ("1MIN", "M1", self.cfg.scalp_timeframe.upper()):
            logger.warning(f"[NDS 1M SCALP + NN] Unsupported timeframe '{timeframe}' for symbol {symbol}.")
            return None
        if not ltf_candles:
            logger.warning(f"[NDS 1M SCALP + NN] No LTF candles provided for symbol {symbol}.")
            return None

        scan_n = compute_dynamic_scan_count(ltf_candles, self.cfg)
        active_candles = ltf_candles[-scan_n:]
        atr = compute_atr(active_candles)
        # UNSPECIFIED_IN_SKILLS: استفاده از ATR در مهارت‌ها صرفاً برای فیلتر نویز/کالمن آمده و در تشخیص سایکل/نود محدودیت ثابت ایجاد نمی‌کند.
        # if atr <= 0:
        #     logger.warning(f"[NDS 1M SCALP + NN] ATR is zero or negative for symbol {symbol}.")
        #     return None

        highs, lows, open_cycles = extract_nodes_and_open_cycles(active_candles)
        closes = np.array([c.close for c in active_candles], dtype=float)
        t_idx = np.arange(len(closes), dtype=float)

        nn_mse = self.hybrid_nn.train_step(t_idx, closes)
        nn_proj_next = float(self.hybrid_nn.predict(np.array([float(len(closes))], dtype=float), closes)[0])
        nn_trust_ok = self.hybrid_nn.last_error_norm <= 0.5

        z_turning_points = find_polynomial_exp_turning_points_z(closes)
        z_target_from_poly_exp = z_turning_points[-1][1] if z_turning_points else None

        hurst_h = estimate_hurst_exponent_dfa(closes)
        fractal_d = 2.0 - hurst_h

        all_nodes_sorted = sorted(highs + lows, key=lambda nd: nd.x_coord)
        is_continuous, continuity_gap, segment_slopes = evaluate_piecewise_trend_pullback_continuity(
            active_candles, all_nodes_sorted, self.hybrid_nn
        )
        fractal_p_metrics = compute_recursive_fractal_and_p_model(active_candles, base_timeframe_minutes=1.0)
        
        htf_bias: Direction | None = None
        seq_trend: Direction | None = None
        seq_info: dict[str, float | str] = {"sequence_stage": "NONE", "expected_next": "NONE"}
        htf_highs, htf_lows, htf_open_cycles, htf_bias = extract_htf_trend_context(htf_candles)
        seq_trend, seq_info = self.detect_n1_n6_s1_s6_trend(htf_candles or [])
        if seq_trend is not None:
            htf_bias = seq_trend
        hhrr_p_direction, p_model_value = self.detect_hhrr_trend_from_p_model(
            active_candles, highs, lows, fractal_p_metrics
        )
        if htf_candles and len(htf_candles) >= 2:
            htf_bias = Direction.LONG if htf_candles[-1].close >= htf_candles[-2].close else Direction.SHORT

        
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
            nn_mse=nn_mse,
            nn_proj_next=nn_proj_next,
            nn_trust_ok=nn_trust_ok,
            is_continuous=is_continuous,
            continuity_gap=continuity_gap,
            segment_slopes=segment_slopes,
            fractal_p_metrics=fractal_p_metrics,
            htf_bias=htf_bias,
            seq_trend=seq_trend,
            seq_info=seq_info,
            hhrr_p_direction=hhrr_p_direction,
            p_model_value=p_model_value,
            scan_n=scan_n,
            htf_highs=htf_highs,
            htf_lows=htf_lows,
            htf_open_cycles=htf_open_cycles,
        )

        signals: list[ScalpSignal] = []
        long_sig = self._evaluate_long_setup(
            **common_kwargs,
            z_target_from_poly_exp=z_target_from_poly_exp,
        )
        if long_sig is not None:
            signals.append(long_sig)

        short_sig = self._evaluate_short_setup(
            **common_kwargs,
            z_target_from_poly_exp=z_target_from_poly_exp,
        )
        if short_sig is not None:
            signals.append(short_sig)

        return signals if signals else None

    async def dispatch_signal(self, signal: ScalpSignal) -> None:
        for sink in self.sinks:
            await sink.send(signal)