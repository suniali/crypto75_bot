from __future__ import annotations

import logging
import math
import numpy as np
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
    min_rr_math: float = 3.5   # اسلاید Nodal_Displacement_Sequencing_Algo: Ratio >= 3.5 (قبلاً 3.0)
    min_rr_strategy: float = 10.0
    enforce_rr_1_to_10: bool = False
    require_all_five_confirmations: bool = False

    low_volume_ratio_max: float = 0.6
    level_tolerance_pct: float = 0.02
    max_symmetry_deviation: float = 0.075
    volatility_volume_window_enabled: bool = True # بازه تحلیل بدون سقف و کف ثابتِ تعداد کندل؛ وابسته به نوسان و حجم بازار

    # --- قواعد منطبق بر جزوه NDS (فصل ۲ و ۳) ---
    # فلگ ستون ستاپ 123Flag است؛ بدون فلگ حد ضرر «پشت فلگ» معنا ندارد -> no setup = no trade
    require_flag: bool = True
    # از بین تأییدهای تقارن/سطح ۸۶.۴/هوک-هوک-رالی حداقل چند مورد (علاوه بر فلگ و سکانس ۱-۲-۳)
    min_extra_confirmations: int = 1
    # بین دو نود هم‌سمت باید حداقل یک نود مخالف باشد (ورود خریداران بین کف‌ها - Algorithmic_Trading_Framework §2.5)
    require_opposite_node_between: bool = True
    # فیلتر تایم‌فریم بالا: off | soft | strict  (جزوه: سوپر-اسکالپ نیازی به روند HTF ندارد؛ هم‌جهتی فقط اعتبار می‌دهد)
    htf_filter_mode: str = "soft"
    # حالت تارگت: flag_z (چک‌لیست سوپر-اسکالپ: TP روی نقطه Z فلگ) | open_nodes (نودهای ۱ و ۲ باز)
    tp_mode: str = "hook_864"
    # گیت R:R (تابع _min_required_rr قبلاً هیچ‌جا صدا زده نمی‌شد)
    enforce_min_rr: bool = True
    # حداقل فضای سطح ۸۶.۴٪ تا ورود، بر حسب ATR، برای تأیید hook_864
    hook_min_room_atr_mult: float = 1.0
    # جلوگیری از صدور مجدد سیگنال برای همان N3
    dedupe_signals: bool = True
    # هم‌راستایی شبکه عصبی به‌صورت گیت (پیش‌فرض خاموش مثل نسخه قبلی)
    require_nn_alignment: bool = False
    # پیووت ماژور (نظر شما): نود وقتی شماره می‌گیرد که اصلاحش ≥ ۳۸٫۲٪ حرکت قبلی باشد یا کف/سقف قبلی را بشکند
    node_min_retracement: float = 0.382
    apply_major_pivot_htf: bool = True
    apply_major_pivot_ltf: bool = True
    # ورود: اصلاح بعد از حرکت صعودیِ پس از N3 باید ≈۸۶٪ خودِ آن حرکت باشد (±تلورانس)
    pullback_864_tolerance: float = 0.06
    min_rally_atr_mult: float = 2.0
    entry_max_bars_after_pullback: int = 3
    # sl_mode: flag (پشت کف اصلاح/فلگ) | n3 (min(valley_1..3) − eps_vol مطابق اسلاید)
    sl_mode: str = "flag"
    # SL_Long = min(Valley_1..3) - eps_vol (اسلاید Bounded Risk): eps_vol = ضریب * ATR (ضریب پیشنهادی من؛ در منبع عددی نیامده)
    sl_vol_allowance_atr_mult: float = 0.25
    # تارگت «تقارن برداری»: P(N_{n+1}) = P_retracement + sgn(dP) * dP_impulsive
    use_vector_symmetry_target: bool = True
    # رژیم هرست (Fractal deck): 0.45<H<0.55 تصادفی -> کاهش/توقف پوزیشن (پیش‌فرض فقط اطلاعاتی)
    block_random_hurst_regime: bool = False
    hurst_random_band: tuple[float, float] = (0.45, 0.55)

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
        # نرمال‌سازی زمان بر اساس پنجره آموزش؛ برای پیش‌بینی گام بعد باید همین مقیاس استفاده شود
        self._t0: float | None = None
        self._span: float = 1.0
        # شبکه عصبی روی «باقیمانده» چندجمله‌ای آموزش می‌بیند و خروجی‌اش در مقیاس باقیمانده ضرب می‌شود
        # (قبلاً خروجی تصادفی ~0.01 مستقیماً به قیمت ~1.09 اضافه می‌شد و MSE/پیش‌بینی را خراب می‌کرد)
        self._res_scale: float = 1.0
        self.epochs_per_step: int = 40

    def _poly_matrix(self, t_norm: np.ndarray) -> np.ndarray:
        return np.column_stack([t_norm ** d for d in range(self.poly_degree + 1)])

    def fit_least_squares(self, t_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
        """برازش کمترین مربعات روی نقاط داده‌شده: alpha_hat = (X^T X)^(-1) X^T y."""
        t_arr = np.asarray(t_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
        if len(t_arr):
            self._t0 = float(t_arr[0])
            self._span = max(float(t_arr[-1] - t_arr[0]), 1e-9)
        if len(t_arr) <= self.poly_degree:
            self.alpha = np.array([float(np.mean(y_arr)) if len(y_arr) else 0.0] + [0.0] * self.poly_degree)
            return self.alpha
        span = self._span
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

        # باگ قبلی: برای آرایه تک‌عضوی span=1e-9 و t_norm=0 می‌شد (مقدار ابتدای پنجره، نه گام بعد).
        # اکنون از همان t0/span پنجره آموزش استفاده می‌شود تا t=len(closes) واقعاً یک گام جلوتر باشد.
        if self._t0 is not None:
            t_norm = (t_arr - self._t0) / self._span
        else:
            span = max(float(t_arr[-1] - t_arr[0]), 1e-9)
            t_norm = (t_arr - t_arr[0]) / span
        poly_pred = self._poly_matrix(t_norm) @ self.alpha  # type: ignore[operator]
        nn_pred, _ = self._forward_nn(t_norm.reshape(-1, 1))
        return poly_pred + nn_pred * self._res_scale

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
        resid = y_arr - poly_pred
        rs = max(float(np.std(resid)), 1e-12)
        self._res_scale = rs
        target = (resid / rs).reshape(-1, 1)

        # backprop روی L = mean((target - NN(t))^2) در فضای نرمال‌شده؛ T_hat = poly + rs * NN
        for _ in range(self.epochs_per_step):
            nn_out, a1 = self._forward_nn(t_col)
            e_n = target - nn_out.reshape(-1, 1)
            d_out = (-2.0 / m) * e_n
            grad_w2 = a1.T @ d_out
            grad_b2 = np.sum(d_out, axis=0, keepdims=True)
            d_a1 = d_out @ self.w2.T
            d_z1 = d_a1 * (1.0 - a1 ** 2)
            grad_w1 = t_col.T @ d_z1
            grad_b1 = np.sum(d_z1, axis=0, keepdims=True)
            self.w2 -= self.learning_rate * grad_w2
            self.b2 -= self.learning_rate * grad_b2
            self.w1 -= self.learning_rate * grad_w1
            self.b1 -= self.learning_rate * grad_b1

        nn_pred, _ = self._forward_nn(t_col)
        y_hat = poly_pred + nn_pred * rs
        err = y_arr - y_hat
        mse = float(np.mean(err ** 2))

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
    deg = min(3, n - 1)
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

    has_123_high_completed = is_strict_consecutive_123_nodes(highs, Direction.SHORT)
    has_123_low_completed = is_strict_consecutive_123_nodes(lows, Direction.LONG)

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


def is_strict_consecutive_123_nodes(nodes: list[Node], direction: Direction) -> bool:
    """
    بررسی ترتیب متوالی و بدون پرش ۳ گره آخر صرفاً در یک سمت:
    - در LONG: ۳ کف متوالی (lows[-3], lows[-2], lows[-1]) با اندیس‌های پشت‌سرهم و قیمت‌های نزولی پیوسته (n3 < n2 < n1)
    - در SHORT: ۳ سقف متوالی (highs[-3], highs[-2], highs[-1]) با اندیس‌های پشت‌سرهم و قیمت‌های صعودی پیوسته (n3 > n2 > n1)
    """
    if len(nodes) < 3:
        return False
    n1, n2, n3 = nodes[-3], nodes[-2], nodes[-1]
    consecutive_indices = (n2.index == n1.index + 1) and (n3.index == n2.index + 1)
    chronological_order = n1.x_coord < n2.x_coord < n3.x_coord
    if not (consecutive_indices and chronological_order):
        return False
    if direction == Direction.LONG:
        return (n1.kind == "LOW" and n2.kind == "LOW" and n3.kind == "LOW") and (n3.price < n2.price < n1.price)
    return (n1.kind == "HIGH" and n2.kind == "HIGH" and n3.kind == "HIGH") and (n3.price > n2.price > n1.price)


def _node_qualified(
    candles: list[Candle], node: Node, same: list[Node], opp: list[Node], min_retrace: float, is_low: bool
) -> bool:
    """
    پیووت ماژور (تعریف شما): نود فقط وقتی «شماره‌گذاری» می‌شود که اصلاحِ بعد از آن حداقل ۳۸٫۲٪ حرکت قبلی باشد،
    یا اصلاح، کف/سقف قبلی (نود مخالف قبلی) را بشکند. is_low=True یعنی دره (کف).
    """
    if min_retrace <= 0.0:
        return True
    nxt = [s for s in same if s.x_coord > node.x_coord]
    end = int(nxt[0].x_coord) if nxt else len(candles)
    after = candles[int(node.x_coord) + 1 : end]
    if not after:
        return False
    prev = [o for o in opp if o.x_coord < node.x_coord]
    if is_low:
        ref = prev[-1].price if prev else candles[0].high
        move = ref - node.price
        if move <= 0:
            return False
        peak = max(c.high for c in after)
        return (peak - node.price) / move >= min_retrace or peak > ref
    ref = prev[-1].price if prev else candles[0].low
    move = node.price - ref
    if move <= 0:
        return False
    trough = min(c.low for c in after)
    return (node.price - trough) / move >= min_retrace or trough < ref


def numbered_chain(
    candles: list[Candle],
    lows: list[Node],
    highs: list[Node],
    min_retrace: float,
    require_between: bool = True,
) -> dict[str, Any] | None:
    """
    زنجیرهٔ شماره‌گذاری‌شدهٔ دره‌ها (فضای LONG): N1 > N2 > N3 .
    - N1 و N2 باید پیووت ماژور (اصلاح‌شده) باشند؛ N3 به‌محض تشکیل (تأیید فراکتال) شماره می‌گیرد.
    - نود بدون اصلاح کافی شماره نمی‌گیرد و نادیده گرفته می‌شود.
    - N3 = آخرین دره‌ای که از دره شماره‌گذاری‌شدهٔ قبلی پایین‌تر است (دره‌های بعد از آن که بالاتر باشند N3 را عوض نمی‌کنند).
    - T = ابتدای ریزش (آخرین قلهٔ ماژور قبل از N1، وگرنه بالاترین سقف قبل از N1).
    """
    q = lambda node: _node_qualified(candles, node, lows, highs, min_retrace, True)
    for k in range(len(lows) - 1, 1, -1):
        n3 = lows[k]
        prev_q = [lows[j] for j in range(k - 1, -1, -1) if q(lows[j])]
        if len(prev_q) < 2:
            continue
        n2, n1 = prev_q[0], prev_q[1]
        if not (n3.price < n2.price < n1.price):
            continue
        if require_between:
            ok = all(any(a.x_coord < o.x_coord < b.x_coord for o in highs) for a, b in ((n1, n2), (n2, n3)))
            if not ok:
                continue
        qh = lambda node: _node_qualified(candles, node, highs, lows, min_retrace, False)
        tops = [o for o in highs if o.x_coord < n1.x_coord and qh(o)]
        n1i = int(n1.x_coord)
        t_price = tops[-1].price if tops else max(c.high for c in candles[: n1i + 1])
        t_price = max(t_price, candles[n1i].high) if not tops else t_price
        p1 = max(c.high for c in candles[n1i : int(n2.x_coord) + 1])
        p2 = max(c.high for c in candles[int(n2.x_coord) : int(n3.x_coord) + 1])
        return {"n1": n1, "n2": n2, "n3": n3, "T": float(t_price), "P1": float(p1), "P2": float(p2)}
    return None


def htf_sequencing_bias(candles: list[Candle], highs: list[Node], lows: list[Node], min_retrace: float) -> Direction | None:
    """
    بایاس HTF با سکانس نودها (جزوه ص ۸۹-۹۱ و ۱۰۹) و شماره‌گذاری پس از اصلاح:
    - N1 و N2 باید پیووت ماژور باشند (اصلاح ≥ min_retrace)؛ N3 به‌محض تشکیل شماره می‌گیرد و روند مشخص می‌شود.
    - سه دره نزولی (N3<N2<N1) => LONG ؛ سه قله صعودی => SHORT (انتظار ریزش).
    - اگر هر دو برقرار بود، الگویی که N3 آن دیرتر تشکیل شده برنده است.
    """
    long_c = numbered_chain(candles, lows, highs, min_retrace)
    mirrored = [Candle(c.timestamp, -c.open, -c.low, -c.high, -c.close, c.volume) for c in candles]
    m_highs, m_lows, _ = extract_nodes_and_open_cycles(mirrored)
    short_c = numbered_chain(mirrored, m_lows, m_highs, min_retrace)
    if long_c and not short_c:
        return Direction.LONG
    if short_c and not long_c:
        return Direction.SHORT
    if long_c and short_c:
        return Direction.SHORT if short_c["n3"].x_coord > long_c["n3"].x_coord else Direction.LONG
    return None


def extract_htf_trend_context(
    htf_candles: list[Candle] | None,
    min_retrace: float = 0.382,
) -> tuple[list[Node], list[Node], list[OpenCycleMarker], Direction | None]:
    """گره‌ها، سایکل‌های باز و جهت روند HTF (مثل 30Min) با روش سکانس شماره‌گذاری‌شده."""
    if not htf_candles or len(htf_candles) < 2:
        return [], [], [], None
    htf_highs, htf_lows, htf_open_cycles = extract_nodes_and_open_cycles(htf_candles)
    return htf_highs, htf_lows, htf_open_cycles, htf_sequencing_bias(htf_candles, htf_highs, htf_lows, min_retrace)


def detect_flag_and_waist(
    candles: list[Candle],
    node3: Node,
    direction: Direction,
    cfg: NDSConfig,
) -> tuple[bool, float, float]:
    if len(candles) < 3:
        return False, 0.0, 0.0

    avg_vol = float(np.mean([c.volume for c in candles]))
    for c in reversed(candles[-3:]):
        low_vol = avg_vol > 0 and c.volume <= avg_vol * cfg.low_volume_ratio_max
        if direction == Direction.LONG and c.low < node3.price and low_vol:
            return True, c.low, (c.high + c.low) / 2.0
        if direction == Direction.SHORT and c.high > node3.price and low_vol:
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
    فلگ طبق جزوه (ص ۳۵-۳۶): موج با حجم کم (Low Volume Spike) از نقطه Z تا نقطه F که از نود ۳ عبور می‌کند.
    - LONG (فلگ منفی): اسپایک نزولی کم‌حجم و F پایین‌تر از N3؛ Z = بالاترین سقف اصلاح بین N3 و اسپایک
    - SHORT (فلگ مثبت): اسپایک صعودی کم‌حجم و F بالاتر از N3؛ Z = پایین‌ترین کف اصلاح بین N3 و اسپایک
    کندل اسپایک باید در ۳ کندل آخر باشد. TP اول = Z و SL پشت F.
    """
    n = len(candles)
    if n < 3:
        return FlagInfo(False)
    vols = [c.volume for c in candles]
    avg_vol = float(np.mean(vols)) if vols else 0.0
    if avg_vol <= 0:
        return FlagInfo(False)
    n3_idx = int(node3.x_coord)
    is_long = direction == Direction.LONG

    def _breach(c: Candle) -> bool:
        return c.low < node3.price if is_long else c.high > node3.price

    spike_idx = -1
    for i in range(n - 1, max(n3_idx, n - 4), -1):
        c = candles[i]
        if _breach(c) and c.volume <= avg_vol * cfg.low_volume_ratio_max:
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
            f"[NDS 1M SCALP + NN] {signal.symbol} -> {signal.direction.value} | "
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
        self.hybrid_nn = HybridNeuralNDSModel(
            poly_degree=cfg.poly_degree,
            hidden_dim=cfg.nn_hidden_dim,
            learning_rate=cfg.nn_learning_rate,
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
    #   ۱) سکانس شماره‌گذاری‌شدهٔ ۱-۲-۳ (N1,N2 پیووت ماژور؛ N3 به‌محض تشکیل)
    #   ۲) لگ‌ها: leg1=T→N1 ، leg2=اوج اصلاح N1→N2 (حداقل leg1) ، leg3=اوج اصلاح N2→N3 (تقریباً leg2، می‌تواند کمتر باشد)
    #   ۳) هوک: تراز ۸۶٫۴٪ از ابتدای ریزش (T) تا انتهای N3  [جزوه ص ۴۱: هوک همواره در نقطه ۳ بسته می‌شود]
    #   ۴) ورود: بعد از N3 یک حرکت صعودی (R) رخ می‌دهد، سپس اصلاح ≈۸۶٪ خودِ R (هوک کوچک/«nd») و پس از اتمام اصلاح، ورود
    # ------------------------------------------------------------------
    def _long_core(
        self, cm: list[Candle], atr: float
    ) -> tuple[dict[str, Any] | None, str]:
        cfg = self.cfg
        highs_m, lows_m, _ = extract_nodes_and_open_cycles(cm)
        min_retr = cfg.node_min_retracement if cfg.apply_major_pivot_ltf else 0.0
        chain = numbered_chain(cm, lows_m, highs_m, min_retr, cfg.require_opposite_node_between)
        if chain is None:
            return None, "no_123_sequence"
        n1, n2, n3 = chain["n1"], chain["n2"], chain["n3"]
        t_price, p1, p2 = chain["T"], chain["P1"], chain["P2"]

        # لگ‌ها طبق تعریف شما
        leg1, leg2, leg3 = t_price - n1.price, p1 - n2.price, p2 - n3.price
        if leg1 <= 0 or leg2 <= 0 or leg3 <= 0:
            return None, "invalid_legs"
        tol = cfg.max_symmetry_deviation
        sym2_ok = leg2 >= leg1 * (1.0 - tol)       # N2 حداقل به اندازه لگ ۱
        sym3_ok = leg3 <= leg2 * (1.0 + tol)       # N3 تقریباً به اندازه لگ ۲؛ کمتر هم می‌تواند باشد
        hook_level = n3.price + 0.864 * (t_price - n3.price)

        # حرکت صعودی بعد از N3 و اصلاح ≈۸۶٪ آن
        n3i = int(n3.x_coord)
        after = cm[n3i + 1 :]
        if len(after) < 3:
            return None, "no_rally_after_n3"
        hi_rel = max(range(len(after)), key=lambda i: after[i].high)
        hi_idx = n3i + 1 + hi_rel
        last = len(cm) - 1
        if hi_idx >= last:
            return None, "no_pullback_yet"
        h1 = cm[hi_idx].high
        rally = h1 - n3.price
        if rally < cfg.min_rally_atr_mult * atr:
            return None, "rally_too_small"
        pb = cm[hi_idx + 1 :]
        p_rel = min(range(len(pb)), key=lambda i: pb[i].low)
        p_idx = hi_idx + 1 + p_rel
        p_low = cm[p_idx].low
        if p_low <= n3.price:
            return None, "pullback_below_n3"
        retr = (h1 - p_low) / rally
        if abs(retr - 0.864) > cfg.pullback_864_tolerance:
            return None, f"pullback_not_864 ({retr:.0%})"
        if p_idx >= last:
            return None, "pullback_not_complete"
        if last - p_idx > cfg.entry_max_bars_after_pullback:
            return None, "stale_pullback"

        # فلگ: اسپایک کم‌حجم در انتهای اصلاح (F = کف اصلاح، Z = ابتدای اسپایک)
        vols = [c.volume for c in cm]
        avg_vol = float(np.mean(vols)) if vols else 0.0
        cand = [p_idx] + ([p_idx - 1] if p_idx - 1 > hi_idx else [])
        flag_ok = False
        for ci in cand:
            c = cm[ci]
            if avg_vol > 0 and c.volume <= avg_vol * cfg.low_volume_ratio_max and c.low <= p_low + 0.25 * atr:
                flag_ok = True
                break
        z_price = max(c.high for c in cm[hi_idx:p_idx]) if p_idx > hi_idx else h1
        p2_idx = int(max(range(int(n2.x_coord), n3i + 1), key=lambda i: cm[i].high))
        return {
            "n1": n1, "n2": n2, "n3": n3, "T": t_price, "P1": p1, "P2": p2,
            "p2_idx": p2_idx, "leg1": leg1, "leg2": leg2, "leg3": leg3,
            "sym2_ok": sym2_ok, "sym3_ok": sym3_ok, "hook_level": hook_level,
            "h1": h1, "h1_idx": hi_idx, "rally": rally, "p_low": p_low, "p_idx": p_idx,
            "retr": retr, "flag_ok": flag_ok, "z": z_price,
            "highs_m": highs_m, "lows_m": lows_m,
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
        z_target_from_poly_exp: float | None = None,
    ) -> ScalpSignal | None:
        cfg = self.cfg
        is_long = direction == Direction.LONG
        sg = 1.0 if is_long else -1.0
        opposite = Direction.SHORT if is_long else Direction.LONG

        # فیلتر HTF (strict: فقط وقتی بایاس صراحتاً مخالف است)
        htf_aligned = htf_bias == direction
        if cfg.htf_filter_mode == "strict" and htf_bias == opposite:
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
        leg1, leg2, leg3 = core["leg1"], core["leg2"], core["leg3"]
        sym_ok = bool(core["sym2_ok"] and core["sym3_ok"])
        hook_m = core["hook_level"]
        hook_ok = (hook_m - entry_m) >= max(cfg.hook_min_room_atr_mult * atr, 1e-9)
        nn_aligned = (sg * (nn_proj_next - entry_price) >= 0.0) and nn_trust_ok
        hhrr_ok = hhrr_p_direction == direction
        kalman_l, kalman_k = self._kalman_leg(symbol, direction, n3, leg3, atr, hurst_h)

        confirmations = {
            "flag_f": flag_ok,
            "sequencing_123": True,
            "pullback_864": True,
            "symmetry": sym_ok,
            "hook_864": bool(hook_ok),
            "hhrr_hook_context": True,
            "hhrr_p_trend": bool(hhrr_ok),
            "n1_n6_s1_s6_seq": seq_trend == direction,
            "hybrid_nn_alignment": bool(nn_aligned),
            "piecewise_continuity": bool(is_continuous),
            "htf_aligned": bool(htf_aligned),
        }
        extras = [sym_ok, bool(hook_ok), bool(hhrr_ok)]
        if cfg.require_all_five_confirmations:
            checklist_ok = flag_ok and all(extras) and nn_aligned
        else:
            checklist_ok = (flag_ok or not cfg.require_flag) and sum(extras) >= cfg.min_extra_confirmations
        if cfg.require_nn_alignment and not nn_aligned:
            checklist_ok = False
        if not checklist_ok:
            return self._rej(direction, "confirmations_insufficient")

        # SL / اسپرد (آینه‌ای): SL پشت فلگ (کف اصلاح) منهای ε_vol ؛ حالت n3: min(valley_1..3) − ε_vol (اسلاید Bounded Risk)
        spread_price = max(float(_get_broker_spread_price(symbol)), 0.0)
        eps_vol = max(cfg.sl_vol_allowance_atr_mult * atr, 0.0)
        base_m = min(n1.price, n2.price, n3.price, p_low) if cfg.sl_mode == "n3" else p_low
        sl_m = base_m - eps_vol
        risk = (entry_m - sl_m) + spread_price
        if entry_m - sl_m <= 0 or risk <= 0:
            return self._rej(direction, "price_beyond_stop")

        raw_targets: dict[str, float | None] = {
            "flag_z": z_m if flag_ok else None,
            "open_node_2": n2.price,
            "open_node_1": n1.price,
            "hook_864": hook_m,
            "poly_exp_z": (sg * z_target_from_poly_exp) if z_target_from_poly_exp is not None else None,
            # P(N_{n+1}) = P_retracement + dP_impulsive  (اسلاید Vector Symmetry): موج بعدی = اندازه حرکت ضربه‌ای قبلی (R)
            "vector_symmetry": p_low + core["rally"] if cfg.use_vector_symmetry_target else None,
        }
        targets_m = {k: float(v) for k, v in raw_targets.items() if v is not None and (v - entry_m) - spread_price > 0}
        tp_key = {"flag_z": "flag_z", "open_nodes": "open_node_1", "hook_864": "hook_864"}.get(cfg.tp_mode, "hook_864")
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
            logger.info("[NDS 1M SCALP + NN] DVA-AR circuit breaker active (lot=0) -> signal suppressed.")
            return self._rej(direction, "dva_circuit_breaker")

        real_nodes = highs if is_long else lows
        metrics: dict[str, float] = {
            "atr": atr, "hurst_h": hurst_h, "fractal_d": fractal_d,
            "level_864": px(hook_m),
            "z_poly_exp_target": float(z_target_from_poly_exp if z_target_from_poly_exp is not None else px(hook_m)),
            "kalman_leg_est": kalman_l, "kalman_gain": kalman_k,
            "leg1": leg1, "leg2": leg2, "leg3": leg3,
            "leg2_over_leg1": leg2 / leg1, "leg3_over_leg2": leg3 / leg2,
            "pullback_retracement": float(core["retr"]),
            "rally_size": float(core["rally"]),
            "hybrid_nn_mse": nn_mse, "hybrid_nn_proj_next": nn_proj_next,
            "hybrid_nn_error_norm": self.hybrid_nn.last_error_norm,
            "continuity_gap": continuity_gap, "segment_slopes_count": float(len(segment_slopes)),
            "ns_sequence_n_count": float(len(highs[-6:])), "ns_sequence_s_count": float(len(lows[-6:])),
            "hhrr_p_model_value": p_model_value, "hhrr_p_aligned": 1.0 if hhrr_ok else 0.0,
            "n1_n6_s1_s6_aligned": 1.0 if seq_trend == direction else 0.0,
            "htf_aligned": 1.0 if htf_aligned else 0.0,
            "htf_high_nodes_count": float(len(htf_highs)), "htf_low_nodes_count": float(len(htf_lows)),
            "htf_open_cycles_count": float(len(htf_open_cycles)),
            "flag_z": px(z_m) if flag_ok else 0.0, "flag_f": px(p_low) if flag_ok else 0.0,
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
            "start_T": {"timestamp": ts(max(int(n1.x_coord) - 1, 0)), "price": px(core["T"]), "label": "T (start of move)"},
            "node_1": {"timestamp": n1.timestamp.isoformat(), "price": px(n1.price), "label": "Node 1"},
            "node_2": {"timestamp": n2.timestamp.isoformat(), "price": px(n2.price), "label": "Node 2"},
            "node_3": {"timestamp": n3.timestamp.isoformat(), "price": px(n3.price), "label": "Node 3"},
            "rally_peak": {"timestamp": ts(core["h1_idx"]), "price": px(h1), "label": "Rally peak (after N3)"},
            "pullback_low": {"timestamp": ts(core["p_idx"]), "price": px(p_low), "retracement": float(core["retr"]),
                             "label": "Pullback ~86% (nd)"},
            "flag": {
                "timestamp": ts(core["p_idx"]), "price": px(p_low), "z": px(z_m), "waist": px(z_m),
                "detected": flag_ok, "label": "Flag (F)" if flag_ok else "Pullback low",
            },
            "hook_864": {"timestamp": ts(len(active_candles) - 1), "price": px(hook_m), "detected": bool(hook_ok),
                         "label": "Hook 86.4% (T→N3)"},
            "symmetry_box": {
                "x_start": float(core["p2_idx"]), "x_end": float(n3.x_coord),
                "y_low": float(min(px(core["P2"]), px(core["P2"] - leg2))),
                "y_high": float(max(px(core["P2"]), px(core["P2"] - leg2))),
                "leg1": float(leg1), "leg2": float(leg2), "leg3": float(leg3),
                "kalman_leg_est": float(kalman_l),
                "label": "Expected leg 3 (= leg 2)",
            },
            "targets": {k: px(v) for k, v in sorted(targets_m.items(), key=lambda kv: abs(kv[1] - entry_m))},
            "primary_target": tp_key,
        }
        side = "سه کف نزولی" if is_long else "سه سقف صعودی"
        notes = [
            f"[سکانس ۱-۲-۳] {side} (N1,N2 پیووت ماژور): N1={px(n1.price):.5f} N2={px(n2.price):.5f} N3={px(n3.price):.5f}؛ شروع حرکت T={px(core['T']):.5f}.",
            f"[لگ‌ها] leg1={leg1:.5f} leg2={leg2:.5f} (≥leg1: {'✓' if core['sym2_ok'] else '✗'}) leg3={leg3:.5f} (≈leg2 یا کمتر: {'✓' if core['sym3_ok'] else '✗'}).",
            f"[هوک ۸۶٫۴٪] از T تا N3 => سطح هدف {px(hook_m):.5f}.",
            f"[ورود] حرکت بعد از N3 تا {px(h1):.5f}؛ اصلاح به {px(p_low):.5f} = {core['retr']:.0%} حرکت؛ اتمام اصلاح تأیید شد.",
            (f"[فلگ] کم‌حجم در کف اصلاح؛ F={px(p_low):.5f}، Z={px(z_m):.5f}." if flag_ok else "[فلگ] تشخیص داده نشد."),
            f"[روند HTF] bias={htf_bias.value if htf_bias else 'N/A'} ({'هم‌جهت' if htf_aligned else 'هم‌جهت نیست/نامشخص'}), mode={cfg.htf_filter_mode}.",
            f"[R:R] risk={risk:.5f} reward={reward:.5f} -> {rr:.2f} (حداقل {self._min_required_rr():.1f}); TP={tp_key}.",
            f"[رژیم هرست] H={hurst_h:.2f}; Dynamic scan={scan_n}.",
            f"DVA-AR: lot={lot:.2f}, dd={cfg.current_drawdown_pct:.2%}/{cfg.max_drawdown_pct:.2%}, recover={cfg.loss_to_recover:.2f}.",
        ]
        return ScalpSignal(
            symbol=symbol, timeframe=timeframe, direction=direction,
            entry_price=entry_real, stop_loss=sl_real, take_profit_z=tp_real, risk_reward=rr, lot_size=lot,
            cycle_polarity=CyclePolarity.POSITIVE if is_long else CyclePolarity.NEGATIVE,
            hook_type=HookType.TYPE_A if is_strict_consecutive_123_nodes(real_nodes, direction) else HookType.TYPE_B,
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
        htf_highs, htf_lows, htf_open_cycles, htf_bias = extract_htf_trend_context(
            htf_candles, self.cfg.node_min_retracement if self.cfg.apply_major_pivot_htf else 0.0
        )
        if self.cfg.htf_filter_mode == "off":
            htf_bias = None  # حالت off: روند HTF نه فیلتر می‌کند، نه تأیید ثبت می‌شود، نه برای حل تعارض LONG/SHORT استفاده می‌شود
        seq_trend, seq_info = self.detect_n1_n6_s1_s6_trend(htf_candles)
        hhrr_p_direction, p_model_value = self.detect_hhrr_trend_from_p_model(
            active_candles, highs, lows, fractal_p_metrics
        )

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
        for direction in (Direction.LONG, Direction.SHORT):
            sig = self._evaluate_setup(
                direction, **common_kwargs, z_target_from_poly_exp=z_target_from_poly_exp
            )
            if sig is not None:
                signals.append(sig)

        # دو سیگنال هم‌زمان خلاف هم (مثلاً رنج منبسط): با روند HTF حل می‌شود، وگرنه ستاپ مبهم = معامله نکن
        if len(signals) == 2:
            aligned = [s for s in signals if s.direction == htf_bias]
            if len(aligned) == 1:
                signals = aligned
            else:
                logger.info("[NDS 1M SCALP + NN] LONG and SHORT setups both valid and unresolved -> no trade.")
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