"""
انجین NDS (Nodal Displacement Sequencing) — نسخه‌ی بازنویسی‌شده‌ی دو‌تایم‌فریمی (30 دقیقه تحلیل / 1 دقیقه ورود)

مبنا (فقط مهارت‌ها، بدون حدس):
  nds-matematics  ........ فرمول‌ها با شناسه‌ی [A1..H2] از references/formulas.md
  nds-2024 / nds-trading-strategy ... هوک A/B، 86.4%، نودها، 123Flag، تقارن
  nds-day-trade-setup ..... گردش‌کار HTF -> LTF، خروج‌های پله‌ای
  nds-123flag-entry-setup . ساختار 1-2-3-F در تایم ورود
  dva-ar-risk-management .. حجم معامله (فایل dva_ar_engine.py)

گردش کار:
  [30Min] نودیابی روی دسته‌ی کندل‌ها -> زنجیره‌ی Z,N1,S1,N2,S2,(N3 | B-bounce,S3) با رعایت اجباریِ توالی
          -> چندجمله‌ای (LS) + خطای RandomForest + اصلاح تطبیقی کالمن [E7] -> پیش‌بینی گام بعدی و ناحیه‌ی آن
          -> state ذخیره/به‌روز می‌شود و در صورت کامل بودن تحلیل «آماده‌ی ورود» (armed) اعلام می‌شود
          -> پس از N3 (یا هوک B) نودها به مقیاس فراکتالی بعد منتقل می‌شوند (Z->N3 می‌شود T1 و N3 می‌شود N1)
  [1Min]  فقط وقتی HTF آماده است: لگ آخر (بین دو نود آخر) -> C ماکرو = مجموع 3 C میکرو [B2,B4,F3]
          -> چندجمله‌ای/نقطه‌ی بحرانی پرچم [H1,A7] -> ستاپ 123F -> سیگنال با SL/تارگت‌های چندمرحله‌ای

قرارداد نمادها:  فضای u = d·قیمت (d=+1 ساختار صعودی با N=High ، d=-1 آینه‌ی آن).
                 در فضای u همیشه: N1<N2<N3 ،  S1>S2>S3 ،  S>Z   (توالی [A4][H1][B7])
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from statistics import NormalDist
from typing import Any, Protocol

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from bot_app.services.mt5_service import _get_broker_spread_price
from nds_bot.dva_ar_engine import DVAARConfig, DVAARRiskEngine, yang_zhang_sigma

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
        history_cap: int | None = None,
    ) -> None:
        if polynomial_degree is not None and int(polynomial_degree) < 1:
            raise ValueError("Node-detection polynomial degree must be a positive integer")
        self.polynomial_degree = polynomial_degree
        self.derivative_window = derivative_window
        self.prominence_sigma = float(max(0.0, prominence_sigma))
        # [تغییر ۱] سقف تاریخچه برای محاسبه‌ی مقیاس پنجره‌ها و آستانه؛ بدون آن مقیاس پنجره با sqrt(طول کل تاریخچه) رشد می‌کند
        # و روی تایم 1 دقیقه (ده‌ها هزار کندل) نودهای میکرو محو می‌شوند. None = رفتار قبلی (برای 30 دقیقه).
        self.history_cap = None if history_cap is None else max(8, int(history_cap))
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

        total_available = len(self.candles) if self.history_cap is None else min(len(self.candles), self.history_cap)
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




# =====================================================================================
# بخش ۲ — فرمول‌های مهارت nds-matematics (کپی وفادار از scripts/nds_math.py؛ شناسه‌ها در کامنت)
# =====================================================================================
K_NDS = 0.864   # [B3] ثابت 86.4% — در کل انجین فقط همین ثابت استفاده می‌شود (ایراد #2: ترکیب 0.86 و 0.864 ممنوع)
RR_MIN = 3.5    # [D2] حداقل Reward:Risk


def terminal_level(p_start: float, p_peak: float, k: float = K_NDS) -> float:
    """[B3] P_terminal = P_peak - k·(P_peak - P_start)  (قرائت retrace یعنی 86.4% بازگشت از قله؛ در هر دو جهت درست است)."""
    return p_peak - k * (p_peak - p_start)


def stop_loss(side: str, extremes: list[float], eps: float) -> float:
    """[D1] Long: min(آخرین 3 دره) - eps_vol ؛ Short: max(آخرین 3 قله) + eps_vol."""
    ex = list(extremes)[-3:]
    if side == "long":
        return min(ex) - eps
    if side == "short":
        return max(ex) + eps
    raise ValueError("side must be 'long' or 'short'")


def reward_risk(entry: float, target: float, sl: float) -> float:
    """[D2] |target - entry| / |entry - SL|."""
    risk = abs(entry - sl)
    return float("inf") if risk == 0 else abs(target - entry) / risk


def error_persistence(innovations, m: int = 5) -> np.ndarray:
    """[E7] سهم جهت‌دار بودن خطای اخیر: |mean(E)| / mean(|E|) روی m گام آخر (0..1)."""
    e = np.asarray(innovations, float)
    out = np.zeros(len(e))
    for t in range(len(e)):
        w = e[max(0, t - m + 1): t + 1]
        d = np.mean(np.abs(w))
        out[t] = abs(np.mean(w)) / d if d > 0 else 0.0
    return out


def adaptive_geometry_filter(l_obs, vol_rank, m: int = 5, q0: float = 1.0, r0: float = 1.0,
                             a: float = 2.0, b: float = 4.0, p0: float = 1.0) -> dict:
    """
    [E7] فیلتر کالمن اسکالر برای طول پنهان L* با Q_t و R_t تطبیقی (ماتریس «نویز در برابر تغییر ساختاری»):
        x_t = x_{t-1} + w_t ,  L_t = x_t + v_t
        E_t = L_t - x^-_t ,  K_t = P^-_t / (P^-_t + R_t) ,  x_t = x^-_t + K_t·E_t
        P^-_t = P_{t-1} + Q_t ,  P_t = (1-K_t)·P^-_t
        نوسان بالا + پایداری خطای پایین  -> نویز     -> R بالا  -> K پایین
        نوسان بالا + پایداری خطای بالا   -> ساختاری  -> Q بالا  -> K بالا
    """
    l_obs = np.asarray(l_obs, float)
    vol_rank = np.broadcast_to(np.asarray(vol_rank, float), l_obs.shape)
    n = len(l_obs)
    x, p = l_obs[0], p0
    out = {k: np.zeros(n) for k in ("x", "gain", "innovation", "Q", "R", "persistence")}
    errs: list[float] = []
    for t in range(n):
        pers = error_persistence(errs, m)[-1] if errs else 0.0
        q_t = q0 * (1 + b * pers * vol_rank[t])
        r_t = r0 * (1 + a * vol_rank[t] * (1 - pers))
        p_minus = p + q_t
        e = l_obs[t] - x
        k = p_minus / (p_minus + r_t)
        x, p = x + k * e, (1 - k) * p_minus
        errs.append(e)
        for key, val in (("x", x), ("gain", k), ("innovation", e), ("Q", q_t), ("R", r_t), ("persistence", pers)):
            out[key][t] = val
    return out


def interval_probability(l_star: float, delta: float, samples: np.ndarray) -> float:
    """[E7] P(L_{t+1} ∈ [L*-δ, L*+δ] | F_t) — برآورد تجربی روی نمونه‌ی طول‌های واقعی گذشته."""
    s = np.asarray(samples, float)
    return float(np.mean((s >= l_star - delta) & (s <= l_star + delta)))


def atr_series(candles: list[Candle], n: int = 14) -> np.ndarray:
    """ATR متحرک (میانگین TR روی n کندل) — برای رتبه‌ی نوسان vol_rank در [E7]."""
    tr = [candles[0].high - candles[0].low]
    for i in range(1, len(candles)):
        c, pc = candles[i], candles[i - 1].close
        tr.append(max(c.high - c.low, abs(c.high - pc), abs(c.low - pc)))
    tr_arr = np.asarray(tr, float)
    return np.asarray([tr_arr[max(0, i - n + 1): i + 1].mean() for i in range(len(tr_arr))])


def _fit_poly_ls(x: np.ndarray, y: np.ndarray) -> tuple[int, np.ndarray]:
    """
    [A5][E1] چندجمله‌ای کمترین مربعات  a_hat=(X'X)^-1 X'y ، درجه‌ی 3 یا 4 (E1) با معیار BIC؛
    برای سگمنت‌های خیلی کوتاه درجه‌ی 1. x باید در [0,1] مقیاس شده باشد.
    """
    n = len(y)
    cands = [g for g in (3, 4) if g <= n - 3] or [max(1, min(1, n - 1))]
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in cands:
            coef = np.polyfit(x, y, g)
            rss = max(float(np.sum((y - np.polyval(coef, x)) ** 2)), 1e-18)
            bic = n * math.log(rss / n) + (g + 1) * math.log(max(n, 2))
            if best is None or bic < best[0]:
                best = (bic, g, coef)
    return best[1], best[2]


# =====================================================================================
# بخش ۳ — ساختارهای داده
# =====================================================================================
@dataclass
class NDSConfig:
    trend_timeframe: str = "30Min"          # تایم تحلیل
    entry_timeframe: str = "1Min"           # تایم ورود
    # --- نودیاب (یک کلاس برای هر دو تایم) ---
    node_prominence_sigma: float = 3.0
    ltf_prominence_sigma: float = 5.0       # حساسیت نودیاب 1 دقیقه (جدا از HTF)
    ltf_history_cap: int = 400              # [تغییر ۱] سقف تاریخچه برای مقیاس پنجره‌ی نودیاب 1 دقیقه
    # --- چندجمله‌ای + RandomForest [C4]  (n_estimators=100, seed=42, split زمانی 80/20 مطابق linear_projection) ---
    rf_n_estimators: int = 100
    rf_random_state: int = 42
    rf_train_frac: float = 0.8
    rf_min_points: int = 10
    # --- کالمن تطبیقی [E7] (پیش‌فرض‌های خود مهارت) ---
    kalman_m: int = 5
    kalman_q0: float = 1.0
    kalman_r0: float = 1.0
    kalman_a: float = 2.0
    kalman_b: float = 4.0
    kalman_p0: float = 1.0
    atr_period: int = 14
    # --- ریسک / خروج ---
    stop_buffer_atr: float = 0.15           # eps_vol = اسپرد + این ضریب × ATR تایم ورود [D1]
    min_reward_risk: float = RR_MIN         # [D2]
    require_low_volume_spike: bool = True   # nds-123flag: Low Volume Spike در F (اگر حجم موجود باشد)
    require_poly_flag: bool = True          # [H1][A7] نقطه‌ی بحرانی چندجمله‌ای پرچم
    dedupe_signals: bool = True
    # --- DVA-AR ---
    account_balance: float = 100.0
    risk_per_trade_pct: float = 0.01
    point_value_per_lot: float = 1.0
    current_drawdown_pct: float = 0.0
    max_drawdown_pct: float = 0.10
    loss_to_recover: float = 0.0
    recovery_horizon_trades: int = 5
    # --- نمودار (اختیاری؛ ماژول nds_charts) ---
    chart_output_dir: str = "charts"
    render_signal_chart: bool = False


@dataclass
class LegFit:
    """یک لگ (T_i یا P_i): چندجمله‌ای LS + اصلاح RF [C4][E3] و طول مشاهده‌شده‌ی L_i برای کالمن."""
    name: str
    start: Node
    end: Node
    i0: int
    i1: int
    poly_degree: int
    poly_coeffs: list[float]
    rmse_poly: float          # خطای باقی‌مانده‌ی چندجمله‌ای
    rmse_rf: float            # خطای اعتبارسنجی (20% آخر، زمانی) پس از اصلاح RF
    length_node: float        # |قیمت دو نود|
    length_obs: float         # L_i = |ŷ_corr(end) - ŷ_corr(start)| [C4] — ورودی کالمن


@dataclass
class Cycle:
    """یک چرخه‌ی NDS در فضای u=d·price. stage: N1,S1,N2,S2,N3A,S3A,B_BOUNCE,B_S3,B_N3."""
    d: int
    scale: int                      # مقیاس فراکتالی (0 اولیه؛ بعد از N3 یک واحد بالا می‌رود)
    z: Node
    n1: Node
    s1: Node | None = None
    n2: Node | None = None
    s2: Node | None = None
    hook: str = "PENDING"           # PENDING / A / B
    bounce: Node | None = None      # هوک B: قله‌ی اصلاحی P2 (کوتاه‌تر از N2) — N3 تشکیل نشده
    s3: Node | None = None
    n3: Node | None = None
    stage: str = "N1"


@dataclass
class NDSSequenceState:
    """حافظه‌ی ترتیبی تحلیل 30 دقیقه — در هر کندل HTF به‌روز می‌شود."""
    symbol: str
    d: int
    cycle: Cycle
    chain_len: int
    legs: dict[str, LegFit]
    kalman_T: dict[str, Any]
    kalman_P: dict[str, Any]
    predictions: dict[str, Any]
    armed: dict[str, Any] | None
    last_close: float
    timestamp: datetime
    geometry: dict[str, Any] = field(default_factory=dict)   # بردار L*، S_t و احتمال بازه (فقط گزارش؛ گیت نیست)
    armed_cycle: Cycle | None = None   # چرخه‌ای که ورود از آن فعال شده (برای ورود پس از S3 چرخه‌ی قبلیِ زنجیره)


@dataclass
class NDSSignal:
    symbol: str
    timeframe: str                  # تایم ورود
    direction: Direction
    entry_price: float
    stop_loss: float
    take_profit_z: float            # تارگت نهایی
    risk_reward: float
    lot_size: float
    cycle_polarity: CyclePolarity
    open_cycles: list[OpenCycleMarker]
    confirmations: dict[str, Any]
    math_metrics: dict[str, float]
    timestamp: datetime
    hook_type: str = ""
    targets: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    chart_annotations: dict[str, Any] = field(default_factory=dict)
    chart_image_path: str | None = None


class SignalSink(Protocol):
    async def send(self, signal: NDSSignal) -> None: ...


# =====================================================================================
# بخش ۴ — زنجیره‌ی چرخه‌ها از روی نودهای تاییدشده (توالی اجباری)
# =====================================================================================
def canonical_nodes(nodes: list[Node]) -> list[Node]:
    """نودهای هم‌نوع متوالی را به اکستریم‌تر فشرده می‌کند تا High/Low متناوب باشند (قاعده‌ی nds-trading-strategy گام 1)."""
    out: list[Node] = []
    for n in sorted(nodes, key=lambda n: n.x_coord):
        if out and out[-1].kind == n.kind:
            better = n.price > out[-1].price if n.kind == "HIGH" else n.price < out[-1].price
            if better:
                out[-1] = n
        else:
            out.append(n)
    return out


def _u(n: Node, d: int) -> float:
    return d * n.price


def _ku(n: Node, d: int) -> str:
    """نوع نود در فضای u (برای d=-1 High و Low جابه‌جا می‌شوند)."""
    if d == 1:
        return n.kind
    return "LOW" if n.kind == "HIGH" else "HIGH"


def _grow_chain(nodes: list[Node], zi: int, d: int) -> list[Cycle] | None:
    """
    از نقطه‌ی Z=nodes[zi] زنجیره‌ی چرخه‌ها را تا آخرین نود تاییدشده می‌سازد.
    قواعد اجباری (در فضای u):  Z<S<N ،  N1<N2 ،  S2<S1 ،  S>Z ،
      هوک A: نود High بعد از S2 بالاتر از N2 = N3 ؛ سپس S3 باید  Z < S3 < S2  باشد.
      هوک B: نود High بعد از S2 پایین‌تر یا مساوی N2 = قله‌ی اصلاحی P2 (N3 تشکیل نشده)؛ سپس S3 (Z<S3<S2)
             و بعد N3>N2.
    نقض هر قاعده -> None (این Z معتبر نیست).
    بعد از N3: «تبدیل فراکتالی» — N3 می‌شود N1 بزرگ و Z ثابت می‌ماند (Z->N3 = T1 جدید)؛ نود بعدی S1 جدید است.
    """
    z = nodes[zi]
    if _ku(z, d) != "LOW":
        return None
    zu = _u(z, d)
    i = zi + 1
    if i >= len(nodes):
        return None
    n1 = nodes[i]
    if _ku(n1, d) != "HIGH" or _u(n1, d) <= zu:
        return None
    i += 1
    chain: list[Cycle] = []
    scale = 0
    while True:
        cyc = Cycle(d, scale, z, n1)
        chain.append(cyc)
        n1u = _u(n1, d)
        if i >= len(nodes):
            return chain
        s1 = nodes[i]
        if not (zu < _u(s1, d) < n1u):
            return None
        cyc.s1, cyc.stage = s1, "S1"
        i += 1
        if i >= len(nodes):
            return chain
        n2 = nodes[i]
        if not _u(n2, d) > n1u:
            return None
        cyc.n2, cyc.stage = n2, "N2"
        i += 1
        if i >= len(nodes):
            return chain
        s2 = nodes[i]
        if not (zu < _u(s2, d) < _u(s1, d)):
            return None
        cyc.s2, cyc.stage = s2, "S2"
        i += 1
        if i >= len(nodes):
            return chain
        x = nodes[i]
        if _u(x, d) > _u(n2, d):                      # هوک A: N3 تشکیل شد
            cyc.hook, cyc.n3, cyc.stage = "A", x, "N3A"
            i += 1
            if i < len(nodes):
                s3 = nodes[i]
                if not (zu < _u(s3, d) < _u(s2, d)):
                    return None
                cyc.s3, cyc.stage = s3, "S3A"
            n1, scale = x, scale + 1                  # تبدیل فراکتالی؛ i به S3 اشاره می‌کند (S1 جدید)
            continue
        cyc.hook, cyc.bounce, cyc.stage = "B", x, "B_BOUNCE"   # هوک B
        i += 1
        if i >= len(nodes):
            return chain
        s3 = nodes[i]
        if not (zu < _u(s3, d) < _u(s2, d)):
            return None
        cyc.s3, cyc.stage = s3, "B_S3"
        i += 1
        if i >= len(nodes):
            return chain
        n3 = nodes[i]
        if not _u(n3, d) > _u(n2, d):
            return None
        cyc.n3, cyc.stage = n3, "B_N3"
        i += 1
        n1, scale = n3, scale + 1
        continue


def best_chain(nodes: list[Node]) -> tuple[list[Cycle], int] | None:
    """زودترین Z معتبر (طولانی‌ترین ساختار بدون نقض توالی) در هر دو جهت؛ برنده: Z زودتر."""
    best: tuple[int, list[Cycle], int] | None = None
    for d in (1, -1):
        for zi in range(len(nodes)):
            ch = _grow_chain(nodes, zi, d)
            if ch is not None:
                if best is None or zi < best[0]:
                    best = (zi, ch, d)
                break
    return (best[1], best[2]) if best else None


def _bounded_center(raw: float, delta: float, lower: float | None, upper: float | None) -> tuple[float, bool]:
    """مرکز ناحیه را طوری جابه‌جا می‌کند که کل ناحیه [مرکز±δ] داخل (lower, upper) بماند (اعمال توالی روی پیش‌بینی)."""
    c, clipped = raw, False
    if lower is not None and c - delta < lower:
        c, clipped = lower + delta, True
    if upper is not None and c + delta > upper:
        c, clipped = upper - delta, True
    if lower is not None and upper is not None and (upper - lower) < 2 * delta:
        c, clipped = 0.5 * (lower + upper), True
    return c, clipped


# =====================================================================================
# بخش ۵ — موتور
# =====================================================================================
class NDSM30Bot:
    """موتور دو‌تایم‌فریمی NDS: تحلیل در 30 دقیقه، ورود 123F در 1 دقیقه."""

    def __init__(self, cfg: NDSConfig, sinks: list[SignalSink]) -> None:
        self.cfg = cfg
        self.sinks = sinks
        self._htf: dict[str, AdaptiveNodeDetector] = {}
        self._ltf: dict[str, AdaptiveNodeDetector] = {}
        self._states: dict[str, NDSSequenceState] = {}
        self._leg_cache: dict[tuple, LegFit] = {}
        self._signaled: dict[tuple, bool] = {}
        self.last_rejections: dict[str, Any] = {}
        self.diagnostic_history: list[dict[str, Any]] = []
        self.attempt_log: list[dict[str, Any]] = []     # هر تلاش ورود (هر F تاییدشده) با همه‌ی شرط‌ها
        self.last_sizing_reason = "not_evaluated"
        self.last_sizing_details: dict[str, Any] = {}
        peak_from_dd = (cfg.account_balance / (1.0 - cfg.current_drawdown_pct)
                        if 0.0 <= cfg.current_drawdown_pct < 1.0 else cfg.account_balance)
        self.dva_engine = DVAARRiskEngine(DVAARConfig(
            account_balance=cfg.account_balance,
            peak_balance=max(peak_from_dd, cfg.account_balance + max(cfg.loss_to_recover, 0.0)),
            risk_per_trade_pct=cfg.risk_per_trade_pct,
            point_value_per_lot=cfg.point_value_per_lot,
            max_drawdown_pct=cfg.max_drawdown_pct,
            recovery_horizon_trades=cfg.recovery_horizon_trades,
        ))

    # ---------------------------------------------------------------- ورودی کندل
    def update_closed_candle(self, symbol: str, timeframe: str, candle: Candle, *,
                             htf_candles: list[Candle] | None = None,
                             evaluate: bool = True) -> list[NDSSignal] | None:
        """
        کندل بسته‌شده‌ی تایم تحلیل  -> نودیابی + به‌روزرسانی state تحلیل (خروجی None).
        کندل بسته‌شده‌ی تایم ورود   -> نودیابی 1 دقیقه + بررسی ستاپ 123F (خروجی: لیست سیگنال یا None).
        """
        tf = timeframe.upper()
        if tf in (self.cfg.trend_timeframe.upper(), "M30", "30MIN"):
            det = self._htf.setdefault(symbol, AdaptiveNodeDetector(
                None, prominence_sigma=self.cfg.node_prominence_sigma))
            for c in (htf_candles if htf_candles is not None else [candle]):
                if not det.candles or c.timestamp > det.candles[-1].timestamp:
                    det.update(c)
            if evaluate:
                self._advance_htf(symbol)
            return None
        if tf in (self.cfg.entry_timeframe.upper(), "M1", "1MIN"):
            det = self._ltf.setdefault(symbol, AdaptiveNodeDetector(
                None, prominence_sigma=self.cfg.ltf_prominence_sigma, history_cap=self.cfg.ltf_history_cap))
            det.update(candle)
            if not evaluate:
                return None
            return self._evaluate_entry(symbol)
        raise ValueError(f"unsupported timeframe {timeframe}")

    def get_state(self, symbol: str) -> NDSSequenceState | None:
        return self._states.get(symbol)

    # ---------------------------------------------------------------- لگ: چندجمله‌ای LS + RF  [A5][C4][E3]
    def _fit_leg(self, symbol: str, candles: list[Candle], a: Node, b: Node, name: str) -> LegFit:
        key = (symbol, name, a.x_coord, b.x_coord, a.price, b.price)
        hit = self._leg_cache.get(key)
        if hit is not None:
            return hit
        i0 = max(0, min(len(candles) - 1, int(round(a.x_coord))))
        i1 = max(0, min(len(candles) - 1, int(round(b.x_coord))))
        if i1 <= i0:
            i1 = min(len(candles) - 1, i0 + 1)
        y = np.asarray([c.close for c in candles[i0:i1 + 1]], float)
        n = len(y)
        x = np.linspace(0.0, 1.0, n)
        deg, coef = _fit_poly_ls(x, y)                      # [A5] کمترین مربعات
        yhat = np.polyval(coef, x)
        resid = y - yhat                                    # ε_t = y_t - ŷ_t  [E1]
        rmse_poly = float(np.sqrt(np.mean(resid ** 2)))
        corrected, rmse_rf = yhat.copy(), rmse_poly
        if n >= self.cfg.rf_min_points:                     # [C4] RF روی خطا؛ آموزش فقط روی 80% اول زمانی (بدون look-ahead)
            cut = max(2, int(n * self.cfg.rf_train_frac))
            rf = RandomForestRegressor(n_estimators=self.cfg.rf_n_estimators,
                                       random_state=self.cfg.rf_random_state, n_jobs=1)
            rf.fit(x[:cut].reshape(-1, 1), resid[:cut])
            corrected = yhat + rf.predict(x.reshape(-1, 1))
            held = y[cut:] - corrected[cut:]
            rmse_rf = float(np.sqrt(np.mean(held ** 2))) if len(held) else rmse_poly
        fit = LegFit(name, a, b, i0, i1, int(deg), [float(c) for c in coef], rmse_poly, rmse_rf,
                     float(abs(b.price - a.price)), float(abs(corrected[-1] - corrected[0])))
        self._leg_cache[key] = fit
        if len(self._leg_cache) > 400:
            self._leg_cache.pop(next(iter(self._leg_cache)))
        return fit

    def _kalman(self, legs: list[LegFit], atr: np.ndarray) -> dict[str, Any]:
        """[E7] کالمن تطبیقی روی طول لگ‌ها؛ vol_rank = رتبه‌ی صدکی ATR در پایان هر لگ."""
        obs = [lg.length_obs for lg in legs]
        vr = [float(np.mean(atr[:lg.i1 + 1] <= atr[lg.i1])) for lg in legs]
        out = adaptive_geometry_filter(obs, vr, m=self.cfg.kalman_m, q0=self.cfg.kalman_q0, r0=self.cfg.kalman_r0,
                                       a=self.cfg.kalman_a, b=self.cfg.kalman_b, p0=self.cfg.kalman_p0)
        return {"obs": obs, "x": out["x"].tolist(), "gain": out["gain"].tolist(),
                "innovation": out["innovation"].tolist(), "Q": out["Q"].tolist(), "R": out["R"].tolist(),
                "persistence": out["persistence"].tolist()}

    def _geometry(self, legs: list[LegFit], k_len: dict[str, Any], atr: np.ndarray,
                  next_start_index: float | None = None) -> dict[str, Any]:
        """
        [E7 + «Vector State Extension» در nds-math-triaxial-lml]  L* = [Length, Direction, Velocity, Acceleration, Duration, Symmetry]ᵀ
          Length   = x_t از کالمن تطبیقی روی طول لگ‌ها (همان k_len)
          Direction= علامت جابه‌جایی آخرین لگ
          Velocity = طول/مدت هر لگ (قیمت بر کندل) ← با همان فیلتر تطبیقی فیلتر می‌شود
          Duration = تعداد کندل هر لگ ← با همان فیلتر تطبیقی فیلتر می‌شود (برای پیش‌بینی زمان)
          Acceleration = (v_i - v_{i-1}) / Duration_i
          Symmetry = S_t = |L_t - L̂_t| / L̂_t  با L̂_t = تخمین پیشین کالمن (= x_{t-1})
        احتمال بازه: interval_probability روی طول‌های واقعی گذشته با δ همان ناحیه‌ی پیش‌بینی. هیچ‌کدام وارد شرط‌های سیگنال نمی‌شود.
        """
        if not legs:
            return {}
        L = [lg.length_obs for lg in legs]
        D = [float(max(1, lg.i1 - lg.i0)) for lg in legs]
        V = [l / d for l, d in zip(L, D)]
        direction = [1 if lg.end.price > lg.start.price else -1 for lg in legs]
        acc = [0.0] + [(V[i] - V[i - 1]) / D[i] for i in range(1, len(legs))]
        prior = [None] + [k_len["x"][i - 1] for i in range(1, len(legs))]
        s_t = [0.0 if (pr_ is None or pr_ <= 0) else abs(L[i] - pr_) / pr_ for i, pr_ in enumerate(prior)]
        vr = [float(np.mean(atr[:lg.i1 + 1] <= atr[lg.i1])) for lg in legs]
        kw = dict(m=self.cfg.kalman_m, q0=self.cfg.kalman_q0, r0=self.cfg.kalman_r0, a=self.cfg.kalman_a,
                  b=self.cfg.kalman_b, p0=self.cfg.kalman_p0)
        kd = adaptive_geometry_filter(D, vr, **kw)
        kv = adaptive_geometry_filter(V, vr, **kw)
        vec = {"Length": float(k_len["x"][-1]), "Direction": int(direction[-1]), "Velocity": float(kv["x"][-1]),
               "Acceleration": float(acc[-1]), "Duration": float(kd["x"][-1]), "Symmetry": float(s_t[-1])}
        delta = max(legs[-1].rmse_rf, abs(k_len["innovation"][-1]))
        return {"vector": vec, "S_t": s_t, "lengths": L, "durations": D, "velocities": V,
                "interval_delta": float(delta),
                "interval_probability": interval_probability(vec["Length"], delta, np.asarray(L)),
                "n_samples": len(L),
                "next_leg_eta_index": (None if next_start_index is None else float(next_start_index + vec["Duration"]))}

    # ---------------------------------------------------------------- تحلیل 30 دقیقه
    def _advance_htf(self, symbol: str) -> NDSSequenceState | None:
        det = self._htf[symbol]
        candles = det.candles
        nodes = canonical_nodes(det.nodes)
        found = best_chain(nodes)
        if found is None or not candles:
            self._states.pop(symbol, None)
            self._record(symbol, candles, None, "no_valid_chain")
            return None
        chain, d = found
        state = self._build_state(symbol, chain, d, candles)
        self._states[symbol] = state
        self._record(symbol, candles, state, None)
        return state

    def _build_state(self, symbol: str, chain: list[Cycle], d: int, candles: list[Candle]) -> NDSSequenceState:
        cyc = chain[-1]
        atr = atr_series(candles, self.cfg.atr_period)
        last_close = float(candles[-1].close)
        legs: dict[str, LegFit] = {}
        legs["T1"] = self._fit_leg(symbol, candles, cyc.z, cyc.n1, "T1")            # Z -> N1
        if cyc.s1:
            legs["P1"] = self._fit_leg(symbol, candles, cyc.n1, cyc.s1, "P1")       # N1 -> S1
        if cyc.n2:
            legs["T2"] = self._fit_leg(symbol, candles, cyc.s1, cyc.n2, "T2")       # S1 -> N2
        if cyc.s2:
            legs["P2"] = self._fit_leg(symbol, candles, cyc.n2, cyc.s2, "P2")       # N2 -> S2
        if cyc.hook == "A" and cyc.n3:
            legs["T3"] = self._fit_leg(symbol, candles, cyc.s2, cyc.n3, "T3")       # S2 -> N3
        t_names = [k for k in ("T1", "T2", "T3") if k in legs]
        p_names = [k for k in ("P1", "P2") if k in legs]
        kT = self._kalman([legs[k] for k in t_names], atr)
        kP = self._kalman([legs[k] for k in p_names], atr) if p_names else {}

        zu, n1u = _u(cyc.z, d), _u(cyc.n1, d)
        geo = self._geometry([legs[k] for k in t_names], kT, atr, cyc.s2.x_coord if cyc.s2 else None)
        pr: dict[str, Any] = {}

        def zone(center_u: float, delta: float, clipped: bool) -> dict[str, Any]:
            a, b = sorted((d * (center_u - delta), d * (center_u + delta)))
            return {"center": d * center_u, "lo": a, "hi": b, "delta": delta, "clipped": clipped}

        # [C1] P(N_{n+1}) = P_retr + sgn·L*   با L* از کالمن؛ توالی به‌صورت حد بالا/پایین ناحیه اعمال می‌شود
        if cyc.s1:                                             # پیش‌بینی N2 بلافاصله پس از S1 (فقط T1 مشاهده شده)
            k1 = self._kalman([legs["T1"]], atr)
            dl = max(legs["T1"].rmse_rf, abs(k1["innovation"][-1]))
            c, cl = _bounded_center(_u(cyc.s1, d) + k1["x"][-1], dl, n1u, None)
            pr["n2"] = zone(c, dl, cl)
        armed = None
        if cyc.s2 and "T2" in legs:                            # پیش‌بینی N3 پس از S2 (T1,T2 مشاهده شده)
            kt2 = self._kalman([legs["T1"], legs["T2"]], atr)
            dl = max(legs["T2"].rmse_rf, abs(kt2["innovation"][-1]))
            c, cl = _bounded_center(_u(cyc.s2, d) + kt2["x"][-1], dl, _u(cyc.n2, d), None)
            pr["n3"] = zone(c, dl, cl)
            n3_ref = _u(cyc.n3, d) if cyc.n3 else c
            pr["terminal_864_A"] = terminal_level(cyc.z.price, d * n3_ref)    # [B3] 86.4% از Z تا N3
            pr["terminal_864_B"] = terminal_level(cyc.z.price, cyc.n2.price)  # هوک B: از Z تا بالاترین قله (N2)
            if cyc.stage == "S2":
                # هوک A در انتظار N3: تا وقتی قیمت زیر S2 نیامده state به‌روز و «آماده‌ی ورود» است
                if d * last_close > _u(cyc.s2, d):
                    armed = {
                        "kind": "A", "d": d, "e": d,
                        "side": Direction.SHORT if d == 1 else Direction.LONG,
                        "zone_lo": pr["n3"]["lo"], "zone_hi": pr["n3"]["hi"], "zone_center": pr["n3"]["center"],
                        "ref_price": cyc.n2.price,                 # توالی N3>N2  (F باید فراتر از N2 باشد)
                        "next_node_price": cyc.s2.price,           # «نود پیش‌رو» برای تارگت سوم
                        "z_price": cyc.z.price, "n2_price": cyc.n2.price, "s2_price": cyc.s2.price,
                        "origin_ts": cyc.s2.pivot_timestamp or cyc.s2.timestamp,
                        "anchor": f"A|{cyc.z.timestamp.isoformat()}|{cyc.s2.timestamp.isoformat()}",
                    }
            elif cyc.stage == "B_BOUNCE" and "P2" in legs:
                kp2 = self._kalman([legs["P1"], legs["P2"]], atr)
                dlb = max(legs["P2"].rmse_rf, abs(kp2["innovation"][-1]))
                lvl_u = d * pr["terminal_864_B"]
                c3, cl3 = _bounded_center(lvl_u, dlb, zu, _u(cyc.s2, d))
                pr["s3"] = zone(c3, dlb, cl3)
                armed = {
                    "kind": "B", "d": d, "e": -d,
                    "side": Direction.LONG if d == 1 else Direction.SHORT,
                    "zone_lo": pr["s3"]["lo"], "zone_hi": pr["s3"]["hi"], "zone_center": pr["s3"]["center"],
                    "ref_price": cyc.s2.price,                    # توالی S3<S2
                    "next_node_price": cyc.bounce.price,          # تارگت 3 هوک B: شکست اصلاحِ P2 (قله‌ی bounce)
                    "z_price": cyc.z.price, "n2_price": cyc.n2.price, "s2_price": cyc.s2.price,
                    "origin_ts": cyc.bounce.pivot_timestamp or cyc.bounce.timestamp,
                    "anchor": f"B|{cyc.z.timestamp.isoformat()}|{cyc.bounce.timestamp.isoformat()}",
                }
        armed_cycle = cyc
        # ---- [افزوده] هوک A: وقتی N3 تشکیل شد و S3 در حال تکمیل است، تحلیل برای ورود 1 دقیقه ارسال می‌شود.
        # در هوک صعودی این همان تکمیل S3 است و در هوک نزولی (آینه) تکمیل N3؛ معامله هم‌جهت با بازگشتِ هوک (Long در صعودی، Short در نزولی).
        # بعد از تشکیل N3 زنجیره به مقیاس بعد منتقل شده (cyc تازه فقط Z و N1 جدید را دارد) پس چرخه‌ی A در chain[-2] است.
        pc = chain[-2] if len(chain) >= 2 else None
        if armed is None and pc is not None and pc.hook == "A" and pc.n3 is not None and pc.s3 is None and cyc.stage == "N1":
            tl = [self._fit_leg(symbol, candles, pc.z, pc.n1, "T1"), self._fit_leg(symbol, candles, pc.s1, pc.n2, "T2"),
                  self._fit_leg(symbol, candles, pc.s2, pc.n3, "T3")]
            kt3 = self._kalman(tl, atr)
            dl3 = max(tl[2].rmse_rf, abs(kt3["innovation"][-1]))
            lvl_u = d * terminal_level(pc.z.price, pc.n3.price)         # [B3] 86.4% از Z تا N3 واقعی = محل S3
            c3, cl3 = _bounded_center(lvl_u, dl3, _u(pc.z, d), _u(pc.s2, d))   # توالی Z<S3<S2
            pr["s3_A"] = zone(c3, dl3, cl3)
            if d * last_close > _u(pc.z, d):
                armed = {
                    "kind": "A_S3", "d": d, "e": -d,
                    "side": Direction.LONG if d == 1 else Direction.SHORT,
                    "zone_lo": pr["s3_A"]["lo"], "zone_hi": pr["s3_A"]["hi"], "zone_center": pr["s3_A"]["center"],
                    "ref_price": pc.s2.price,                          # توالی S3<S2
                    "next_node_price": pc.s2.price,                    # تارگت 3: شکست نود پیش‌رو (S2) در مسیر بازگشت
                    "z_price": pc.z.price, "n2_price": pc.n2.price, "s2_price": pc.s2.price, "n3_price": pc.n3.price,
                    "origin_ts": pc.n3.pivot_timestamp or pc.n3.timestamp,
                    "anchor": f"A_S3|{pc.z.timestamp.isoformat()}|{pc.n3.timestamp.isoformat()}",
                    "kalman_T": kt3,
                    "geometry": self._geometry(tl, kt3, atr),
                }
                armed_cycle = pc
        return NDSSequenceState(symbol, d, cyc, len(chain), legs, kT, kP, pr, armed, last_close,
                                candles[-1].timestamp, geo, armed_cycle)

    # ---------------------------------------------------------------- ورود 1 دقیقه
    def _spread(self, symbol: str) -> float:
        try:
            return max(float(_get_broker_spread_price(symbol)), 0.0)
        except Exception:
            return 0.0

    def _poly_flag(self, candles: list[Candle], i0: int, i_now: int, e: int, v_f: float, tol_extra: float) -> dict:
        """
        [H1][A7] پرچم = تابع چندجمله‌ای که سطح نود را برمی‌گرداند: روی سقف‌های لگ آخر (فضای v) چندجمله‌ای LS می‌بندیم،
        باید نقطه‌ی بحرانی T'(x)=0 با T''(x)<0 (قله) داخل بازه وجود داشته باشد و مقدارش در نوار تلورانس
        (پوش خطای برازش + اسپرد) برابر سطح F باشد.
        """
        seg = candles[i0:i_now + 1]
        if len(seg) < 6:
            return {"ok": False, "reason": "short_window"}
        y = np.asarray([(c.high if e == 1 else -c.low) for c in seg], float)
        x = np.linspace(0.0, 1.0, len(y))
        deg, coef = _fit_poly_ls(x, y)
        resid = y - np.polyval(coef, x)
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        band = float(np.max(np.abs(resid)))        # نوار تلورانس = بزرگ‌ترین خطای برازش (پوش خطا) + اسپرد [H1: برابری با تلورانس]
        d1, d2 = np.polyder(coef, 1), np.polyder(coef, 2)
        peaks = []
        for r in np.roots(d1):
            if abs(r.imag) < 1e-9 and 0.0 < r.real < 1.0 and np.polyval(d2, r.real) < 0:
                peaks.append((float(np.polyval(coef, r.real)), float(r.real)))
        if not peaks:
            return {"ok": False, "reason": "no_critical_max", "rmse": rmse, "deg": deg}
        val, xr = max(peaks)
        tol = band + tol_extra
        return {"ok": abs(val - v_f) <= tol, "peak_value": val, "peak_x": xr, "rmse": rmse, "tol": tol, "deg": deg}

    def _evaluate_entry(self, symbol: str) -> list[NDSSignal] | None:
        state = self._states.get(symbol)
        det = self._ltf.get(symbol)
        if state is None or state.armed is None or det is None or not det.nodes:
            return None
        armed = state.armed
        candles = det.candles
        i_now = len(candles) - 1
        nodes = canonical_nodes(det.nodes)
        F = nodes[-1]
        if F.confirmed_index != i_now:        # فقط در کندلی که F همین‌حالا تایید شده (بدون look-ahead، هر F یک‌بار)
            return None
        e = int(armed["e"])
        vk = (lambda n: n.kind) if e == 1 else (lambda n: "LOW" if n.kind == "HIGH" else "HIGH")
        v = lambda n: e * n.price
        if vk(F) != "HIGH":
            return None
        idx = {id(n): k for k, n in enumerate(nodes)}
        highs = [n for n in nodes if vk(n) == "HIGH"]
        cond: dict[str, Any] = {k: None for k in (
            "htf_armed", "micro_123_sequence", "lows_above_origin", "origin_after_htf_anchor", "price_in_zone",
            "sequence_ok", "low_volume_spike", "poly_flag", "reward_risk_ok", "dva_lot_ok")}
        cond["htf_armed"] = True
        res: dict[str, Any] = {}
        if len(highs) >= 4 and highs[-1] is F:
            h1, h2, h3 = highs[-4], highs[-3], highs[-2]
            k1 = idx[id(h1)]
            # [nds-trading-strategy گام 1] هر سقف جدید باید بالاتر از قبلی باشد: 1<2<3<F  (F = شکستِ اسپایکی نود 3)
            cond["micro_123_sequence"] = v(h1) < v(h2) < v(h3) < v(F)
            if k1 >= 1 and cond["micro_123_sequence"]:
                L0 = nodes[k1 - 1]                                        # مبدأ لگ آخر (نود دوم از دو نود آخرِ لگ)
                l1, l2, l3 = nodes[k1 + 1], nodes[k1 + 3], nodes[k1 + 5]  # دره‌های بین سقف‌ها؛ l3 = Z میکروِ پرچم
                cond["lows_above_origin"] = all(v(x) > v(L0) for x in (l1, l2, l3))
                cond["origin_after_htf_anchor"] = (L0.pivot_timestamp or L0.timestamp) >= armed["origin_ts"]
                lo_v, hi_v = sorted((e * armed["zone_lo"], e * armed["zone_hi"]))
                cond["price_in_zone"] = v(F) >= lo_v                       # قیمت به ناحیه‌ی تحلیل رسیده
                res["zone_overshoot"] = v(F) > hi_v
                cond["sequence_ok"] = v(F) > e * armed["ref_price"]        # N3>N2 (هوک A) یا S3<S2 (هوک B)
                # --- حجم: Low Volume Spike در F  (اگر حجم موجود باشد)
                i_L0, i_F = int(round(L0.x_coord)), int(round(F.x_coord))
                vols = np.asarray([c.volume for c in candles[i_L0:i_F + 1]], float)
                if vols.size and np.any(vols > 0):
                    cond["low_volume_spike"] = bool(candles[i_F].volume <= np.median(vols))
                else:
                    cond["low_volume_spike"] = None
                # --- پرچم چندجمله‌ای
                spread = self._spread(symbol)
                pf = self._poly_flag(candles, int(round(l3.x_coord)), i_now, e, v(F), spread)   # پنجره‌ی پرچم: از Z میکرو تا الان (طول متغیر)
                cond["poly_flag"] = bool(pf["ok"])
                res["poly_flag"] = pf
                # --- C ماکرو = مجموع 3 C میکرو  [B2][B4][F3]  (فقط محاسبه/گزارش؛ 3 ریز‌چرخه = همان 1-2-3)
                lows_seq = [L0, l1, l2]
                R = [v(h) - v(lw) for h, lw in zip((h1, h2, h3), lows_seq)]
                C = [(1.0 - K_NDS) * r for r in R]
                res["c_micro"], res["r_micro"] = C, R
                res["c_macro"], res["r_macro"] = float(sum(C)), float(sum(R))
                res["macro_close_level"] = float(e * (v(L0) + sum(C)))    # [B4] P(t_n+k)=P(t_n)+C_macro
                # --- سطوح معامله
                side = armed["side"]
                entry = float(candles[-1].close)
                atr_l = compute_atr(candles[-120:])
                eps = spread + self.cfg.stop_buffer_atr * atr_l            # ε_vol [D1]
                ext = [h2.price, h3.price, F.price]          # آخرین 3 اکستریمِ سمت مخالف معامله [D1] (قله برای Short، دره برای Long)
                sl = stop_loss("short" if side == Direction.SHORT else "long", ext, eps)
                z_micro = l3.price                                          # تارگت 1: Z میکرو (بین نود 3 و F)
                t2 = terminal_level(L0.price, F.price)                      # تارگت 2: 86.4% دو نود آخر
                t3 = float(armed["next_node_price"])                        # تارگت 3: شکست نود پیش‌رو
                if armed["kind"] == "A":
                    final = terminal_level(armed["z_price"], F.price)       # تارگت نهایی: 86.4% از Z تا N3(=F)
                    final_lbl = "86.4% Z->N3"
                elif armed["kind"] == "A_S3":                               # [افزوده] پس از تکمیل S3 هوک A: هدف = شکست N3
                    final = float(armed["n3_price"])                    # تنها تارگتِ این پوزیشن: شکست N3 (تارگت‌های قبلی اعمال نمی‌شود)
                    final_lbl = "break of N3"
                else:                                                       # هوک B: 86.4% از N2 تا S3(=F)  [B3]
                    final = terminal_level(armed["n2_price"], F.price)
                    final_lbl = "86.4% N2->S3"
                sgn = 1.0 if side == Direction.LONG else -1.0
                if armed["kind"] == "A_S3":
                    tg = [("Target: " + final_lbl, final)]
                else:
                    tg = [("T1 micro-Z", z_micro), ("T2 86.4% last-2-nodes", t2), ("T3 next-node", t3), ("Final " + final_lbl, final)]
                targets = [{"label": a, "price": float(b), "profit_ok": bool(sgn * (b - entry) > 0)} for a, b in tg]
                profit_final = sgn * (final - entry) > 0 and (sgn * (entry - sl) > 0)
                rr = reward_risk(entry, final, sl) if profit_final else 0.0
                cond["reward_risk_ok"] = bool(profit_final and rr >= self.cfg.min_reward_risk)
                res.update({"entry": entry, "stop": sl, "eps_vol": eps, "rr": rr, "targets": targets,
                            "L0": L0, "h1": h1, "h2": h2, "h3": h3, "l1": l1, "l2": l2, "l3": l3})
                lot = 0.0
                if profit_final:
                    lot = self.calc_dva_position_size(entry, sl, final, F.price, self._spread(symbol), candles)
                cond["dva_lot_ok"] = lot > 0
                res["lot"] = lot
        gating = {k: v_ for k, v_ in cond.items() if k != "low_volume_spike" and (k != "poly_flag" or self.cfg.require_poly_flag)}
        if cond.get("low_volume_spike") is not None and self.cfg.require_low_volume_spike:
            gating["low_volume_spike"] = cond["low_volume_spike"]
        failed = [k for k, ok in gating.items() if not ok]
        self.attempt_log.append({"timestamp": candles[-1].timestamp, "kind": armed["kind"], "F": F.price,
                                 "conditions": dict(cond), "failed": failed, "false": [k for k, v_ in cond.items() if v_ is False], "anchor": armed["anchor"]})
        if failed:
            self.last_rejections[armed["kind"]] = failed[0]
            return None
        dedupe_key = (symbol, armed["kind"], armed["side"].value, armed["anchor"], F.pivot_timestamp.isoformat() if F.pivot_timestamp else '')  # هر F فقط یک‌بار؛ F بالاتر = ستاپ جدید
        if self.cfg.dedupe_signals and dedupe_key in self._signaled:
            self.last_rejections[armed["kind"]] = "duplicate"
            return None
        self._signaled[dedupe_key] = True
        side = armed["side"]
        sig = NDSSignal(
            symbol=symbol, timeframe=self.cfg.entry_timeframe, direction=side, entry_price=res["entry"],
            stop_loss=res["stop"], take_profit_z=res["targets"][-1]["price"], risk_reward=float(res["rr"]),
            lot_size=float(res["lot"]),
            cycle_polarity=CyclePolarity.NEGATIVE if side == Direction.SHORT else CyclePolarity.POSITIVE,
            open_cycles=self._htf[symbol].open_cycles, confirmations=dict(cond),
            math_metrics={"c_macro": res["c_macro"], "r_macro": res["r_macro"], "macro_close_level": res["macro_close_level"],
                          "eps_vol": res["eps_vol"], "zone_lo": armed["zone_lo"], "zone_hi": armed["zone_hi"],
                          "zone_center": armed["zone_center"], "F": F.price,
                          "poly_peak": float(res["poly_flag"].get("peak_value", 0.0))},
            timestamp=candles[-1].timestamp, hook_type=armed["kind"], targets=res["targets"],
            notes=[f"[NDS] هوک {armed['kind']} | {side.value} | ورود {res['entry']:.5f} SL {res['stop']:.5f} RR {res['rr']:.2f}"],
        )
        geo_ = armed.get("geometry") or state.geometry or {}
        vec_ = geo_.get("vector", {})
        sig.math_metrics.update({f"L_star_{k.lower()}": float(v_) for k, v_ in vec_.items()})
        sig.math_metrics.update({"S_t": float(vec_.get("Symmetry", 0.0)),
                                 "interval_probability": float(geo_.get("interval_probability", float("nan"))),
                                 "interval_delta": float(geo_.get("interval_delta", float("nan")))})
        cyc = state.armed_cycle or state.cycle
        sig.chart_annotations = {
            "htf_nodes": {k: self._ser(getattr(cyc, k)) for k in ("z", "n1", "s1", "n2", "s2", "bounce", "s3", "n3")},
            "predictions": state.predictions, "armed": {k: (v_.value if isinstance(v_, Direction) else v_) for k, v_ in armed.items() if k not in ("origin_ts", "kalman_T", "geometry")}, "geometry": geo_,
            "ltf_nodes": {k: self._ser(res[k]) for k in ("L0", "h1", "l1", "h2", "l2", "h3", "l3")} | {"F": self._ser(F)},
            "targets": res["targets"], "entry": res["entry"], "stop": res["stop"], "overshoot": res.get("zone_overshoot", False),
            "c_micro": res["c_micro"], "kalman_T": armed.get("kalman_T", state.kalman_T), "kalman_P": state.kalman_P,
            "poly_flag": res["poly_flag"], "e": e, "d": armed["d"],
        }
        if self.cfg.render_signal_chart:
            try:
                import nds_charts
                sig.chart_image_path = nds_charts.render_signal_charts(
                    sig, self._htf[symbol].candles, candles, self.cfg.chart_output_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("chart rendering failed: %s", exc)
        return [sig]

    @staticmethod
    def _ser(n: Node | None) -> dict[str, Any] | None:
        if n is None:
            return None
        return {"kind": n.kind, "price": float(n.price), "index": int(round(n.x_coord)),
                "confirmed_index": int(n.confirmed_index),
                "pivot_timestamp": (n.pivot_timestamp or n.timestamp).isoformat()}

    # ---------------------------------------------------------------- DVA-AR [dva-ar-risk-management]
    def calc_dva_position_size(self, entry: float, stop: float, take_profit: float, reversal_level: float,
                               spread_price: float, ltf_candles: list[Candle]) -> float:
        """حجم با DVA-AR: σ از یانگ-ژانگ واقعی (نه ATR)، فاصله‌ی ریسک = max(SL, tail)+اسپرد، ضریب نزدیکی به تارگت با P_rev."""
        sigma = None
        n = self.dva_engine.cfg.yz_window
        if len(ltf_candles) >= n + 1:
            c = ltf_candles[-(n + 1):]
            try:
                sigma = yang_zhang_sigma([x.open for x in c], [x.high for x in c], [x.low for x in c],
                                         [x.close for x in c], n)
            except ValueError:
                sigma = None
        sizing = self.dva_engine.size_trade(
            entry=entry, stop_loss=stop, sigma_yz=sigma, spread_price=spread_price, take_profit=take_profit,
            reversal_level=reversal_level, current_drawdown_pct=self.dva_engine.current_drawdown_pct,
            loss_to_recover=self.dva_engine.loss_to_recover)
        self.last_sizing_reason = sizing.reason
        self.last_sizing_details = {"reason": sizing.reason, "base_risk": sizing.base_risk, "adr_risk": sizing.adr_risk,
                                    "proximity_scale": sizing.proximity_scale, "total_risk": sizing.total_risk,
                                    "stop_distance": sizing.stop_distance, "raw_lot": sizing.raw_lot, "lot": sizing.lot}
        return float(sizing.lot)

    # ---------------------------------------------------------------- لاگ / ذخیره‌سازی
    def _record(self, symbol, candles, state, rejection) -> None:
        self.diagnostic_history.append({
            "timestamp": candles[-1].timestamp.isoformat() if candles else None, "bars": len(candles),
            "stage": state.cycle.stage if state else "waiting", "hook": state.cycle.hook if state else None,
            "scale": state.cycle.scale if state else None, "armed": (state.armed or {}).get("kind") if state else None,
            "rejection": rejection})
        if len(self.diagnostic_history) > 5000:
            del self.diagnostic_history[:-5000]

    def save_runtime_state(self, file_path: str) -> None:
        """کندل‌ها + کلیدهای dedupe؛ نودیاب و state در load با بازپخش بازسازی می‌شوند (قطعی و بدون وابستگی به pickle)."""
        cd = lambda c: {"t": c.timestamp.isoformat(), "o": c.open, "h": c.high, "l": c.low, "c": c.close, "v": c.volume}
        payload = {"version": 13,
                   "htf": {s: [cd(c) for c in d.candles] for s, d in self._htf.items()},
                   "ltf": {s: [cd(c) for c in d.candles] for s, d in self._ltf.items()},
                   "signaled": [list(k) for k in self._signaled]}
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        with open(file_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(file_path + ".tmp", file_path)

    def load_runtime_state(self, file_path: str) -> bool:
        if not os.path.exists(file_path):
            return False
        with open(file_path, "r", encoding="utf-8") as f:
            p = json.load(f)
        mk = lambda x: Candle(datetime.fromisoformat(x["t"]), x["o"], x["h"], x["l"], x["c"], x["v"])
        self._htf, self._ltf, self._states = {}, {}, {}
        for s, rows in p.get("htf", {}).items():
            det = self._htf.setdefault(s, AdaptiveNodeDetector(None, prominence_sigma=self.cfg.node_prominence_sigma))
            for r in rows:
                det.update(mk(r))
            self._advance_htf(s)
        for s, rows in p.get("ltf", {}).items():
            det = self._ltf.setdefault(s, AdaptiveNodeDetector(
                None, prominence_sigma=self.cfg.ltf_prominence_sigma, history_cap=self.cfg.ltf_history_cap))
            for r in rows:
                det.update(mk(r))
        self._signaled = {tuple(k): True for k in p.get("signaled", [])}
        return True

    async def dispatch_signal(self, signal: NDSSignal) -> None:
        await asyncio.gather(*(s.send(signal) for s in self.sinks), return_exceptions=True)
