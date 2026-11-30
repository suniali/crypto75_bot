from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone as dt_tz
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from bot_app.models import TradeDecisionLog
from bot_app.services.mt5_service import (
    GLOBAL_NETWORK_GUARD,
    fetch_mt5_rates_guarded,
    start_mt5_connection,
    stop_mt5_connection,
)
from bot_app.services.notification_service import enqueue_signal_for_notification

TF_MINUTES: Dict[str, int] = {
    "M1": 1,
    "M5": 5,
    "M10": 10,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

# نقشه تایم‌فریم‌های روند (HTF) برای هر تایم‌فریم ورود (LTF)
TREND_TFS_FOR: Dict[str, List[str]] = {
    "M1": ["M30", "H1", "H4"],
    "M5": ["H1", "H4"],
    "M15": ["H1", "H4"],
    "M30": ["H4", "D1"],
    "H1": ["H4", "D1"],
}

# سازگاری عقب‌رو (پایین‌ترین تایم روند برای هر LTF)
HTF_FOR: Dict[str, str] = {
    ltf: tfs[0] for ltf, tfs in TREND_TFS_FOR.items() if tfs
}
logger = logging.getLogger("NDS_Core")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def persist_analysis_log(
    record: Dict[str, Any],
    log_file: str = "logs/nds_analysis_trace.jsonl",
) -> None:
    """ثبت و ذخیره کامل جزئیات تحلیل و سیگنال در لاگر و فایل JSONL."""
    try:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        enriched = {
            "logged_at_utc": datetime.now(dt_tz.utc).isoformat(),
            **record,
        }
        logger.info("NDS_ANALYSIS_LOG | %s", json.dumps(enriched, ensure_ascii=False, default=str))
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(enriched, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:
        logger.warning("Failed to persist NDS analysis log: %s", exc)


def get_shared_rf_model_path(symbol: str) -> str:
    # اگر مسیر مستقیم مشخص شده بود، همان را برگردان؛ در غیر این صورت بر اساس نماد یک مسیر استاندارد بساز
    custom_path = os.getenv("NDS_RF_MODEL_PATH", "").strip()
    if custom_path:
        return custom_path
    models_dir = os.getenv("NDS_MODELS_DIR", "models").strip() or "models"
    clean_symbol = symbol.strip().upper().replace("/", "_")
    return os.path.join(models_dir, f"nds_rf_{clean_symbol}.pkl")


@dataclass
class NDSSignal:
    symbol: str
    htf: str
    ltf: str
    direction: str  # "BUY" یا "SELL"
    htf_trend: str  # "BULLISH" یا "BEARISH"
    timestamp: pd.Timestamp
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    rr_ratio: float
    hurst: float
    fractal_dimension: float
    symmetry_deviation: float
    kalman_leg_length: float
    rf_corrected_leg_length: float
    displacement_atr_ratio: float
    hook_type: str = "TYPE_A"
    cycle_phase: str = "RALLY2_F_TO_Z_T"
    flag_transition: str = "123FLAG_CONFIRMED"
    low_volume_spike_at_f: bool = False
    lml_tail_risk: float = 0.0
    nsi_score: float = 0.0
    tp1_source: str = "BELOW_N3_PULLBACK_LOW"
    tp2_source: str = "BELOW_NODE1_PULLBACK"
    node123_exit_level: Optional[float] = None
    htf_scenario: str = "123_STRUCTURE"
    hook_sequence_trace: List[str] = field(default_factory=list)
    analysis_log: Dict[str, Any] = field(default_factory=dict)
    nodes: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    htf_nodes: Dict[str, Tuple[int, float]] = field(default_factory=dict)


def fetch_mt5_rates(
    symbol: str,
    timeframe: int | str,
    count: int = 3000,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
) -> pd.DataFrame:
    """دریافت ایمن کندل‌های OHLCV از طریق سرویس مرکزی mt5_service و گارد شبکه."""
    return fetch_mt5_rates_guarded(
        symbol=symbol,
        timeframe=timeframe,
        count=count,
        login=login,
        password=password,
        server=server,
    )


def dispatch_signal_via_notification_service(
    signal: NDSSignal,
    calculated_volume: float = 0.0,
    risk_amount_usd: float = 0.0,
    risk_percentage: float = 1.0,
) -> int:
    """ثبت سیگنال تاییدشده به همراه تمام لاگ‌های تحلیل در TradeDecisionLog و ارسال به صف notification_service."""
    confidence = float(np.clip(1.0 - float(signal.symmetry_deviation), 0.05, 0.99))
    features_snapshot = {
        "strategy_type": "NDS_DAY_TRADE",
        "symbol": signal.symbol,
        "timeframe": signal.ltf,
        "htf": signal.htf,
        "htf_trend": signal.htf_trend,
        "htf_scenario": signal.htf_scenario,
        "hook_sequence_trace": signal.hook_sequence_trace,
        "side": signal.direction,
        "entry_price": signal.entry_price,
        "stop_loss": signal.stop_loss,
        "tp1": signal.take_profit_1,
        "tp2": signal.take_profit_2,
        "take_profit": signal.take_profit_2,
        "tp1_source": signal.tp1_source,
        "tp2_source": signal.tp2_source,
        "node123_exit_level": signal.node123_exit_level,
        "exit_rule": "NODE_123_FINAL_EXIT_ALWAYS",
        "rr": signal.rr_ratio,
        "hurst": signal.hurst,
        "fractal_dimension": signal.fractal_dimension,
        "symmetry_error": signal.symmetry_deviation,
        "kalman_leg_length": signal.kalman_leg_length,
        "rf_corrected_leg_length": signal.rf_corrected_leg_length,
        "displacement_atr_ratio": signal.displacement_atr_ratio,
        "hook_type": signal.hook_type,
        "cycle_phase": signal.cycle_phase,
        "flag_transition": signal.flag_transition,
        "low_volume_spike_at_f": signal.low_volume_spike_at_f,
        "lml_tail_risk": signal.lml_tail_risk,
        "nsi_score": signal.nsi_score,
        "calculated_volume": calculated_volume,
        "risk_amount_usd": risk_amount_usd,
        "risk_percentage": risk_percentage,
        "signal_timestamp": str(signal.timestamp),
        "analysis_log": signal.analysis_log,
    }

    log_entry = TradeDecisionLog.objects.create(
        symbol=signal.symbol,
        action=signal.direction,
        ai_confidence=confidence,
        features_snapshot=features_snapshot,
        notification_status="pending",
    )
    persist_analysis_log(
        {
            "event": "SIGNAL_DISPATCHED",
            "trade_decision_log_id": log_entry.id,
            "symbol": signal.symbol,
            "htf": signal.htf,
            "ltf": signal.ltf,
            "direction": signal.direction,
            "htf_trend": signal.htf_trend,
            "htf_scenario": signal.htf_scenario,
            "hook_type": signal.hook_type,
            "entry_price": signal.entry_price,
            "stop_loss": signal.stop_loss,
            "tp1": signal.take_profit_1,
            "tp2": signal.take_profit_2,
            "node123_exit_level": signal.node123_exit_level,
            "analysis_log": signal.analysis_log,
        }
    )
    enqueue_signal_for_notification(log_entry.id)
    logger.info(
        "سیگنال NDS در TradeDecisionLog (#%s) ثبت و وارد صف notification_service شد.",
        log_entry.id,
    )
    return log_entry.id


def load_mt5_1m_csv_and_resample_m30(csv_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """خواندن دیتای ۱ دقیقه CSV و ساخت خودکار تایم‌فریم ۳۰ دقیقه (M30)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"فایل دیتا یافت نشد: {csv_path}")

    with open(csv_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    first_token = first_line.split(",")[0].strip() if first_line else ""
    has_header = not (len(first_token) >= 8 and first_token[:4].isdigit())

    if has_header:
        raw = pd.read_csv(csv_path)
        cols_lower = {c.lower().strip(): c for c in raw.columns}
        if "date" in cols_lower and "time" in cols_lower:
            dt_series = pd.to_datetime(
                raw[cols_lower["date"]].astype(str).str.strip()
                + " "
                + raw[cols_lower["time"]].astype(str).str.strip(),
                errors="coerce",
            )
        else:
            t_col = next(
                (cols_lower[k] for k in ["timestamp", "datetime", "time", "date"] if k in cols_lower),
                None,
            )
            if t_col is None:
                raise ValueError("ستون تاریخ/زمان در فایل CSV شناسایی نشد.")
            dt_series = pd.to_datetime(raw[t_col], errors="coerce")

        df_m1 = pd.DataFrame(
            {
                "open": raw[cols_lower["open"]].astype(float).to_numpy(),
                "high": raw[cols_lower["high"]].astype(float).to_numpy(),
                "low": raw[cols_lower["low"]].astype(float).to_numpy(),
                "close": raw[cols_lower["close"]].astype(float).to_numpy(),
                "volume": raw[cols_lower.get("volume", cols_lower.get("tick_volume", ""))]
                .astype(float)
                .to_numpy()
                if ("volume" in cols_lower or "tick_volume" in cols_lower)
                else np.zeros(len(raw), dtype=float),
            },
            index=dt_series,
        )
    else:
        raw = pd.read_csv(
            csv_path,
            header=None,
            names=["date", "time", "open", "high", "low", "close", "volume"],
        )
        dt_series = pd.to_datetime(
            raw["date"].astype(str).str.strip() + " " + raw["time"].astype(str).str.strip(),
            format="%Y.%m.%d %H:%M",
            errors="coerce",
        )
        if dt_series.isna().all():
            dt_series = pd.to_datetime(
                raw["date"].astype(str).str.strip() + " " + raw["time"].astype(str).str.strip(),
                errors="coerce",
            )

        df_m1 = pd.DataFrame(
            {
                "open": raw["open"].astype(float).to_numpy(),
                "high": raw["high"].astype(float).to_numpy(),
                "low": raw["low"].astype(float).to_numpy(),
                "close": raw["close"].astype(float).to_numpy(),
                "volume": raw["volume"].fillna(0.0).astype(float).to_numpy(),
            },
            index=dt_series,
        )

    df_m1 = df_m1[~df_m1.index.isna()]
    df_m1 = df_m1[~df_m1.index.duplicated(keep="last")]
    df_m1.sort_index(inplace=True)

    df_m30 = (
        df_m1.resample("30min", label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )

    return df_m30, df_m1


class AdaptiveKalmanLegEstimator:
    def __init__(self, initial_leg: float = 1.0, process_var: float = 0.05, meas_var: float = 0.25) -> None:
        self.state_est: float = max(initial_leg, 1e-6)
        self.error_cov: float = 1.0
        self.base_q: float = process_var
        self.base_r: float = meas_var
        self.prev_innovation: float = 0.0

    def update(self, observed_leg: float, atr: float, hurst: float) -> Tuple[float, float]:
        obs = max(float(observed_leg), 1e-9)
        atr_safe = max(float(atr), 1e-9)

        innovation_pred = obs - self.state_est
        error_persistence = min(abs(innovation_pred * self.prev_innovation) / (atr_safe ** 2), 3.0)
        trend_boost = 1.0 + max(hurst - 0.5, 0.0) * 2.0

        q_t = self.base_q * trend_boost * (1.0 + error_persistence)
        r_t = self.base_r * (1.0 + max(0.5 - hurst, 0.0) * 1.5)

        pred_state = self.state_est
        pred_cov = self.error_cov + q_t

        innovation = obs - pred_state
        kalman_gain = float(np.clip(pred_cov / (pred_cov + r_t), 0.05, 0.95))

        updated_state = pred_state + kalman_gain * innovation
        self.state_est = max(float(updated_state), 1e-9)
        self.error_cov = (1.0 - kalman_gain) * pred_cov
        self.prev_innovation = innovation

        return self.state_est, abs(innovation) / max(self.state_est, 1e-9)


class ClassicNeuralResidualCorrector:
    """شبکه عصبی کلاسیک برای اصلاح خطای باقیمانده با فرمول theta <- theta - eta * (dL / dtheta)."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        epochs: int = 25,
        max_samples: int = 1000,
        model_path: str = "models/nds_rf_model.pkl",
    ) -> None:
        self.eta: float = float(learning_rate)
        self.epochs: int = int(epochs)
        self.max_samples: int = int(max_samples)
        self.model_path: str = model_path
        self.features_buf: List[np.ndarray] = []
        self.residuals_buf: List[float] = []
        # 6 ویژگی ورودی + 1 بایاس = 7 پارامتر theta
        self.theta: np.ndarray = np.zeros(7, dtype=float)
        self._try_load_model()

    def _try_load_model(self) -> None:
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, "rb") as f:
                    payload = pickle.load(f)
                theta_loaded = payload.get("theta")
                if theta_loaded is not None and len(theta_loaded) == len(self.theta):
                    self.theta = np.asarray(theta_loaded, dtype=float)
                self.features_buf = [np.asarray(x, dtype=float) for x in payload.get("features_buf", [])]
                self.residuals_buf = [float(r) for r in payload.get("residuals_buf", [])]
            except Exception:
                pass

    def save_model(self) -> None:
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(
                {
                    "theta": self.theta,
                    "features_buf": [x.tolist() for x in self.features_buf[-300:]],
                    "residuals_buf": self.residuals_buf[-300:],
                },
                f,
            )

    @staticmethod
    def _augment_features(feat: List[float]) -> np.ndarray:
        arr = np.asarray(feat, dtype=float)
        scale = np.array([10.0, 1.0, 0.05, 1.0, 5.0, 1.0], dtype=float)
        normed = np.clip(arr / np.maximum(scale, 1e-9), -10.0, 10.0)
        return np.append(normed, 1.0)

    def predict_residual(self, feat: List[float]) -> float:
        x = self._augment_features(feat)
        return float(np.dot(self.theta, x))

    def _train_step(self, x: np.ndarray, target_residual: float) -> float:
        pred = float(np.dot(self.theta, x))
        error = float(target_residual - pred)
        # مشتق L = 0.5 * (y - theta^T x)^2 نسبت به theta برابر است با: dL/dtheta = -error * x
        grad_theta = -error * x
        grad_norm = float(np.linalg.norm(grad_theta))
        if grad_norm > 5.0:
            grad_theta = grad_theta * (5.0 / grad_norm)
        # فرمول کلاسیک: theta <- theta - eta * (dL / dtheta)
        self.theta = self.theta - self.eta * grad_theta
        return 0.5 * (error ** 2)

    def observe_and_predict(
        self,
        geom_pred_leg: float,
        actual_leg: float,
        hurst: float,
        atr_norm: float,
        nsi_score: float,
        vol_ratio: float,
        lml_risk: float,
    ) -> float:
        feat = [
            float(geom_pred_leg),
            float(hurst),
            float(atr_norm),
            float(nsi_score),
            float(vol_ratio),
            float(lml_risk),
        ]
        residual = float(actual_leg - geom_pred_leg)
        x_curr = self._augment_features(feat)

        if len(self.features_buf) > 0:
            recent_x = self.features_buf[-min(len(self.features_buf), 32):]
            recent_r = self.residuals_buf[-min(len(self.residuals_buf), 32):]
            for _ in range(max(1, self.epochs // 5)):
                for x_prev, r_prev in zip(recent_x, recent_r):
                    self._train_step(x_prev, r_prev)

        pred_res = self.predict_residual(feat)

        self.features_buf.append(x_curr)
        self.residuals_buf.append(residual)
        if len(self.features_buf) > self.max_samples:
            overflow = len(self.features_buf) - self.max_samples
            del self.features_buf[:overflow]
            del self.residuals_buf[:overflow]

        return max(float(geom_pred_leg + pred_res), 1e-6)


class NDSAnalyzer:
    FIB_CYCLE_RATIO = 0.864
    MIN_DISPLACEMENT_ATR = 1.5
    MAX_SYMMETRY_DEVIATION = 0.45
    MIN_RR = 2.0

    def __init__(self, model_path: str = "models/nds_rf_model.pkl") -> None:
        self.kalman = AdaptiveKalmanLegEstimator()
        self.nn_corrector = ClassicNeuralResidualCorrector(model_path=model_path)
        self.last_confirmed_flag: Optional[Dict[str, object]] = None
        self.last_analysis_log: Dict[str, Any] = {}

    @staticmethod
    def build_continuous_trend_and_pullback_functions(
        t_start: float,
        val_start: float,
        t_mid: float,
        val_mid: float,
        t_end: float,
        val_end: float,
    ) -> Dict[str, Any]:
        """
        ساخت توابع صریح روند T_i(t) و اصلاح P_i(t) با اعمال مستقیم شرط پیوستگی:
        T_i(t_end) = P_i(t_start)
        """
        dt_trend = max(float(t_mid - t_start), 1e-9)
        slope_t = (float(val_mid) - float(val_start)) / dt_trend
        alpha_0 = float(val_start) - slope_t * float(t_start)
        alpha_1 = slope_t

        def trend_fn(t: float) -> float:
            return float(alpha_0 + alpha_1 * float(t))

        # اعمال مستقیم شرط پیوستگی در نقطه اتصال t_mid
        val_at_join = trend_fn(t_mid)
        dt_pull = max(float(t_end - t_mid), 1e-9)
        slope_p = (float(val_end) - val_at_join) / dt_pull
        beta_0 = val_at_join - slope_p * float(t_mid)
        beta_1 = slope_p

        def pullback_fn(t: float) -> float:
            return float(beta_0 + beta_1 * float(t))

        return {
            "T_i": trend_fn,
            "P_i": pullback_fn,
            "alpha": (round(alpha_0, 6), round(alpha_1, 6)),
            "beta": (round(beta_0, 6), round(beta_1, 6)),
            "continuity_diff": abs(trend_fn(t_mid) - pullback_fn(t_mid)),
        }

    @staticmethod
    def decompose_fractal_and_symmetrical_trend(
        leg_length: float,
        duration_bars: float,
        max_levels: int = 3,
    ) -> Dict[str, Any]:
        """
        تقسیم بازگشتی روند به ۳ زیرروند با مقیاس زمانی دقیق tau / 3^k
        و تجزیه روند متقارن به ۳ بخش مساوی (T / 3).
        """
        t_val = float(leg_length)
        equal_three_parts = [round(t_val / 3.0, 6)] * 3
        tau_base = max(float(duration_bars), 1.0)
        time_scales = {
            f"k={k}": round(tau_base / (3 ** k), 6)
            for k in range(max_levels + 1)
        }
        return {
            "equal_three_parts_T_over_3": equal_three_parts,
            "fractal_time_scales_tau_over_3k": time_scales,
            "sub_trend_count_per_level": 3,
        }

    @staticmethod
    def compute_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
        """تبدیل OHLC به کندل‌های Heikin Ashi جهت حذف نویز و استخراج نودهای تمیز."""
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=["open", "high", "low", "close"])

        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)

        ha_close = (o + h + l + c) / 4.0
        ha_open = np.empty(len(df), dtype=float)
        ha_open[0] = (o[0] + c[0]) / 2.0
        for i in range(1, len(df)):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

        ha_high = np.maximum.reduce([h, ha_open, ha_close])
        ha_low = np.minimum.reduce([l, ha_open, ha_close])

        return pd.DataFrame(
            {"open": ha_open, "high": ha_high, "low": ha_low, "close": ha_close},
            index=df.index,
        )

    @staticmethod
    def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        high = df["high"]
        low = df["low"]
        prev_close = df["close"].shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        return tr.rolling(period, min_periods=1).mean()

    @staticmethod
    def compute_hurst(series: np.ndarray, max_lag: int = 20) -> float:
        clean = np.asarray(series, dtype=float)
        clean = clean[~np.isnan(clean)]
        if len(clean) < max_lag + 5:
            return 0.5

        lags = np.arange(2, max_lag + 1)
        tau = []
        for lag in lags:
            diff = clean[lag:] - clean[:-lag]
            std_val = np.std(diff)
            tau.append(std_val if std_val > 1e-12 else 1e-12)

        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return float(np.clip(poly[0], 0.05, 0.95))

    @staticmethod
    def compute_lml_tail_risk(returns: np.ndarray, alpha: float = 1.35) -> float:
        r = np.asarray(returns, dtype=float)
        r = r[~np.isnan(r)]
        if len(r) < 15:
            return 0.15
        abs_r = np.abs(r)
        scale = float(np.median(abs_r)) + 1e-9
        extreme_ratio = float(np.mean(abs_r > 2.5 * scale))
        kurt_proxy = float(np.mean((abs_r / scale) ** alpha))
        tail_score = np.clip(0.5 * extreme_ratio + 0.08 * np.log1p(kurt_proxy), 0.01, 0.99)
        return round(float(tail_score), 3)

    @staticmethod
    def compute_node_symmetry_index(leg1: float, leg2: float, dur1: int, dur2: int) -> float:
        p_ratio = min(leg1, leg2) / max(leg1, leg2, 1e-9)
        d1 = max(int(dur1), 1)
        d2 = max(int(dur2), 1)
        t_ratio = min(d1, d2) / max(d1, d2)
        nsi = 0.7 * p_ratio + 0.3 * t_ratio
        return round(float(np.clip(nsi, 0.0, 1.0)), 3)

    @classmethod
    def find_swings(
        cls, df: pd.DataFrame, left: int = 3, right: int = 3, use_heikin_ashi: bool = True
    ) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
        """استخراج نودهای سوینگ تمیز بر پایه کندل‌های Heikin Ashi برای جلوگیری از نویز کندل‌های خام."""
        src = cls.compute_heikin_ashi(df) if use_heikin_ashi else df
        if len(src) < left + right + 1:
            return [], []

        highs = src["high"].to_numpy(dtype=float)
        lows = src["low"].to_numpy(dtype=float)
        min_prominence = float(cls.compute_atr(src, period=14).iloc[-1]) * 0.25 if len(src) >= 14 else 0.0

        raw_highs: List[Tuple[int, float]] = []
        raw_lows: List[Tuple[int, float]] = []

        n = len(src)
        for i in range(left, n - right):
            win_h = highs[i - left : i + right + 1]
            win_l = lows[i - left : i + right + 1]
            if highs[i] == np.max(win_h):
                local_base = min(np.min(win_h[:left]), np.min(win_h[left + 1 :]))
                if (highs[i] - local_base) >= min_prominence:
                    raw_highs.append((i, float(highs[i])))
            if lows[i] == np.min(win_l):
                local_top = max(np.max(win_l[:left]), np.max(win_l[left + 1 :]))
                if (local_top - lows[i]) >= min_prominence:
                    raw_lows.append((i, float(lows[i])))

        swing_highs: List[Tuple[int, float]] = []
        for idx_h, val_h in raw_highs:
            if swing_highs and abs(val_h - swing_highs[-1][1]) <= 1e-9:
                continue
            swing_highs.append((idx_h, val_h))

        swing_lows: List[Tuple[int, float]] = []
        for idx_l, val_l in raw_lows:
            if swing_lows and abs(val_l - swing_lows[-1][1]) <= 1e-9:
                continue
            swing_lows.append((idx_l, val_l))

        return swing_highs, swing_lows

    @classmethod
    def locate_end_of_flag_node(
        cls,
        df: pd.DataFrame,
        start_idx: int,
        direction: str,
        use_heikin_ashi: bool = True,
    ) -> Optional[Tuple[int, float]]:
        """شماره‌گذاری نود در انتهای فلگ پس از تکمیل فاز اصلاح/اسپایک."""
        src = cls.compute_heikin_ashi(df) if use_heikin_ashi else df
        if start_idx < 0 or start_idx >= len(src):
            return None

        seg = src.iloc[start_idx:]
        if len(seg) == 0:
            return None

        if direction == "BUY":
            rel = int(np.argmin(seg["low"].to_numpy(dtype=float)))
            end_idx = start_idx + rel
            return end_idx, float(src["low"].iloc[end_idx])

        rel = int(np.argmax(seg["high"].to_numpy(dtype=float)))
        end_idx = start_idx + rel
        return end_idx, float(src["high"].iloc[end_idx])

    @staticmethod
    def fit_polynomial_least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """حل مستقیم مسئله کمترین مربعات با فرمول ماتریسی: alpha_hat = (X^T * X)^(-1) * X^T * y."""
        xtx = X.T @ X
        # افزودن رگولاریزیشن بسیار کوچک روی قطر برای جلوگیری از خطای ماتریس تکین
        reg = 1e-9 * np.eye(xtx.shape[0], dtype=float)
        try:
            return np.linalg.solve(xtx + reg, X.T @ y)
        except np.linalg.LinAlgError:
            params, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            return params

    @classmethod
    def detect_polynomial_exponential_turning_point(cls, prices: np.ndarray) -> Optional[Tuple[int, float]]:
        arr = np.asarray(prices, dtype=float)
        n = len(arr)
        if n < 15:
            return None

        # نرمال‌سازی زمانی برای پایداری عددی توان‌های چندجمله‌ای و جمله نمایی
        x = np.linspace(-1.0, 1.0, n, dtype=float)
        scale_t = max(float(n - 1) / 2.0, 1.0)
        delta_total = float(arr[-1] - arr[0])
        mean_abs = max(float(np.mean(np.abs(arr))), 1e-6)
        k = float(np.clip(delta_total / (mean_abs * max(n, 1)), -0.04, 0.04))
        exp_basis = np.exp(k * x)

        # ماتریس طراحی چندجمله‌ای درجه 3 + جمله نمایی
        design = np.column_stack([x**3, x**2, x, np.ones(n), exp_basis])
        params = cls.fit_polynomial_least_squares(design, arr)
        a, b, c, d, alpha = [float(v) for v in params]

        grid = np.linspace(max(-1.0, 1.0 - 36.0 / scale_t), 1.0, 80)
        # مشتق اول نسبت به x
        dy_dx = 3.0 * a * (grid**2) + 2.0 * b * grid + c + alpha * k * np.exp(k * grid)
        sign_changes = np.where(np.diff(np.sign(dy_dx)) != 0)[0]
        if len(sign_changes) == 0:
            return None

        last_sc = int(sign_changes[-1])
        z_x = float(grid[last_sc])
        z_idx = int(np.clip(round((z_x + 1.0) * scale_t), 0, n - 1))
        z_val = float(a * (z_x**3) + b * (z_x**2) + c * z_x + d + alpha * np.exp(k * z_x))
        return z_idx, z_val

    def _classify_hook_and_cycle_anatomy(
        self,
        sub: pd.DataFrame,
        direction: str,
        n1: Tuple[int, float],
        n2: Tuple[int, float],
        n3: Tuple[int, float],
        f_node: Tuple[int, float],
        swing_highs: List[Tuple[int, float]],
        swing_lows: List[Tuple[int, float]],
    ) -> Tuple[str, str, bool, List[str]]:
        """
        تشخیص دقیق هوک نوع A و B بر اساس توالی نودها و اصلاح‌ها:
        - نوع A صعودی: N1 -> S1 -> N2 -> S2 -> N3 -> S3
        - نوع B صعودی: N1 -> S1 -> N2 -> S2 -> اصلاح S2 -> حرکت به سمت S3 -> تکمیل N3
        و قرینه آن برای ساختار نزولی.
        """
        n1_idx, n1_val = n1
        n2_idx, n2_val = n2
        n3_idx, n3_val = n3
        f_idx, f_val = f_node

        ha_sub = self.compute_heikin_ashi(sub)
        trace: List[str] = []

        if direction == "BUY":
            s1 = swing_highs[-3] if len(swing_highs) >= 3 else (n1_idx, max(n1_val, n2_val))
            s2 = swing_highs[-2] if len(swing_highs) >= 2 else (n2_idx, max(n2_val, n3_val))
            s3 = swing_highs[-1] if len(swing_highs) >= 1 else (n3_idx, float(ha_sub["high"].iloc[-1]))

            s2_pullback_slice = ha_sub.iloc[s2[0] : max(s2[0] + 1, n3_idx + 1)]
            s2_retraced_and_rebounded = (
                len(s2_pullback_slice) >= 2
                and float(s2_pullback_slice["low"].min()) < s2[1]
                and s3[0] >= n2_idx
            )
            has_n3_after_s3_attempt = n3_idx >= s2[0] and s3[1] >= s2[1]

            if s2_retraced_and_rebounded and has_n3_after_s3_attempt and n3_idx > s2[0]:
                hook_type = "TYPE_B"
                trace = ["N1", "S1", "N2", "S2", "S2_PULLBACK", "TO_S3", "COMPLETE_N3"]
            else:
                hook_type = "TYPE_A"
                trace = ["N1", "S1", "N2", "S2", "N3", "S3"]
        else:
            s1 = swing_lows[-3] if len(swing_lows) >= 3 else (n1_idx, min(n1_val, n2_val))
            s2 = swing_lows[-2] if len(swing_lows) >= 2 else (n2_idx, min(n2_val, n3_val))
            s3 = swing_lows[-1] if len(swing_lows) >= 1 else (n3_idx, float(ha_sub["low"].iloc[-1]))

            s2_pullback_slice = ha_sub.iloc[s2[0] : max(s2[0] + 1, n3_idx + 1)]
            s2_retraced_and_rebounded = (
                len(s2_pullback_slice) >= 2
                and float(s2_pullback_slice["high"].max()) > s2[1]
                and s3[0] >= n2_idx
            )
            has_n3_after_s3_attempt = n3_idx >= s2[0] and s3[1] <= s2[1]

            if s2_retraced_and_rebounded and has_n3_after_s3_attempt and n3_idx > s2[0]:
                hook_type = "TYPE_B"
                trace = ["N1", "S1", "N2", "S2", "S2_PULLBACK", "TO_S3", "COMPLETE_N3"]
            else:
                hook_type = "TYPE_A"
                trace = ["N1", "S1", "N2", "S2", "N3", "S3"]

        low_vol_spike_f = False
        if "volume" in sub.columns and len(sub) >= 20:
            vols = sub["volume"].to_numpy(dtype=float)
            avg_vol = float(np.mean(vols[-25:]))
            f_local_start = max(0, f_idx - 1)
            f_local_end = min(len(vols), f_idx + 2)
            f_vol = float(np.min(vols[f_local_start:f_local_end])) if f_local_end > f_local_start else avg_vol
            if avg_vol > 0 and f_vol <= 0.65 * avg_vol:
                low_vol_spike_f = True

        curr_close = float(ha_sub["close"].iloc[-1])
        if direction == "BUY":
            broke_f_confirm = curr_close > float(ha_sub["high"].iloc[f_idx]) if f_idx < len(ha_sub) - 1 else False
        else:
            broke_f_confirm = curr_close < float(ha_sub["low"].iloc[f_idx]) if f_idx < len(ha_sub) - 1 else False

        cycle_phase = "RALLY2_F_TO_Z_T" if broke_f_confirm else "RALLY2_AT_F"
        return hook_type, cycle_phase, low_vol_spike_f, trace

    def _detect_flag_to_flag_transition(
        self,
        direction: str,
        current_time: pd.Timestamp,
        f_val: float,
        atr: float,
    ) -> str:
        prev = self.last_confirmed_flag
        if prev is None:
            return "123FLAG_CONFIRMED"

        prev_dir = prev.get("direction")
        prev_time = prev.get("time")
        prev_f = float(prev.get("f_val", f_val))

        if prev_dir == direction and isinstance(prev_time, pd.Timestamp):
            mins_diff = abs((current_time - prev_time).total_seconds()) / 60.0
            if 5.0 <= mins_diff <= 180.0:
                if direction == "BUY" and f_val > prev_f - 0.5 * atr:
                    return "123FLAG_TO_123FLAG"
                if direction == "SELL" and f_val < prev_f + 0.5 * atr:
                    return "123FLAG_TO_123FLAG"

        return "123FLAG_CONFIRMED"

    def detect_htf_trend_and_nodes(
        self, df_htf: pd.DataFrame
    ) -> Tuple[str, Dict[str, Tuple[int, float]], str, Optional[float]]:
        """
        تشخیص روند و سناریوی HTF (مثل M30) بر اساس کندل‌های Heikin Ashi:
        1) تشکیل نود ۱ و ۲ و ۳ صعودی در HTF -> روند شورت (BEARISH) برای ورود ۱-۲-۳ فلگ در M1، و بلعکس.
        2) سناریوی دو هوک در HTF با حرکت/اصلاح تقریبی 86.4% به سمت پایین و هوک‌های نزولی -> روند شورت (BEARISH) برای برگشت در M1، و بلعکس.
        3) سایکل کامل (۲ هوک + رالی + فلگ) -> انتظار حرکت به سمت ~86.4% و محاسبه تارگت از نود ۱ و ۲ باز نزدیک 86.4% روی گام رالی بعد از هوک دوم و تقارن‌ها.
        """
        swing_highs, swing_lows = self.find_swings(df_htf, left=3, right=3, use_heikin_ashi=True)
        ha_htf = self.compute_heikin_ashi(df_htf)
        htf_nodes: Dict[str, Tuple[int, float]] = {}

        if len(ha_htf) < 25:
            return "SIDEWAYS", htf_nodes, "INSUFFICIENT_HTF_BARS", None

        # حالت ۱: نود ۱ و ۲ و ۳ صعودی در تایم بالا -> جهت شورت (BEARISH) در تایم پایین، و بلعکس
        if len(swing_highs) >= 3:
            h1, h2, h3 = swing_highs[-3], swing_highs[-2], swing_highs[-1]
            if h1[0] < h2[0] < h3[0] and h3[1] > h2[1] > h1[1]:
                leg_a = abs(h2[1] - h1[1])
                leg_b = abs(h3[1] - h2[1])
                sym_ratio = min(leg_a, leg_b) / max(leg_a, leg_b, 1e-12)
                if sym_ratio >= 0.45:
                    htf_nodes = {"1": h1, "2": h2, "3": h3}
                    return "BEARISH", htf_nodes, "HTF_123_ASCENDING_TO_SHORT", None

        if len(swing_lows) >= 3:
            l1, l2, l3 = swing_lows[-3], swing_lows[-2], swing_lows[-1]
            if l1[0] < l2[0] < l3[0] and l3[1] < l2[1] < l1[1]:
                leg_a = abs(l1[1] - l2[1])
                leg_b = abs(l2[1] - l3[1])
                sym_ratio = min(leg_a, leg_b) / max(leg_a, leg_b, 1e-12)
                if sym_ratio >= 0.45:
                    htf_nodes = {"1": l1, "2": l2, "3": l3}
                    return "BULLISH", htf_nodes, "HTF_123_DESCENDING_TO_LONG", None

        # حالت ۲ و ۳: بررسی دو هوک و سایکل کامل (۲ هوک + رالی + فلگ) با تراز تقریبی 86.4%
        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            last_h = swing_highs[-1]
            prev_h = swing_highs[-2]
            last_l = swing_lows[-1]
            prev_l = swing_lows[-2]
            curr_ha_close = float(ha_htf["close"].iloc[-1])

            # سناریوی شورت: دو هوک نزولی/سقف‌های پایین‌تر با اصلاح نزدیک 86.4% یا سایکل کامل
            bear_hooks = last_h[1] <= prev_h[1] and last_l[1] < prev_l[1]
            if bear_hooks:
                leg_span = max(prev_h[1] - last_l[1], 1e-9)
                retracement_from_low = (curr_ha_close - last_l[1]) / leg_span
                near_864 = abs(retracement_from_low - self.FIB_CYCLE_RATIO) <= 0.14 or retracement_from_low >= 0.72

                full_cycle_seen = len(swing_highs) >= 3 and len(swing_lows) >= 3
                if full_cycle_seen:
                    rally_start_idx = max(prev_l[0], swing_lows[-2][0])
                    rally_slice = ha_htf.iloc[rally_start_idx:]
                    if len(rally_slice) >= 2:
                        rally_low = float(rally_slice["low"].min())
                        rally_high = float(rally_slice["high"].max())
                        open_12_864_target = rally_high - self.FIB_CYCLE_RATIO * max(rally_high - rally_low, 1e-9)
                        down_sym_span = abs(prev_h[1] - prev_l[1])
                        sym_target = last_h[1] - down_sym_span
                        target_864 = min(open_12_864_target, sym_target)
                        htf_nodes = {"H1": prev_h, "H2": last_h, "L2": last_l}
                        return "BEARISH", htf_nodes, "HTF_FULL_CYCLE_TO_864_SHORT", round(target_864, 5)

                if near_864:
                    htf_nodes = {"H1": prev_h, "H2": last_h, "L2": last_l}
                    return "BEARISH", htf_nodes, "HTF_TWO_HOOKS_864_SHORT", None

            # سناریوی لانگ: دو هوک صعودی/کف‌های بالاتر با اصلاح نزدیک 86.4% یا سایکل کامل
            bull_hooks = last_l[1] >= prev_l[1] and last_h[1] > prev_h[1]
            if bull_hooks:
                leg_span = max(last_h[1] - prev_l[1], 1e-9)
                retracement_from_high = (last_h[1] - curr_ha_close) / leg_span
                near_864 = abs(retracement_from_high - self.FIB_CYCLE_RATIO) <= 0.14 or retracement_from_high >= 0.72

                full_cycle_seen = len(swing_highs) >= 3 and len(swing_lows) >= 3
                if full_cycle_seen:
                    rally_start_idx = max(prev_h[0], swing_highs[-2][0])
                    rally_slice = ha_htf.iloc[rally_start_idx:]
                    if len(rally_slice) >= 2:
                        rally_high = float(rally_slice["high"].max())
                        rally_low = float(rally_slice["low"].min())
                        open_12_864_target = rally_low + self.FIB_CYCLE_RATIO * max(rally_high - rally_low, 1e-9)
                        up_sym_span = abs(prev_h[1] - prev_l[1])
                        sym_target = last_l[1] + up_sym_span
                        target_864 = max(open_12_864_target, sym_target)
                        htf_nodes = {"L1": prev_l, "L2": last_l, "H2": last_h}
                        return "BULLISH", htf_nodes, "HTF_FULL_CYCLE_TO_864_LONG", round(target_864, 5)

                if near_864:
                    htf_nodes = {"L1": prev_l, "L2": last_l, "H2": last_h}
                    return "BULLISH", htf_nodes, "HTF_TWO_HOOKS_864_LONG", None

        return "SIDEWAYS", htf_nodes, "SIDEWAYS_OR_NO_PATTERN", None

    def evaluate_123flag_at_index(
        self,
        df_ltf: pd.DataFrame,
        idx: int,
        htf_trend: str,
        symbol: str,
        htf_label: str,
        ltf_label: str,
        htf_nodes: Optional[Dict[str, Tuple[int, float]]] = None,
        htf_scenario: str = "123_STRUCTURE",
        htf_cycle_target_864: Optional[float] = None,
        train_nn_on_signal: bool = True,
    ) -> Optional[NDSSignal]:
        if idx < 45 or idx >= len(df_ltf):
            return None

        sub = df_ltf.iloc[: idx + 1]
        ha_sub = self.compute_heikin_ashi(sub)
        atr = float(self.compute_atr(ha_sub, period=14).iloc[-1])
        if atr <= 0:
            return None

        closes = ha_sub["close"].to_numpy(dtype=float)
        swing_highs, swing_lows = self.find_swings(sub, left=2, right=2, use_heikin_ashi=True)
        hurst = self.compute_hurst(closes[-120:], max_lag=20)
        fractal_dim = round(2.0 - hurst, 3)

        if hurst < 0.42:
            return None

        returns = np.diff(closes[-80:])
        lml_risk = self.compute_lml_tail_risk(returns)
        z_turn = self.detect_polynomial_exponential_turning_point(closes[-45:])

        vol_ratio = 1.0
        if "volume" in sub.columns and len(sub) >= 15:
            v_mean = float(np.mean(sub["volume"].to_numpy()[-15:]))
            if v_mean > 0:
                vol_ratio = float(sub["volume"].iloc[-1]) / v_mean

        atr_norm = atr / max(abs(closes[-1]), 1e-6)

        if htf_trend == "BULLISH":
            if len(swing_lows) < 3 or len(swing_highs) < 2:
                return None

            n1_idx, n1_val = swing_lows[-3]
            n2_idx, n2_val = swing_lows[-2]
            n3_idx, n3_val = swing_lows[-1]

            if not (n1_idx < n2_idx < n3_idx and n3_val < n2_val < n1_val):
                return None

            end_flag = self.locate_end_of_flag_node(sub, start_idx=n3_idx, direction="BUY", use_heikin_ashi=True)
            if end_flag is None:
                return None
            f_idx, f_val = end_flag

            if f_idx == n3_idx and abs(f_val - n3_val) <= 1e-9:
                return None

            leg1 = abs(n1_val - n2_val)
            leg2 = abs(n2_val - n3_val)
            if leg1 < self.MIN_DISPLACEMENT_ATR * atr or leg2 < self.MIN_DISPLACEMENT_ATR * atr:
                return None

            nsi_score = self.compute_node_symmetry_index(leg1, leg2, n2_idx - n1_idx, n3_idx - n2_idx)
            kalman_l, sym_dev = self.kalman.update(observed_leg=leg2, atr=atr, hurst=hurst)
            if sym_dev > self.MAX_SYMMETRY_DEVIATION:
                return None

            hook_type, cycle_phase, low_vol_f, hook_trace = self._classify_hook_and_cycle_anatomy(
                sub=sub,
                direction="BUY",
                n1=(n1_idx, n1_val),
                n2=(n2_idx, n2_val),
                n3=(n3_idx, n3_val),
                f_node=(f_idx, f_val),
                swing_highs=swing_highs,
                swing_lows=swing_lows,
            )

            entry_price = float(ha_sub["close"].iloc[-1])
            sl_buffer = (0.5 + 0.35 * lml_risk) * atr
            stop_loss = f_val - sl_buffer
            risk = entry_price - stop_loss
            if risk <= 0:
                return None

            n3_pullback_highs = [h[1] for h in swing_highs if n3_idx <= h[0] <= f_idx]
            if n3_pullback_highs:
                n3_pullback_high = max(n3_pullback_highs)
            else:
                end_slice = max(n3_idx + 1, f_idx + 1)
                n3_pullback_high = float(ha_sub["high"].iloc[n3_idx:end_slice].max())

            tp1 = n3_pullback_high + 0.05 * atr
            tp1_source = "ABOVE_N3_PULLBACK_HIGH"

            n1_pullback_highs = [h[1] for h in swing_highs if h[0] >= n1_idx]
            if htf_cycle_target_864 is not None and htf_cycle_target_864 > tp1:
                tp2 = float(htf_cycle_target_864)
                tp2_source = "HTF_CYCLE_864_AND_SYMMETRY"
            elif n1_pullback_highs:
                tp2 = max(n1_pullback_highs) + 0.05 * atr
                tp2_source = "ABOVE_NODE1_PULLBACK"
            else:
                tp2 = float(ha_sub["high"].iloc[n1_idx:].max()) + 0.05 * atr
                tp2_source = "ABOVE_NODE1_PULLBACK"

            rr = (tp1 - entry_price) / risk
            if rr < self.MIN_RR:
                return None

            seg_model = self.build_continuous_trend_and_pullback_functions(
                t_start=float(n1_idx),
                val_start=float(n1_val),
                t_mid=float(n2_idx),
                val_mid=float(n2_val),
                t_end=float(n3_idx),
                val_end=float(n3_val),
            )
            fractal_sym = self.decompose_fractal_and_symmetrical_trend(
                leg_length=leg2,
                duration_bars=max(n3_idx - n2_idx, 1),
                max_levels=3,
            )

            nn_feat = [
                float(kalman_l),
                float(hurst),
                float(atr_norm),
                float(nsi_score),
                float(vol_ratio),
                float(lml_risk),
            ]
            if train_nn_on_signal:
                rf_leg = self.nn_corrector.observe_and_predict(
                    geom_pred_leg=kalman_l,
                    actual_leg=leg2,
                    hurst=hurst,
                    atr_norm=atr_norm,
                    nsi_score=nsi_score,
                    vol_ratio=vol_ratio,
                    lml_risk=lml_risk,
                )
            else:
                pred_res = self.nn_corrector.predict_residual(nn_feat)
                rf_leg = max(float(kalman_l + pred_res), 1e-6)

            nodes_dict: Dict[str, Tuple[int, float]] = {
                "1": (n1_idx, n1_val),
                "2": (n2_idx, n2_val),
                "3": (n3_idx, n3_val),
                "F": (f_idx, f_val),
            }
            if z_turn is not None:
                nodes_dict["Z"] = (z_turn[0], round(z_turn[1], 5))

            flag_transition = self._detect_flag_to_flag_transition(
                direction="BUY",
                current_time=sub.index[-1],
                f_val=f_val,
                atr=atr,
            )
            self.last_confirmed_flag = {
                "direction": "BUY",
                "time": sub.index[-1],
                "f_val": f_val,
            }

            node123_exit = float(max(n2_val, n3_val))
            analysis_log = {
                "timestamp": str(sub.index[-1]),
                "symbol": symbol,
                "htf": htf_label,
                "ltf": ltf_label,
                "htf_trend": htf_trend,
                "htf_scenario": htf_scenario,
                "htf_cycle_target_864": htf_cycle_target_864,
                "direction": "BUY",
                "hook_type": hook_type,
                "hook_sequence_trace": hook_trace,
                "cycle_phase": cycle_phase,
                "flag_transition": flag_transition,
                "nodes_ha": nodes_dict,
                "entry_price": round(entry_price, 5),
                "stop_loss": round(stop_loss, 5),
                "tp1": round(tp1, 5),
                "tp2": round(tp2, 5),
                "node123_exit_level": round(node123_exit, 5),
                "hurst": round(hurst, 3),
                "fractal_dimension": fractal_dim,
                "nsi_score": nsi_score,
                "symmetry_deviation": round(sym_dev, 3),
                "lml_tail_risk": lml_risk,
                "continuous_tp_model": {
                    "alpha": seg_model["alpha"],
                    "beta": seg_model["beta"],
                    "continuity_diff": seg_model["continuity_diff"],
                },
                "fractal_and_symmetrical_trend": fractal_sym,
            }
            self.last_analysis_log = analysis_log
            persist_analysis_log({"event": "SETUP_EVALUATED", **analysis_log})

            return NDSSignal(
                symbol=symbol,
                htf=htf_label,
                ltf=ltf_label,
                direction="BUY",
                htf_trend=htf_trend,
                timestamp=sub.index[-1],
                entry_price=round(entry_price, 5),
                stop_loss=round(stop_loss, 5),
                take_profit_1=round(tp1, 5),
                take_profit_2=round(tp2, 5),
                rr_ratio=round(rr, 2),
                hurst=round(hurst, 3),
                fractal_dimension=fractal_dim,
                symmetry_deviation=round(sym_dev, 3),
                kalman_leg_length=round(kalman_l, 5),
                rf_corrected_leg_length=round(rf_leg, 5),
                displacement_atr_ratio=round(leg2 / atr, 2),
                hook_type=hook_type,
                cycle_phase=cycle_phase,
                flag_transition=flag_transition,
                low_volume_spike_at_f=low_vol_f,
                lml_tail_risk=lml_risk,
                nsi_score=nsi_score,
                tp1_source=tp1_source,
                tp2_source=tp2_source,
                node123_exit_level=round(node123_exit, 5),
                htf_scenario=htf_scenario,
                hook_sequence_trace=hook_trace,
                analysis_log=analysis_log,
                nodes=nodes_dict,
                htf_nodes=htf_nodes or {},
            )

        if htf_trend == "BEARISH":
            if len(swing_highs) < 3 or len(swing_lows) < 2:
                return None

            n1_idx, n1_val = swing_highs[-3]
            n2_idx, n2_val = swing_highs[-2]
            n3_idx, n3_val = swing_highs[-1]

            if not (n1_idx < n2_idx < n3_idx and n3_val > n2_val > n1_val):
                return None

            end_flag = self.locate_end_of_flag_node(sub, start_idx=n3_idx, direction="SELL", use_heikin_ashi=True)
            if end_flag is None:
                return None
            f_idx, f_val = end_flag

            if f_idx == n3_idx and abs(f_val - n3_val) <= 1e-9:
                return None

            leg1 = abs(n2_val - n1_val)
            leg2 = abs(n3_val - n2_val)
            if leg1 < self.MIN_DISPLACEMENT_ATR * atr or leg2 < self.MIN_DISPLACEMENT_ATR * atr:
                return None

            nsi_score = self.compute_node_symmetry_index(leg1, leg2, n2_idx - n1_idx, n3_idx - n2_idx)
            kalman_l, sym_dev = self.kalman.update(observed_leg=leg2, atr=atr, hurst=hurst)
            if sym_dev > self.MAX_SYMMETRY_DEVIATION:
                return None

            hook_type, cycle_phase, low_vol_f, hook_trace = self._classify_hook_and_cycle_anatomy(
                sub=sub,
                direction="SELL",
                n1=(n1_idx, n1_val),
                n2=(n2_idx, n2_val),
                n3=(n3_idx, n3_val),
                f_node=(f_idx, f_val),
                swing_highs=swing_highs,
                swing_lows=swing_lows,
            )

            entry_price = float(ha_sub["close"].iloc[-1])
            sl_buffer = (0.5 + 0.35 * lml_risk) * atr
            stop_loss = f_val + sl_buffer
            risk = stop_loss - entry_price
            if risk <= 0:
                return None

            n3_pullback_lows = [l[1] for l in swing_lows if n3_idx <= l[0] <= f_idx]
            if n3_pullback_lows:
                n3_pullback_low = min(n3_pullback_lows)
            else:
                end_slice = max(n3_idx + 1, f_idx + 1)
                n3_pullback_low = float(ha_sub["low"].iloc[n3_idx:end_slice].min())

            tp1 = n3_pullback_low - 0.05 * atr
            tp1_source = "BELOW_N3_PULLBACK_LOW"

            n1_pullback_lows = [l[1] for l in swing_lows if l[0] >= n1_idx]
            if htf_cycle_target_864 is not None and htf_cycle_target_864 < tp1:
                tp2 = float(htf_cycle_target_864)
                tp2_source = "HTF_CYCLE_864_AND_SYMMETRY"
            elif n1_pullback_lows:
                tp2 = min(n1_pullback_lows) - 0.05 * atr
                tp2_source = "BELOW_NODE1_PULLBACK"
            else:
                tp2 = float(ha_sub["low"].iloc[n1_idx:].min()) - 0.05 * atr
                tp2_source = "BELOW_NODE1_PULLBACK"

            rr = (entry_price - tp1) / risk
            if rr < self.MIN_RR:
                return None

            seg_model = self.build_continuous_trend_and_pullback_functions(
                t_start=float(n1_idx),
                val_start=float(n1_val),
                t_mid=float(n2_idx),
                val_mid=float(n2_val),
                t_end=float(n3_idx),
                val_end=float(n3_val),
            )
            fractal_sym = self.decompose_fractal_and_symmetrical_trend(
                leg_length=leg2,
                duration_bars=max(n3_idx - n2_idx, 1),
                max_levels=3,
            )

            nn_feat = [
                float(kalman_l),
                float(hurst),
                float(atr_norm),
                float(nsi_score),
                float(vol_ratio),
                float(lml_risk),
            ]
            if train_nn_on_signal:
                rf_leg = self.nn_corrector.observe_and_predict(
                    geom_pred_leg=kalman_l,
                    actual_leg=leg2,
                    hurst=hurst,
                    atr_norm=atr_norm,
                    nsi_score=nsi_score,
                    vol_ratio=vol_ratio,
                    lml_risk=lml_risk,
                )
            else:
                pred_res = self.nn_corrector.predict_residual(nn_feat)
                rf_leg = max(float(kalman_l + pred_res), 1e-6)

            nodes_dict = {
                "1": (n1_idx, n1_val),
                "2": (n2_idx, n2_val),
                "3": (n3_idx, n3_val),
                "F": (f_idx, f_val),
            }
            if z_turn is not None:
                nodes_dict["Z"] = (z_turn[0], round(z_turn[1], 5))

            flag_transition = self._detect_flag_to_flag_transition(
                direction="SELL",
                current_time=sub.index[-1],
                f_val=f_val,
                atr=atr,
            )
            self.last_confirmed_flag = {
                "direction": "SELL",
                "time": sub.index[-1],
                "f_val": f_val,
            }

            node123_exit = float(min(n2_val, n3_val))
            analysis_log = {
                "timestamp": str(sub.index[-1]),
                "symbol": symbol,
                "htf": htf_label,
                "ltf": ltf_label,
                "htf_trend": htf_trend,
                "htf_scenario": htf_scenario,
                "htf_cycle_target_864": htf_cycle_target_864,
                "direction": "SELL",
                "hook_type": hook_type,
                "hook_sequence_trace": hook_trace,
                "cycle_phase": cycle_phase,
                "flag_transition": flag_transition,
                "nodes_ha": nodes_dict,
                "entry_price": round(entry_price, 5),
                "stop_loss": round(stop_loss, 5),
                "tp1": round(tp1, 5),
                "tp2": round(tp2, 5),
                "node123_exit_level": round(node123_exit, 5),
                "hurst": round(hurst, 3),
                "fractal_dimension": fractal_dim,
                "nsi_score": nsi_score,
                "symmetry_deviation": round(sym_dev, 3),
                "lml_tail_risk": lml_risk,
                "continuous_tp_model": {
                    "alpha": seg_model["alpha"],
                    "beta": seg_model["beta"],
                    "continuity_diff": seg_model["continuity_diff"],
                },
                "fractal_and_symmetrical_trend": fractal_sym,
            }
            self.last_analysis_log = analysis_log
            persist_analysis_log({"event": "SETUP_EVALUATED", **analysis_log})

            return NDSSignal(
                symbol=symbol,
                htf=htf_label,
                ltf=ltf_label,
                direction="SELL",
                htf_trend=htf_trend,
                timestamp=sub.index[-1],
                entry_price=round(entry_price, 5),
                stop_loss=round(stop_loss, 5),
                take_profit_1=round(tp1, 5),
                take_profit_2=round(tp2, 5),
                rr_ratio=round(rr, 2),
                hurst=round(hurst, 3),
                fractal_dimension=fractal_dim,
                symmetry_deviation=round(sym_dev, 3),
                kalman_leg_length=round(kalman_l, 5),
                rf_corrected_leg_length=round(rf_leg, 5),
                displacement_atr_ratio=round(leg2 / atr, 2),
                hook_type=hook_type,
                cycle_phase=cycle_phase,
                flag_transition=flag_transition,
                low_volume_spike_at_f=low_vol_f,
                lml_tail_risk=lml_risk,
                nsi_score=nsi_score,
                tp1_source=tp1_source,
                tp2_source=tp2_source,
                node123_exit_level=round(node123_exit, 5),
                htf_scenario=htf_scenario,
                hook_sequence_trace=hook_trace,
                analysis_log=analysis_log,
                nodes=nodes_dict,
                htf_nodes=htf_nodes or {},
            )

        return None