from __future__ import annotations

import logging
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np
import pandas as pd
import requests

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

try:
    from sklearn.ensemble import RandomForestRegressor
except ImportError:
    RandomForestRegressor = None

logger = logging.getLogger("NDS_Core")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

T = TypeVar("T")


class NetworkAndMT5Guard:
    """
    لایه حفاظت و مدیریت خطای شبکه و اتصال متاتریدر ۵:
    - Retry با تاخیر نمایی (Exponential Backoff + Jitter) برای خطاهای موقتی شبکه و MT5
    - Circuit Breaker برای جلوگیری از ارسال درخواست‌های پیاپی هنگام قطعی کامل اینترنت/سرور
    - بررسی سلامت اتصال MT5 (terminal_info.connected) و بازیابی خودکار نشست (Auto-Reconnect)
    - صف محلی (Dead-Letter / Retry Queue) برای پیام‌های تلگرامی که به دلیل قطعی موقت ارسال نشده‌اند
    """

    def __init__(
        self,
        max_retries: int = 4,
        base_backoff: float = 1.5,
        max_backoff: float = 30.0,
        circuit_failure_threshold: int = 5,
        circuit_reset_seconds: float = 60.0,
    ) -> None:
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.max_backoff = max_backoff
        self.circuit_failure_threshold = circuit_failure_threshold
        self.circuit_reset_seconds = circuit_reset_seconds

        self.consecutive_failures: int = 0
        self.circuit_open_until: float = 0.0
        self.pending_telegram_queue: List[Tuple[str, str, str]] = []

    def _check_circuit(self) -> None:
        now = time.time()
        if self.consecutive_failures >= self.circuit_failure_threshold:
            if now < self.circuit_open_until:
                wait_left = round(self.circuit_open_until - now, 1)
                raise ConnectionError(
                    f"Circuit Breaker باز است (قطعی مکرر شبکه/سرور). تلاش مجدد تا {wait_left} ثانیه دیگر مسدود است."
                )
            logger.info("Circuit Breaker وارد حالت Half-Open شد؛ تست اتصال مجدد...")

    def _record_success(self) -> None:
        if self.consecutive_failures > 0:
            logger.info("اتصال بازیابی شد؛ شمارنده خطاهای متوالی صفر شد.")
        self.consecutive_failures = 0
        self.circuit_open_until = 0.0

    def _record_failure(self, err: Exception) -> None:
        self.consecutive_failures += 1
        logger.warning(f"خطای شبکه/اتصال ({self.consecutive_failures}/{self.circuit_failure_threshold}): {err}")
        if self.consecutive_failures >= self.circuit_failure_threshold:
            self.circuit_open_until = time.time() + self.circuit_reset_seconds
            logger.error(f"Circuit Breaker باز شد! توقف درخواست‌ها به مدت {self.circuit_reset_seconds} ثانیه.")

    def execute_with_retry(self, func: Callable[[], T], operation_name: str = "network_op") -> T:
        self._check_circuit()
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                result = func()
                self._record_success()
                return result
            except Exception as exc:
                last_exc = exc
                self._record_failure(exc)
                if attempt == self.max_retries:
                    break
                delay = min(self.base_backoff * (2 ** (attempt - 1)), self.max_backoff)
                jitter = float(np.random.uniform(0.1, 0.5))
                sleep_time = round(delay + jitter, 2)
                logger.warning(
                    f"[{operation_name}] تلاش {attempt}/{self.max_retries} ناموفق بود. انتظار {sleep_time}s قبل از تلاش مجدد..."
                )
                time.sleep(sleep_time)

        raise ConnectionError(f"عملیات [{operation_name}] پس از {self.max_retries} تلاش ناموفق ماند.") from last_exc

    def ensure_mt5_connected(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
    ) -> None:
        if mt5 is None:
            raise RuntimeError("کتابخانه MetaTrader5 نصب نیست.")

        def _connect() -> bool:
            term_info = mt5.terminal_info()
            if term_info is None or not getattr(term_info, "connected", False):
                mt5.shutdown()
                if not mt5.initialize():
                    raise ConnectionError(f"عدم موفقیت در initialize متاتریدر: {mt5.last_error()}")
                if login and password and server:
                    if not mt5.login(login=login, password=password, server=server):
                        raise ConnectionError(f"عدم موفقیت در لاگین MT5: {mt5.last_error()}")
                term_info = mt5.terminal_info()
                if term_info is None or not getattr(term_info, "connected", False):
                    raise ConnectionError("ترمینال MT5 به سرور بروکر متصل نیست (No Connection).")
            return True

        self.execute_with_retry(_connect, operation_name="MT5_Connection_HealthCheck")

    def enqueue_telegram(self, text: str, bot_token: str, chat_id: str) -> None:
        if len(self.pending_telegram_queue) >= 50:
            self.pending_telegram_queue.pop(0)
        self.pending_telegram_queue.append((text, bot_token, chat_id))
        logger.warning(f"پیام سیگنال در صف انتظار شبکه ذخیره شد (طول صف: {len(self.pending_telegram_queue)}).")

    def flush_telegram_queue(self, session: requests.Session) -> int:
        if not self.pending_telegram_queue:
            return 0
        sent_count = 0
        remaining: List[Tuple[str, str, str]] = []
        for idx, (text, token, cid) in enumerate(self.pending_telegram_queue):
            try:
                url = f"https://api.telegram.org/bot{token}/sendMessage"
                resp = session.post(
                    url,
                    json={"chat_id": cid, "text": text, "parse_mode": "Markdown"},
                    timeout=(5, 10),
                )
                resp.raise_for_status()
                sent_count += 1
            except Exception as exc:
                logger.warning(f"ارسال پیام معوق تلگرام ناموفق ماند: {exc}")
                remaining.extend(self.pending_telegram_queue[idx:])
                break
        self.pending_telegram_queue = remaining
        if sent_count > 0:
            logger.info(f"{sent_count} پیام معوق از صف شبکه با موفقیت ارسال شد.")
        return sent_count


GLOBAL_NETWORK_GUARD = NetworkAndMT5Guard()
HTTP_SESSION = requests.Session()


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
    tp1_source: str = "OPEN_NODE_1_2"
    nodes: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    htf_nodes: Dict[str, Tuple[int, float]] = field(default_factory=dict)


def fetch_mt5_rates(
    symbol: str,
    timeframe: int,
    count: int = 1000,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
    guard: NetworkAndMT5Guard = GLOBAL_NETWORK_GUARD,
) -> pd.DataFrame:
    """دریافت ایمن کندل‌های OHLCV از متاتریدر ۵ با مدیریت خطای شبکه و بازیابی اتصال."""
    guard.ensure_mt5_connected(login=login, password=password, server=server)

    def _pull() -> pd.DataFrame:
        if not mt5.symbol_select(symbol, True):
            raise ConnectionError(f"نماد {symbol} در MT5 انتخاب نشد: {mt5.last_error()}")
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            raise ConnectionError(f"دیتایی برای {symbol} دریافت نشد: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df.set_index("time", inplace=True)
        df.rename(columns={"tick_volume": "volume"}, inplace=True)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        return df[["open", "high", "low", "close", "volume"]].copy()

    return guard.execute_with_retry(_pull, operation_name=f"MT5_Fetch_{symbol}")


def load_mt5_1m_csv_and_resample_m30(csv_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    خواندن مستقیم فایل دیتای ۱ دقیقه (بدون هدر یا با هدر) با فرمت:
    2021.01.03,18:00,1904.998000,1910.898000,1903.288000,1909.718000,0
    و ساخت خودکار تایم‌فریم ۳۰ دقیقه (M30) از روی همان دیتای ۱ دقیقه (M1).
    """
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
            t_col = next((cols_lower[k] for k in ["timestamp", "datetime", "time", "date"] if k in cols_lower), None)
            if t_col is None:
                raise ValueError("ستون تاریخ/زمان در فایل CSV شناسایی نشد.")
            dt_series = pd.to_datetime(raw[t_col], errors="coerce")

        df_m1 = pd.DataFrame(
            {
                "open": raw[cols_lower["open"]].astype(float).to_numpy(),
                "high": raw[cols_lower["high"]].astype(float).to_numpy(),
                "low": raw[cols_lower["low"]].astype(float).to_numpy(),
                "close": raw[cols_lower["close"]].astype(float).to_numpy(),
                "volume": raw[cols_lower.get("volume", cols_lower.get("tick_volume", ""))].astype(float).to_numpy()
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


def format_signal_telegram_text(signal: NDSSignal) -> str:
    return (
        f"📊 *سیگنال جدید NDS (Day Trade + 123Flag)*"
        f"• نماد: `{signal.symbol}`"
        f"• روند HTF ({signal.htf}): *{signal.htf_trend}*"
        f"• تایم‌فریم ورود: `{signal.ltf}`"
        f"• جهت معامله: *{signal.direction}*"
        f"• نوع هوک / فاز چرخه: `{signal.hook_type}` | `{signal.cycle_phase}`"
        f"• وضعیت الگو: `{signal.flag_transition}` | LowVol@F: `{signal.low_volume_spike_at_f}`"
        f"• قیمت ورود: `{signal.entry_price}`"
        f"• حد ضرر (SL): `{signal.stop_loss}`"
        f"• تارگت ۱ (`{signal.tp1_source}`): `{signal.take_profit_1}`"
        f"• تارگت ۲ (0.864 / Z-Symmetry): `{signal.take_profit_2}`"
        f"• نسبت R:R: `{signal.rr_ratio}`"
        f"• Hurst (`H`): `{signal.hurst}` | بعد فرکتالی (`D`): `{signal.fractal_dimension}`"
        f"• Kalman L*: `{signal.kalman_leg_length}` | RF-Corrected L: `{signal.rf_corrected_leg_length}`"
        f"• NSI Score: `{signal.nsi_score}` | LML Tail Risk: `{signal.lml_tail_risk}`"
        f"• انحراف تقارن: `{signal.symmetry_deviation}` | زمان: `{signal.timestamp}`"
    )


def send_telegram_signal(
    signal: NDSSignal,
    bot_token: str,
    chat_id: str,
    guard: NetworkAndMT5Guard = GLOBAL_NETWORK_GUARD,
) -> dict:
    guard.flush_telegram_queue(HTTP_SESSION)
    text = format_signal_telegram_text(signal)
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
    }

    def _post() -> dict:
        resp = HTTP_SESSION.post(url, json=payload, timeout=(5.0, 10.0))
        if resp.status_code == 429:
            retry_after = float(resp.json().get("parameters", {}).get("retry_after", 3.0))
            time.sleep(retry_after)
            raise ConnectionError(f"Telegram Rate Limit (429), retry after {retry_after}s")
        resp.raise_for_status()
        return resp.json()

    try:
        return guard.execute_with_retry(_post, operation_name="Telegram_SendMessage")
    except Exception as exc:
        guard.enqueue_telegram(text=text, bot_token=bot_token, chat_id=chat_id)
        return {"ok": False, "queued": True, "error": str(exc)}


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


class RandomForestResidualCorrector:
    def __init__(
        self,
        min_samples: int = 16,
        retrain_every: int = 10,
        model_path: str = "models/nds_rf_model.pkl",
    ) -> None:
        self.min_samples = min_samples
        self.retrain_every = retrain_every
        self.model_path = model_path
        self.features_buf: List[List[float]] = []
        self.residuals_buf: List[float] = []
        self.model: Optional[object] = None
        self.updates_since_fit: int = 0
        self._try_load_model()

    def _try_load_model(self) -> None:
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, "rb") as f:
                    payload = pickle.load(f)
                self.model = payload.get("model")
                self.features_buf = payload.get("features_buf", [])
                self.residuals_buf = payload.get("residuals_buf", [])
            except Exception:
                self.model = None

    def save_model(self) -> None:
        if self.model is None:
            return
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "features_buf": self.features_buf[-300:],
                    "residuals_buf": self.residuals_buf[-300:],
                },
                f,
            )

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

        self.features_buf.append(feat)
        self.residuals_buf.append(residual)
        if len(self.features_buf) > 300:
            self.features_buf.pop(0)
            self.residuals_buf.pop(0)

        self.updates_since_fit += 1

        if RandomForestRegressor is not None and len(self.features_buf) >= self.min_samples:
            if self.model is None or self.updates_since_fit >= self.retrain_every:
                X = np.asarray(self.features_buf[:-1], dtype=float)
                y = np.asarray(self.residuals_buf[:-1], dtype=float)
                rf = RandomForestRegressor(n_estimators=30, max_depth=4, random_state=42, n_jobs=-1)
                rf.fit(X, y)
                self.model = rf
                self.updates_since_fit = 0

            if self.model is not None:
                pred_res = float(self.model.predict(np.asarray([feat], dtype=float))[0])
                return max(float(geom_pred_leg + pred_res), 1e-6)

        if len(self.residuals_buf) >= 3:
            ewm_res = float(np.mean(self.residuals_buf[-5:]))
            return max(float(geom_pred_leg + 0.5 * ewm_res), 1e-6)
        return max(float(geom_pred_leg), 1e-6)


class NDSAnalyzer:
    FIB_CYCLE_RATIO = 0.864
    MIN_DISPLACEMENT_ATR = 1.5
    MAX_SYMMETRY_DEVIATION = 0.45
    MIN_RR = 2.0

    def __init__(self, model_path: str = "models/nds_rf_model.pkl") -> None:
        self.kalman = AdaptiveKalmanLegEstimator()
        self.rf_corrector = RandomForestResidualCorrector(model_path=model_path)
        self.last_confirmed_flag: Optional[Dict[str, object]] = None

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

    @staticmethod
    def find_swings(
        df: pd.DataFrame, left: int = 2, right: int = 2
    ) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        raw_highs: List[Tuple[int, float]] = []
        raw_lows: List[Tuple[int, float]] = []

        n = len(df)
        for i in range(left, n - right):
            win_h = highs[i - left : i + right + 1]
            win_l = lows[i - left : i + right + 1]
            if highs[i] == np.max(win_h):
                raw_highs.append((i, float(highs[i])))
            if lows[i] == np.min(win_l):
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

    @staticmethod
    def detect_polynomial_exponential_turning_point(prices: np.ndarray) -> Optional[Tuple[int, float]]:
        arr = np.asarray(prices, dtype=float)
        n = len(arr)
        if n < 15:
            return None

        x = np.arange(n, dtype=float)
        delta_total = arr[-1] - arr[0]
        k = np.clip(delta_total / (max(np.mean(np.abs(arr)), 1e-6) * n), -0.04, 0.04)
        exp_basis = np.exp(k * x)

        design = np.column_stack([x**3, x**2, x, np.ones(n), exp_basis])
        params, _, _, _ = np.linalg.lstsq(design, arr, rcond=None)
        a, b, c, d, alpha = params

        grid = np.linspace(max(0.0, n - 18.0), float(n - 1), 60)
        dy = 3.0 * a * (grid**2) + 2.0 * b * grid + c + alpha * k * np.exp(k * grid)
        sign_changes = np.where(np.diff(np.sign(dy)) != 0)[0]
        if len(sign_changes) == 0:
            return None

        last_sc = int(sign_changes[-1])
        z_x = float(grid[last_sc])
        z_idx = int(round(z_x))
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
    ) -> Tuple[str, str, bool]:
        n1_idx, n1_val = n1
        n2_idx, n2_val = n2
        f_idx, f_val = f_node

        if direction == "BUY":
            prior_highs = [h[1] for h in swing_highs if h[0] <= n2_idx]
            ref_top = max(prior_highs) if prior_highs else n1_val
            ref_span = max(ref_top - n1_val, 1e-9)
            retrace_depth = (ref_top - f_val) / ref_span
        else:
            prior_lows = [l[1] for l in swing_lows if l[0] <= n2_idx]
            ref_bot = min(prior_lows) if prior_lows else n1_val
            ref_span = max(n1_val - ref_bot, 1e-9)
            retrace_depth = (f_val - ref_bot) / ref_span

        hook_type = "TYPE_A" if retrace_depth >= 0.618 else "TYPE_B"

        low_vol_spike_f = False
        if "volume" in sub.columns and len(sub) >= 20:
            vols = sub["volume"].to_numpy(dtype=float)
            avg_vol = float(np.mean(vols[-25:]))
            f_local_start = max(0, f_idx - 1)
            f_local_end = min(len(vols), f_idx + 2)
            f_vol = float(np.min(vols[f_local_start:f_local_end])) if f_local_end > f_local_start else avg_vol
            if avg_vol > 0 and f_vol <= 0.65 * avg_vol:
                low_vol_spike_f = True

        curr_close = float(sub["close"].iloc[-1])
        if direction == "BUY":
            broke_f_confirm = curr_close > float(sub["high"].iloc[f_idx]) if f_idx < len(sub) - 1 else False
        else:
            broke_f_confirm = curr_close < float(sub["low"].iloc[f_idx]) if f_idx < len(sub) - 1 else False

        cycle_phase = "RALLY2_F_TO_Z_T" if broke_f_confirm else "RALLY2_AT_F"
        return hook_type, cycle_phase, low_vol_spike_f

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

    def detect_htf_trend_and_nodes(self, df_htf: pd.DataFrame) -> Tuple[str, Dict[str, Tuple[int, float]]]:
        swing_highs, swing_lows = self.find_swings(df_htf, left=3, right=3)
        htf_nodes: Dict[str, Tuple[int, float]] = {}

        if len(swing_highs) >= 3 and len(swing_lows) >= 3:
            h1, h2, h3 = swing_highs[-3], swing_highs[-2], swing_highs[-1]
            l1, l2, l3 = swing_lows[-3], swing_lows[-2], swing_lows[-1]

            bull_123 = h1[0] < h2[0] < h3[0] and h3[1] > h2[1] > h1[1] and l3[1] > l2[1]
            bear_123 = l1[0] < l2[0] < l3[0] and l3[1] < l2[1] < l1[1] and h3[1] < h2[1]

            if bull_123:
                leg_a = abs(h2[1] - l1[1])
                leg_b = abs(h3[1] - l2[1])
                sym_ratio = min(leg_a, leg_b) / max(leg_a, leg_b, 1e-12)
                if sym_ratio >= 0.55:
                    htf_nodes = {"1": h1, "2": h2, "3": h3}
                    return "BULLISH", htf_nodes

            if bear_123:
                leg_a = abs(h1[1] - l2[1])
                leg_b = abs(h2[1] - l3[1])
                sym_ratio = min(leg_a, leg_b) / max(leg_a, leg_b, 1e-12)
                if sym_ratio >= 0.55:
                    htf_nodes = {"1": l1, "2": l2, "3": l3}
                    return "BEARISH", htf_nodes

        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            last_h = swing_highs[-1]
            last_l = swing_lows[-1]
            prev_h = swing_highs[-2]
            prev_l = swing_lows[-2]

            if last_h[0] > last_l[0]:
                leg_up = max(last_h[1] - prev_l[1], 1e-9)
                retracement = (last_h[1] - float(df_htf["close"].iloc[-1])) / leg_up
                if last_h[1] > prev_h[1] and last_l[1] >= prev_l[1] and retracement < self.FIB_CYCLE_RATIO:
                    htf_nodes = {"1": prev_h, "2": last_l, "3": last_h}
                    return "BULLISH", htf_nodes
            else:
                leg_down = max(prev_h[1] - last_l[1], 1e-9)
                rebound = (float(df_htf["close"].iloc[-1]) - last_l[1]) / leg_down
                if last_l[1] < prev_l[1] and last_h[1] <= prev_h[1] and rebound < self.FIB_CYCLE_RATIO:
                    htf_nodes = {"1": prev_l, "2": last_h, "3": last_l}
                    return "BEARISH", htf_nodes

        return "SIDEWAYS", htf_nodes

    def _compute_tp1_on_open_node_or_waist(
        self,
        direction: str,
        entry_price: float,
        n1_val: float,
        n2_val: float,
        swing_highs: List[Tuple[int, float]],
        swing_lows: List[Tuple[int, float]],
    ) -> Tuple[float, str]:
        if direction == "BUY":
            waist_n2 = 0.5 * (n2_val + swing_highs[-1][1]) if swing_highs else n2_val
            candidates = [
                p
                for p in [n1_val, n2_val, waist_n2, swing_highs[-1][1] if swing_highs else n1_val]
                if p > entry_price
            ]
            if candidates:
                best_tp1 = min(candidates)
                source = "WAIST_N2" if abs(best_tp1 - waist_n2) <= 1e-9 else "OPEN_NODE_1_2"
                return float(best_tp1), source
            return float(entry_price + self.FIB_CYCLE_RATIO * abs(n1_val - n2_val)), "FALLBACK_0864"

        waist_n2 = 0.5 * (n2_val + swing_lows[-1][1]) if swing_lows else n2_val
        candidates = [
            p
            for p in [n1_val, n2_val, waist_n2, swing_lows[-1][1] if swing_lows else n1_val]
            if p < entry_price
        ]
        if candidates:
            best_tp1 = max(candidates)
            source = "WAIST_N2" if abs(best_tp1 - waist_n2) <= 1e-9 else "OPEN_NODE_1_2"
            return float(best_tp1), source
        return float(entry_price - self.FIB_CYCLE_RATIO * abs(n2_val - n1_val)), "FALLBACK_0864"

    def evaluate_123flag_at_index(
        self,
        df_ltf: pd.DataFrame,
        idx: int,
        htf_trend: str,
        symbol: str,
        htf_label: str,
        ltf_label: str,
        htf_nodes: Optional[Dict[str, Tuple[int, float]]] = None,
    ) -> Optional[NDSSignal]:
        if idx < 45 or idx >= len(df_ltf):
            return None

        sub = df_ltf.iloc[: idx + 1]
        atr = float(self.compute_atr(sub, period=14).iloc[-1])
        if atr <= 0:
            return None

        closes = sub["close"].to_numpy(dtype=float)
        swing_highs, swing_lows = self.find_swings(sub, left=2, right=2)
        hurst = self.compute_hurst(closes[-120:], max_lag=20)
        fractal_dim = round(2.0 - hurst, 3)

        if hurst < 0.42:
            return None

        returns = np.diff(closes[-80:])
        lml_risk = self.compute_lml_tail_risk(returns)
        z_turn = self.detect_polynomial_exponential_turning_point(closes[-45:])

        if htf_trend == "BULLISH":
            if len(swing_lows) < 3 or len(swing_highs) < 2:
                return None

            n1_idx, n1_val = swing_lows[-3]
            n2_idx, n2_val = swing_lows[-2]
            n3_idx, n3_val = swing_lows[-1]

            if not (n1_idx < n2_idx < n3_idx and n3_val < n2_val < n1_val):
                return None

            flag_slice = sub.iloc[n3_idx:]
            f_rel_pos = int(np.argmin(flag_slice["low"].to_numpy()))
            f_idx = n3_idx + f_rel_pos
            f_val = float(sub["low"].iloc[f_idx])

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

            hook_type, cycle_phase, low_vol_f = self._classify_hook_and_cycle_anatomy(
                sub=sub,
                direction="BUY",
                n1=(n1_idx, n1_val),
                n2=(n2_idx, n2_val),
                n3=(n3_idx, n3_val),
                f_node=(f_idx, f_val),
                swing_highs=swing_highs,
                swing_lows=swing_lows,
            )

            vol_ratio = 1.0
            if "volume" in sub.columns and len(sub) >= 15:
                v_mean = float(np.mean(sub["volume"].to_numpy()[-15:]))
                if v_mean > 0:
                    vol_ratio = float(sub["volume"].iloc[-1]) / v_mean

            rf_leg = self.rf_corrector.observe_and_predict(
                geom_pred_leg=kalman_l,
                actual_leg=leg2,
                hurst=hurst,
                atr_norm=atr / max(abs(closes[-1]), 1e-6),
                nsi_score=nsi_score,
                vol_ratio=vol_ratio,
                lml_risk=lml_risk,
            )

            entry_price = float(sub["close"].iloc[-1])
            sl_buffer = (0.5 + 0.35 * lml_risk) * atr
            stop_loss = f_val - sl_buffer
            risk = entry_price - stop_loss
            if risk <= 0:
                return None

            tp1, tp1_source = self._compute_tp1_on_open_node_or_waist(
                direction="BUY",
                entry_price=entry_price,
                n1_val=n1_val,
                n2_val=n2_val,
                swing_highs=swing_highs,
                swing_lows=swing_lows,
            )

            ref_high = max(h[1] for h in swing_highs[-2:])
            impulse_span = max(ref_high - f_val, rf_leg)
            tp2_candidates = [
                f_val + self.FIB_CYCLE_RATIO * impulse_span,
                entry_price + self.FIB_CYCLE_RATIO * (leg1 + rf_leg),
            ]
            nodes_dict: Dict[str, Tuple[int, float]] = {
                "1": (n1_idx, n1_val),
                "2": (n2_idx, n2_val),
                "3": (n3_idx, n3_val),
                "F": (f_idx, f_val),
            }
            if z_turn is not None and z_turn[1] > tp1:
                tp2_candidates.append(z_turn[1])
                nodes_dict["Z"] = (z_turn[0], round(z_turn[1], 5))
            tp2 = max(tp2_candidates)

            rr = (tp1 - entry_price) / risk
            if rr < self.MIN_RR:
                return None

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

            flag_slice = sub.iloc[n3_idx:]
            f_rel_pos = int(np.argmax(flag_slice["high"].to_numpy()))
            f_idx = n3_idx + f_rel_pos
            f_val = float(sub["high"].iloc[f_idx])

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

            hook_type, cycle_phase, low_vol_f = self._classify_hook_and_cycle_anatomy(
                sub=sub,
                direction="SELL",
                n1=(n1_idx, n1_val),
                n2=(n2_idx, n2_val),
                n3=(n3_idx, n3_val),
                f_node=(f_idx, f_val),
                swing_highs=swing_highs,
                swing_lows=swing_lows,
            )

            vol_ratio = 1.0
            if "volume" in sub.columns and len(sub) >= 15:
                v_mean = float(np.mean(sub["volume"].to_numpy()[-15:]))
                if v_mean > 0:
                    vol_ratio = float(sub["volume"].iloc[-1]) / v_mean

            rf_leg = self.rf_corrector.observe_and_predict(
                geom_pred_leg=kalman_l,
                actual_leg=leg2,
                hurst=hurst,
                atr_norm=atr / max(abs(closes[-1]), 1e-6),
                nsi_score=nsi_score,
                vol_ratio=vol_ratio,
                lml_risk=lml_risk,
            )

            entry_price = float(sub["close"].iloc[-1])
            sl_buffer = (0.5 + 0.35 * lml_risk) * atr
            stop_loss = f_val + sl_buffer
            risk = stop_loss - entry_price
            if risk <= 0:
                return None

            tp1, tp1_source = self._compute_tp1_on_open_node_or_waist(
                direction="SELL",
                entry_price=entry_price,
                n1_val=n1_val,
                n2_val=n2_val,
                swing_highs=swing_highs,
                swing_lows=swing_lows,
            )

            ref_low = min(l[1] for l in swing_lows[-2:])
            impulse_span = max(f_val - ref_low, rf_leg)
            tp2_candidates = [
                f_val - self.FIB_CYCLE_RATIO * impulse_span,
                entry_price - self.FIB_CYCLE_RATIO * (leg1 + rf_leg),
            ]
            nodes_dict = {
                "1": (n1_idx, n1_val),
                "2": (n2_idx, n2_val),
                "3": (n3_idx, n3_val),
                "F": (f_idx, f_val),
            }
            if z_turn is not None and z_turn[1] < tp1:
                tp2_candidates.append(z_turn[1])
                nodes_dict["Z"] = (z_turn[0], round(z_turn[1], 5))
            tp2 = min(tp2_candidates)

            rr = (entry_price - tp1) / risk
            if rr < self.MIN_RR:
                return None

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
                nodes=nodes_dict,
                htf_nodes=htf_nodes or {},
            )

        return None
