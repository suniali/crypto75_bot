"""
انجین مدیریت ریسک پویای DVA-AR (نسخه‌ی اصلاح‌شده)

مبنا:
  - اسلایدهای Precision Blueprint / Risk Protocol / Dynamic Capital Resilience
  - مقاله‌ی NDS Money Management (فقط برای ضریب نزدیکی به تارگت و تریل)

ماژول‌ها:
  ۱) موتور نوسان یانگ-ژانگ          -> yang_zhang_sigma()
  ۲) فاصله‌ی ریسک دنباله (Tail-Risk) -> DVAARRiskEngine.tail_distance()
  ۳) بازیابی مستهلک‌شونده (ADR)      -> DVAARRiskEngine.risk_budget()
  ۴) فیلتر اجرای گسسته + کلید قطع    -> DVAARRiskEngine.size_trade()
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_FLOOR
from statistics import NormalDist

import numpy as np

# ---------------------------------------------------------------------------
# پروفایل‌های ریسک (اسلاید «ماتریس پیکربندی سیستم»)
# ---------------------------------------------------------------------------
PROFILES: dict[str, dict] = {
    "conservative": dict(   # کم‌ریسک
        risk_per_trade_pct=0.005,
        recovery_horizon_trades=8,
        recovery_cap_pct=0.0025,
        max_drawdown_pct=0.06,
        lock_cooldown_hours=48.0,
        probation_trades=5,
        inactivity_days=7.0,
    ),
    "balanced": dict(       # ریسک متوسط
        risk_per_trade_pct=0.01,
        recovery_horizon_trades=4,
        recovery_cap_pct=0.0075,
        max_drawdown_pct=0.12,
        lock_cooldown_hours=24.0,
        probation_trades=3,
        inactivity_days=10.0,
    ),
    "aggressive": dict(     # پرریسک
        risk_per_trade_pct=0.02,
        recovery_horizon_trades=2,
        recovery_cap_pct=0.015,
        max_drawdown_pct=0.20,
        lock_cooldown_hours=12.0,
        probation_trades=2,
        inactivity_days=14.0,
    ),
}


@dataclass
class DVAARConfig:
    # --- حساب ---
    account_balance: float = 100.0          # موجودی (Equity) فعلی
    peak_balance: float | None = None       # قله‌ی موجودی؛ اگر None باشد = account_balance

    # --- پروفایل (پیش‌فرض: متوسط) ---
    risk_per_trade_pct: float = 0.01
    recovery_horizon_trades: int = 4
    recovery_cap_pct: float = 0.0075        # سقف جبران، درصد از موجودی فعلی
    max_drawdown_pct: float = 0.12          # آستانه‌ی کلید قطع
    lock_cooldown_hours: float = 24.0       # مدت قفل بعد از رسیدن به سقف افت
    probation_trades: int = 3               # تعداد معامله‌ی آزمایشی (ریسک دفاعی) بعد از باز شدن قفل
    inactivity_days: float = 10.0           # بی‌فعالیتی بیش از این مدت = «قفل بازگشت»

    # --- مدل ریاضی (مقادیر پیشنهادی؛ در اسلایدها نیامده) ---
    alpha_tail: float = 0.05                # z = Φ⁻¹(1-α) = 1.645
    horizon_bars: float = 1.0               # Δt: تعداد کندل نگهداری معامله
    yz_window: int = 20                     # n برای یانگ-ژانگ

    # --- اجرا ---
    point_value_per_lot: float = 1.0
    lot_step: float = 0.01                  # از volume_step نماد در MT5 بخوانید
    min_lot: float = 0.01
    max_lot: float | None = None

    # --- رفتار ---
    circuit_breaker_mode: str = "full"      # "full": همه‌چیز قفل | "recovery_only": فقط جبران قفل
    max_proximity_reduction: float = 0.75   # سقف δ برای ضریب نزدیکی به تارگت

    @classmethod
    def from_profile(cls, name: str, **overrides) -> "DVAARConfig":
        if name not in PROFILES:
            raise ValueError(f"پروفایل نامعتبر: {name}. گزینه‌ها: {list(PROFILES)}")
        return cls(**{**PROFILES[name], **overrides})


@dataclass
class SizingResult:
    lot: float = 0.0
    reason: str = "ok"                # ok / circuit_breaker / invalid_input / stop_too_small / below_min_lot
    base_risk: float = 0.0
    adr_risk: float = 0.0
    proximity_scale: float = 1.0
    total_risk: float = 0.0
    stop_distance: float = 0.0
    drawdown_pct: float = 0.0
    raw_lot: float = 0.0


# ---------------------------------------------------------------------------
# ۱) موتور نوسان یانگ-ژانگ
# ---------------------------------------------------------------------------
def yang_zhang_sigma(opens, highs, lows, closes, n: int = 20) -> float:
    """
    نوسان یانگ-ژانگ برای هر کندل (بر حسب بازده‌ی لگاریتمی، یک عدد کسری مثل 0.012).

        σ²_YZ = σ²_open + k·σ²_close + (1-k)·σ²_RS
        k = 0.34 / (1.34 + (n+1)/(n-1))

    حداقل n+1 کندل لازم است (کندل اول فقط برای close قبلی استفاده می‌شود).
    """
    if n < 2:
        raise ValueError("n باید حداقل 2 باشد")
    O, H, L, C = (np.asarray(a, dtype=float)[-(n + 1):] for a in (opens, highs, lows, closes))
    if len(C) < n + 1:
        raise ValueError(f"حداقل {n + 1} کندل لازم است")
    if min(O.min(), H.min(), L.min(), C.min()) <= 0:
        raise ValueError("قیمت‌ها باید مثبت باشند")

    o = np.log(O[1:] / C[:-1])                    # گپ شبانه
    c = np.log(C[1:] / O[1:])                     # open -> close
    rs = (np.log(H[1:] / C[1:]) * np.log(H[1:] / O[1:]) +
          np.log(L[1:] / C[1:]) * np.log(L[1:] / O[1:]))   # Rogers-Satchell

    var_o = float(np.var(o, ddof=1))
    var_c = float(np.var(c, ddof=1))
    var_rs = float(np.mean(rs))
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return math.sqrt(max(var_o + k * var_c + (1.0 - k) * var_rs, 0.0))


# ---------------------------------------------------------------------------
# ابزارهای کمکی
# ---------------------------------------------------------------------------
def _floor_to_step(x: float, step: float) -> float:
    """گرد کردن رو به پایین به مضرب گام بروکر (هرگز ریسک را بالاتر نمی‌برد)."""
    if step <= 0:
        return x
    d = Decimal(str(x * (1 + 1e-12)))
    s = Decimal(str(step))
    return float((d / s).to_integral_value(rounding=ROUND_FLOOR) * s)


def midpoint(p_rev: float, p_target: float) -> float:
    return (p_rev + p_target) / 2.0


# ---------------------------------------------------------------------------
# وضعیت حساب: قله، افت، قفل و باز شدن خودکار قفل (بدون ذخیره در دیتابیس)
# ---------------------------------------------------------------------------
@dataclass
class AccountState:
    equity: float = 0.0
    peak: float = 0.0                  # قله‌ی مبنا (بعد از هر باز شدن قفل از نو ساخته می‌شود)
    drawdown_pct: float = 0.0          # کسری (0.05 = ۵٪)
    loss_to_recover: float = 0.0
    locked: bool = False
    locked_at: datetime | None = None
    unlock_at: datetime | None = None
    probation_remaining: int = 0       # معامله‌ی آزمایشی باقی‌مانده بعد از باز شدن قفل


def replay_account_state(
    events,
    initial_equity: float,
    max_drawdown_pct: float,
    lock_cooldown_hours: float = 24.0,
    probation_trades: int = 3,
    now: datetime | None = None,
) -> AccountState:
    """
    معاملات را به ترتیب زمانی بازپخش می‌کند. events = [(زمان بسته شدن، سود/زیان خالص), ...]

    قاعده:
      ۱) وقتی افت از قله به سقف پروفایل برسد، حساب قفل می‌شود.
      ۲) بعد از lock_cooldown_hours قفل خودکار باز می‌شود و قله‌ی مبنا برابر موجودی همان لحظه می‌شود
         (وگرنه افت هنوز بالای سقف است و فوراً دوباره قفل می‌شد).
      ۳) probation_trades معامله‌ی بعدی دوره‌ی آزمایشی است (ریسک دفاعی؛ اعمالش با فراخواننده).
    """
    cooldown = timedelta(hours=max(0.0, float(lock_cooldown_hours)))
    equity = peak = max(float(initial_equity), 0.01)
    locked_at: datetime | None = None
    probation_left = 0
    last_ts: datetime | None = None

    if now is None:
        now = datetime.now()

    for ts, pnl in events:
        ts = ts or last_ts or now
        if locked_at is not None and ts >= locked_at + cooldown:
            peak, probation_left, locked_at = equity, int(probation_trades), None
        equity += float(pnl)
        if locked_at is None and probation_left > 0:
            probation_left -= 1
        peak = max(peak, equity)
        dd = (peak - equity) / peak if peak > 0 else 0.0
        if locked_at is None and max_drawdown_pct > 0 and dd >= max_drawdown_pct:
            locked_at, probation_left = ts, 0
        last_ts = ts

    if locked_at is not None and now >= locked_at + cooldown:
        peak, probation_left, locked_at = equity, int(probation_trades), None

    dd = (peak - equity) / peak if peak > 0 else 0.0
    return AccountState(
        equity=equity,
        peak=peak,
        drawdown_pct=max(0.0, dd),
        loss_to_recover=max(0.0, peak - equity),
        locked=locked_at is not None,
        locked_at=locked_at,
        unlock_at=(locked_at + cooldown) if locked_at is not None else None,
        probation_remaining=probation_left,
    )


# ---------------------------------------------------------------------------
# قفل بازگشت (Re-entry): بعد از وقفه‌ی طولانی در معامله، شروع آرام برای برگشت اعتماد به نفس
# ---------------------------------------------------------------------------
@dataclass
class ReturnState:
    active: bool = False
    wins_needed: int = 0               # برد لازم برای باز شدن (از کیفیت معامله‌گر)
    wins_done: int = 0
    trades_done: int = 0               # معامله‌های (برد/ضرر) بعد از بازگشت
    max_trades: int = 0                # سقف ایمنی: بعد از این تعداد، قفل به هر حال تمام می‌شود
    gap_days: float = 0.0              # طول وقفه‌ای که قفل را فعال کرده
    last_trade_at: datetime | None = None
    days_since_last: float = 0.0


def replay_return_state(
    events,
    now: datetime,
    inactivity_days: float,
    requirements_fn,
    has_open_trade: bool = False,
) -> ReturnState:
    """
    events = [(زمان ورود، زمان خروج، نوع: 'win'|'loss'|'be'), ...] به ترتیب زمانی.
    requirements_fn(i) -> (برد لازم، سقف معامله) با کیفیت معامله‌گر قبل از معامله‌ی i.

    قواعد:
      - ژورنال خالی = هیچ قفلی.
      - اگر از آخرین معامله بیش از inactivity_days گذشته و معامله‌ی باز نیست، قفل فعال است.
      - اگر معامله‌گر برگشته، وقفه‌ی بین دو معامله هم قفل را فعال می‌کند و از همان معامله شمرده می‌شود.
      - فقط بردها پیشرفت‌اند؛ ضرر پیشرفت را صفر نمی‌کند و سر به سر نادیده است.
      - با رسیدن به برد لازم، یا سقف معامله، قفل تمام می‌شود (هرگز گیر نمی‌افتد).
    """
    st = ReturnState()
    if not events:
        return st
    gap = timedelta(days=max(0.0, float(inactivity_days)))
    active = False
    need = max_t = wins = trades = 0
    gap_days = 0.0
    prev_exit: datetime | None = None

    for i, (entry, exit_, kind) in enumerate(events):
        start = entry or exit_
        if prev_exit is not None and start is not None and (start - prev_exit) >= gap:
            need, max_t = requirements_fn(i)
            active, wins, trades = True, 0, 0
            gap_days = (start - prev_exit).total_seconds() / 86400.0
        if active and kind != 'be':
            trades += 1
            if kind == 'win':
                wins += 1
            if wins >= need or trades >= max_t:
                active = False
        end = exit_ or start
        if end is not None and (prev_exit is None or end > prev_exit):
            prev_exit = end

    if not active and prev_exit is not None and not has_open_trade and (now - prev_exit) >= gap:
        need, max_t = requirements_fn(len(events))
        active, wins, trades = True, 0, 0
        gap_days = (now - prev_exit).total_seconds() / 86400.0

    st.active = active
    st.wins_needed = int(need) if active else 0
    st.wins_done = int(wins) if active else 0
    st.trades_done = int(trades) if active else 0
    st.max_trades = int(max_t) if active else 0
    st.gap_days = gap_days if active else 0.0
    st.last_trade_at = prev_exit
    st.days_since_last = ((now - prev_exit).total_seconds() / 86400.0) if prev_exit is not None else 0.0
    return st


# ---------------------------------------------------------------------------
# انجین
# ---------------------------------------------------------------------------
class DVAARRiskEngine:
    def __init__(self, cfg: DVAARConfig) -> None:
        self.cfg = cfg
        self.lock_state: AccountState | None = None   # اگر ست شود، منبع حقیقت قفل است
        if self.cfg.peak_balance is None:
            self.cfg.peak_balance = self.cfg.account_balance

    # ----- وضعیت حساب -----
    def update_equity(self, equity: float) -> None:
        """بعد از بسته شدن هر معامله صدا بزنید."""
        self.cfg.account_balance = float(equity)
        self.cfg.peak_balance = max(self.cfg.peak_balance or 0.0, float(equity))

    def reset_peak(self) -> None:
        """بعد از برداشت (Payout) صدا بزنید تا افت کاذب ساخته نشود."""
        self.cfg.peak_balance = self.cfg.account_balance

    def sync_state(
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
        """همگام‌سازی تنظیمات و وضعیت حساب از پروفایل runtime."""
        if account_balance is not None:
            self.cfg.account_balance = float(account_balance)
        if max_drawdown_pct is not None:
            self.cfg.max_drawdown_pct = float(max_drawdown_pct)
        if recovery_horizon_trades is not None:
            self.cfg.recovery_horizon_trades = int(recovery_horizon_trades)
        if point_value_per_lot is not None:
            self.cfg.point_value_per_lot = float(point_value_per_lot)
        if risk_per_trade_pct is not None:
            self.cfg.risk_per_trade_pct = float(risk_per_trade_pct)

        balance = self.cfg.account_balance
        if peak_balance is not None:
            self.cfg.peak_balance = max(float(peak_balance), balance)
        elif current_drawdown_pct is not None:
            dd = min(max(float(current_drawdown_pct), 0.0), 0.999999)
            self.cfg.peak_balance = balance / (1.0 - dd) if balance > 0 else 0.0
        elif loss_to_recover is not None:
            self.cfg.peak_balance = max(balance, balance + max(float(loss_to_recover), 0.0))
        elif self.cfg.peak_balance is None or balance > self.cfg.peak_balance:
            self.cfg.peak_balance = balance

    @property
    def current_drawdown_pct(self) -> float:
        peak = self.cfg.peak_balance or 0.0
        if peak <= 0:
            return 0.0
        return max(0.0, (peak - self.cfg.account_balance) / peak)

    @property
    def loss_to_recover(self) -> float:
        return max(0.0, (self.cfg.peak_balance or 0.0) - self.cfg.account_balance)

    # ----- ۳) بودجه‌ی ریسک: پایه + ADR با میراسازی و سقف -----
    def risk_budget(
        self,
        current_drawdown_pct: float | None = None,
        loss_to_recover: float | None = None,
    ) -> tuple[float, float, bool]:
        """Returns: (ریسک پایه، ریسک جبران، قفل‌شده؟)"""
        cfg = self.cfg
        dd = self.current_drawdown_pct if current_drawdown_pct is None else current_drawdown_pct
        rec_loss = self.loss_to_recover if loss_to_recover is None else loss_to_recover

        base = max(0.0, cfg.account_balance) * cfg.risk_per_trade_pct

        # کلید قطع
        if self.lock_state is not None:
            locked = self.lock_state.locked
        else:
            locked = cfg.max_drawdown_pct > 0 and dd >= cfg.max_drawdown_pct
        if locked and cfg.circuit_breaker_mode == "full":
            return 0.0, 0.0, True

        adr = 0.0
        if not locked and rec_loss > 0 and cfg.recovery_horizon_trades > 0 and cfg.max_drawdown_pct > 0:
            dd_ratio = float(np.clip(dd / cfg.max_drawdown_pct, 0.0, 1.0))
            damping = max(0.0, 1.0 - dd_ratio ** 2)                     # میراسازی سهمی
            adr = (rec_loss / cfg.recovery_horizon_trades) * damping    # توزیع خطی روی افق
            adr = min(adr, cfg.recovery_cap_pct * max(0.0, cfg.account_balance))  # سقف جبران
        return base, adr, locked

    def calculate_risk_amount(self, **kwargs) -> float:
        base, adr, _ = self.risk_budget(**kwargs)
        return base + adr

    # ----- ۲) فاصله‌ی ریسک دنباله -----
    def tail_distance(self, price: float, sigma_yz: float, spread_price: float = 0.0) -> float:
        """d_t = Φ⁻¹(1-α_tail) · P_t · σ_YZ · √Δt + s_spread"""
        z = NormalDist().inv_cdf(1.0 - self.cfg.alpha_tail)
        return z * price * sigma_yz * math.sqrt(self.cfg.horizon_bars) + max(spread_price, 0.0)

    # ----- ضریب نزدیکی به تارگت (مقاله NDS، بخش ۶ و ۷) -----
    def proximity_scale(self, entry: float, take_profit: float | None, reversal_level: float | None) -> float:
        """
        G = (P_entry - P_rev) / (P_target - P_rev) × 100
        δ = 0.3 × (G - 50) / 10      (فقط وقتی G > 50)
        N_final = N × (1 - δ)
        """
        if take_profit is None or reversal_level is None:
            return 1.0
        span = take_profit - reversal_level
        if span == 0:
            return 1.0
        g = (entry - reversal_level) / span * 100.0
        if g <= 50.0:
            return 1.0
        delta = min(0.3 * (g - 50.0) / 10.0, self.cfg.max_proximity_reduction)
        return 1.0 - delta

    # ----- ۴) محاسبه‌ی حجم نهایی -----
    def size_trade(
        self,
        entry: float,
        stop_loss: float | None = None,
        sigma_yz: float | None = None,
        spread_price: float = 0.0,
        take_profit: float | None = None,
        reversal_level: float | None = None,
        current_drawdown_pct: float | None = None,
        loss_to_recover: float | None = None,
    ) -> SizingResult:
        """
        فاصله‌ی ریسک = max(حد ضرر شما، فاصله‌ی دنباله‌ی آماری) + اسپرد
        (حد ضرری تنگ‌تر از نویز آماری بازار، حجم را کاذب بالا نمی‌برد.)
        حداقل یکی از stop_loss یا sigma_yz لازم است.
        """
        cfg = self.cfg
        dd = self.current_drawdown_pct if current_drawdown_pct is None else current_drawdown_pct
        res = SizingResult(drawdown_pct=dd)

        if entry <= 0 or cfg.point_value_per_lot <= 0 or cfg.account_balance <= 0:
            res.reason = "invalid_input"
            return res
        if stop_loss is None and sigma_yz is None:
            res.reason = "invalid_input"
            return res

        base, adr, locked = self.risk_budget(current_drawdown_pct, loss_to_recover)
        res.base_risk, res.adr_risk = base, adr
        if locked and cfg.circuit_breaker_mode == "full":
            res.reason = "circuit_breaker"
            return res

        user_stop = abs(entry - stop_loss) if stop_loss is not None else 0.0
        tail = (self.tail_distance(entry, sigma_yz) if sigma_yz else 0.0)
        stop_dist = max(user_stop, tail) + max(spread_price, 0.0)
        res.stop_distance = stop_dist
        if stop_dist < max(abs(entry) * 1e-4, 1e-5):
            res.reason = "stop_too_small"
            return res

        res.proximity_scale = self.proximity_scale(entry, take_profit, reversal_level)
        res.total_risk = (base + adr) * res.proximity_scale

        res.raw_lot = res.total_risk / (stop_dist * cfg.point_value_per_lot)
        lot = _floor_to_step(res.raw_lot, cfg.lot_step)
        if cfg.max_lot is not None:
            lot = min(lot, cfg.max_lot)
        if lot < cfg.min_lot:
            res.reason = "below_min_lot"
            return res
        res.lot = round(lot, 8)
        return res

    def calculate_position_size(self, *args, **kwargs) -> float:
        return self.size_trade(*args, **kwargs).lot

    # ----- تریل بعد از نقطه‌ی میانی (مقاله NDS، بخش ۸) -----
    def trailing_lot(self, n_final: float, price: float, p_mid: float, p_target: float,
                     stop_distance: float) -> float:
        """
        N_trail = N_final × [1 − λ·(P − P_mid)/(P_target − P_mid)] ،  λ = stop_distance/(P_target − P_mid)
        حجمی که بعد از عبور از نقطه‌ی میانی باید باقی بماند.
        """
        span = p_target - p_mid
        if span == 0 or n_final <= 0:
            return 0.0
        progress = float(np.clip((price - p_mid) / span, 0.0, 1.0))
        lam = abs(stop_distance / span)
        n = max(0.0, n_final * (1.0 - lam * progress))
        return _floor_to_step(n, self.cfg.lot_step)