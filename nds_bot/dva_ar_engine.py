from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class DVAARConfig:
    account_balance: float = 100.0
    risk_per_trade_pct: float = 0.01
    point_value_per_lot: float = 1.0
    current_drawdown_pct: float = 0.0
    max_drawdown_pct: float = 0.10
    loss_to_recover: float = 0.0
    recovery_horizon_trades: int = 5
    tail_risk_atr_mult: float = 0.15


class DVAARRiskEngine:
    """انجین مستقل مدیریت ریسک پویای DVA-AR."""

    def __init__(self, cfg: DVAARConfig) -> None:
        self.cfg = cfg

    def calculate_risk_amount(
        self,
        base_risk_amount: float | None = None,
        vol_scale: float = 1.0,
        target_proximity_scale: float = 1.0,
        current_drawdown_pct: float | None = None,
        max_drawdown_pct: float | None = None,
        loss_to_recover: float | None = None,
        recovery_horizon_trades: int | None = None,
    ) -> float:
        """محاسبه مبلغ ریسک مجاز با منطق DVA-AR (Circuit Breaker + DVA + ADR با میراسازی سهمی)."""
        cur_dd = self.cfg.current_drawdown_pct if current_drawdown_pct is None else current_drawdown_pct
        max_dd = self.cfg.max_drawdown_pct if max_drawdown_pct is None else max_drawdown_pct
        rec_loss = self.cfg.loss_to_recover if loss_to_recover is None else loss_to_recover
        rec_horizon = (
            self.cfg.recovery_horizon_trades if recovery_horizon_trades is None else recovery_horizon_trades
        )

        # کلید قطع (Circuit Breaker): قفل ریسک در صورت رسیدن یا عبور از حداکثر افت سرمایه مجاز
        if max_dd > 0 and cur_dd >= max_dd:
            return 0.0

        raw_base = (
            self.cfg.account_balance * self.cfg.risk_per_trade_pct
            if base_risk_amount is None
            else float(base_risk_amount)
        )
        base_risk_budget = max(0.0, raw_base) * float(np.clip(vol_scale, 0.25, 1.5))

        # بازیابی تطبیقی زیان (ADR) با میراسازی غیرخطی سهمی
        adr_budget = 0.0
        if rec_loss > 0 and rec_horizon > 0 and max_dd > 0:
            dd_ratio = float(np.clip(cur_dd / max_dd, 0.0, 1.0))
            damping = max(0.0, 1.0 - (dd_ratio ** 2))
            adr_budget = (float(rec_loss) / float(rec_horizon)) * damping

        prox_scale = float(np.clip(target_proximity_scale, 0.25, 1.0))
        return max(0.0, (base_risk_budget + adr_budget) * prox_scale)
    
    def calculate_position_size(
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
        stop_dist = abs(entry - stop_loss)
        min_valid_stop = max(abs(entry) * 1e-4, 1e-5)
        if stop_dist < min_valid_stop or self.cfg.point_value_per_lot <= 0 or self.cfg.account_balance <= 0:
            return 0.0
        
        cur_dd = self.cfg.current_drawdown_pct if current_drawdown_pct is None else current_drawdown_pct
        max_dd = self.cfg.max_drawdown_pct if max_drawdown_pct is None else max_drawdown_pct
        rec_loss = self.cfg.loss_to_recover if loss_to_recover is None else loss_to_recover
        rec_horizon = (
            self.cfg.recovery_horizon_trades if recovery_horizon_trades is None else recovery_horizon_trades
        )

        # کلید قطع (Circuit Breaker): قفل حجم در صورت نقض سقف مجاز افت سرمایه
        if max_dd > 0 and cur_dd >= max_dd:
            return 0.0

        # فیلتر نوسان (DVA)
        vol_ref = atr if atr > 0 else stop_dist
        vol_ratio = stop_dist / max(vol_ref, 1e-9)
        vol_scale = float(np.clip(vol_ratio, 0.25, 1.5))

        # محافظت در برابر ریسک دُم (Tail-Risk Buffer) + اسپرد زنده نماد
        effective_spread = max(float(spread_price), 0.0)
        effective_stop_dist = stop_dist + effective_spread + (self.cfg.tail_risk_atr_mult * atr if atr > 0 else 0.0)
        base_risk_budget = self.cfg.account_balance * self.cfg.risk_per_trade_pct * vol_scale

        # بازیابی تطبیقی زیان (ADR) با میراسازی غیرخطی سهمی
        adr_budget = 0.0
        if rec_loss > 0 and rec_horizon > 0 and max_dd > 0:
            dd_ratio = float(np.clip(cur_dd / max_dd, 0.0, 1.0))
            damping = max(0.0, 1.0 - (dd_ratio ** 2))
            adr_budget = (rec_loss / rec_horizon) * damping

        # تعدیل نزدیکی به تارگت و نقطه میانی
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

        total_risk_amount = max(0.0, (base_risk_budget + adr_budget) * target_proximity_scale)
        raw_lot = total_risk_amount / (effective_stop_dist * self.cfg.point_value_per_lot)

        if raw_lot < 0.01:
            return 0.0
        return round(raw_lot, 2)