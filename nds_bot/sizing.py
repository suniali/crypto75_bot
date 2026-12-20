"""nds_bot/sizing.py - single source of truth for position sizing (replaces
calculate_dynamic_lot_size / compute_simple_risk_lot / _round_lot_down usage).
Never rounds UP to the broker minimum: if the risk budget cannot buy volume_min, the trade is skipped."""
from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolSpec:
    tick_size: float      # mt5.symbol_info(sym).trade_tick_size
    tick_value: float     # account-currency value of one tick for 1 lot (trade_tick_value_loss is safer)
    volume_min: float
    volume_step: float
    volume_max: float

    @property
    def loss_per_lot_per_price_unit(self) -> float:
        return self.tick_value / self.tick_size


def spec_from_mt5(symbol: str) -> SymbolSpec:
    import MetaTrader5 as mt5                      # Windows only
    si = mt5.symbol_info(symbol)
    if si is None:
        raise RuntimeError(f"symbol_info({symbol}) failed: {mt5.last_error()}")
    tv = getattr(si, "trade_tick_value_loss", 0.0) or si.trade_tick_value
    return SymbolSpec(si.trade_tick_size, tv, si.volume_min, si.volume_step, si.volume_max)


def compute_volume(risk_amount: float, entry: float, sl: float, spec: SymbolSpec) -> tuple[float, float]:
    """Return (volume, actual_risk_amount). volume == 0.0 means: skip the trade."""
    dist = abs(float(entry) - float(sl))
    if dist <= 1e-12 or risk_amount <= 0 or spec.tick_size <= 0 or spec.tick_value <= 0:
        return 0.0, 0.0
    loss_per_lot = dist * spec.loss_per_lot_per_price_unit
    raw = risk_amount / loss_per_lot
    step = max(spec.volume_step, 1e-9)
    vol = math.floor(raw / step + 1e-9) * step         # floor to the step (epsilon fixes 0.29/0.01 = 28.999..)
    if vol < spec.volume_min - 1e-12:
        return 0.0, 0.0                                # NEVER force volume_min
    vol = min(vol, spec.volume_max)
    decimals = max(0, int(round(-math.log10(step)))) if step < 1 else 0
    vol = round(vol, decimals)
    return vol, round(vol * loss_per_lot, 2)
