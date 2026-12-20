"""nds_bot/exits.py - exit plan (thirds / halves) + generic trade simulation for the NDS engine."""
from __future__ import annotations
import numpy as np


def _pick_scheme(cfg, recent_win_rate):
    if cfg.exit_scheme in ("thirds", "halves"):
        return cfg.exit_scheme
    # "auto": halves only when the recent win rate is known AND below the threshold
    if recent_win_rate is not None and recent_win_rate < cfg.auto_halves_below_win_rate:
        return "halves"
    return "thirds"


def build_exit_plan(setup, cfg, recent_win_rate=None):
    """List of (price, fraction) ordered from the nearest to the farthest target. Fractions sum to 1.
    Targets: nearest open node, furthest open node (both open nodes closed), final target (HTF node 3)."""
    nd = setup.nd                                   # +1: SELL setup (targets below), -1: BUY setup
    d = -nd                                         # trade direction
    opens = [setup.o[0].price, setup.o[1].price]
    near = max(opens) if nd == 1 else min(opens)
    far = min(opens) if nd == 1 else max(opens)
    final = setup.tp_final
    if d * (final - far) < 0:                       # final must not be nearer than the furthest open node
        final = far
    scheme = _pick_scheme(cfg, recent_win_rate)
    raw = ([(near, 1 / 3), (far, 1 / 3), (final, 1 / 3)] if scheme == "thirds"
           else [(far, 0.5), (final, 0.5)])
    raw = [(px, w) for px, w in raw if d * (px - setup.entry) > 0]       # only targets beyond entry
    if not raw:
        return []
    merged: list[list[float]] = []
    for px, w in sorted(raw, key=lambda t: d * t[0]):
        if merged and np.isclose(merged[-1][0], px):
            merged[-1][1] += w
        else:
            merged.append([px, w])
    tot = sum(w for _, w in merged)
    return [(float(px), float(w / tot)) for px, w in merged]


def simulate_plan(entry, sl, d, plan, high, low, close, start, max_hold,
                  cost_price=0.0, move_be_after_first=True, same_bar_sl_first=True):
    risk = abs(entry - sl)
    if risk <= 0 or not plan:
        return {"r": 0.0, "outcome": "invalid", "tp_filled": 0, "bars_held": 0}
    cost_r = cost_price / risk
    rem, realized, filled, active_sl = 1.0, 0.0, 0, float(sl)
    end = min(len(high), start + 1 + max_hold)
    for b in range(start + 1, end):
        hi, lo = high[b], low[b]
        sl_hit = (lo <= active_sl) if d == 1 else (hi >= active_sl)
        k = 0
        while filled + k < len(plan):
            px = plan[filled + k][0]
            if (hi >= px) if d == 1 else (lo <= px):
                k += 1
            else:
                break
        if sl_hit and k > 0 and same_bar_sl_first:                       # conservative intra-bar order
            realized += rem * d * (active_sl - entry) / risk
            return {"r": realized - cost_r, "outcome": "sl_after_fill" if filled else "sl",
                    "tp_filled": filled, "bars_held": b - start}
        for px, w in plan[filled:filled + k]:
            realized += w * d * (px - entry) / risk
            rem -= w
        filled += k
        if k > 0 and move_be_after_first:
            active_sl = max(active_sl, entry) if d == 1 else min(active_sl, entry)
        if rem <= 1e-9:
            return {"r": realized - cost_r, "outcome": "tp_final", "tp_filled": filled, "bars_held": b - start}
        if sl_hit:
            sl_px = sl if (k > 0 and not same_bar_sl_first) else active_sl
            realized += rem * d * (sl_px - entry) / risk
            return {"r": realized - cost_r, "outcome": "sl_after_fill" if filled else "sl",
                    "tp_filled": filled, "bars_held": b - start}
    last = close[end - 1]
    realized += rem * d * (last - entry) / risk
    return {"r": realized - cost_r, "outcome": "timeout_after_fill" if filled else "timeout",
            "tp_filled": filled, "bars_held": end - start - 1}
