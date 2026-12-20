import numpy as np, types
from sizing import SymbolSpec, compute_volume
from exits import build_exit_plan, simulate_plan
# --- sizing
xau=SymbolSpec(0.01,1.0,0.01,0.01,50)           # 100 oz: $100 per $1 per lot
print(compute_volume(50, 2000.0, 1996.0, xau))   # risk 50 / (4*100)=0.125 -> 0.12 lots, risk 48
print(compute_volume(2, 2000.0, 1996.0, xau))    # 2/400=0.005 < min -> (0,0)
print(compute_volume(29, 2000.0, 1999.0, xau))   # 0.29 -> 0.29 (float-safe)
# --- exits
P=lambda x: types.SimpleNamespace(price=x)
cfg=types.SimpleNamespace(exit_scheme="thirds",auto_halves_below_win_rate=0.35)
buy=types.SimpleNamespace(nd=-1,o=(P(102.),P(103.)),tp_final=105.,entry=100.)
print("BUY thirds",build_exit_plan(buy,cfg))
sell=types.SimpleNamespace(nd=1,o=(P(98.),P(97.)),tp_final=95.,entry=100.)
print("SELL thirds",build_exit_plan(sell,cfg))
cfg.exit_scheme="halves"; print("BUY halves",build_exit_plan(buy,cfg))
cfg.exit_scheme="auto"; print("auto wr=0.2",build_exit_plan(buy,cfg,0.2)," auto wr=0.5",build_exit_plan(buy,cfg,0.5))
# --- simulation BUY entry 100 sl 99
plan=[(102.,1/3),(103.,1/3),(105.,1/3)]
H=np.array([100,102.5,103.5,106]); L=np.array([100,101,102,104]); C=H.copy()
r=simulate_plan(100,99,1,plan,H,L,C,0,10); print("all targets", round(r["r"],4), "expected", round((2+3+5)/3,4), r["outcome"])
H=np.array([100,102.5,101]); L=np.array([100,101,98.5]); C=np.array([100,101,99])
r=simulate_plan(100,99,1,plan,H,L,C,0,10); print("tp1 then BE stop", round(r["r"],4),"expected",round(2/3,4), r["outcome"])
H=np.array([100,102.5]); L=np.array([100,98.5]); C=H
r=simulate_plan(100,99,1,plan,H,L,C,0,10); print("same-bar SL+TP1", round(r["r"],4),"expected -1", r["outcome"])
# SELL mirror: entry 100 sl 101, plan down
planS=[(98.,1/3),(97.,1/3),(95.,1/3)]
H=np.array([100,99,98]); L=np.array([100,97.5,94]); C=L
r=simulate_plan(100,101,-1,planS,H,L,C,0,10); print("SELL all targets", round(r["r"],4),"expected",round((2+3+5)/3,4), r["outcome"])
