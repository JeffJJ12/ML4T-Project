import numpy as np, pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

S = c.validation_strategies()
st, rets, val_idx, tv = S["strategies"], S["rets"], S["val_idx"], S["tv"]
years = len(val_idx) / 252
rf = c.get_rf(val_idx)
sharpe = lambda r: ((r - rf).mean() / (r - rf).std(ddof=1)) * np.sqrt(252)

# 1. cost sweep and break-even
rows = []
for name in ["Ridge", "LightGBM", "Rule baseline"]:
    g, tn = st[name]["gross"], st[name]["turn"]
    for k in [0, 0.5, 1, 2, 3, 4, 6, 10]:
        net = g - tn * k * c.COST
        rows.append(dict(strategy=name, cost_bp=k * c.COST * 1e4, net_sharpe=sharpe(net),
                         net_cagr=(1 + net).prod() ** (1 / years) - 1))
sweep = pd.DataFrame(rows)
sweep.to_csv("cost_sweep.csv", index=False)

be = []
bench = st["60/40 SPY/SHY"]["net"]
for name in ["Ridge", "LightGBM", "Rule baseline"]:
    g, tn = st[name]["gross"], st[name]["turn"]
    turn_yr = tn.sum() / years
    exc_cash = (g - rf).mean() * 252
    exc_bench = (g - bench).mean() * 252
    cs = exc_cash / turn_yr
    regime = "hard floor (fails)" if cs < c.COST else ("gray zone" if cs < 3 * c.COST else "comfortable")
    be.append(dict(strategy=name, turnover_per_yr=turn_yr, approx_hold_days=252 / max(turn_yr / 2, 1e-9),
                   gross_excess_vs_cash=exc_cash, breakeven_bp_vs_cash=cs * 1e4,
                   breakeven_bp_vs_6040=exc_bench / turn_yr * 1e4, regime=regime))
be = pd.DataFrame(be)
print("BREAK-EVEN COST (assumed cost = 5 bp per traded notional)\n", be.round(3).to_string(index=False))
print("(A negative break-even vs 60/40 means the strategy already earns less than 60/40 before any cost.)")
be.to_csv("breakeven.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name in ["Ridge", "LightGBM", "Rule baseline"]:
    s = sweep[sweep.strategy == name]
    ax[0].plot(s.cost_bp, s.net_sharpe, marker="o", label=name)
ax[0].axvline(c.COST * 1e4, color="k", ls="--"); ax[0].set_xlabel("cost per traded notional (bp)"); ax[0].set_title("Net Sharpe vs cost"); ax[0].legend()
r = sweep[sweep.strategy == "Ridge"].set_index("cost_bp")
ax[1].bar(["gross", "net @5bp", "net @15bp"], [r.net_sharpe.iloc[0], r.loc[c.COST * 1e4, "net_sharpe"], r.loc[3 * c.COST * 1e4, "net_sharpe"]],
          color=["grey", "tab:blue", "tab:red"])
ax[1].set_title(f"Ridge: gross to net Sharpe (break-even {be.loc[0, 'breakeven_bp_vs_cash']:.0f} bp vs cash)")
fig.tight_layout(); fig.savefig("fig3_cost_sweep.png", dpi=150)

# 2. stress tests at 3x costs
eps = {"2008 crisis": ("2008-01-01", "2009-06-30"), "2020 COVID": ("2020-02-01", "2020-06-30"), "2022 rate shock": ("2022-01-01", "2022-12-31")}
srows = []
for ename, (a, b) in eps.items():
    sl = val_idx[(val_idx >= a) & (val_idx <= b)]
    if len(sl) < 20:
        print(f"[stress] {ename}: not inside the validation window, skipped")
        continue
    for name in ["Ridge", "Rule baseline", "60/40 SPY/SHY", "SPY buy&hold"]:
        net = st[name]["gross"] - st[name]["turn"] * 3 * c.COST
        e = net.loc[sl]; cum = (1 + e).cumprod()
        srows.append(dict(episode=ename, strategy=name, ret=cum.iloc[-1] - 1, max_dd=(cum / cum.cummax() - 1).min()))
stress = pd.DataFrame(srows)
if len(stress):
    print("\nSTRESS TESTS (costs x3)\n", stress.round(3).to_string(index=False)); stress.to_csv("stress_tests.csv", index=False)

# 3. volatility-target overlay, with and without (t-1 information only, no leverage)
rr = st["Ridge"]["net"]
vol = rr.ewm(span=20).std().shift(1) * np.sqrt(252)
target = rr.iloc[:252].std() * np.sqrt(252)
scale = (target / vol).clip(upper=1.0).fillna(1.0)
ro = scale * rr + (1 - scale) * rets["SHY"] - scale.diff().abs().fillna(0) * c.COST
ov = pd.DataFrame({"Ridge (no overlay)": c.perf(pd.DataFrame({"net": rr, "turn": st["Ridge"]["turn"]})),
                   "Ridge + vol target": c.perf(pd.DataFrame({"net": ro, "turn": st["Ridge"]["turn"] + scale.diff().abs().fillna(0)}))}).T
print(f"\nOVERLAY (target vol {target:.1%}, fixed from first validation year)\n", ov.round(3).to_string())
ov.to_csv("overlay.csv")

# 4. beta to SPY
ex_r, ex_m = rr - rf, rets["SPY"] - rf
res = sm.OLS(ex_r, sm.add_constant(ex_m)).fit(cov_type="HAC", cov_kwds={"maxlags": 21})
rb = (rr.rolling(252).cov(rets["SPY"]) / rets["SPY"].rolling(252).var()).dropna()
print(f"\nBETA to SPY: {res.params.iloc[1]:.2f}  95% CI [{res.params.iloc[1]-1.96*res.bse.iloc[1]:.2f}, {res.params.iloc[1]+1.96*res.bse.iloc[1]:.2f}]; "
      f"rolling 252d min {rb.min():.2f} median {rb.median():.2f} max {rb.max():.2f}")

# 5. regime slice (thresholds known at t-1)
vol_s = tv["SPY_Vol_20"].shift(1)
q1, q2 = vol_s.expanding(252).quantile(1 / 3), vol_s.expanding(252).quantile(2 / 3)
vreg = pd.Series(np.where(vol_s <= q1, "low vol", np.where(vol_s <= q2, "mid vol", "high vol")), index=tv.index)
trend = pd.Series(np.where(tv["SPY_Price"].shift(1) > tv["SPY_Price"].shift(1).rolling(200).mean(), "uptrend", "downtrend"), index=tv.index)
lab = (vreg + " / " + trend).loc[val_idx]
rg = []
for k in sorted(lab.unique()):
    m = lab == k
    r1, rs = rr[m], rets["SPY"][m]
    rg.append(dict(regime=k, days=int(m.sum()),
                   strategy_sharpe=((r1 - rf[m]).mean() / (r1 - rf[m]).std(ddof=1)) * np.sqrt(252),
                   spy_sharpe=((rs - rf[m]).mean() / (rs - rf[m]).std(ddof=1)) * np.sqrt(252), strategy_worst_day=r1.min()))
rg = pd.DataFrame(rg)
print("\nREGIME SLICE (volatility tercile x trend, thresholds known at t-1)\n", rg.round(3).to_string(index=False))
rg.to_csv("regime_slice.csv", index=False)