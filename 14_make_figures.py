import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

val = pd.read_csv("returns_validation.csv", index_col=0, parse_dates=True)
hb = pd.read_csv("holdout/backtests.csv", index_col=0, parse_dates=True)
ho = hb[[x for x in hb.columns if x.endswith("|net")]].rename(columns=lambda x: x.split("|")[0])
boundary = ho.index[0]

fig, ax = plt.subplots(figsize=(9, 5))
for col in val.columns:
    v = (1 + val[col]).cumprod()
    h = (1 + ho[col]).cumprod() * v.iloc[-1]
    ax.plot(pd.concat([v, h]), label=col, lw=2 if col == "Ridge" else 1)
ax.axvline(boundary, color="k", ls="--"); ax.text(boundary, ax.get_ylim()[1] * 0.97, " holdout starts", va="top")
ax.set_title("Equity curves, net of costs (growth of $1)"); ax.legend(); fig.tight_layout()
fig.savefig("fig1_equity_curves.png", dpi=150)

r = pd.concat([val["Ridge"], ho["Ridge"]])
cum = (1 + r).cumprod()
dd = cum / cum.cummax() - 1
fig, ax = plt.subplots(figsize=(9, 4))
ax.fill_between(dd.index, dd, 0, color="tab:red", alpha=.4)
for lvl, name in [(-.05, "watch"), (-.10, "halve"), (-.15, "halt"), (-.20, "unwind")]:
    ax.axhline(lvl, color="k", ls=":", lw=.8); ax.text(dd.index[0], lvl, f" {name} {lvl:.0%}", va="bottom", fontsize=8)
ax.axvline(boundary, color="k", ls="--")
ax.set_title("Ridge strategy drawdown vs kill-switch thresholds"); fig.tight_layout()
fig.savefig("fig6_drawdown_killswitch.png", dpi=150)