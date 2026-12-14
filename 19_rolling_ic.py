import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

S = c.validation_strategies()
tv, st, val_idx = S["tv"], S["strategies"], S["val_idx"]
ridge, lgbm = S["preds"]["ridge"][0], S["preds"]["lgb"][0]
y = tv["SPY_Target_Label"]
W = 63                                                          # about 3 months
scores = {"Ridge": ridge, "LightGBM": lgbm, "Rule (-Vol_20)": (-tv["SPY_Vol_20"]).where(ridge.notna())}

def rolling_ic(p, y, w=W):
    d = pd.DataFrame({"p": p, "y": y}).dropna()
    out = [spearmanr(d.p.iloc[i - w:i], d.y.iloc[i - w:i])[0] for i in range(w, len(d) + 1)]
    return pd.Series(out, index=d.index[w - 1:])

ric = {k: rolling_ic(v, y) for k, v in scores.items()}
rf = c.get_rf(val_idx)
rs = lambda r, w=126: ((r - rf).rolling(w).mean() / (r - rf).rolling(w).std()) * np.sqrt(252)

fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for k, s in ric.items():
    ax[0].plot(s, label=f"{k} (mean {s.mean():+.2f})", lw=1.6 if k == "Ridge" else 0.9)
ax[0].axhline(0, color="k", lw=.8)
ax[0].set_title("Rolling 63-day IC, SPY label (noisy: 21-day labels overlap, so ~3 independent points per window)")
ax[0].legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02))
for k, ls_ in [("Ridge", "-"), ("60/40 SPY/SHY", "--"), ("SPY buy&hold", ":")]:
    ax[1].plot(rs(st[k]["net"]).dropna(), label=k, lw=1.8 if k == "Ridge" else 1.2, ls=ls_)
ax[1].axhline(0, color="k", lw=.8); ax[1].set_title("Rolling 126-day Sharpe (net of costs, T-bill risk-free)"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig2b_rolling_ic_sharpe.png", dpi=150)

fig, ax = plt.subplots(figsize=(9, 4.5))
for k in ["Ridge", "Rule baseline", "60/40 SPY/SHY", "SPY buy&hold"]:
    ax.plot((1 + st[k]["net"]).cumprod(), label=k, lw=2 if k == "Ridge" else 1)
ax.set_title("Validation period only: growth of $1, net of costs"); ax.legend(); fig.tight_layout()
fig.savefig("fig1_equity_validation.png", dpi=150)

r = ric["Ridge"]
print(f"Ridge rolling IC: share of days > 0 = {(r > 0).mean():.0%}, min {r.min():+.2f}, median {r.median():+.2f}, max {r.max():+.2f}")
print("Share of days with positive rolling IC, by model:", {k: f"{(v > 0).mean():.0%}" for k, v in ric.items()})
print("Ridge rolling IC by year (mean):\n", r.groupby(r.index.year).mean().round(3).to_string())
print("saved fig2b_rolling_ic_sharpe.png, fig1_equity_validation.png")