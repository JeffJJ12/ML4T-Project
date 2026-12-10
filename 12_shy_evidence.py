import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("market_data.csv", index_col="Date", parse_dates=True)
d = d[d.index < "2025-01-01"]
r = d[["SPY_Return", "SHY_Return", "GLD_Return"]]
roll = r["SPY_Return"].rolling(252).corr(r["SHY_Return"])
print(f"Full-sample corr SPY-SHY: {r['SPY_Return'].corr(r['SHY_Return']):+.2f}")
print(f"Rolling 252d corr: min {roll.min():+.2f}, median {roll.median():+.2f}, max {roll.max():+.2f}, share > 0: {(roll > 0).mean():.0%}")
print(f"Annualised vol: SHY {r['SHY_Return'].std()*np.sqrt(252):.1%}, SPY {r['SPY_Return'].std()*np.sqrt(252):.1%}")

episodes = {"2008 crisis": ("2008-01-01", "2009-06-30"), "2020 COVID": ("2020-02-01", "2020-06-30"), "2022 rate shock": ("2022-01-01", "2022-12-31")}
rows = []
for name, (a, b) in episodes.items():
    row = {"episode": name}
    for t in ["SPY", "SHY", "GLD"]:
        p = d.loc[a:b, f"{t}_Price"]
        row[f"{t}_maxDD"] = (p / p.cummax() - 1).min()
        row[f"{t}_return"] = p.iloc[-1] / p.iloc[0] - 1
    row["corr_SPY_SHY"] = r.loc[a:b, "SPY_Return"].corr(r.loc[a:b, "SHY_Return"])
    rows.append(row)
ev = pd.DataFrame(rows).set_index("episode")
print("\n", ev.round(3).to_string())
ev.to_csv("shy_episodes.csv")
shy = d["SHY_Price"]
dd = shy / shy.cummax() - 1
print(f"\nSHY worst drawdown: {dd.min():.1%} on {dd.idxmin().date()}")

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(roll); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("Rolling 252-day correlation SPY vs SHY")
ax[1].plot(dd); ax[1].set_title("SHY drawdown from running peak")
for s, e in episodes.values():
    for x in ax: x.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="grey", alpha=.15)
fig.tight_layout(); fig.savefig("shy_evidence.png", dpi=150)