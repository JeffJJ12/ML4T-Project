import os, pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAND = {"SPY": "US large cap", "QQQ": "US growth equity", "IWM": "US small cap", "EFA": "Developed ex-US equity",
        "EEM": "Emerging equity", "VNQ": "US REITs", "HYG": "High-yield bonds", "LQD": "Investment-grade corp bonds",
        "TLT": "Long Treasuries", "IEF": "Intermediate Treasuries", "SHY": "Short Treasuries",
        "GLD": "Gold", "DBC": "Broad commodities"}
FILE = "candidate_etf_prices.csv"
if not os.path.exists(FILE):
    import yfinance as yf
    px = yf.download(list(CAND), start="2006-01-01", end="2024-01-01", auto_adjust=True, progress=False)["Close"]
    px.to_csv(FILE)
px = pd.read_csv(FILE, index_col=0, parse_dates=True)
r = px.pct_change()
corr = r.corr(min_periods=500)
corr.round(2).to_csv("correlation_matrix.csv")

tbl = pd.DataFrame({"description": pd.Series(CAND), "corr_with_SPY": corr["SPY"],
                    "first_date": px.apply(lambda s: s.first_valid_index())}).sort_values("corr_with_SPY", ascending=False)
print(tbl.round(2).to_string())
eq = [a for a in ["QQQ", "IWM", "EFA", "EEM", "VNQ"] if a in corr]
print("\nAverage corr with SPY, equity-like ETFs:", round(corr.loc[eq, "SPY"].mean(), 2))
print("Corr with SPY: GLD", round(corr.loc["GLD", "SPY"], 2), "| SHY", round(corr.loc["SHY", "SPY"], 2),
      "| IEF", round(corr.loc["IEF", "SPY"], 2))
bad = r["SPY"] <= r["SPY"].quantile(0.05)
print("\nCorr with SPY on SPY's worst 5% days:\n", r[bad].corr()["SPY"].drop("SPY").round(2).sort_values().to_string())

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=6)
fig.colorbar(im); ax.set_title("Daily-return correlation, candidate ETFs 2006-2023")
fig.tight_layout(); fig.savefig("correlation_matrix.png", dpi=150)