import json, os, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
import common as c

S = "13_ief_robustness.py"
cfg = json.load(open("frozen_config.json"))
if os.path.exists("candidate_etf_prices.csv"):
    ief = pd.read_csv("candidate_etf_prices.csv", index_col=0, parse_dates=True)["IEF"]
else:
    import yfinance as yf
    ief = yf.download("IEF", start="2006-01-01", end="2025-01-01", auto_adjust=True, progress=False)["Close"].squeeze()

df = c.load_data()
df["IEF_Price"] = ief.reindex(df.index, method="ffill")
df["IEF_Return"] = df["IEF_Price"].pct_change()
r, p = df["IEF_Return"], df["IEF_Price"]
df["IEF_Vol_20"] = r.rolling(20).std() * np.sqrt(252)
df["IEF_Vol_60"] = r.rolling(60).std() * np.sqrt(252)
df["IEF_EWMA_Vol_20"] = r.ewm(span=20).std() * np.sqrt(252)
df["IEF_Mom_21"] = p.pct_change(21)
df["IEF_DD_252"] = p / p.rolling(252).max() - 1
df["SPY_IEF_Corr_60"] = df["SPY_Return"].rolling(60).corr(r)
fwd = p.shift(-c.H) / p - 1
df["IEF_Target_Label"] = fwd / (r.rolling(c.H).std() * np.sqrt(252))
FEATS = {"SPY": c.SPY_F, "GLD": c.GLD_F,
         "IEF": ["IEF_Vol_20", "IEF_Vol_60", "IEF_EWMA_Vol_20", "IEF_Mom_21", "IEF_DD_252", "SPY_IEF_Corr_60"]}
df = df.dropna(subset=sum(FEATS.values(), []))
tv, _ = c.split(df)
folds = c.wf_folds(tv.index)
val_idx = tv.index[folds[0][1][0]:]
rets = tv[["SPY_Return", "GLD_Return", "IEF_Return", "SHY_Return"]].rename(columns=lambda x: x.split("_")[0])
mask = c.decision_mask(tv.index, cfg["cadence"])
pred = {a: c.oos_pred(tv, FEATS[a], f"{a}_Target_Label", lambda: Ridge(alpha=cfg["alpha"]), folds) for a in FEATS}

def run(assets):
    W = pd.DataFrame(0.0, index=tv.index, columns=["SPY", "GLD", "IEF", "SHY"])
    for a in assets:
        b = cfg["k"] * pred[a].std()
        W[a] = c.state_path((pred[a] > b).fillna(False).values, (pred[a] < -b).fillna(False).values, mask) / len(assets)
    W["SHY"] = 1 - W[["SPY", "GLD", "IEF"]].sum(axis=1)
    w = W.shift(1); w.iloc[0] = [0, 0, 0, 1.0]
    turn = w.diff().abs().sum(axis=1); turn.iloc[0] = 1.0
    net = (w * rets).sum(axis=1) - turn * c.COST
    return pd.DataFrame({"net": net, "turn": turn}).loc[val_idx]

base, ext = run(["SPY", "GLD"]), run(["SPY", "GLD", "IEF"])
out = pd.DataFrame({"SPY+GLD (main)": c.perf(base), "SPY+GLD+IEF": c.perf(ext)}).T
print(f"Validation {val_idx[0].date()}..{val_idx[-1].date()}\n", out.round(3).to_string())
print("IEF corr with SPY:", round(tv["IEF_Return"].corr(tv["SPY_Return"]), 2))
c.log_run(S, "robustness_ief", "add_IEF_sleeve", {"assets": "SPY,GLD,IEF"}, str(val_idx[0].date()), "val_sharpe_ann",
          c.perf(ext)["sharpe"], "robustness check only; holdout untouched", n_trials=1)