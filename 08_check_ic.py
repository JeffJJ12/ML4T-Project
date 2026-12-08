import json, os, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
import common as c

S = "08_check_ic.py"
c.seed_ledger()
df = c.load_data()
tv, _ = c.split(df)
folds = c.wf_folds(tv.index)
ALPHA = json.load(open("frozen_config.json"))["alpha"] if os.path.exists("frozen_config.json") else 100.0
mk = lambda: Ridge(alpha=ALPHA)
pred = c.oos_pred(tv, c.SPY_F, "SPY_Target_Label", mk, folds)
obs = c.ic_hac(pred, tv.SPY_Target_Label)
print(f"Observed SPY IC = {obs[0]:+.3f} HAC CI [{obs[1]:+.3f}, {obs[2]:+.3f}] p={obs[3]:.3f}")

# 1) look-ahead: features on truncated prices must equal features on full prices
raw = df[["SPY_Price", "GLD_Price", "SPY_Return", "GLD_Return"]]
full = c.build_features(raw)
rng = np.random.default_rng(0)
bad = 0
for t in rng.choice(np.arange(400, len(raw)), 25, replace=False):
    cut = c.build_features(raw.iloc[: t + 1]).iloc[-1][c.SPY_F + c.GLD_F]
    bad += not np.allclose(cut.values.astype(float), full.iloc[t][c.SPY_F + c.GLD_F].values.astype(float), equal_nan=True)
print(f"1) look-ahead test: {bad} of 25 dates differ ->", "PASS" if bad == 0 else "FAIL")

# 2) timing placebo
print("2) timing placebo:")
for k in [0, 5, 10, 21]:
    print(f"   shift {k:>2}d: IC={c.ic_hac(pred.shift(k), tv.SPY_Target_Label)[0]:+.3f}")

# 3) shuffled label in 21-day blocks
y = tv.SPY_Target_Label.values.copy()
blocks = [y[i:i + c.H] for i in range(0, len(y), c.H)]
null = []
for b in range(100):
    order = rng.permutation(len(blocks))
    tv2 = tv.copy()
    tv2["SPY_Target_Label"] = np.concatenate([blocks[i] for i in order])[: len(y)]
    p2 = c.oos_pred(tv2, c.SPY_F, "SPY_Target_Label", mk, folds)
    null.append(stats.spearmanr(p2, tv2.SPY_Target_Label, nan_policy="omit")[0])
real = stats.spearmanr(pred, tv.SPY_Target_Label, nan_policy="omit")[0]
p = (1 + np.sum(np.array(null) >= real)) / (len(null) + 1)
print(f"3) shuffled-label: real={real:+.3f}, null 95th pct={np.percentile(null, 95):+.3f}, p={p:.3f}")

# 4) raw forward return, 5) mechanical link to the label denominator
print(f"4) IC vs raw forward return: {c.ic_hac(pred, tv.SPY_FwdRet)[0]:+.3f}")
print(f"5) corr(Vol_20, label denominator) = {tv.SPY_Vol_20.corr(tv.SPY_Return.rolling(21).std() * np.sqrt(252)):.3f}")
print(f"   IC of -SPY_Vol_20 alone: {c.ic_hac(-tv.SPY_Vol_20, tv.SPY_Target_Label)[0]:+.3f}")
c.log_run(S, "ic_check", "spy_ridge", {"alpha": ALPHA}, "val", "ic_spy_hac", obs[0],
          f"CI[{obs[1]:.3f},{obs[2]:.3f}] shuffled_p={p:.3f}", n_trials=0)