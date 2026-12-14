import numpy as np, pandas as pd
from scipy.stats import rankdata
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

S = c.validation_strategies()
tv, folds, cfg = S["tv"], S["folds"], S["cfg"]
ridge, lgbm = S["preds"]["ridge"], S["preds"]["lgb"]
models = {
    "SPY": {"Rule (-Vol_20)": (-tv["SPY_Vol_20"]).where(ridge[0].notna()), "Ridge": ridge[0], "LightGBM": lgbm[0]},
    "GLD": {"Rule (-Vol_20)": (-tv["GLD_Vol_20"]).where(ridge[1].notna()), "Ridge": ridge[1], "LightGBM": lgbm[1]},
}

def z(x):
    r = rankdata(x)
    return (r - r.mean()) / r.std()

def paired_delta(a, b, y, lags=c.H):
    d = pd.DataFrame({"a": a, "b": b, "y": y}).dropna()
    dt = z(d.y) * (z(d.a) - z(d.b))
    res = sm.OLS(dt, np.ones(len(dt))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    m, se = res.params[0], res.bse[0]
    return m, m - 1.96 * se, m + 1.96 * se

rows = []
for a, mm in models.items():
    y = tv[f"{a}_Target_Label"]
    for name, p in mm.items():
        ic, lo, hi, _ = c.ic_hac(p, y)
        fi = np.array(c.fold_ics(p, y, folds))
        rows.append(dict(asset=a, comparison=name, ic=ic, ci_lo=lo, ci_hi=hi, pct_pos_folds=(fi > 0).mean()))
    for hi_m, lo_m in [("Ridge", "Rule (-Vol_20)"), ("LightGBM", "Ridge"), ("LightGBM", "Rule (-Vol_20)")]:
        d, lo, hi = paired_delta(mm[hi_m], mm[lo_m], y)
        rows.append(dict(asset=a, comparison=f"delta: {hi_m} minus {lo_m}", ic=d, ci_lo=lo, ci_hi=hi, pct_pos_folds=np.nan))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
t.round(4).to_csv("model_compare.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
years = [tv.index[va[0]].year for _, va in folds]
for ax, a in zip(axes, ["SPY", "GLD"]):
    for k, (name, p) in enumerate(models[a].items()):
        ax.bar(np.arange(len(years)) + k * 0.27, c.fold_ics(p, tv[f"{a}_Target_Label"], folds), width=0.27, label=name)
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(np.arange(len(years)) + 0.27); ax.set_xticklabels(years, rotation=60)
    ax.set_title(f"{a}: IC per validation fold")
axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig("fig2_fold_ic.png", dpi=150)

try:
    import shap, lightgbm as lgb
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(tv[c.SPY_F])
    X = pd.DataFrame(sc.transform(tv[c.SPY_F]), columns=c.SPY_F, index=tv.index)
    mdl = lgb.LGBMRegressor(**cfg["lgb"]).fit(X, tv["SPY_Target_Label"])
    sv = shap.TreeExplainer(mdl).shap_values(X)
    plt.figure(); shap.summary_plot(sv, X, show=False); plt.tight_layout(); plt.savefig("fig5_shap_lgbm_spy.png", dpi=150)
    print("mean |SHAP| per feature:\n", pd.Series(np.abs(sv).mean(0), index=c.SPY_F).sort_values(ascending=False).round(3).to_string())
except Exception as e:
    print("SHAP skipped:", e)