import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import common as c

S = "09_validate_and_freeze.py"
c.seed_ledger()
df = c.load_data()
tv, _ = c.split(df)
folds = c.wf_folds(tv.index)
rets = c.get_rets(tv)
val_idx = tv.index[folds[0][1][0]:]
WIN = f"{val_idx[0].date()}..{val_idx[-1].date()}"

def strat_from_scores(ps, pg, k, cadence):
    m = c.decision_mask(tv.index, cadence)
    bs, bg = k * ps.std(), k * pg.std()
    st_s = c.state_path((ps > bs).fillna(False).values, (ps < -bs).fillna(False).values, m)
    st_g = c.state_path((pg > bg).fillna(False).values, (pg < -bg).fillna(False).values, m)
    return c.run_backtest(rets, c.weights_from_states(tv.index, st_s, st_g)).loc[val_idx], bs, bg

# A. Ridge alpha sweep, 8 orders of magnitude
best = None
for a in [1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5]:
    ps = c.oos_pred(tv, c.SPY_F, "SPY_Target_Label", lambda: Ridge(alpha=a), folds)
    pg = c.oos_pred(tv, c.GLD_F, "GLD_Target_Label", lambda: Ridge(alpha=a), folds)
    ic_s, lo_s, hi_s, _ = c.ic_hac(ps, tv.SPY_Target_Label)
    ic_g = c.ic_hac(pg, tv.GLD_Target_Label)[0]
    bt, _, _ = strat_from_scores(ps, pg, 0.0, "W")
    sr = c.perf(bt)["sharpe"]
    c.log_run(S, "ridge_alpha", f"alpha={a}", {"alpha": a}, WIN, "val_ic_spy", ic_s)
    c.log_run(S, "ridge_alpha", f"alpha={a}", {"alpha": a}, WIN, "val_sharpe_ann", sr)
    print(f"alpha={a:>8} IC_SPY={ic_s:+.3f} [{lo_s:+.3f},{hi_s:+.3f}] IC_GLD={ic_g:+.3f} Sharpe={sr:.2f}")
    if best is None or (ic_s + ic_g) / 2 > best[0]:
        best = ((ic_s + ic_g) / 2, a, ps, pg)
_, ALPHA, ps, pg = best
print("chosen alpha:", ALPHA)

# B. band x cadence grid
grid = []
for cad in ["W", "M"]:
    for k in [0.0, 0.25, 0.5]:
        bt, bs, bg = strat_from_scores(ps, pg, k, cad)
        p = c.perf(bt)
        c.log_run(S, "band_cadence", f"{cad}_k={k}", {"cadence": cad, "k": k}, WIN, "val_sharpe_ann", p["sharpe"])
        c.log_run(S, "band_cadence", f"{cad}_k={k}", {"cadence": cad, "k": k}, WIN, "val_turnover", p["turnover_per_yr"])
        grid.append((p["sharpe"], cad, k))
        print(f"cadence={cad} k={k}: Sharpe={p['sharpe']:.2f} turnover={p['turnover_per_yr']*100:.0f}%/yr")
_, CAD, K = max(grid)
print("chosen cadence/k:", CAD, K)

# C. LightGBM, one frozen config
LGB = dict(n_estimators=100, learning_rate=0.05, max_depth=3, num_leaves=7, objective="l1", random_state=42, verbose=-1)
ls = c.oos_pred(tv, c.SPY_F, "SPY_Target_Label", lambda: lgb.LGBMRegressor(**LGB), folds)
lg = c.oos_pred(tv, c.GLD_F, "GLD_Target_Label", lambda: lgb.LGBMRegressor(**LGB), folds)
bt_lgb, bs_l, bg_l = strat_from_scores(ls, lg, K, CAD)
c.log_run(S, "lightgbm", "frozen_cfg", LGB, WIN, "val_ic_spy", c.ic_hac(ls, tv.SPY_Target_Label)[0])
c.log_run(S, "lightgbm", "frozen_cfg", LGB, WIN, "val_sharpe_ann", c.perf(bt_lgb)["sharpe"])

# D. rule baseline (thresholds from first training window only)
tr0 = tv.iloc[folds[0][0]]
th = {a: (tr0[f"{a}_Vol_20"].quantile(0.70), tr0[f"{a}_Vol_20"].quantile(0.875)) for a in ["SPY", "GLD"]}
m = c.decision_mask(tv.index, CAD)
sts = {a: c.state_path((tv[f"{a}_Vol_20"].shift(1) < th[a][0]).values,
                       (tv[f"{a}_Vol_20"].shift(1) > th[a][1]).values, m) for a in th}
bt_rule = c.run_backtest(rets, c.weights_from_states(tv.index, sts["SPY"], sts["GLD"])).loc[val_idx]
c.log_run(S, "rule_baseline", "q70_q875", {}, WIN, "val_sharpe_ann", c.perf(bt_rule)["sharpe"])

# E. comparison table
bt_ridge, bs, bg = strat_from_scores(ps, pg, K, CAD)
table = {"Ridge": bt_ridge, "LightGBM": bt_lgb, "Rule baseline": bt_rule,
         "Static 1/3 mix": c.static_mix(rets.loc[val_idx]),
         "SPY buy&hold": pd.DataFrame({"net": rets.loc[val_idx, "SPY"], "turn": 0.0})}
out = pd.DataFrame({k: c.perf(v) for k, v in table.items()}).T
print("\nVALIDATION", WIN); print(out.round(3).to_string())
out.to_csv("results_validation.csv")
pd.DataFrame({k: v["net"] for k, v in table.items()}).to_csv("returns_validation.csv")

# F. Ridge interpretation
co = []
for tr, _ in folds:
    sc = StandardScaler().fit(tv.iloc[tr][c.SPY_F])
    co.append(Ridge(alpha=ALPHA).fit(sc.transform(tv.iloc[tr][c.SPY_F]), tv.iloc[tr]["SPY_Target_Label"]).coef_)
co = pd.DataFrame(co, columns=c.SPY_F)
print(pd.DataFrame({"mean_coef": co.mean(), "sign_consistency": (np.sign(co) == np.sign(co.mean())).mean()}).round(3))
print("per-fold IC (SPY):", np.round(c.fold_ics(ps, tv.SPY_Target_Label, folds), 3))

json.dump({"setup_version": c.SETUP_VERSION, "alpha": ALPHA, "cadence": CAD, "k": K, "lgb": LGB,
           "band_ridge": [bs, bg], "band_lgb": [bs_l, bg_l]}, open("frozen_config.json", "w"), indent=1)
print("frozen_config.json written. Trials in ledger:", c.trial_count())