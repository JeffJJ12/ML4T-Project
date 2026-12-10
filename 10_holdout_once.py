import json, os, sys, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import common as c

if "--go" not in sys.argv:
    sys.exit("Holdout locked. Run with --go only when told to.")

S = "10_holdout_once.py"
if os.path.exists("holdout_done.flag") and "--force" not in sys.argv:
    sys.exit("STOP: holdout already used. Re-running = contamination.")
cfg = json.load(open("frozen_config.json"))
df = c.load_data()
tv, ho = c.split(df)
rets = c.get_rets(ho)
CAD, WIN = cfg["cadence"], f"{ho.index[0].date()}..{ho.index[-1].date()}"

def fit_predict(feats, target, model):
    sc = StandardScaler().fit(tv[feats])
    return pd.Series(model.fit(sc.transform(tv[feats]), tv[target]).predict(sc.transform(ho[feats])), index=ho.index)

def from_scores(ps, pg, bands):
    m = c.decision_mask(ho.index, CAD)
    st_s = c.state_path((ps > bands[0]).values, (ps < -bands[0]).values, m)
    st_g = c.state_path((pg > bands[1]).values, (pg < -bands[1]).values, m)
    return c.run_backtest(rets, c.weights_from_states(ho.index, st_s, st_g))

ps = fit_predict(c.SPY_F, "SPY_Target_Label", Ridge(alpha=cfg["alpha"]))
pg = fit_predict(c.GLD_F, "GLD_Target_Label", Ridge(alpha=cfg["alpha"]))
ls = fit_predict(c.SPY_F, "SPY_Target_Label", lgb.LGBMRegressor(**cfg["lgb"]))
lg = fit_predict(c.GLD_F, "GLD_Target_Label", lgb.LGBMRegressor(**cfg["lgb"]))
bt = {"Ridge": from_scores(ps, pg, cfg["band_ridge"]), "LightGBM": from_scores(ls, lg, cfg["band_lgb"])}

m = c.decision_mask(ho.index, CAD)
full_vol = pd.concat([tv, ho])
sts = {}
for a in ["SPY", "GLD"]:
    lo_t, hi_t = tv[f"{a}_Vol_20"].quantile(0.70), tv[f"{a}_Vol_20"].quantile(0.875)
    v = full_vol[f"{a}_Vol_20"].shift(1).loc[ho.index]
    sts[a] = c.state_path((v < lo_t).values, (v > hi_t).values, m)
bt["Rule baseline"] = c.run_backtest(rets, c.weights_from_states(ho.index, sts["SPY"], sts["GLD"]))
bt["Static 1/3 mix"] = c.static_mix(rets)
bt["SPY buy&hold"] = pd.DataFrame({"net": rets["SPY"], "turn": 0.0})

table = pd.DataFrame({k: c.perf(v) for k, v in bt.items()}).T
print(f"HOLDOUT {WIN}\n", table.round(3).to_string())
table.to_csv("results_holdout.csv")
pd.DataFrame({k: v["net"] for k, v in bt.items()}).to_csv("returns_holdout.csv")

r = bt["Ridge"]["net"]
sr, lo, hi = c.sharpe_ci(r)
n = c.trial_count()
dsr, sr_star = c.deflated_sharpe(r, n, c.trial_sharpe_var_daily())
v, cv = c.var_cvar(r)
ic = c.ic_hac(ps, ho.SPY_Target_Label)
print(f"\nRidge holdout Sharpe {sr:.2f} 95% CI [{lo:.2f}, {hi:.2f}]")
print(f"Holdout SPY IC {ic[0]:+.3f} HAC CI [{ic[1]:+.3f}, {ic[2]:+.3f}]")
print(f"DSR (trials = {n}): {dsr:.2%}; expected max random Sharpe = {sr_star:.2f}")
print(f"Strategy 95% VaR {v:.2%} CVaR {cv:.2%} (daily)")
c.log_run(S, "holdout", "single_run", cfg, WIN, "holdout_sharpe_ann", sr, f"CI[{lo:.2f},{hi:.2f}] DSR={dsr:.3f}", n_trials=0)
open("holdout_done.flag", "w").write(pd.Timestamp.now().isoformat())