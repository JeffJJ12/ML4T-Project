import json, os, sys, subprocess, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import common as c

S = "10_holdout_once.py"
if "--go" not in sys.argv:
    sys.exit("Holdout locked. Run with --go only when told to.")
REHEARSAL = c.OUT_DIR == "rehearsal"
if os.path.exists(f"{c.OUT_DIR}/holdout_done.flag") and "--force" not in sys.argv and not REHEARSAL:
    sys.exit("STOP: holdout already used (holdout/holdout_done.flag exists). Re-running = contamination.")

def git(*a):
    return subprocess.check_output(["git", *a], stderr=subprocess.DEVNULL).decode().strip()

if REHEARSAL:
    print("REHEARSAL MODE: pretend holdout = 2023-2024 (already seen). Output goes to rehearsal/.")
if REHEARSAL:
    print("REHEARSAL MODE: pretend holdout = 2023-2024 (already seen). Output goes to rehearsal/.")
try:
    dirty = [l for l in git("status", "--porcelain").splitlines() if l[3:].endswith((".py", ".yaml", "frozen_config.json"))]
    git("ls-files", "--error-unmatch", "frozen_config.json")
except Exception:
    if not REHEARSAL:
        sys.exit("STOP: git check failed. frozen_config.json must be committed before the holdout run.")
    dirty = []
if dirty and not REHEARSAL:
    sys.exit("STOP: commit these first so the freeze is timestamped in git:\n  " + "\n  ".join(dirty))
COMMIT = git("rev-parse", "--short", "HEAD")
os.makedirs(c.OUT_DIR, exist_ok=True)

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
full_vol = df   # full series (tv has the last 21 pre-holdout rows purged)
sts = {}
for a in ["SPY", "GLD"]:
    lo_t, hi_t = tv[f"{a}_Vol_20"].quantile(0.70), tv[f"{a}_Vol_20"].quantile(0.875)
    v = full_vol[f"{a}_Vol_20"].shift(1).loc[ho.index]
    sts[a] = c.state_path((v < lo_t).values, (v > hi_t).values, m)
bt["Rule baseline"] = c.run_backtest(rets, c.weights_from_states(ho.index, sts["SPY"], sts["GLD"]))
mix = lambda w: c.static_mix(rets, w).assign(gross=lambda d: d["net"])
bt["Static 1/3 mix"] = mix((1 / 3, 1 / 3, 1 / 3))
bt["60/40 SPY/SHY"] = mix((0.6, 0.0, 0.4))
bt["SPY buy&hold"] = pd.DataFrame({"net": rets["SPY"], "gross": rets["SPY"], "turn": 0.0})

pd.concat({k: v[["net", "gross", "turn"]] for k, v in bt.items()}, axis=1).pipe(
    lambda d: d.set_axis([f"{a}|{b}" for a, b in d.columns], axis=1)).to_csv(f"{c.OUT_DIR}/backtests.csv")
pd.DataFrame({"ridge_spy": ps, "ridge_gld": pg, "lgb_spy": ls, "lgb_gld": lg}).to_csv(f"{c.OUT_DIR}/predictions.csv")
table = pd.DataFrame({k: c.perf(v) for k, v in bt.items()}).T
table.to_csv(f"{c.OUT_DIR}/results_holdout.csv")
print(f"HOLDOUT {WIN}\n", table.round(3).to_string())

r = bt["Ridge"]["net"]
sr, lo, hi = c.sharpe_ci(r)
n = c.trial_count()
dsr, sr_star = c.deflated_sharpe(r, n, c.trial_sharpe_var_daily())
v, cv = c.var_cvar(r)
ic = c.ic_hac(ps, ho.SPY_Target_Label)
metrics = dict(window=WIN, n_days=len(ho), git_commit=COMMIT, setup_version=cfg.get("setup_version"), config=cfg,
               ridge_sharpe=sr, ridge_sharpe_ci=[lo, hi], dsr=dsr, expected_max_random_sharpe=sr_star, trials=n,
               var95=v, cvar95=cv, ic_spy=ic[0], ic_spy_ci=[ic[1], ic[2]], run_time=pd.Timestamp.now().isoformat())
json.dump(metrics, open(f"{c.OUT_DIR}/metrics.json", "w"), indent=1, default=float)
print(f"\nRidge holdout Sharpe {sr:.2f} 95% CI [{lo:.2f}, {hi:.2f}]")
print(f"Holdout SPY IC {ic[0]:+.3f} HAC CI [{ic[1]:+.3f}, {ic[2]:+.3f}]")
print(f"DSR (trials = {n}): {dsr:.2%}; expected max random Sharpe = {sr_star:.2f}")
print(f"Strategy 95% VaR {v:.2%} CVaR {cv:.2%} (daily)")
c.log_run(S, "holdout", "single_run", cfg, WIN, "holdout_sharpe_ann", sr, f"CI[{lo:.2f},{hi:.2f}] DSR={dsr:.3f}", n_trials=0)
open(f"{c.OUT_DIR}/holdout_done.flag", "w").write(json.dumps({"time": metrics["run_time"], "commit": COMMIT}))
print(f"\nsaved to {c.OUT_DIR}/")