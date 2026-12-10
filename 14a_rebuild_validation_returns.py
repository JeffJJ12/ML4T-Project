import json, pandas as pd
from sklearn.linear_model import Ridge
import lightgbm as lgb
import common as c

cfg = json.load(open("frozen_config.json"))
df = c.load_data()
tv, _ = c.split(df)
folds = c.wf_folds(tv.index)
rets = c.get_rets(tv)
val_idx = tv.index[folds[0][1][0]:]
m = c.decision_mask(tv.index, cfg["cadence"])

def strat(ps, pg, bands):
    st_s = c.state_path((ps > bands[0]).fillna(False).values, (ps < -bands[0]).fillna(False).values, m)
    st_g = c.state_path((pg > bands[1]).fillna(False).values, (pg < -bands[1]).fillna(False).values, m)
    return c.run_backtest(rets, c.weights_from_states(tv.index, st_s, st_g)).loc[val_idx]

ps = c.oos_pred(tv, c.SPY_F, "SPY_Target_Label", lambda: Ridge(alpha=cfg["alpha"]), folds)
pg = c.oos_pred(tv, c.GLD_F, "GLD_Target_Label", lambda: Ridge(alpha=cfg["alpha"]), folds)
ls = c.oos_pred(tv, c.SPY_F, "SPY_Target_Label", lambda: lgb.LGBMRegressor(**cfg["lgb"]), folds)
lg = c.oos_pred(tv, c.GLD_F, "GLD_Target_Label", lambda: lgb.LGBMRegressor(**cfg["lgb"]), folds)
tr0 = tv.iloc[folds[0][0]]
sts = {}
for a in ["SPY", "GLD"]:
    lo, hi = tr0[f"{a}_Vol_20"].quantile(0.70), tr0[f"{a}_Vol_20"].quantile(0.875)
    sts[a] = c.state_path((tv[f"{a}_Vol_20"].shift(1) < lo).values, (tv[f"{a}_Vol_20"].shift(1) > hi).values, m)
out = {"Ridge": strat(ps, pg, cfg["band_ridge"]), "LightGBM": strat(ls, lg, cfg["band_lgb"]),
       "Rule baseline": c.run_backtest(rets, c.weights_from_states(tv.index, sts["SPY"], sts["GLD"])).loc[val_idx],
       "Static 1/3 mix": c.static_mix(rets.loc[val_idx]),
       "SPY buy&hold": pd.DataFrame({"net": rets.loc[val_idx, "SPY"], "turn": 0.0})}
pd.DataFrame({k: v["net"] for k, v in out.items()}).to_csv("returns_validation.csv")
print("rebuilt returns_validation.csv from frozen config")