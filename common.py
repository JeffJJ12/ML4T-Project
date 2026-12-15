import os, json, subprocess, datetime as dt
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

SETUP_VERSION = "v4"
# Rehearsal mode (REHEARSAL=1): pretend the holdout is 2023-2024 (already-seen data) to test the holdout tools safely.
if os.environ.get("REHEARSAL") == "1":
    HOLDOUT_START, HOLDOUT_END = "2023-01-01", "2024-12-31"
OUT_DIR = "rehearsal" if os.environ.get("REHEARSAL") == "1" else "holdout"
H = 21
HOLDOUT_START = "2025-01-01"
HOLDOUT_END = "2026-12-01"
COST = 0.0005
LEDGER = "run_log.csv"
SPY_F = ["SPY_Vol_20", "SPY_Vol_60", "SPY_EWMA_Vol_20", "SPY_Mom_21", "SPY_DD_252", "SPY_GLD_Corr_60"]
GLD_F = ["GLD_Vol_20", "GLD_Vol_60", "GLD_EWMA_Vol_20", "GLD_Mom_21", "GLD_DD_252", "SPY_GLD_Corr_60"]
TBILL_FILE = "tbill_daily.csv"


def load_tbill():
    if not os.path.exists(TBILL_FILE):
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
        t = pd.read_csv(url, na_values=["."])
        t.columns = ["Date", "DTB3"]
        t["Date"] = pd.to_datetime(t["Date"])
        t.set_index("Date")["DTB3"].to_csv(TBILL_FILE)
    t = pd.read_csv(TBILL_FILE, index_col=0, parse_dates=True).iloc[:, 0]
    return t.ffill() / 100 / 252


def get_rf(idx):
    try:
        return load_tbill().reindex(idx, method="ffill").fillna(0.0)
    except Exception as e:
        print("WARNING: T-bill rate unavailable, using rf=0:", e)
        return pd.Series(0.0, index=idx)

def build_features(df):
    df = df.copy()
    for a in ["SPY", "GLD"]:
        r, p = df[f"{a}_Return"], df[f"{a}_Price"]
        df[f"{a}_Vol_20"] = r.rolling(20).std() * np.sqrt(252)
        df[f"{a}_Vol_60"] = r.rolling(60).std() * np.sqrt(252)
        df[f"{a}_EWMA_Vol_20"] = r.ewm(span=20).std() * np.sqrt(252)
        df[f"{a}_Mom_21"] = p.pct_change(21)
        df[f"{a}_DD_252"] = p / p.rolling(252).max() - 1
    df["SPY_GLD_Corr_60"] = df["SPY_Return"].rolling(60).corr(df["GLD_Return"])
    return df


def add_labels(df):
    df = df.copy()
    for a in ["SPY", "GLD"]:
        fwd = df[f"{a}_Price"].shift(-H) / df[f"{a}_Price"] - 1
        df[f"{a}_FwdRet"] = fwd
        df[f"{a}_Target_Label"] = fwd / (df[f"{a}_Return"].rolling(H).std() * np.sqrt(252))
    return df


def load_data():
    if os.path.exists("ml_features_dataset.parquet"):
        df = pd.read_parquet("ml_features_dataset.parquet")
        if "SPY_FwdRet" not in df:
            df = df.join(add_labels(df)[["SPY_FwdRet", "GLD_FwdRet"]])
    else:
        raise FileNotFoundError("ml_features_dataset.parquet not found. Run 01_data_collection.py first.")
    return df.dropna(subset=SPY_F + GLD_F)

def split(df):
    tv = df[df.index < HOLDOUT_START].iloc[:-H]
    ho = df[(df.index >= HOLDOUT_START) & (df.index < HOLDOUT_END)]
    return tv, ho

def wf_folds(idx, min_train_years=5, last_year=int(HOLDOUT_START[:4]) - 1, gap=H):
    out = []
    for y in range(idx[0].year + min_train_years, last_year + 1):
        va = np.where(idx.year == y)[0]
        if len(va) == 0 or va[0] - gap <= 0:
            continue
        out.append((np.arange(0, va[0] - gap), va))
    return out


def oos_pred(df, feats, target, make_model, folds):
    pred = pd.Series(np.nan, index=df.index)
    for tr, va in folds:
        sc = StandardScaler().fit(df.iloc[tr][feats])
        m = make_model().fit(sc.transform(df.iloc[tr][feats]), df.iloc[tr][target])
        pred.iloc[va] = m.predict(sc.transform(df.iloc[va][feats]))
    return pred


def ic_hac(pred, target, lags=H):
    d = pd.DataFrame({"p": pred, "t": target}).dropna()
    rp, rt = rankdata(d.p), rankdata(d.t)
    rp, rt = (rp - rp.mean()) / rp.std(), (rt - rt.mean()) / rt.std()
    res = sm.OLS(rt, sm.add_constant(rp)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ic, se = res.params[1], res.bse[1]
    return ic, ic - 1.96 * se, ic + 1.96 * se, res.pvalues[1]


def fold_ics(pred, target, folds):
    return [stats.spearmanr(pred.iloc[va], target.iloc[va], nan_policy="omit")[0] for _, va in folds]


def decision_mask(idx, cadence):
    n = np.arange(len(idx))
    if cadence == "D":
        return np.ones(len(idx), bool)
    last = pd.Series(n, index=idx).groupby(idx.to_period(cadence)).transform("max").values
    return n == last


def state_path(enter, exit_, mask):
    s, out = 0, np.zeros(len(mask))
    for i in range(len(mask)):
        if mask[i]:
            if enter[i]:
                s = 1
            elif exit_[i]:
                s = 0
        out[i] = s
    return out


def weights_from_states(idx, st_spy, st_gld):
    w = pd.DataFrame({"SPY": 0.5 * st_spy, "GLD": 0.5 * st_gld}, index=idx)
    w["SHY"] = 1 - w["SPY"] - w["GLD"]
    return w


def run_backtest(rets, w_target, cost=COST):
    w = w_target.shift(1)
    w.iloc[0] = [0.0, 0.0, 1.0]
    gross = (w * rets[["SPY", "GLD", "SHY"]]).sum(axis=1)
    turn = w.diff().abs().sum(axis=1)
    turn.iloc[0] = w.iloc[0].abs().sum()
    return pd.DataFrame({"net": gross - turn * cost, "gross": gross, "turn": turn})


def get_rets(df):
    return df[["SPY_Return", "GLD_Return", "SHY_Return"]].rename(columns=lambda c: c.split("_")[0])


def static_mix(rets, w=(1 / 3, 1 / 3, 1 / 3)):
    return pd.DataFrame({"net": (rets[["SPY", "GLD", "SHY"]] * np.array(w)).sum(axis=1), "turn": 0.0})


def perf(bt):
    r = bt["net"]
    ex = r - get_rf(r.index)
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    below = dd < 0
    grp = (~below).cumsum()
    years = len(r) / 252
    return {"sharpe": ex.mean() / ex.std(ddof=1) * np.sqrt(252), "ann_ret": cum.iloc[-1] ** (1 / years) - 1,
            "max_dd": dd.min(), "max_dd_days": int(below.groupby(grp).sum().max()),
            "turnover_per_yr": bt["turn"].sum() / years, "end_value": cum.iloc[-1]}


def sharpe_ci(r):
    ex = r - get_rf(r.index)
    sr = ex.mean() / ex.std(ddof=1)
    sk, ku = stats.skew(ex), stats.kurtosis(ex, fisher=False)
    se = np.sqrt((1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (len(ex) - 1))
    return sr * np.sqrt(252), (sr - 1.96 * se) * np.sqrt(252), (sr + 1.96 * se) * np.sqrt(252)


def var_cvar(r, q=0.05):
    v = np.percentile(r, q * 100)
    return v, r[r <= v].mean()


def deflated_sharpe(r, n_trials, var_trial_sr_daily):
    ex = r - get_rf(r.index)
    sr, T = ex.mean() / ex.std(ddof=1), len(ex)
    sk, ku = stats.skew(ex), stats.kurtosis(ex, fisher=False)
    g = 0.5772156649
    sr_star = np.sqrt(var_trial_sr_daily) * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials)
                                             + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (sr - sr_star) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return stats.norm.cdf(z), sr_star * np.sqrt(252)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def log_run(script, family, trial, config, window, metric, value, decision="", n_trials=1):
    row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), git_commit=_commit(), script=script,
               family=f"{SETUP_VERSION}_{family}", trial=trial, config=json.dumps(config, default=str), window=window,
               metric=metric, value=value, decision=decision, n_trials=n_trials)
    pd.DataFrame([row]).to_csv(LEDGER, mode="a", header=not os.path.exists(LEDGER), index=False)


def seed_ledger():
    if os.path.exists(LEDGER):
        return
    log_run("manual", "pre_v3_history", "unlogged_setups", {}, "n/a", "note", np.nan,
            "about 10 setups tried before the ledger existed", n_trials=10)
    log_run("manual", "holdout_contamination", "rule_baseline_run", {}, "2022-2023", "note", np.nan,
            "rule-baseline holdout script was run before setup v3; holdout NOT fully sealed", n_trials=0)


def trial_count():
    d = pd.read_csv(LEDGER)
    return int(d.drop_duplicates(["family", "trial"])["n_trials"].sum())


def trial_sharpe_var_daily():
    d = pd.read_csv(LEDGER)
    s = d[d.metric == "val_sharpe_ann"].drop_duplicates(["family", "trial"])["value"].astype(float)
    return (s.var() / 252) if len(s) > 1 else 0.05 / 252

# ---------------- frozen strategies on the validation window (no holdout)
def validation_strategies():
    from sklearn.linear_model import Ridge
    import lightgbm as lgb
    cfg = json.load(open("frozen_config.json"))
    df = load_data()
    tv, _ = split(df)
    folds = wf_folds(tv.index)
    rets_all = get_rets(tv)
    val_idx = tv.index[folds[0][1][0]:]
    m = decision_mask(tv.index, cfg["cadence"])

    def strat(ps, pg, bands):
        st_s = state_path((ps > bands[0]).fillna(False).values, (ps < -bands[0]).fillna(False).values, m)
        st_g = state_path((pg > bands[1]).fillna(False).values, (pg < -bands[1]).fillna(False).values, m)
        return run_backtest(rets_all, weights_from_states(tv.index, st_s, st_g)).loc[val_idx]

    ps = oos_pred(tv, SPY_F, "SPY_Target_Label", lambda: Ridge(alpha=cfg["alpha"]), folds)
    pg = oos_pred(tv, GLD_F, "GLD_Target_Label", lambda: Ridge(alpha=cfg["alpha"]), folds)
    ls = oos_pred(tv, SPY_F, "SPY_Target_Label", lambda: lgb.LGBMRegressor(**cfg["lgb"]), folds)
    lg = oos_pred(tv, GLD_F, "GLD_Target_Label", lambda: lgb.LGBMRegressor(**cfg["lgb"]), folds)
    tr0 = tv.iloc[folds[0][0]]
    sts = {}
    for a in ["SPY", "GLD"]:
        lo, hi = tr0[f"{a}_Vol_20"].quantile(0.70), tr0[f"{a}_Vol_20"].quantile(0.875)
        sts[a] = state_path((tv[f"{a}_Vol_20"].shift(1) < lo).values, (tv[f"{a}_Vol_20"].shift(1) > hi).values, m)
    r = rets_all.loc[val_idx]
    mix = lambda w: static_mix(r, w).assign(gross=lambda d: d["net"])
    out = {"Ridge": strat(ps, pg, cfg["band_ridge"]), "LightGBM": strat(ls, lg, cfg["band_lgb"]),
           "Rule baseline": run_backtest(rets_all, weights_from_states(tv.index, sts["SPY"], sts["GLD"])).loc[val_idx],
           "Static 1/3 mix": mix((1 / 3, 1 / 3, 1 / 3)), "60/40 SPY/SHY": mix((0.6, 0.0, 0.4)),
           "SPY buy&hold": pd.DataFrame({"net": r["SPY"], "gross": r["SPY"], "turn": 0.0})}
    return dict(cfg=cfg, tv=tv, folds=folds, val_idx=val_idx, rets=r, strategies=out,
                preds={"ridge": (ps, pg), "lgb": (ls, lg)})