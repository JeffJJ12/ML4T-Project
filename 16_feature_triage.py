import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import common as c

df = c.load_data()
tv, _ = c.split(df)
folds = c.wf_folds(tv.index)
vr = np.concatenate([va for _, va in folds])
HURDLE = 2 * 2 * c.COST
print(f"Validation rows: {len(vr)}; effective sample about {len(vr) / c.H:.0f} (21-day overlapping labels)")

rows = []
for a in ["SPY", "GLD"]:
    y, price, ret = tv[f"{a}_Target_Label"], tv[f"{a}_Price"], tv[f"{a}_Return"]
    fwd21 = tv[f"{a}_FwdRet"]
    for f in (c.SPY_F if a == "SPY" else c.GLD_F):
        x = tv[f]
        ic, lo, hi, p = c.ic_hac(x.iloc[vr], y.iloc[vr])
        fold = np.array(c.fold_ics(x, y, folds))
        icir = fold.mean() / fold.std(ddof=1)
        same = float((np.sign(fold) == np.sign(fold.mean())).mean())
        ic_placebo = c.ic_hac(x.shift(21).iloc[vr], y.iloc[vr])[0]
        decay = []
        for h in (5, 21, 63):
            lab = (price.shift(-h) / price - 1) / (ret.rolling(h).std() * np.sqrt(252))
            decay.append(stats.spearmanr(x.iloc[vr], lab.iloc[vr], nan_policy="omit")[0])
        q = pd.qcut(x.iloc[vr], 5, labels=False, duplicates="drop")
        qm = fwd21.iloc[vr].groupby(q.values).mean()
        mono = stats.spearmanr(qm.index, qm.values)[0]
        spread = qm.iloc[-1] - qm.iloc[0]
        rows.append(dict(asset=a, feature=f, ic=ic, ci_lo=lo, ci_hi=hi, p=p, icir=icir, same_sign_folds=same,
                         ic_placebo21=ic_placebo, ic_h5=decay[0], ic_h21=decay[1], ic_h63=decay[2],
                         quintile_mono=mono, q5_minus_q1_21d=spread))
t = pd.DataFrame(rows)
t["p_bh"] = multipletests(t.p, alpha=0.05, method="fdr_bh")[1]
t["bh_sig"] = t.p_bh < 0.05

def decide(r):
    slow = abs(r.ic_placebo21) >= 0.5 * abs(r.ic) and abs(r.ic) > 0.02
    if (r.ci_lo < 0 < r.ci_hi) and r.same_sign_folds < 0.6 and not r.bh_sig:
        return "STOP"
    if r.bh_sig and r.same_sign_folds >= 0.7 and abs(r.quintile_mono) >= 0.8 and abs(r.q5_minus_q1_21d) > HURDLE and not slow:
        return "PROCEED"
    return "REVISE"
t["decision"] = t.apply(decide, axis=1)
t["note"] = np.where((t.ic_placebo21.abs() >= 0.5 * t.ic.abs()) & (t.ic.abs() > 0.02), "slow state proxy (placebo keeps IC)", "")
print(f"Number of tests (searched set) = {len(t)}; Benjamini-Hochberg at 5%\n")
print(t[["asset", "feature", "ic", "ci_lo", "ci_hi", "icir", "same_sign_folds", "ic_placebo21", "quintile_mono", "p_bh", "decision"]].round(3).to_string(index=False))
print("\nDecisions:", t.decision.value_counts().to_dict())
t.round(4).to_csv("feature_triage.csv", index=False)