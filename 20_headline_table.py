import json, numpy as np, pandas as pd
import common as c

S = c.validation_strategies()
st, folds, tv, val_idx, rets_v = S["strategies"], S["folds"], S["tv"], S["val_idx"], S["rets"]
hb = pd.read_csv(f"{c.OUT_DIR}/backtests.csv", index_col=0, parse_dates=True)
hp = pd.read_csv(f"{c.OUT_DIR}/predictions.csv", index_col=0, parse_dates=True)
df = c.load_data()
_, ho = c.split(df)
hs = {k: hb[[f"{k}|net", f"{k}|gross", f"{k}|turn"]].set_axis(["net", "gross", "turn"], axis=1)
      for k in {x.split("|")[0] for x in hb.columns}}
N = c.trial_count()
VAR = c.trial_sharpe_var_daily()

def mtrl(sr_ann):
    return ((1.645 + 0.84) / sr_ann) ** 2 if sr_ann > 0 else np.nan

def overlay(net, shy, target):
    vol = net.ewm(span=20).std().shift(1) * np.sqrt(252)
    sc = (target / vol).clip(upper=1.0).fillna(1.0)
    return sc * net + (1 - sc) * shy - sc.diff().abs().fillna(0) * c.COST

target = st["Ridge"]["net"].iloc[:252].std() * np.sqrt(252)

def column(bt, ic_tuple, fold_ic, shy, bench):
    g, net, tn = bt["gross"], bt["net"], bt["turn"]
    years = len(net) / 252
    rf = c.get_rf(net.index)
    gs = c.sharpe_ci(g)
    be = ((g - rf).mean() * 252) / (tn.sum() / years) * 1e4
    ro = overlay(net, shy, target)
    p_o = c.perf(pd.DataFrame({"net": ro, "turn": tn}))
    p = c.perf(bt)
    dsr, _ = c.deflated_sharpe(net, N, VAR)
    return {
        "Signal: SPY daily IC [HAC 95% CI]": f"{ic_tuple[0]:+.3f} [{ic_tuple[1]:+.3f}, {ic_tuple[2]:+.3f}]",
        "Signal: ICIR (per fold)": f"{np.mean(fold_ic) / np.std(fold_ic, ddof=1):.2f}",
        "Signal: share of positive folds": f"{np.mean(np.array(fold_ic) > 0):.0%}",
        "Portfolio: gross Sharpe [CI]": f"{gs[0]:.2f} [{gs[1]:.2f}, {gs[2]:.2f}]",
        "Portfolio: max drawdown": f"{p['max_dd']:.1%}",
        "Portfolio: turnover per year": f"{p['turnover_per_yr']:.2f}",
        "Costs: net Sharpe at 5 bp": f"{p['sharpe']:.2f}",
        "Costs: break-even cost (bp vs cash)": f"{be:.0f}",
        "Overlay: net Sharpe / max DD": f"{p_o['sharpe']:.2f} / {p_o['max_dd']:.1%}",
        f"Inference: Deflated Sharpe (trials={N})": f"{dsr:.0%}",
        "Inference: min track record (years)": f"{mtrl(p['sharpe']):.0f}" if p["sharpe"] > 0 else "n/a (Sharpe <= 0)",
        "Benchmark 60/40: Sharpe / max DD": f"{c.perf(bench)['sharpe']:.2f} / {c.perf(bench)['max_dd']:.1%}",
    }

ps = S["preds"]["ridge"][0]
ic_v = c.ic_hac(ps, tv["SPY_Target_Label"])
fold_v = c.fold_ics(ps, tv["SPY_Target_Label"], folds)
q = ho.index.to_period("Q")
lab = ho["SPY_Target_Label"]
fold_h = [pd.concat([hp["ridge_spy"][q == k], lab[q == k]], axis=1).dropna().corr(method="spearman").iloc[0, 1]
          for k in sorted(set(q)) if pd.concat([hp["ridge_spy"][q == k], lab[q == k]], axis=1).dropna().shape[0] > 10]
ic_h = c.ic_hac(hp["ridge_spy"], lab)

col_v = column(st["Ridge"], ic_v, fold_v, rets_v["SHY"], st["60/40 SPY/SHY"])
col_h = column(hs["Ridge"], ic_h, fold_h, c.get_rets(ho)["SHY"], hs["60/40 SPY/SHY"])
t = pd.DataFrame({f"Validation {val_idx[0].year}-{val_idx[-1].year}": col_v,
                  f"Holdout {ho.index[0].date()}..{ho.index[-1].date()}": col_h})
print(t.to_string())
t.to_csv("headline_table.csv")
open("headline_table.md", "w").write(t.to_markdown())

sv, sh = c.sharpe_ci(st["Ridge"]["net"]), c.sharpe_ci(hs["Ridge"]["net"])
if sv[1] < 0 < sv[2] and sh[1] < 0 < sh[2]:
    pat = "never resolved (Sharpe interval spans zero in both periods)"
elif np.sign(ic_v[0]) != np.sign(ic_h[0]) and abs(ic_v[0]) > 0.02:
    pat = "decay or sign flip (IC changes sign)"
elif c.perf(hs["Ridge"])["sharpe"] <= 0 < c.sharpe_ci(hs["Ridge"]["gross"])[0]:
    pat = "marginal behind a cost screen (gross positive, net not)"
elif sh[0] > sv[0] + 0.2:
    pat = "strengthen"
else:
    pat = "hold (similar behaviour in validation and holdout)"
print("\nSuggested pattern:", pat, "(automatic suggestion, confirm manually)")