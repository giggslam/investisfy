"""Signal long/flat backtest vs QQQ buy-and-hold.
Rules: start invested. A bearish signal at day t's close -> sell at day t+1 open. A bullish signal -> buy at t+1 open.
Cost 5 bps per side. Cash earns 0. Windows end at the last bar. Usage: python backtest.py <data_dir> <out_dir>"""
import sys, os, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sig_lib import signals
DATA, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
COST = 0.0005; YEARS = [1, 3, 5, 10, 15, 20]
def load(t):
    d = pd.read_csv(f"{DATA}/{t}.csv", index_col=0, parse_dates=True)
    d = d[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna()
    return d[~d.index.duplicated()].sort_index()
def run(df, bull, bear):
    """returns daily strategy return series, position series, n trades"""
    o, c = df.Open.values, df.Close.values; n = len(df); b, s = bull.values, bear.values
    pos = np.ones(n); ret = np.zeros(n); p = 1; trades = 0
    for i in range(1, n):
        want = p
        if s[i-1] and not b[i-1]: want = 0
        elif b[i-1] and not s[i-1]: want = 1
        if want == p: ret[i] = p * (c[i] / c[i-1] - 1)
        elif want == 1: ret[i] = (c[i] / o[i] - 1) - COST; trades += 1
        else: ret[i] = (o[i] / c[i-1] - 1) - COST; trades += 1
        p = want; pos[i] = p
    return pd.Series(ret, df.index), pd.Series(pos, df.index), trades
def metrics(r):
    eq = (1 + r).cumprod(); yrs = len(r) / 252
    return dict(total=eq.iloc[-1] - 1, cagr=eq.iloc[-1] ** (1 / yrs) - 1, mdd=(eq / eq.cummax() - 1).min(),
                sharpe=r.mean() / r.std() * 252 ** .5 if r.std() > 0 else 0)
tickers = sorted(f[:-4] for f in os.listdir(DATA) if f.endswith(".csv"))
D = {t: load(t) for t in tickers}; q = D["QQQ"]; qret = q.Close.pct_change().fillna(0)
end = q.index[-1]; rows = []
for t in tickers:
    df = D[t]; S = signals(df); bh = df.Close.pct_change().fillna(0); names = list(S)
    for en, ex in itertools.product(names, names):
        r, pos, _ = run(df, S[en][0], S[ex][1])
        for y in YEARS + ["IS", "OOS"]:
            if y == "IS": a, z = end - pd.DateOffset(years=20), end - pd.DateOffset(years=10)
            elif y == "OOS": a, z = end - pd.DateOffset(years=10), end
            else: a, z = end - pd.DateOffset(years=y), end
            if df.index[0] > a + pd.Timedelta(days=10): continue
            rr = r[a:z].iloc[1:]; 
            if len(rr) < 200: continue
            m = metrics(rr); mq = metrics(qret[a:z].iloc[1:]); mb = metrics(bh[a:z].iloc[1:])
            pp = pos[a:z]
            rows.append(dict(ticker=t, entry=en, exit=ex, window=str(y), **{k: round(v, 4) for k, v in m.items()},
                             exposure=round(pp.mean(), 3), trades=int((pp.diff().abs() > 0).sum()),
                             qqq_cagr=round(mq["cagr"], 4), qqq_mdd=round(mq["mdd"], 4), qqq_sharpe=round(mq["sharpe"], 3),
                             bh_cagr=round(mb["cagr"], 4), bh_mdd=round(mb["mdd"], 4)))
R = pd.DataFrame(rows); R["beat"] = R.cagr > R.qqq_cagr; R["beat_bh"] = R.cagr > R.bh_cagr
R.to_csv(f"{OUT}/all_results.csv", index=False)
W = R[R.window.isin([str(y) for y in YEARS])]
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 40)
out = []
def P(title, df): out.append(f"\n### {title}\n" + df.to_string())
bench = W[(W.ticker == "QQQ")].groupby("window").agg(qqq_cagr=("qqq_cagr", "first"), qqq_mdd=("qqq_mdd", "first"), qqq_sharpe=("qqq_sharpe", "first"))
P("QQQ buy&hold by window", bench.loc[[str(y) for y in YEARS if str(y) in bench.index]])
bhs = W.groupby(["ticker", "window"]).bh_cagr.first().unstack()[[str(y) for y in YEARS if str(y) in W.window.unique()]]
P("Each ETF buy&hold CAGR by window", bhs)
g = W.groupby(["ticker", "entry", "exit"]).agg(n=("beat", "size"), beat_qqq=("beat", "sum"), beat_own_bh=("beat_bh", "sum"),
        avg_excess=("cagr", lambda s: 0), worst_mdd=("mdd", "min"), avg_expo=("exposure", "mean")).reset_index()
ex = W.assign(x=W.cagr - W.qqq_cagr).groupby(["ticker", "entry", "exit"]).x.mean().reset_index(name="avg_excess_vs_qqq")
g = g.drop(columns="avg_excess").merge(ex)
io = R[R.window.isin(["IS", "OOS"])].assign(x=lambda d: d.cagr - d.qqq_cagr).pivot_table(index=["ticker", "entry", "exit"], columns="window", values="x").reset_index()
g = g.merge(io, how="left")
for k in ("IS", "OOS"):
    if k not in g: g[k] = np.nan
g.to_csv(f"{OUT}/summary_by_strategy.csv", index=False)
full = g[g.n == g.n.max()]
P("Strategies beating QQQ B&H in ALL windows (top 25 by avg excess CAGR)", full[full.beat_qqq == full.n].sort_values("avg_excess_vs_qqq", ascending=False).head(25))
P("Same, restricted to strategies that ALSO beat their own ETF's buy&hold in >= half the windows", full[(full.beat_qqq == full.n) & (full.beat_own_bh >= full.n / 2)].sort_values("avg_excess_vs_qqq", ascending=False).head(25))
P("Count of strategies (of %d per ETF) beating QQQ in all windows, by ETF" % (len(g) // max(len(tickers), 1)), full.assign(a=full.beat_qqq == full.n).groupby("ticker").a.sum().to_frame("n_all_windows"))
sel = g.dropna(subset=["IS", "OOS"]).sort_values("IS", ascending=False).head(30)
P("Walk-forward: top 30 picked on in-sample (years 10-5 ago) excess CAGR, with out-of-sample (last 5y) excess", sel[["ticker", "entry", "exit", "IS", "OOS"]])
out.append("\nOOS hit rate of top-30 IS picks: %d/30 beat QQQ out-of-sample; mean OOS excess %.4f" % ((sel.OOS > 0).sum(), sel.OOS.mean()))
allio = g.dropna(subset=["IS", "OOS"]); out.append("All strategies: %d/%d beat QQQ OOS; IS-OOS rank corr %.3f" % ((allio.OOS > 0).sum(), len(allio), allio.IS.corr(allio.OOS, method="pearson")))
sg = W.assign(x=W.cagr - W.bh_cagr).groupby("exit").agg(avg_excess_vs_own_bh=("x", "mean"), beat_own_bh=("beat_bh", "mean"), mdd=("mdd", "mean"), bh_mdd=("bh_mdd", "mean")).sort_values("avg_excess_vs_own_bh", ascending=False)
P("By EXIT signal, averaged over all ETFs/entries/windows (vs own buy&hold)", sg.round(4))
sg = W.assign(x=W.cagr - W.bh_cagr).groupby("entry").agg(avg_excess_vs_own_bh=("x", "mean"), beat_own_bh=("beat_bh", "mean")).sort_values("avg_excess_vs_own_bh", ascending=False)
P("By ENTRY signal", sg.round(4))
txt = "\n".join(out); open(f"{OUT}/SUMMARY.txt", "w").write(txt); print(txt)
