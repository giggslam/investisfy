"""隨機入場 + 隨機持有期 Monte Carlo：月回報來自 backtest_npe.py 的 monthly_returns.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
rng = np.random.default_rng(42)
N_SIM = 20000
KEEP = ["MOS_A (價 <= A點)", "NPE_A Q1", "NPE_A Q5", "NPE_B Q1", "只看質素 Q1 (倍數最高)",
        "歷史均值法 Q1 (PE/5y均)", "盈利收益率 Q1 (低PE)", "EW 全股票池", "SPY", "QQQ", "RSP"]

def run(path):
    R = pd.read_csv(path, index_col=0, parse_dates=True)
    R = R[[c for c in KEEP if c in R]]
    first = {c: R.index.get_loc(R[c].ne(0).idxmax()) for c in R}   # 歷史均值法頭 3 年全現金，從首次持股起計
    L = np.log1p(R.fillna(0)).values; C = np.vstack([np.zeros(L.shape[1]), np.cumsum(L, 0)])
    n = len(R); out = []
    for _ in range(N_SIM):
        h = int(rng.integers(12, 241))            # 1-20 年（月）
        h = min(h, n - 12)                        # 數據只有約 15 年 -> 上限截短
        s0 = int(rng.integers(0, n - h + 1))
        cagr = np.exp((C[s0 + h] - C[s0]) * 12 / h) - 1
        out.append([s0, h] + list(cagr))
    df = pd.DataFrame(out, columns=["start", "h"] + list(R.columns))
    df["start"] = R.index[df["start"]]
    for c in R:                                   # 窗口早於該策略首次持股 -> 不計
        df.loc[df["start"] < R.index[first[c]], c] = np.nan
    return df

def summarize(df, name):
    cols = [c for c in df.columns if c not in ("start", "h")]
    rows = []
    for c in cols:
        x, s, e = df[c], df["SPY"], df["EW 全股票池"]
        ok = x.notna()
        rows.append(dict(策略=c, 中位CAGR=x.median(), 勝SPY率=(x[ok] > s[ok]).mean(),
                         中位超額vsSPY=(x - s).median(), 勝等權率=(x[ok] > e[ok]).mean(),
                         最差5pct=x.quantile(0.05)))
    t = pd.DataFrame(rows).set_index("策略")
    bk = pd.cut(df["h"] / 12, [0.99, 3, 5, 10, 16], labels=["1-3年", "3-5年", "5-10年", "10-15年"])
    byh = pd.DataFrame({c: [(df.loc[bk == b, c] > df.loc[bk == b, "SPY"])[df.loc[bk == b, c].notna()].mean()
                            for b in bk.cat.categories] for c in cols}, index=bk.cat.categories).T
    return t, byh

if __name__ == "__main__":
    base = Path(__file__).parent
    with open(base / "MC_SUMMARY.txt", "w") as fh:
        dirs = sys.argv[1:] or ["results_npe_sp500_pit", "results_npe_ndx_pit"]
        for u in dirs:
            df = run(base / u / "monthly_returns.csv")
            t, byh = summarize(df, u)
            byy = df.groupby(df["start"].dt.year)[[c for c in df.columns if c not in ("start","h")]].apply(
                lambda g: (g.drop(columns="SPY").gt(g["SPY"], axis=0)).mean())
            s = (f"\n===== {u} (模擬 {N_SIM}, 持有 1-20 年但數據只有約 15 年，故實際 1-15 年) =====\n"
                 + t.round(3).to_string() + "\n\n-- 勝 SPY 率，按持有期 --\n" + byh.round(2).to_string()
                 + "\n\n-- 勝 SPY 率，按入場年份 --\n" + byy.round(2).to_string() + "\n")
            fh.write(s); print(s)
