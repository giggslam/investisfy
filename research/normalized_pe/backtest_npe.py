"""
回測：常態化市盈率「折讓 / 安全邊際」能否預測未來回報？

每月月底：用當時已申報的 10-K 計 A 點（保守，3 年平均 NOPAT）與 B 點（樂觀，
最近 NOPAT 按過去增長外推 5 年，上限 15%）每股內在價值，得出
    折讓 upside = 內在價值 / 股價 - 1
策略（下月持有，等權，每次換倉成本 10 bps）：
  MOS_A   : 持有所有 股價 <= A 點價值 的股票（無股票 -> 現金）
  MOS_B   : 持有所有 股價 <= B 點價值 的股票
  Q1..Q5  : 按 upside_A 分五組（Q1 最平）
對照：
  PE_vs_5y : 文章批評的「歷史均值法」，現 PE / 自己過去 5 年平均 PE，最低一組
  EY       : 單純盈利收益率 (NI / 市值) 最高一組
  Quality  : 只用常態化倍數（5 項係數），最高一組，不看價格
  EW / SPY / QQQ : 等權全股票池 / 標普 / 納指
用法：
  python backtest_npe.py              # 原本 93 隻大型股
  python backtest_npe.py sp500_pit    # 每月當時真實的 S&P 500 成份股（先跑 fetch_data.py --sp500）
  python backtest_npe.py sp500_now    # 今日 S&P 500 成份股套用到全期（有倖存者偏差，作對照）
  python backtest_npe.py ndx_pit      # 每月當時真實的 Nasdaq-100 成份股（先跑 fetch_data.py --ndx）
  python backtest_npe.py ndx_now      # 今日 Nasdaq-100 成份股套用到全期
  python backtest_npe.py all          # 五個都跑
金融 / 保險 / 地產（SIC 6000-6799）一律排除。
"""
from __future__ import annotations
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

from universe import UNIVERSE
from fundamentals import fy_table, metrics_at, fair_values

D = Path(__file__).with_name("data_npe")
OUT0 = Path(__file__).with_name("results_npe")
START, COST = "2011-06-30", 0.0010
try:
    pd.date_range("2020-01-01", periods=2, freq="ME"); ME = "ME"
except ValueError:
    ME = "M"


def load_px(t):
    f = D / "px" / f"{t}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
    return df


def split_factor_after(splits: pd.Series, date) -> float:
    s = splits[(splits.index > date) & (splits > 0)]
    return float(s.prod()) if len(s) else 1.0


def is_fin(t, sic):
    v = sic.get(t)
    return v is not None and 6000 <= v <= 6799


def build_panel(tickers):
    rows = []
    sicf = D / "sic.json"
    sic = json.loads(sicf.read_text()) if sicf.exists() else {}
    for t in tickers:
        f = D / "sec" / f"{t}.json"
        if is_fin(t, sic):
            continue
        px = load_px(t)
        if not f.exists() or px is None:
            print("skip", t); continue
        cik = json.loads(f.read_text()).get("cik")
        try:
            fy = fy_table(f)
        except Exception as e:
            print("fy error", t, e); continue
        if fy.empty:
            print("no fy", t); continue
        me = px["Close"].resample(ME).last().dropna()
        splits = px["Stock Splits"]
        for d, close in me[me.index >= START].items():
            m = metrics_at(fy, d)
            if m is None:
                continue
            pe, a, b, s = fair_values(m)
            k = split_factor_after(splits, m["filed"])          # 股數轉成今日拆股口徑
            sh = m["shares"] * k
            mcap = close * sh
            rows.append(dict(date=d, ticker=t, cik=cik if cik is not None else t, close=close, pe_mult=pe,
                             fv_a=a / k, fv_b=b / k, up_a=a / k / close - 1, up_b=b / k / close - 1,
                             pe_trail=mcap / m["ni_last"] if m["ni_last"] > 0 else np.nan,
                             ey=m["ni_last"] / mcap, **{f"tier_{x}": v for x, v in s.tiers.items()},
                             roic=m["roic"], fcf_conv=m["fcf_conv"], gm=m["gross_margin"],
                             worst_rev=m["worst_rev_chg"], nd_ebitda=m["nd_ebitda"], fy_end=m["fy_end"],
                             mcap=mcap))
    p = pd.DataFrame(rows)
    # 股價 / 股數對不上（ticker 被另一間公司重用，如 yfinance 的 PARA 已是另一隻多次合股的細價股；
    # 或股數單位錯）：S&P 500 成份股市值不可能 < 3 億或 > 10 萬億美元 -> 剔除該行
    bad = (p["mcap"] < 3e8) | (p["mcap"] > 1e13)
    if bad.any():
        print("mcap out of range, dropped rows:", p.loc[bad, "ticker"].value_counts().to_dict())
    p = p[~bad]
    # 歷史均值法：現 PE / 過去 60 個月平均 PE（至少 36 個月）
    p = p.sort_values(["ticker", "date"])
    p["pe_avg5"] = p.groupby("ticker")["pe_trail"].transform(
        lambda s: s.shift(1).rolling(60, min_periods=36).mean())
    p["pe_rel"] = p["pe_trail"] / p["pe_avg5"]
    return p


def monthly_returns(tickers):
    r = {}
    for t in tickers:
        px = load_px(t)
        if px is not None:
            r[t] = px["Adj Close"].resample(ME).last().pct_change()
    return pd.DataFrame(r)


def run_weights(W: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    """W.loc[d] = 月底 d 決定的權重，賺取 d 之後一個月的回報。"""
    W = W.fillna(0.0)
    Rn = R.shift(-1).reindex(index=W.index, columns=W.columns).fillna(0.0)
    gross = (W * Rn).sum(axis=1)
    turn = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
    return (gross - turn * COST).shift(1).dropna()   # 對齊到實現月份


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(12)
    mdd = (eq / eq.cummax() - 1).min()
    return dict(CAGR=cagr, Vol=vol, Sharpe=(r.mean() * 12) / vol if vol else np.nan, MDD=mdd)


def main(name: str, p: pd.DataFrame, cover: pd.DataFrame | None = None):
    OUT = OUT0 if name == "core" else OUT0.with_name(f"results_npe_{name}")
    OUT.mkdir(exist_ok=True)
    p.to_csv(OUT / "panel.csv", index=False)
    dates = sorted(p["date"].unique())
    R = monthly_returns(sorted(p["ticker"].unique()) + ["SPY", "QQQ", "RSP"])
    tick = sorted(p["ticker"].unique())

    def W_from(mask_fn):
        W = pd.DataFrame(0.0, index=pd.DatetimeIndex(dates), columns=tick)
        for d, g in p.groupby("date"):
            sel = mask_fn(g)
            if len(sel):
                W.loc[d, sel] = 1.0 / len(sel)
        return W

    def quint(col, q, asc=False):
        def f(g):
            g = g.dropna(subset=[col])
            if len(g) < 20:
                return []
            rk = g[col].rank(ascending=asc, pct=True, method="first")
            return list(g.loc[(rk > (q - 1) / 5) & (rk <= q / 5), "ticker"])
        return f

    strat = {
        "MOS_A (價 <= A點)": W_from(lambda g: list(g.loc[g.up_a >= 0, "ticker"])),
        "MOS_B (價 <= B點)": W_from(lambda g: list(g.loc[g.up_b >= 0, "ticker"])),
    }
    for q in range(1, 6):
        strat[f"NPE_A Q{q}"] = W_from(quint("up_a", q))
    strat["NPE_B Q1"] = W_from(quint("up_b", 1))
    strat["歷史均值法 Q1 (PE/5y均)"] = W_from(quint("pe_rel", 1, asc=True))
    strat["盈利收益率 Q1 (低PE)"] = W_from(quint("ey", 1))
    strat["只看質素 Q1 (倍數最高)"] = W_from(quint("pe_mult", 1))
    strat["EW 全股票池"] = W_from(lambda g: list(g["ticker"]))

    rets = {k: run_weights(W, R) for k, W in strat.items()}
    idx = rets["EW 全股票池"].index
    for b in ("SPY", "QQQ", "RSP"):
        if b in R:
            rets[b] = R[b].reindex(idx)
    rets = pd.DataFrame(rets).dropna(how="all")
    rets.to_csv(OUT / "monthly_returns.csv")

    halves = {"全期": rets, "前半": rets.iloc[: len(rets) // 2], "後半": rets.iloc[len(rets) // 2:]}
    tab = []
    for name, rr in halves.items():
        for k in rr.columns:
            tab.append(dict(period=name, strategy=k, start=rr.index[0].date(), end=rr.index[-1].date(),
                            **stats(rr[k])))
    tab = pd.DataFrame(tab)
    tab.to_csv(OUT / "summary.csv", index=False)

    # 秩相關 IC：upside 與未來 12 個月回報
    fwd12 = (1 + R.shift(-1)).rolling(12).apply(np.prod, raw=True).shift(-11) - 1
    ics = []
    for d, g in p.groupby("date"):
        if d not in fwd12.index:
            continue
        f = fwd12.loc[d].reindex(g["ticker"]).values
        for col in ("up_a", "up_b", "pe_rel", "ey", "pe_mult"):
            x = g[col].values if col != "pe_rel" else -g[col].values
            ok = ~np.isnan(x) & ~np.isnan(f)
            if ok.sum() >= 20:
                ics.append(dict(date=d, sig=col, ic=pd.Series(x[ok]).rank().corr(pd.Series(f[ok]).rank())))
    ic = pd.DataFrame(ics, columns=["date", "sig", "ic"])
    ic_sum = ic.groupby("sig")["ic"].agg(["mean", "std", "count"])
    ic_sum["t(粗略,重疊)"] = ic_sum["mean"] / ic_sum["std"] * np.sqrt(ic_sum["count"] / 12)
    ic_sum.to_csv(OUT / "ic.csv")

    # 平均持股數、最新快照
    cnt = {k: (W > 0).sum(axis=1).mean() for k, W in strat.items()}
    last = p[p.date == p.date.max()].sort_values("up_a", ascending=False)
    last.to_csv(OUT / "snapshot_latest.csv", index=False)

    pd.set_option("display.width", 200)
    with open(OUT / "SUMMARY.txt", "w") as fh:
        for name in halves:
            t = tab[tab.period == name].set_index("strategy")[["start", "end", "CAGR", "Vol", "Sharpe", "MDD"]]
            fh.write(f"\n== {name} ==\n{t.round(3).to_string()}\n")
        fh.write("\n== 平均持股數 ==\n" + pd.Series(cnt).round(1).to_string() + "\n")
        fh.write("\n== 12 個月秩相關 IC ==\n" + ic_sum.round(3).to_string() + "\n")
        fh.write("\n== 覆蓋 ==\n股票數 %d, 月份 %d, 每月平均股票 %.1f\n" % (
            p.ticker.nunique(), p.date.nunique(), p.groupby("date").size().mean()))
        if cover is not None:
            cover.to_csv(OUT / "coverage.csv")
            fh.write("成份股覆蓋（非金融成份股中有財報+股價的比例），每年 1 月：\n"
                     + cover[cover.index.month == 1].round(2).to_string() + "\n")
        fh.write("\n== 最新快照（按 A 點折讓排序）==\n" + last[
            ["ticker", "close", "pe_mult", "fv_a", "fv_b", "up_a", "up_b", "tier_roic", "tier_fcf_conv",
             "tier_pricing", "tier_cycle", "tier_health"]].round(2).to_string(index=False) + "\n")
    print((OUT / "SUMMARY.txt").read_text())


def load_panel(index: str) -> pd.DataFrame:
    """sp500: panel_all.pkl（S&P 500 + 核心池）；ndx: panel_ndx.pkl，與 panel_all 重疊的股票直接沿用。"""
    import sp500
    cache = D / "panel_all.pkl"
    if cache.exists():
        allp = pd.read_pickle(cache)
    else:
        allp = build_panel(sorted(set(sp500.all_tickers()) | set(UNIVERSE)))
        allp.to_pickle(cache)
    if index == "sp500":
        return allp
    import ndx
    cache = D / "panel_ndx.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    tk = {t for t in ndx.all_tickers() if "@" not in t}      # "@OLD" = 代號已被另一間公司重用
    have = set(allp.ticker)
    p = pd.concat([allp[allp.ticker.isin(tk)], build_panel(sorted(tk - have))], ignore_index=True)
    p.to_pickle(cache)
    return p


def run(which: str):
    if which == "core":
        main("core", build_panel(UNIVERSE)); return
    index, mode = which.rsplit("_", 1)                        # sp500_pit / sp500_now / ndx_pit / ndx_now
    mod = __import__(index)
    allp = load_panel(index)
    sic = json.loads((D / "sic.json").read_text())
    if mode == "now":
        now = {t for t in mod.current_members() if not is_fin(t, sic)}
        p = allp[allp.ticker.isin(now)]
        p = p.sort_values("ticker").drop_duplicates(["date", "cik"])   # GOOG/GOOGL 等同一公司只留一隻
        main(which, p); return
    mem = mod.members_by_month(sorted(allp["date"].unique()))
    # ticker 重用：成份股名單中該 ticker 在此日期前屬另一間公司，而 SEC / yfinance 數據是現任公司的。
    # IR：2020-03-02 前是舊 Ingersoll-Rand（現 TT），之後才是 Gardner Denver 改名的 Ingersoll Rand。
    # （EP / CPWR / TE / STI / PARA 等由 build_panel 的市值範圍檢查剔除，或當時根本無數據。）
    # Nasdaq-100 的重用代號（GOLD / LIFE / VIP / DELL / SNDK / NWSA / FOXA / FOX）已在 ndx.py 改名為 "<T>@OLD"。
    reused_before = {"IR": pd.Timestamp("2020-03-02")} if index == "sp500" else {}
    keep = [t in mem.get(d, ()) and d >= reused_before.get(t, d)
            for d, t in zip(allp["date"], allp["ticker"])]
    p = allp[keep].sort_values("ticker").drop_duplicates(["date", "cik"])
    cov = []
    for d, ms in mem.items():
        nonfin = [t for t in ms if not is_fin(t, sic)]   # 無 SIC（未能對應 SEC）的當非金融計
        cov.append(dict(date=d, members=len(ms), nonfin=len(nonfin),
                        covered=int((p.date == d).sum())))
    cov = pd.DataFrame(cov).set_index("date")
    cov["ratio"] = cov["covered"] / cov["nonfin"]
    main(which, p, cov)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "core"
    for w in (["core", "sp500_now", "sp500_pit", "ndx_now", "ndx_pit"] if arg == "all" else [arg]):
        print("=====", w); run(w)
