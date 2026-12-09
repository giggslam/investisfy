#!/usr/bin/env python3
"""科技池動能輪動：每週訊號與目標持倉。

規則（詳見同目錄 README.md）：
  標的池 QQQ、SMH、XLK。動能期間 63、126、252 個交易日。
  每個「小份」= 一個批次 x 一個動能期間，共 4 x 3 = 12 小份，各佔 1/12。
  小份的持倉：三檔按該期間報酬排名取前 2 名，剔除報酬 <= 0 的，
  餘下的等權；全部被剔除就持有現金。
  每週最後一個交易日收盤後檢查，只調整輪到的那個批次，下一個交易日開盤執行。

用法：
  python rotation_signal.py                    # 用 yfinance 下載最新資料
  python rotation_signal.py --capital 20000    # 同時列出金額與股數
  python rotation_signal.py --asof 2026-12-04  # 回看某一天的訊號
  python rotation_signal.py --week-done        # 本週最後交易日不是週五時（例如週五休市）
  python rotation_signal.py --csv-dir data/    # 改用本機 CSV（<代號>.csv，含 Date、Open、Close）
  python rotation_signal.py --backtest         # 以相同規則回測並對比 QQQ 買入持有
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNIVERSE = ["QQQ", "SMH", "XLK"]
LOOKBACKS = [63, 126, 252]
TOP_K = 2
N_TRANCHES = 4
TRANCHE_NAMES = "ABCD"
COST = 0.0005  # 回測用的單邊成本
EPOCH_MONDAY = pd.Timestamp("1970-01-05")


def load_prices(csv_dir: str | None, start: str = "2004-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳 (還原權息收盤價, 還原權息開盤價)，欄為代號。"""
    closes, opens = {}, {}
    if csv_dir:
        for t in UNIVERSE:
            d = pd.read_csv(Path(csv_dir) / f"{t}.csv", index_col=0, parse_dates=True)
            d = d[["Open", "Close"]].apply(pd.to_numeric, errors="coerce").dropna()
            d = d[~d.index.duplicated()].sort_index()
            closes[t], opens[t] = d["Close"], d["Open"]
    else:
        import yfinance as yf

        raw = yf.download(UNIVERSE, start=start, auto_adjust=True, progress=False, group_by="ticker")
        for t in UNIVERSE:
            closes[t], opens[t] = raw[t]["Close"], raw[t]["Open"]
    c = pd.DataFrame(closes).dropna()
    o = pd.DataFrame(opens).reindex(c.index)
    c.index = pd.to_datetime(c.index).tz_localize(None)
    o.index = c.index
    return c, o


def week_index(dates: pd.DatetimeIndex) -> np.ndarray:
    """自固定起點起算的週序號（週一為一週開始），用來決定輪到哪個批次。"""
    return ((dates.normalize() - EPOCH_MONDAY).days // 7).to_numpy()


def target_weights(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """每天收盤時，單一動能期間的目標權重（列和為 0 至 1，其餘為現金）。"""
    mom = close.pct_change(lookback)
    picked = (mom.rank(axis=1, ascending=False) <= TOP_K) & (mom > 0)
    n = picked.sum(axis=1).replace(0, np.nan)
    w = picked.astype(float).div(n, axis=0).fillna(0.0)
    w[mom.isna().any(axis=1)] = 0.0
    return w


def rebalance_days(close: pd.DataFrame) -> pd.Series:
    """每週最後一個交易日 -> 該週輪到的批次編號（0 至 3）。"""
    wk = pd.Series(week_index(close.index), index=close.index)
    last = wk.groupby(wk).apply(lambda s: s.index[-1])
    return pd.Series((last.index.to_numpy() % N_TRANCHES), index=pd.DatetimeIndex(last.to_numpy()))


def sleeve_weights(close: pd.DataFrame) -> dict[tuple[int, int], pd.DataFrame]:
    """12 個小份各自的每日持倉訊號（於再平衡日收盤決定，持有到下次輪到）。"""
    reb = rebalance_days(close)
    out = {}
    for lb in LOOKBACKS:
        tw = target_weights(close, lb)
        for k in range(N_TRANCHES):
            days = reb.index[reb.to_numpy() == k]
            w = tw.copy()
            w.loc[~w.index.isin(days)] = np.nan
            out[(k, lb)] = w.ffill().fillna(0.0)
    return out


def report(close: pd.DataFrame, asof: pd.Timestamp | None, capital: float | None, week_done: bool) -> None:
    if asof is not None:
        close = close.loc[:asof]
    if len(close) < max(LOOKBACKS) + 5:
        sys.exit("資料不足，至少需要 252 個交易日以上的歷史。")
    today = close.index[-1]
    this_week = int(week_index(close.index[-1:])[0])
    due = this_week % N_TRANCHES
    # 週五收盤（或加 --week-done）才算本週結束；未結束時持倉只用到上週為止的訊號
    done = week_done or today.weekday() >= 4
    settled = close if done else close[week_index(close.index) < this_week]
    reb = rebalance_days(settled)
    sleeves = sleeve_weights(settled)

    print(f"資料截至 {today.date()} 收盤")
    if done:
        print(f"本週已結束，輪到批次 {TRANCHE_NAMES[due]}：請在下一個交易日開盤把它調整到下表的持倉。\n")
    else:
        print(f"本週尚未結束，輪到批次 {TRANCHE_NAMES[due]}：等本週最後一個交易日收盤後再執行一次本腳本確認。"
              "下面第二、三部分是到上週為止的持倉。\n")

    print("一、目前動能（報酬 %）與各期間的目標持倉")
    rows = []
    for lb in LOOKBACKS:
        mom = close.pct_change(lb).iloc[-1] * 100
        tw = target_weights(close, lb).iloc[-1]
        held = "、".join(f"{t} {tw[t]:.0%}" for t in UNIVERSE if tw[t] > 0) or "全數現金"
        rows.append({"動能期間": f"{lb} 日", **{t: f"{mom[t]:+.1f}" for t in UNIVERSE}, "若今天再平衡": held})
    print(pd.DataFrame(rows).to_string(index=False), "\n")

    print("二、各批次目前應持有（按各自上次再平衡日的訊號）")
    rows = []
    for k in range(N_TRANCHES):
        days = reb.index[reb.to_numpy() == k]
        last = days[-1] if len(days) else None
        for lb in LOOKBACKS:
            w = sleeves[(k, lb)].iloc[-1]
            held = "、".join(f"{t} {w[t]:.0%}" for t in UNIVERSE if w[t] > 0) or "現金"
            rows.append({"批次": TRANCHE_NAMES[k], "期間": lb, "訊號日": last.date() if last is not None else "-", "持倉": held})
    print(pd.DataFrame(rows).to_string(index=False), "\n")

    total = sum(s.iloc[-1] for s in sleeves.values()) / len(sleeves)
    cash = 1 - total.sum()
    print("三、整體目標權重")
    rows = [{"標的": t, "權重": f"{total[t]:.1%}"} for t in UNIVERSE] + [{"標的": "現金", "權重": f"{cash:.1%}"}]
    if capital:
        px = close.iloc[-1]
        for r, t in zip(rows, UNIVERSE):
            r["金額"] = f"{capital * total[t]:,.0f}"
            r["約股數"] = f"{capital * total[t] / px[t]:.1f}"
            r["收盤價"] = f"{px[t]:.2f}"
        rows[-1].update({"金額": f"{capital * cash:,.0f}", "約股數": "", "收盤價": ""})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n注意：價格為還原權息價，股數只供估算；下單前以券商即時報價為準。")


def backtest(close: pd.DataFrame, open_: pd.DataFrame, start: str | None) -> None:
    sleeves = sleeve_weights(close)
    target = sum(sleeves.values()) / len(sleeves)  # 收盤決定
    w = target.shift(1).fillna(0.0)                # 次日開盤起持有
    wp = w.shift(1).fillna(0.0)
    overnight = open_ / close.shift(1) - 1
    intraday = close / open_ - 1
    r = (wp * overnight).sum(axis=1) + (w * intraday).sum(axis=1) - COST * (w - wp).abs().sum(axis=1)
    r = r.fillna(0.0)
    first = close.index[max(LOOKBACKS) + 5]
    begin = max(first, pd.Timestamp(start)) if start else first
    bh = close.pct_change().fillna(0.0)

    def stats(x: pd.Series) -> dict:
        x = x.loc[begin:]
        eq = (1 + x).cumprod()
        yrs = len(x) / 252
        vol = x.std() * 252 ** 0.5
        return {"年化報酬": f"{eq.iloc[-1] ** (1 / yrs) - 1:.1%}", "Sharpe": f"{x.mean() * 252 / vol:.2f}",
                "最大回撤": f"{(eq / eq.cummax() - 1).min():.1%}"}

    rows = [{"策略": "科技池輪動（本腳本規則）", **stats(r)}]
    rows += [{"策略": f"{t} 買入持有", **stats(bh[t])} for t in UNIVERSE]
    print(f"回測期間 {begin.date()} 至 {close.index[-1].date()}，單邊成本 {COST:.2%}，現金不計息")
    print(pd.DataFrame(rows).to_string(index=False))
    expo = w.loc[begin:].sum(axis=1)
    turn = (w - wp).abs().sum(axis=1).loc[begin:].sum() / (len(expo) / 252)
    print(f"平均持倉比例 {expo.mean():.0%}，全數現金的日子 {(expo == 0).mean():.0%}，年換手約 {turn:.1f} 倍")


def main() -> None:
    ap = argparse.ArgumentParser(description="科技池動能輪動：每週訊號與目標持倉")
    ap.add_argument("--csv-dir", help="改用本機 CSV 資料夾，不下載")
    ap.add_argument("--asof", help="只用到這一天為止的資料，格式 YYYY-MM-DD")
    ap.add_argument("--capital", type=float, help="撥給策略的金額，用來換算金額與股數")
    ap.add_argument("--week-done", action="store_true", help="本週最後一個交易日不是週五（例如週五休市）時加上")
    ap.add_argument("--backtest", action="store_true", help="回測並對比買入持有")
    ap.add_argument("--start", help="回測起始日，格式 YYYY-MM-DD")
    a = ap.parse_args()
    close, open_ = load_prices(a.csv_dir)
    if a.backtest:
        backtest(close, open_, a.start)
    else:
        report(close, pd.Timestamp(a.asof) if a.asof else None, a.capital, a.week_done)


if __name__ == "__main__":
    main()
