"""
Nasdaq-100 歷史成份股（point-in-time）。
來源：github.com/jmccarrell/n100tickers（nasdaq-100-ticker-history，持續維護，覆蓋 2003-01-01 至今）
每年一個 YAML：tickers_on_Jan_1 + 年內每次變動（union = 加入、difference = 剔除），用當時交易代號。
本模組把它展開成 data_npe/ndx_hist.csv（同 sp500_hist.csv 格式：date,tickers；每次變動一行完整名單），
並把「當時代號」換成「今日代號」（FB -> META 等），因為 SEC / yfinance 數據是按今日代號存的。
金融 / 保險 / 地產（SEC SIC 6000-6799）在 backtest_npe.py 排除。
"""

from __future__ import annotations
import re
from pathlib import Path

import pandas as pd
import requests

D = Path(__file__).with_name("data_npe")
SRC = D / "ndx_src"
HIST = D / "ndx_hist.csv"
RAW = "https://raw.githubusercontent.com/jmccarrell/n100tickers/HEAD/src/nasdaq_100_ticker_history"
YEARS = range(2003, pd.Timestamp.today().year + 1)

# 當時代號 -> 今日代號（同一間公司、同一個 SEC CIK，只是改了代號；已逐個對過 company_tickers.json 的 CIK）。
# 被收購 / 除牌的公司（ATVI、XLNX、CELG…）不在此表：SEC company_tickers.json 已無其代號 -> 計作 no CIK。
# 改代號但已是另一間公司 / 另一個 CIK 的（MYL->VTRS、VIAB->PARA、BRCM->AVGO、KRFT->KHC）亦不換。
RENAME = {
    "FB": "META",       # 2022-06-09，CIK 1326801
    "PCLN": "BKNG",     # 2018-02-27，CIK 1075531
    "SYMC": "GEN",      # Symantec -> NortonLifeLock -> Gen Digital，CIK 849399
    "NLOK": "GEN",
    "HANS": "MNST",     # Hansen Natural -> Monster Beverage，CIK 865752
    "KFT": "MDLZ",      # Kraft Foods Inc -> Mondelez（2012-10），CIK 1103982
    "LMCA": "FWONA",    # Liberty Media Corp，CIK 1560385
    "LMCK": "FWONK",
    "WLTW": "WTW",      # CIK 1140536（金融，會被 SIC 排除）
    "RIMM": "BB",       # BlackBerry，40-F，無 10-K XBRL
    "CTRP": "TCOM",     # Trip.com，20-F
}
# 代號被另一間公司重用：此日期之前的成份股是舊公司，而 SEC / yfinance 數據是今日用此代號的公司
# -> 舊期間改名為 "<T>@OLD"（無數據，計作 no CIK）。
REUSED_BEFORE = {
    "GOLD": "2020-01-01",   # 2011-13 Randgold Resources；今日 GOLD = Gold.com（前 A-Mark）
    "LIFE": "2020-01-01",   # 2008-13 Life Technologies；今日 LIFE = Ethos Technologies
    "VIP": "2020-01-01",    # 2013-15 VimpelCom；今日 VIP = Vulcan Infrastructure & Power
    "DELL": "2014-01-01",   # 2003-13 舊 Dell Inc（2013 私有化）；今日 DELL = Dell Technologies
    "SNDK": "2020-01-01",   # 2009-16 舊 SanDisk（被 WDC 收購）；今日 SNDK = 2025 分拆的 Sandisk
    "NWSA": "2013-07-01",   # 2013-07 前是舊 News Corp（-> 21st Century Fox）；今日 NWSA = 新 News Corp
    "FOXA": "2019-03-19",   # 2019-03 前是 21st Century Fox（被 Disney 收購）；今日 FOXA = Fox Corp
    "FOX": "2019-03-19",
}


def _today_ticker(t: str, d: pd.Timestamp) -> str:
    t = RENAME.get(t, t)
    cut = REUSED_BEFORE.get(t)
    return f"{t}@OLD" if cut and d < pd.Timestamp(cut) else t


def download_src():
    SRC.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        f = SRC / f"n100-ticker-changes-{y}.yaml"
        if f.exists() and y < pd.Timestamp.today().year:
            continue
        r = requests.get(f"{RAW}/n100-ticker-changes-{y}.yaml", timeout=60)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        f.write_bytes(r.content)


def _parse(f: Path):
    """極簡 YAML 解析（只支援此 repo 的固定格式，不依賴 pyyaml）。"""
    jan1, changes, cur, op, sect = [], {}, None, None, None
    for ln in f.read_text().splitlines():
        s = ln.split(" #")[0].rstrip()
        if not s.strip() or s.lstrip().startswith(("---", "#", "year:")):
            continue
        if s == "tickers_on_Jan_1:":
            sect = "jan"
            continue
        if s == "changes:":
            sect = "chg"
            continue
        if m := re.fullmatch(r"\s*-\s*(\S+)", s):
            (jan1 if sect == "jan" else changes[cur].setdefault(op, [])).append(
                m.group(1)
            )
            continue
        if m := re.fullmatch(r"""\s+['"]?(\d{4}-\d\d-\d\d)['"]?:""", s):
            cur = m.group(1)
            changes[cur] = {}
            continue
        if m := re.fullmatch(r"\s+(union|difference):", s):
            op = m.group(1)
            continue
        raise ValueError(f"{f.name}: 無法解析 {s!r}")
    return jan1, changes


def build_hist(rename: bool = True) -> pd.DataFrame:
    """展開成每次變動一行的完整名單；同時檢查每年 Jan 1 名單 = 上年年末推算結果。"""
    if not SRC.exists() or not any(SRC.glob("*.yaml")):
        download_src()
    rows, prev = [], None
    for y in YEARS:
        f = SRC / f"n100-ticker-changes-{y}.yaml"
        if not f.exists():
            continue
        jan1, chg = _parse(f)
        s = set(jan1)
        if prev is not None and s != prev:
            print(
                f"[ndx] {y} Jan 1 與上年推算不符: +{sorted(s - prev)} -{sorted(prev - s)}"
            )
        rows.append((pd.Timestamp(f"{y}-01-01"), set(s)))
        for d in sorted(chg):
            ops = chg[d]
            s = (s - set(ops.get("difference", []))) | set(ops.get("union", []))
            rows.append((pd.Timestamp(d), set(s)))
        prev = s
    out = []
    for d, s in rows:
        ts = {_today_ticker(t, d) for t in s} if rename else s
        out.append(dict(date=d.date(), tickers=",".join(sorted(norm(t) for t in ts))))
    h = pd.DataFrame(out).drop_duplicates("date", keep="last")
    h = h[h.tickers != h.tickers.shift()]  # 名單無變的 Jan 1 行去掉
    return h


def write_hist():
    D.mkdir(exist_ok=True)
    h = build_hist()
    h.to_csv(HIST, index=False)
    print("ndx hist", len(h), "rows", h.date.min(), "->", h.date.max())


def norm(t: str) -> str:
    return t.strip().upper().replace(".", "-")


def load_hist() -> pd.DataFrame:
    if not HIST.exists():
        write_hist()
    h = pd.read_csv(HIST)
    h["date"] = pd.to_datetime(h["date"])
    h["tickers"] = h["tickers"].apply(
        lambda s: sorted({norm(x) for x in str(s).split(",") if x.strip()})
    )
    return h.sort_values("date").reset_index(drop=True)


def members_by_month(month_ends, since="2010-01-01") -> dict:
    """{month_end: set(tickers)}，用當日或之前最近一份名單。"""
    h = load_hist()
    h = h[h.date >= pd.Timestamp(since) - pd.Timedelta(days=400)]
    out = {}
    for d in month_ends:
        row = h[h.date <= d]
        if len(row):
            out[pd.Timestamp(d)] = set(row.iloc[-1]["tickers"])
    return out


def all_tickers(since="2010-01-01") -> list[str]:
    h = load_hist()
    h = h[
        h.date >= pd.Timestamp(since) - pd.Timedelta(days=400)
    ]  # 含 since 當日仍生效的名單
    return sorted(set().union(*h["tickers"]))


def current_members() -> list[str]:
    return list(load_hist().iloc[-1]["tickers"])


if __name__ == "__main__":
    download_src()
    write_hist()
    print(
        len(all_tickers()),
        "tickers ever in NDX since 2010;",
        len(current_members()),
        "now",
    )
