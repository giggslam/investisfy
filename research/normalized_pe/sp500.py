"""
S&P 500 歷史成份股（point-in-time），來源：github.com/fja05680/sp500
"S&P 500 Historical Components & Changes(MM-DD-YYYY).csv"，每行 = 某日的完整成份股名單。
金融 / 保險 / 地產（SEC SIC 6000-6799）排除：ROIC、EBITDA 模型不適用。
"""

from __future__ import annotations
import re
from pathlib import Path
from datetime import datetime

import pandas as pd
import requests

D = Path(__file__).with_name("data_npe")
HIST = D / "sp500_hist.csv"


def download_hist():
    D.mkdir(exist_ok=True)
    lst = requests.get(
        "https://api.github.com/repos/fja05680/sp500/contents/", timeout=60
    ).json()
    pat = re.compile(
        r"S&P 500 Historical Components & Changes\((\d\d-\d\d-\d{4})\)\.csv"
    )
    files = [
        (datetime.strptime(m.group(1), "%m-%d-%Y"), x["download_url"])
        for x in lst
        if (m := pat.fullmatch(x["name"]))
    ]
    if (
        not files
    ):  # repo 現已改用無日期檔名："... Changes (Updated).csv"（持續更新的版本）
        files = [
            (datetime.max, x["download_url"])
            for x in lst
            if x["name"] == "S&P 500 Historical Components & Changes (Updated).csv"
        ]
    if not files:
        raise RuntimeError("找不到歷史成份股 CSV，請檢查 fja05680/sp500 repo 檔名")
    dt, url = max(files)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    HIST.write_bytes(r.content)
    print("sp500 hist", dt.date(), url)


def norm(t: str) -> str:
    return t.strip().upper().replace(".", "-")


def load_hist() -> pd.DataFrame:
    if not HIST.exists():
        download_hist()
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
    h = h[h.date >= pd.Timestamp(since)]
    return sorted(set().union(*h["tickers"]))


def current_members() -> list[str]:
    return list(load_hist().iloc[-1]["tickers"])
