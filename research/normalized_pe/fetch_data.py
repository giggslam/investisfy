"""
下載回測所需數據（在本機 Mac 執行，雲端無法連 SEC / Yahoo）
  1. SEC EDGAR XBRL companyfacts：每間公司歷年 10-K 財報數字（含申報日期，可做 point-in-time）
  2. yfinance：日線 Close / Adj Close / 拆股

用法：
  export SEC_UA="Your Name your@email"    # SEC 要求 User-Agent 帶聯絡方式
  python fetch_data.py                     # 預設股票池，存到 ./data_npe/
  python fetch_data.py --sp500 / --ndx     # 2010 年起曾入 S&P 500 / Nasdaq-100 的所有股票
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

import requests

from universe import UNIVERSE, BENCH

OUT = Path(__file__).with_name("data_npe")
UA = os.environ.get("SEC_UA", "Investisfy research script admin@example.com")

CONCEPTS = [
    # 損益
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet",
    "CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
    "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    "IncomeTaxExpenseBenefit", "InterestExpense",
    "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss",
    "WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic",
    "EarningsPerShareDiluted", "EarningsPerShareBasic",
    # 現金流
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    "PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
    "DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
    "DepreciationAmortizationAndAccretionNet", "Depreciation",
    "ShareBasedCompensation", "AllocatedShareBasedCompensationExpense",
    # 資產負債
    "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtCurrent", "DebtCurrent",
    "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "ShortTermBorrowings", "CommercialPaper",
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "ShortTermInvestments", "MarketableSecuritiesCurrent",
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent",
    "MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
]


# SEC 的 company_tickers.json 現時把 XOM 指向新成立的 ExxonMobil Holdings Corp (CIK 2115436)，
# 該實體幾乎沒有歷史 10-K；歷史財報在 Exxon Mobil Corp (CIK 34088)。
CIK_OVERRIDE = {"XOM": 34088}


def sec_get(url):
    for i in range(4):
        r = requests.get(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        time.sleep(2 * (i + 1))
    r.raise_for_status()


def fetch_sec(tickers):
    d = OUT / "sec"; d.mkdir(parents=True, exist_ok=True)
    cik_miss = set()
    cik_map = {v["ticker"].upper(): int(v["cik_str"])
               for v in sec_get("https://www.sec.gov/files/company_tickers.json").values()}
    for t in tickers:
        f = d / f"{t}.json"
        if f.exists() and json.loads(f.read_text()).get("v") == 2:   # v2 = 含 EPS 標籤
            continue
        if t in cik_miss:
            continue
        cik = CIK_OVERRIDE.get(t) or cik_map.get(t.replace("-", ".")) or cik_map.get(t)
        if cik is None:
            print("no CIK", t); cik_miss.add(t); continue
        j = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        time.sleep(0.15)                     # SEC 限速 10 req/s
        if not j:
            print("no facts", t); continue
        g = j.get("facts", {}).get("us-gaap", {})
        keep = {c: g[c]["units"] for c in CONCEPTS if c in g}
        f.write_text(json.dumps({"ticker": t, "cik": cik, "v": 2, "facts": keep}))
        print("sec", t, len(keep), "concepts")


def fetch_sic(tickers):
    """SEC submissions -> SIC 行業代碼（6000-6799 = 金融保險地產，回測時排除）。"""
    f = OUT / "sic.json"
    sic = json.loads(f.read_text()) if f.exists() else {}
    for t in tickers:
        p = OUT / "sec" / f"{t}.json"
        if t in sic or not p.exists():
            continue
        cik = json.loads(p.read_text())["cik"]
        j = sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        time.sleep(0.15)
        sic[t] = int(j["sic"]) if j and str(j.get("sic", "")).isdigit() else None
    f.write_text(json.dumps(sic))
    return sic


def fetch_prices(tickers):
    import yfinance as yf
    d = OUT / "px"; d.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        f = d / f"{t}.csv"
        if f.exists():
            continue
        miss = d / "_missing.txt"
        missing = set(miss.read_text().split()) if miss.exists() else set()
        if t in missing:
            continue
        try:
            df = yf.Ticker(t).history(start="2008-01-01", auto_adjust=False, actions=True)
        except Exception as e:
            df = None; print("px error", t, e)
        if df is None or df.empty:
            print("no px", t)
            with open(miss, "a") as fh:
                fh.write(t + "\n")
            continue
        df.index = df.index.tz_localize(None).normalize()
        df[["Close", "Adj Close", "Stock Splits"]].to_csv(f)
        print("px", t, len(df))


if __name__ == "__main__":
    if sys.argv[1:] == ["--sp500"]:
        import sp500
        tk = sorted(set(sp500.all_tickers()) | set(UNIVERSE))
        print(len(tk), "tickers ever in S&P 500 since 2010")
    elif sys.argv[1:] == ["--ndx"]:
        import ndx
        tk = sorted({t for t in ndx.all_tickers() if "@" not in t} | set(UNIVERSE))  # "@OLD" = 代號已被重用，無數據
        print(len(tk), "tickers ever in Nasdaq-100 since 2010")
    else:
        tk = sys.argv[1:] or UNIVERSE
    fetch_sec(tk)
    fetch_sic(tk)
    fetch_prices(tk + [b for b in BENCH + ["RSP"] if b not in tk])
