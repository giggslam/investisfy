"""
把 SEC XBRL companyfacts 整理成「每個財年一行」的表，並保留首次申報日期 (filed)，
令回測只用當時已公開的數字（point-in-time，避免前視偏差）。
"""

from __future__ import annotations
import json, math
from pathlib import Path

import numpy as np
import pandas as pd

from npe import Thresholds, score_from_financials, intrinsic_value_per_share

DUR = "dur"
INST = "inst"


def _annual(units: dict, kind: str) -> pd.DataFrame:
    rows = []
    for unit, lst in units.items():
        if unit not in ("USD", "shares", "USD/shares"):
            continue
        for x in lst:
            if not str(x.get("form", "")).startswith("10-K"):
                continue
            end = pd.Timestamp(x["end"])
            if kind == DUR:
                if "start" not in x:
                    continue
                days = (end - pd.Timestamp(x["start"])).days
                if not 340 <= days <= 390:
                    continue
            elif "start" in x:
                continue
            rows.append((end, float(x["val"]), pd.Timestamp(x["filed"])))
    return pd.DataFrame(rows, columns=["end", "val", "filed"])


def _merged(facts: dict, tags: list[str], kind: str) -> pd.DataFrame:
    """多個候選標籤合併：每個期末日取最早申報的數字（同日按標籤優先次序）。"""
    parts = []
    for p, t in enumerate(tags):
        if t in facts:
            d = _annual(facts[t], kind)
            if (
                d.empty
            ):  # 空表是 object dtype，concat 後會令 val 變 object（log10 出錯）
                continue
            d["prio"] = p
            parts.append(d)
    if not parts:
        return pd.DataFrame(columns=["end", "val", "filed"])
    d = pd.concat(parts).sort_values(["end", "filed", "prio"])
    return d.drop_duplicates("end")[["end", "val", "filed"]]


FIELDS = {
    "rev": (
        DUR,
        [
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueNet",
            "SalesRevenueGoodsNet",
        ],
    ),
    "cogs": (
        DUR,
        [
            "CostOfRevenue",
            "CostOfGoodsAndServicesSold",
            "CostOfGoodsSold",
            "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        ],
    ),
    "gp": (DUR, ["GrossProfit"]),
    "opinc": (DUR, ["OperatingIncomeLoss"]),
    "pretax": (
        DUR,
        [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        ],
    ),
    "tax": (DUR, ["IncomeTaxExpenseBenefit"]),
    "intexp": (DUR, ["InterestExpense"]),
    "ni": (
        DUR,
        [
            "NetIncomeLoss",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
            "ProfitLoss",
        ],
    ),
    "eps": (DUR, ["EarningsPerShareDiluted", "EarningsPerShareBasic"]),
    "shares": (
        DUR,
        [
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfSharesOutstandingBasic",
        ],
    ),
    "cfo": (
        DUR,
        [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
    ),
    "capex": (
        DUR,
        [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        ],
    ),
    "da": (
        DUR,
        [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "DepreciationAmortizationAndAccretionNet",
            "Depreciation",
        ],
    ),
    "sbc": (DUR, ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"]),
    "equity": (
        INST,
        [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ],
    ),
    "ltd_total": (INST, ["LongTermDebt"]),
    "ltd_nc": (
        INST,
        ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    ),
    "debt_cur": (
        INST,
        ["DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
    ),
    "ltd_cur": (INST, ["LongTermDebtCurrent"]),
    "stb": (INST, ["ShortTermBorrowings"]),
    "cp": (INST, ["CommercialPaper"]),
    "cash": (
        INST,
        [
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        ],
    ),
    "sti": (
        INST,
        [
            "ShortTermInvestments",
            "MarketableSecuritiesCurrent",
            "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
            "AvailableForSaleSecuritiesCurrent",
        ],
    ),
    "lti": (
        INST,
        [
            "MarketableSecuritiesNoncurrent",
            "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
        ],
    ),
}


def fy_table(path: Path) -> pd.DataFrame:
    facts = json.loads(Path(path).read_text())["facts"]
    key = _merged(facts, FIELDS["ni"][1], DUR)
    if key.empty:
        return pd.DataFrame()
    out = key.rename(columns={"val": "ni"}).set_index("end")
    for name, (kind, tags) in FIELDS.items():
        if name == "ni":
            continue
        s = _merged(facts, tags, kind).set_index("end")
        if s.empty:
            out[name] = np.nan
            continue
        # 期末日容許 ±7 日（52/53 週財年）
        s = s.reindex(out.index, method="nearest", tolerance=pd.Timedelta(days=7))
        late = s["filed"] > out["filed"] + pd.Timedelta(
            days=45
        )  # 只在之後年份才出現的數字 -> 當時不可得
        out[name] = s["val"].where(~late)
    out = out.sort_index()
    # 部分公司 XBRL 股數單位標錯（MCD 2023-25 以百萬計 732.3；COP 2012-21、NVDA 2008-11 以千計）。
    # 股票池全是大型股，真實攤薄股數必 > 1e7：小於此值按千 / 百萬還原。
    # 以 淨利 / 攤薄 EPS 反推股數做錨：若申報股數細 1,000 倍或 1,000,000 倍（以千 / 百萬計）則還原。
    # 不用固定門檻，因 NVR、AZO 等真實股數本身只有數百萬。
    sh = out["shares"]
    implied = (out["ni"] / out["eps"]).where(
        (out["eps"].abs() > 0.01) & (out["ni"].abs() > 0)
    )
    r = implied / sh
    k = np.where(r > 300, 10.0 ** (3 * np.round(np.log10(r.clip(lower=1)) / 3)), 1.0)
    sh = sh * k
    out["shares"] = np.where(
        sh < 1e4, sh * 1e6, sh
    )  # 無 EPS 時的後備：無公司少於 1 萬股

    z = lambda c: out[c].fillna(0.0)
    out["gp"] = out["gp"].fillna(out["rev"] - out["cogs"])
    # 無稅前盈利標籤（如 NVR）時以 淨利 + 所得稅 還原
    out["pretax"] = out["pretax"].fillna(out["ni"] + out["tax"])
    out["opinc"] = out["opinc"].fillna(out["pretax"] + z("intexp"))
    tr = (out["tax"] / out["pretax"]).where(out["pretax"] > 0)
    out["tax_rate"] = tr.clip(0.05, 0.35).fillna(0.21)
    out["nopat"] = out["opinc"] * (1 - out["tax_rate"])
    out["ebitda"] = out["opinc"] + z("da")
    cur = out["debt_cur"].fillna(z("ltd_cur") + z("stb") + z("cp"))
    out["debt"] = np.where(
        out["ltd_total"].notna(),
        out["ltd_total"] + z("stb") + z("cp"),
        z("ltd_nc") + cur,
    )
    out["cashx"] = z("cash") + z("sti") + z("lti")
    out["fcf_x_sbc"] = out["cfo"] - z("capex") - z("sbc")
    return out


def metrics_at(
    fy: pd.DataFrame, date: pd.Timestamp, max_age_days: int = 460
) -> dict | None:
    """date 當日已申報的最近 3 個財年 -> 5 大指標的量化輸入。"""
    h = fy[fy["filed"] <= date]
    if len(h) < 3 or (date - h.index[-1]).days > max_age_days:
        return None
    l3, last = h.iloc[-3:], h.iloc[-1]
    if l3["nopat"].isna().any() or pd.isna(last["shares"]) or last["shares"] <= 0:
        return None
    nopat3 = l3["nopat"].sum()
    ic3 = (l3["equity"] + l3["debt"] - l3["cashx"]).sum()
    roic = nopat3 / ic3 if ic3 > 0 else (math.inf if nopat3 > 0 else -math.inf)
    fcf = l3["fcf_x_sbc"].sum()
    fcf_conv = fcf / nopat3 if nopat3 > 0 and not pd.isna(fcf) else float("nan")
    rev3 = l3["rev"].sum()
    gm = l3["gp"].sum() / rev3 if rev3 > 0 and l3["gp"].notna().all() else float("nan")
    om = l3["opinc"].sum() / rev3 if rev3 > 0 else float("nan")
    r = h["rev"].iloc[-9:]
    chg = r.pct_change().dropna()
    worst = chg.min() if len(chg) else float("nan")
    nd = last["debt"] - last["cashx"]
    eb = last["ebitda"]
    nd_ebitda = nd / eb if eb > 0 else (math.inf if nd > 0 else -1.0)
    n0, n2 = l3["nopat"].iloc[0], l3["nopat"].iloc[-1]
    g = (n2 / n0) ** 0.5 - 1 if n0 > 0 and n2 > 0 else 0.0
    return dict(
        roic=roic,
        fcf_conv=fcf_conv,
        gross_margin=gm,
        op_margin=om,
        worst_rev_chg=worst,
        nd_ebitda=nd_ebitda,
        nopat_norm=nopat3 / 3,
        nopat_last=n2,
        growth=min(max(g, 0.0), 0.15),
        ni_last=last["ni"],
        net_cash=-nd,
        shares=last["shares"],
        filed=last["filed"],
        fy_end=h.index[-1],
    )


def fair_values(m: dict, th: Thresholds = Thresholds(), cash_payout: float = 0.5):
    """回傳 (常態化PE, A點每股價值, B點每股價值, Score)；股數為當時申報口徑。"""
    s = score_from_financials(m, th)
    a = intrinsic_value_per_share(
        m["nopat_norm"], s.pe, m["net_cash"], m["shares"], cash_payout
    )
    eb = m["nopat_last"] * (1 + m["growth"]) ** 5
    b = intrinsic_value_per_share(eb, s.pe, m["net_cash"], m["shares"], cash_payout)
    return s.pe, a, b, s
