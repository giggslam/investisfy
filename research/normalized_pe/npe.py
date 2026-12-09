"""
常態化市盈率 (Normalized P/E) 定錨模型
=====================================
來源概念：知識蒸餾所〈常態化市盈率定錨應用指南〉(2026-12-08)，建基於 Damodaran
內在市盈率公式  PE = (1 - g/ROIC) / (r - g)。

    常態化市盈率 = 20 x 投入資本回報係數 x 現金流轉化係數 x 商業模式係數
                       x 行業週期係數 x 財務健康係數          (夾在 5.5 - 20 倍)
    每股內在價值 = [常態化核心營業淨利 x 常態化市盈率
                    + 淨現金 x 現金分派折算係數] / 全面攤薄股數

文章的係數是分析師「人手判斷」三檔（一流 / 中度 / 重度）。本檔提供兩種用法：
  1. manual_multiple()：你自己判斷每項是哪一檔，直接計倍數與目標價（文章原意）。
  2. score_from_financials()：用財報數字把每項自動歸檔（量化代理，供回測用）。
     門檻是本實作自訂的，文章沒有給數字門檻。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

BASE_PE = 20.0          # 1 / 5% 常態化無風險利率
PE_FLOOR, PE_CAP = 5.5, 20.0

# 表 1：三檔係數區間（一流 / 中度 / 重度）
FACTOR_TABLE = {
    "roic":      {"top": (0.90, 1.00), "mid": (0.75, 0.85), "heavy": (0.55, 0.65)},
    "fcf_conv":  {"top": (1.00, 1.00), "mid": (0.90, 0.95), "heavy": (0.75, 0.85)},
    "pricing":   {"top": (0.95, 1.00), "mid": (0.80, 0.90), "heavy": (0.65, 0.75)},
    "cycle":     {"top": (1.00, 1.00), "mid": (0.85, 0.90), "heavy": (0.70, 0.80)},
    "health":    {"top": (1.00, 1.00), "mid": (0.90, 0.95), "heavy": (0.75, 0.85)},
}
FACTOR_NAMES_ZH = {
    "roic": "投入資本回報", "fcf_conv": "現金流轉化", "pricing": "商業模式定價權",
    "cycle": "行業週期風險", "health": "財務健康槓桿",
}


def tier_value(factor: str, tier: str, where: str = "mid") -> float:
    """where = low / mid / high：取該檔區間的下限、中位或上限。"""
    lo, hi = FACTOR_TABLE[factor][tier]
    return {"low": lo, "mid": (lo + hi) / 2, "high": hi}[where]


def combine(factors: dict[str, float], base: float = BASE_PE) -> float:
    pe = base
    for v in factors.values():
        pe *= v
    return min(max(pe, PE_FLOOR), PE_CAP)


def manual_multiple(tiers: dict[str, str], where: str = "mid") -> float:
    """tiers 例：{"roic":"top","fcf_conv":"top","pricing":"top","cycle":"mid","health":"top"}"""
    return combine({k: tier_value(k, t, where) for k, t in tiers.items()})


def intrinsic_value_per_share(core_earnings: float, pe: float, net_cash: float,
                              shares: float, cash_payout: float = 0.5) -> float:
    """淨現金為正時乘以分派折算係數；淨負債則 100% 扣減。"""
    cash_part = net_cash * cash_payout if net_cash > 0 else net_cash
    return (core_earnings * pe + cash_part) / shares


# ---------------------------------------------------------------- 量化代理
@dataclass
class Thresholds:
    """財報數字 -> 檔位。全部可調；預設值是本實作的判斷，不是文章給的。"""
    roic_top: float = 0.25        # 3 年平均 ROIC >= 25% 一流
    roic_mid: float = 0.12        # 12-25% 中度；< 12% 重度
    fcf_top: float = 0.85         # (CFO - capex - SBC) / NOPAT, 3 年合計
    fcf_mid: float = 0.60
    gm_top: float = 0.55          # 3 年平均毛利率（無毛利數據時用營業利潤率）
    gm_mid: float = 0.30
    om_top: float = 0.30
    om_mid: float = 0.15
    cyc_top: float = -0.03        # 近 8 年最差一年收入按年變化
    cyc_mid: float = -0.15
    nd_top: float = 1.0           # 淨負債 / EBITDA
    nd_mid: float = 2.5
    where: str = "mid"            # 取檔位區間中位


def _tier(x, top, mid, higher_is_better=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "mid"              # 缺數據 -> 中度（不獎不罰）
    if higher_is_better:
        return "top" if x >= top else ("mid" if x >= mid else "heavy")
    return "top" if x <= top else ("mid" if x <= mid else "heavy")


@dataclass
class Score:
    metrics: dict = field(default_factory=dict)
    tiers: dict = field(default_factory=dict)
    factors: dict = field(default_factory=dict)
    pe: float = float("nan")


def score_from_financials(m: dict, th: Thresholds = Thresholds()) -> Score:
    """m 需要：roic, fcf_conv, gross_margin, op_margin, worst_rev_chg, nd_ebitda"""
    t = {
        "roic": _tier(m.get("roic"), th.roic_top, th.roic_mid),
        "fcf_conv": _tier(m.get("fcf_conv"), th.fcf_top, th.fcf_mid),
        "pricing": (_tier(m.get("gross_margin"), th.gm_top, th.gm_mid)
                    if m.get("gross_margin") is not None and not math.isnan(m.get("gross_margin"))
                    else _tier(m.get("op_margin"), th.om_top, th.om_mid)),
        "cycle": _tier(m.get("worst_rev_chg"), th.cyc_top, th.cyc_mid),
        "health": ("heavy" if m.get("nd_ebitda") == float("inf")
                   else _tier(m.get("nd_ebitda"), th.nd_top, th.nd_mid, higher_is_better=False)),
    }
    f = {k: tier_value(k, v, th.where) for k, v in t.items()}
    return Score(metrics=m, tiers=t, factors=f, pe=combine(f))


if __name__ == "__main__":
    # 文章「第 1 檔」例子：五項皆一流
    print("五項一流:", manual_multiple({k: "top" for k in FACTOR_TABLE}))
    print("重資本強週期:", manual_multiple({"roic": "heavy", "fcf_conv": "mid", "pricing": "heavy",
                                            "cycle": "heavy", "health": "mid"}))
