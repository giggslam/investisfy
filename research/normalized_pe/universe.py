# 美國大型非金融股（金融股的 ROIC / EBITDA 不適用此模型，排除）。
# 注意：這是「今日」的大型股名單，回測有倖存者偏差（見 README）。
UNIVERSE = [
    # 科技 / 平台 / 半導體
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ADBE", "CRM", "ORCL", "CSCO", "INTC", "AMD",
    "QCOM", "TXN", "AVGO", "IBM", "ACN", "INTU", "NOW", "ADP", "MA", "V", "NFLX", "AMAT", "LRCX",
    "MU", "KLAC", "ADI",
    # 消費
    "KO", "PEP", "PG", "WMT", "COST", "HD", "LOW", "MCD", "SBUX", "NKE", "TGT", "PM", "MO", "CL",
    "KMB", "DIS", "CMCSA", "BKNG", "TJX", "YUM", "GIS", "MDLZ",
    # 醫療
    "JNJ", "PFE", "MRK", "ABBV", "LLY", "BMY", "AMGN", "GILD", "UNH", "CVS", "TMO", "DHR", "ABT",
    "MDT", "ISRG",
    # 工業
    "CAT", "DE", "HON", "MMM", "UNP", "UPS", "FDX", "LMT", "RTX", "BA", "GD", "EMR", "ITW",
    # 能源 / 原材料
    "XOM", "CVX", "COP", "SLB", "OXY", "FCX", "NUE",
    # 電訊 / 公用 / 汽車
    "T", "VZ", "NEE", "DUK", "SO", "F", "GM", "TSLA",
]
BENCH = ["SPY", "QQQ"]
