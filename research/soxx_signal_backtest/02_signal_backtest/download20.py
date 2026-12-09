import yfinance as yf, os, time
os.makedirs("data20", exist_ok=True)
T=["SOXX","SMH","QQQ","XLK","XLF","XLE","XLV","XLI","XLY","XLP","XLU","XLB","SPY"]
for t in T:
    for attempt in (1,2):
        d=yf.download(t,start="2004-06-01",end="2026-12-09",auto_adjust=True,progress=False)
        d.columns=[c[0] if isinstance(c,tuple) else c for c in d.columns]
        if len(d): break
        time.sleep(3)
    if len(d)==0: print(t,"EMPTY"); continue
    d.to_csv(f"data20/{t}.csv"); print(t,len(d),d.index[0].date(),d.index[-1].date(),round(float(d.Close.iloc[-1]),2))
