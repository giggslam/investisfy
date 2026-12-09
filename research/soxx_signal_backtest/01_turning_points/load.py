import json,sys,pandas as pd,pandas_market_calendars as mcal
def load(t):
    d=json.load(open(f"/tmp/ta/raw/{t}.json"))
    n={k:len(v) for k,v in d.items()}
    days=mcal.get_calendar("NYSE").valid_days("2024-12-09","2026-12-07").tz_localize(None)
    N=n["close"]; assert len(set(n.values()))==1,n
    df=pd.DataFrame({k.capitalize():d[k] for k in["open","high","low","close","volume"]},index=days[-N:])
    bad=df[(df.Low>df[["Open","Close"]].min(axis=1)+0.011)|(df.High<df[["Open","Close"]].max(axis=1)-0.011)]
    return df,n,len(days),bad
if __name__=="__main__":
    for t in sys.argv[1:]:
        df,n,nd,bad=load(t); print(t,n,nd,df.index[0].date(),len(bad)); print(bad)
