import sys, numpy as np, pandas as pd
DATA=sys.argv[1]; COST=0.0005
T=["QQQ","SMH","SOXX","SPY","XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]
def ld(t):
    d=pd.read_csv(f"{DATA}/{t}.csv",index_col=0,parse_dates=True)[["Open","Close"]].apply(pd.to_numeric,errors="coerce").dropna()
    return d[~d.index.duplicated()].sort_index()
D={t:ld(t) for t in T}; C=pd.DataFrame({t:D[t].Close for t in T}).dropna(); O=pd.DataFrame({t:D[t].Open for t in T}).reindex(C.index)
ON=O/C.shift(1)-1; ID=C/O-1
def run(target):
    w=target.shift(1).fillna(0); wp=w.shift(1).fillna(0)
    r=(wp*ON[w.columns]).sum(axis=1)+(w*ID[w.columns]).sum(axis=1)-COST*(w-wp).abs().sum(axis=1)
    return r.fillna(0), w
def M(r):
    r=r.dropna(); eq=(1+r).cumprod(); y=len(r)/252
    cagr=eq.iloc[-1]**(1/y)-1; mdd=(eq/eq.cummax()-1).min(); vol=r.std()*252**.5
    return dict(cagr=cagr,sharpe=r.mean()*252/vol if vol>0 else 0,mdd=mdd)
me=C.index.to_series().groupby([C.index.year,C.index.month]).max().values
we=C.index.to_series().groupby([C.index.isocalendar().year.values,C.index.isocalendar().week.values]).max().values
def hold(x,days):
    x=x.copy(); x.loc[~x.index.isin(days)]=np.nan; return x.ffill().fillna(0)
SEC=["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]
U={"全部13":T,"9行業+QQQ+SMH":SEC+["QQQ","SMH"],"9行業":SEC,"9行業+QQQ":SEC+["QQQ"],"QQQ+SMH+XLK+SOXX":["QQQ","SMH","XLK","SOXX"],"QQQ+SMH+XLK":["QQQ","SMH","XLK"]}
def mom(L):
    if L=="blend": return (C.pct_change(21)+C.pct_change(63)+C.pct_change(126)+C.pct_change(252))/4
    if L=="12-1": return C.shift(21)/C.shift(252)-1
    return C.pct_change(L)
sma200=C.rolling(200).mean()
S={}; P={}
for un,u in U.items():
  for L in [21,42,63,126,189,252,"blend","12-1"]:
    m=mom(L)[u]; rk=m.rank(axis=1,ascending=False)
    for K in [1,2,3]:
      top=(rk<=K)
      for flt in ["無","絕對動能","SMA200","QQQ>SMA200"]:
        ok=top.copy()
        if flt=="絕對動能": ok=ok&(m>0)
        if flt=="SMA200": ok=ok&(C[u]>sma200[u])
        if flt=="QQQ>SMA200": ok=ok.mul((C.QQQ>sma200.QQQ),axis=0).astype(bool)
        for wt in ["固定1/K","選中等權"]:
          if wt=="固定1/K": w=ok.astype(float)/K
          else:
            n=ok.sum(axis=1).replace(0,np.nan); w=ok.astype(float).div(n,axis=0).fillna(0)
          if flt=="無" and wt=="選中等權": continue
          w[m.isna().any(axis=1)]=0
          for fq,days in [("月",me),("週",we)]:
            r,ww=run(hold(w,days)); n=f"{un}|{L}|K{K}|{flt}|{wt}|{fq}"
            S[n]=(r,ww); P[n]=dict(uni=un,L=str(L),K=K,flt=flt,wt=wt,fq=fq)
END=C.index[-1]; START=END-pd.DateOffset(years=20); MID=END-pd.DateOffset(years=10)
bh={t:C[t].pct_change().fillna(0) for t in T}
rows=[]
for n,(r,w) in S.items():
    a,b,f=M(r[START:MID]),M(r[MID:]),M(r[START:]); h=(w[START:]>0).sum(axis=1)
    rows.append(dict(name=n,**P[n],is_cagr=a["cagr"],is_sharpe=a["sharpe"],is_mdd=a["mdd"],oos_cagr=b["cagr"],oos_sharpe=b["sharpe"],oos_mdd=b["mdd"],
        full_cagr=f["cagr"],full_sharpe=f["sharpe"],full_mdd=f["mdd"],expo=w[START:].sum(axis=1).mean(),nh=h.mean(),cash=(h==0).mean(),
        turn=(w-w.shift(1)).abs().sum(axis=1)[START:].sum()/20))
R=pd.DataFrame(rows).set_index("name")
R.to_pickle("R.pkl"); pd.to_pickle({n:v[0] for n,v in S.items()},"rets.pkl"); pd.to_pickle({n:v[1] for n,v in S.items()},"w.pkl"); pd.to_pickle(bh,"bh.pkl"); C.to_pickle("C.pkl")
print(START.date(),MID.date(),END.date(),len(R))
