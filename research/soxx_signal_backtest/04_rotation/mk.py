import numpy as np, pandas as pd
C=pd.read_pickle('C.pkl'); bh=pd.read_pickle('bh.pkl')
# sensitivity: lookback and rebalance-day offset for candidate
COST=0.0005
import sys
T=list(C.columns)
def ld(t):
    d=pd.read_csv(f"/tmp/d20/{t}.csv",index_col=0,parse_dates=True)[["Open","Close"]].apply(pd.to_numeric,errors="coerce").dropna()
    return d[~d.index.duplicated()].sort_index()
O=pd.DataFrame({t:ld(t).Open for t in T}).reindex(C.index); ON=O/C.shift(1)-1; ID=C/O-1
def run(t):
    w=t.shift(1).fillna(0); wp=w.shift(1).fillna(0)
    return ((wp*ON[w.columns]).sum(axis=1)+(w*ID[w.columns]).sum(axis=1)-COST*(w-wp).abs().sum(axis=1)).fillna(0)
def M(r):
    eq=(1+r).cumprod(); y=len(r)/252; v=r.std()*252**.5
    return eq.iloc[-1]**(1/y)-1, r.mean()*252/v, (eq/eq.cummax()-1).min()
S,MID=pd.Timestamp("2006-12-07"),pd.Timestamp("2016-12-07")
pos=pd.Series(np.arange(len(C)),C.index)
def strat(u,L,K,step=21,off=0,eq=True):
    m=C[u].pct_change(L); ok=(m.rank(axis=1,ascending=False)<=K)&(m>0)
    if eq: n=ok.sum(axis=1).replace(0,np.nan); w=ok.astype(float).div(n,axis=0).fillna(0)
    else: w=ok.astype(float)/K
    days=C.index[(pos.values%step)==off]; w=w.copy(); w.loc[~w.index.isin(days)]=np.nan
    return run(w.ffill().fillna(0))

def trend(a,kind):
    c=C[a]
    if kind=="band":
        s=c.rolling(200).mean(); b=pd.Series(np.nan,c.index); b[c>s*1.02]=1; b[c<s*0.98]=0; sig=b.ffill().fillna(0)
        return run(pd.DataFrame({a:sig}))
    sig=(c.pct_change(252)>0).astype(float); w=pd.DataFrame({a:sig}); me=C.index.to_series().groupby([C.index.year,C.index.month]).max().values
    w.loc[~w.index.isin(me)]=np.nan; return run(w.ffill().fillna(0))
T3=["QQQ","SMH","XLK"]; SEC=["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]; offs=[0,5,10,15]
def ens(u,K,Ls,eq=True): return pd.concat([strat(u,L,K,21,o,eq) for L in Ls for o in offs],axis=1).mean(axis=1)
X={"QQQ 買入持有":bh["QQQ"],"SMH 買入持有":bh["SMH"],"SPY 買入持有":bh["SPY"],
 "輪動 科技池 最多2檔(建議版)":ens(T3,2,[63,126,252]),"輪動 科技池 最多1檔":ens(T3,1,[63,126,252]),"輪動 科技池 最多3檔":ens(T3,3,[63,126,252]),
 "輪動 科技池 最多2檔 63日 月底":strat(T3,63,2,21,0) ,
 "輪動 9行業+QQQ+SMH 最多3檔":ens(SEC+["QQQ","SMH"],3,[252]),"輪動 9行業 最多3檔":ens(SEC,3,[252]),
 "SMH SMA200±2%":trend("SMH","band"),"QQQ SMA200±2%":trend("QQQ","band"),"QQQ 12月動能":trend("QQQ","mom")}
X=pd.DataFrame(X)["2005-07-01":"2026-12-07"]
X.to_pickle("X.pkl"); print(X.index[0],X.index[-1],len(X))
