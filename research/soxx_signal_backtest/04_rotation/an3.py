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

q=bh["QQQ"]
def row(n,r): 
    print(f"{n:42s} IS {M(r[S:MID])[0]:.3f} OOS {M(r[MID:])[0]:.3f} full {M(r[S:])[0]:.3f} sh {M(r[S:])[1]:.3f} mdd {M(r[S:])[2]:.3f} | IS sh {M(r[S:MID])[1]:.3f} OOS sh {M(r[MID:])[1]:.3f} mdd08 {M(r['2007-10':'2009-03'])[2]:.3f} mdd22 {M(r['2021-11':'2022-12'])[2]:.3f}")
row("QQQ B&H",q); row("SMH B&H",bh["SMH"])
offs=[0,5,10,15]
for name,u in [("QQQ+SMH+XLK",["QQQ","SMH","XLK"]),("QQQ+SMH",["QQQ","SMH"]),("9行業+QQQ+SMH",["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY","QQQ","SMH"]),("9行業",["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"])]:
  for K in [1,2,3]:
    if K>len(u): continue
    for Ls,ln in [([63],"63"),([252],"252"),([63,126,252],"63/126/252")]:
      for eq in [True,False]:
        r=pd.concat([strat(u,L,K,21,o,eq) for L in Ls for o in offs],axis=1).mean(axis=1)
        row(f"{name} K{K} L{ln} {'等權' if eq else '1/K'} 4批",r)
