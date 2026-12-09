import numpy as np, pandas as pd
R=pd.read_pickle("R.pkl"); bh=pd.read_pickle("bh.pkl"); rets=pd.read_pickle("rets.pkl"); W=pd.read_pickle("w.pkl"); C=pd.read_pickle("C.pkl")
pd.set_option("display.width",300,"display.max_rows",400,"display.max_colwidth",60,"display.float_format","{:.3f}".format)
cols=["is_cagr","is_sharpe","is_mdd","oos_cagr","oos_sharpe","oos_mdd","full_cagr","full_sharpe","full_mdd","nh","cash","turn"]
Z=R[R.flt!="無"]; both=Z[(Z.is_cagr>0.11336)&(Z.oos_cagr>0.19476)]
print(both[cols].to_string())
for u in ["全部13","9行業+QQQ+SMH","9行業"]:
    x=Z[Z.uni==u]; print("\nbest full sharpe",u); print(x.sort_values("full_sharpe",ascending=False).head(4)[cols].to_string())
    print("best full cagr",u); print(x.sort_values("full_cagr",ascending=False).head(3)[cols].to_string())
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
u=["QQQ","SMH","XLK"]
print("\nlookback sens (K2, eq, every 21d, avg over 21 offsets): L, IS cagr, OOS cagr, full cagr, full sharpe, full mdd; and n offsets beating QQQ both halves")
for K in [1,2,3]:
  for L in [21,42,63,84,105,126,189,252]:
    rs=[strat(u,L,K,21,o) for o in range(21)]
    a=np.array([[M(r[S:MID])[0],M(r[MID:])[0],*M(r[S:])] for r in rs])
    print(K,L,np.round(a.mean(0),3),"min/max full cagr",a[:,2].min().round(3),a[:,2].max().round(3),"both",int(((a[:,0]>0.11336)&(a[:,1]>0.19476)).sum()),"full>QQQ",int((a[:,2]>0.1526).sum()))
print("\nuniverse QQQ+SMH only / with SOXX, K2 L63")
for uu in [["QQQ","SMH"],["QQQ","SMH","XLK","SOXX"],["QQQ","XLK"],["SMH","XLK"]]:
    rs=[strat(uu,63,min(2,len(uu)),21,o) for o in range(21)]; a=np.array([[M(r[S:MID])[0],M(r[MID:])[0],*M(r[S:])] for r in rs]); print(uu,np.round(a.mean(0),3))
n="QQQ+SMH+XLK|63|K2|絕對動能|選中等權|月"; r=rets[n][S:]
y=pd.DataFrame({"strat":(1+r).groupby(r.index.year).prod()-1,"QQQ":(1+bh["QQQ"][S:]).groupby(r.index.year).prod()-1,"SMH":(1+bh["SMH"][S:]).groupby(r.index.year).prod()-1}); y["diff"]=y.strat-y.QQQ; print(y.round(3)); print("years beat",(y["diff"]>0).sum(),len(y))
print(W[n].tail(3)); print(C[u].pct_change(63).tail(2))
# rolling 5y
e=(1+r).cumprod(); q=(1+bh["QQQ"][S:]).cumprod(); x=(e/e.shift(1260))**(1/5)-(q/q.shift(1260))**(1/5); print("rolling5y excess: share>0",(x.dropna()>0).mean(),"min",x.min(),"max",x.max())
