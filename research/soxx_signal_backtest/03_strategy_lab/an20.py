import pandas as pd, numpy as np, sys
pd.set_option("display.width",250,"display.max_rows",300,"display.max_columns",40,"display.max_colwidth",50,"display.float_format","{:.3f}".format)
R=pd.read_pickle("R20.pkl"); rets=pd.read_pickle("rets20.pkl"); bh=pd.read_pickle("bh20.pkl")
S,MID=pd.Timestamp("2006-12-07"),pd.Timestamp("2016-12-07")
def M(r):
    eq=(1+r).cumprod(); y=len(r)/252; return [round(v,3) for v in (eq.iloc[-1]**(1/y)-1, r.mean()/r.std()*252**.5, (eq/eq.cummax()-1).min())]
for t in ["QQQ","SMH","SOXX","XLK","SPY"]: print(t,"P1",M(bh[t][S:MID]),"P2",M(bh[t][MID:]),"FULL",M(bh[t][S:]))
c=["is_cagr","is_sharpe","is_mdd","oos_cagr","oos_sharpe","oos_mdd","full_cagr","full_sharpe","full_mdd","expo","turn"]
cand=["趨勢|SMH|收盤>SMA200(±2%緩衝)|日","趨勢|QQQ|收盤>SMA200(±2%緩衝)|日","趨勢|QQQ|收盤>SMA200|月","趨勢|QQQ|12月動能>0|月","趨勢|SOXX|收盤>SMA200(±2%緩衝)|日","趨勢|XLK|收盤>SMA200(±2%緩衝)|日","輪動|QQQ+SMH|動能126|前1|濾網絕對動能|月","輪動|8 行業+QQQ+SMH|動能blend|前3|濾網無|月","輪動|8 行業|動能252|前3|濾網SMA200|月"]
print(R.loc[cand,c].T)
print(R.groupby(["fam","uni"]).agg(n=("beat_is","size"),beat_is=("beat_is","mean"),beat_oos=("beat_oos","mean"),full=("full_cagr",lambda s:(s>M(bh["QQQ"][S:])[0]).mean()),sh_full=("full_sharpe",lambda s:(s>M(bh["QQQ"][S:])[1]).mean()),med_full_mdd=("full_mdd","median")))
b=R[R.beat_is&R.beat_oos]; print("both halves beat QQQ cagr:",len(b)); print(b.sort_values("full_sharpe",ascending=False)[c].head(12))
x=R[R.uni=="QQQ"]; print(x[c].sort_values("full_cagr",ascending=False))
yr=pd.DataFrame({k:(1+v[S:]).groupby(v[S:].index.year).prod()-1 for k,v in {"QQQ":bh["QQQ"],"SMH":bh["SMH"],"SMH策略":rets[cand[0]],"QQQ策略":rets[cand[1]]}.items()}); print(yr.round(3))
