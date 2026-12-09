import pandas as pd, numpy as np, sys
pd.set_option("display.width",250,"display.max_rows",300,"display.max_columns",40,"display.max_colwidth",50,"display.float_format","{:.3f}".format)
R=pd.read_pickle("R.pkl"); rets=pd.read_pickle("rets.pkl"); bh=pd.read_pickle("bh.pkl")
c=["is_cagr","is_sharpe","is_mdd","oos_cagr","oos_sharpe","oos_mdd","full_cagr","full_sharpe","full_mdd","expo","turn"]
cand=["趨勢|SMH|收盤>SMA200(±2%緩衝)|日","趨勢|SMH|收盤>SMA200|日","趨勢|SMH|SMA50>SMA200|日","趨勢|SOXX|收盤>SMA200(±2%緩衝)|日","輪動|QQQ+SMH|動能126|前1|濾網無|月","輪動|QQQ+SMH|動能126|前1|濾網絕對動能|月","輪動|QQQ+SMH+XLK+SOXX|動能126|前3|濾網無|月","輪動|8 行業+QQQ+SMH|動能blend|前3|濾網無|月","輪動|8 行業|動能252|前3|濾網SMA200|月","趨勢|QQQ|收盤>SMA200(±2%緩衝)|日"]
print(R.loc[cand,c].T)
print("both halves beat QQQ cagr:",(R.beat_is&R.beat_oos).sum(),"of",len(R)); print(R[R.beat_is&R.beat_oos].groupby("uni").size())
print("both halves beat QQQ sharpe:",(R.sh_is&R.sh_oos).sum()); print(R[R.sh_is&R.sh_oos][c[:9]])
START=pd.Timestamp("2017-01-18")
yr=pd.DataFrame({k:(1+v[START:]).groupby(v[START:].index.year).prod()-1 for k,v in {**{"QQQ":bh["QQQ"],"SMH":bh["SMH"]},**{n:rets[n] for n in cand[:1]+cand[4:6]+cand[7:8]}}.items()}); print(yr)
def roll(r,q,n=756):
    a=(1+r[START:]).cumprod(); b=(1+q[START:]).cumprod(); x=(a/a.shift(n))/(b/b.shift(n)); x=x.dropna(); return (x>1).mean(), len(x)
for n in cand: print(n, "rolling3y win vs QQQ %.2f"%roll(rets[n],bh["QQQ"])[0], "1y %.2f"%roll(rets[n],bh["QQQ"],252)[0])
print("SMH bh rolling3y %.2f 1y %.2f"%(roll(bh["SMH"],bh["QQQ"])[0],roll(bh["SMH"],bh["QQQ"],252)[0]))
