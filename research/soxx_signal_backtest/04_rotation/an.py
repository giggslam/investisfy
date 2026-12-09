import numpy as np, pandas as pd
R=pd.read_pickle("R.pkl"); bh=pd.read_pickle("bh.pkl"); rets=pd.read_pickle("rets.pkl")
pd.set_option("display.width",280,"display.max_rows",400,"display.max_colwidth",60,"display.float_format","{:.3f}".format)
def M(r):
    eq=(1+r).cumprod(); y=len(r)/252; v=r.std()*252**.5
    return eq.iloc[-1]**(1/y)-1, r.mean()*252/v, (eq/eq.cummax()-1).min()
q=bh["QQQ"]; S,MID,E=pd.Timestamp("2006-12-07"),pd.Timestamp("2016-12-07"),pd.Timestamp("2026-12-07")
qi,qo,qf=M(q[S:MID]),M(q[MID:]),M(q[S:]); print("QQQ IS,OOS,FULL",qi,qo,qf)
R["bi"]=R.is_cagr>qi[0]; R["bo"]=R.oos_cagr>qo[0]; R["both"]=R.bi&R.bo; R["bf"]=R.full_cagr>qf[0]
R["si"]=R.is_sharpe>qi[1]; R["so"]=R.oos_sharpe>qo[1]; R["sboth"]=R.si&R.so
print("overall",R[["bi","bo","both","bf","sboth"]].mean())
for k in ["uni","L","K","flt","wt","fq"]:
    print(R.groupby(k).agg(n=("bi","size"),bi=("bi","mean"),bo=("bo","mean"),both=("both","mean"),bf=("bf","mean"),sboth=("sboth","mean"),full_cagr=("full_cagr","median"),full_sh=("full_sharpe","median"),full_mdd=("full_mdd","median")))
cols=["is_cagr","is_sharpe","is_mdd","oos_cagr","oos_sharpe","oos_mdd","full_cagr","full_sharpe","full_mdd","nh","cash","turn"]
Z=R[R.flt!="無"]
print("\nTop 15 by IS sharpe (0-3 holdings only)"); print(Z.sort_values("is_sharpe",ascending=False).head(15)[cols])
print("\nTop 15 by IS cagr"); print(Z.sort_values("is_cagr",ascending=False).head(15)[cols])
t=Z.sort_values("is_sharpe",ascending=False).head(30); print("top30 IS sharpe -> OOS: beat cagr",t.bo.mean(),"beat sharpe",t.so.mean(),"mean oos cagr",t.oos_cagr.mean(),"mdd",t.oos_mdd.mean())
t=Z.sort_values("is_cagr",ascending=False).head(30); print("top30 IS cagr -> OOS: beat cagr",t.bo.mean(),"mean oos cagr",t.oos_cagr.mean())
print("rank corr cagr",Z.is_cagr.rank().corr(Z.oos_cagr.rank()),"sharpe",Z.is_sharpe.rank().corr(Z.oos_sharpe.rank()))
Z=Z.assign(minsh=Z[["is_sharpe","oos_sharpe"]].min(axis=1),minex=np.minimum(Z.is_cagr-qi[0],Z.oos_cagr-qo[0]))
print("\nBoth-halves winners:",Z.both.sum()); print(Z[Z.both].sort_values("minex",ascending=False).head(25)[cols])
print("\nBoth winners by universe"); print(Z[Z.both].groupby(["uni","K","flt"]).size())
print("\nTop by min sharpe"); print(Z.sort_values("minsh",ascending=False).head(15)[cols])
