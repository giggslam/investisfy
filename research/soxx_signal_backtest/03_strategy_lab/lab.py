import sys, itertools, numpy as np, pandas as pd
DATA=sys.argv[1]; COST=0.0005
T=["QQQ","SMH","SOXX","SPY","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]
def ld(t):
    d=pd.read_csv(f"{DATA}/{t}.csv",index_col=0,parse_dates=True)[["Open","Close"]].apply(pd.to_numeric,errors="coerce").dropna()
    return d[~d.index.duplicated()].sort_index()
D={t:ld(t) for t in T}; C=pd.DataFrame({t:D[t].Close for t in T}).dropna(); O=pd.DataFrame({t:D[t].Open for t in T}).reindex(C.index)
ON=O/C.shift(1)-1; ID=C/O-1   # overnight, intraday
def run(target):
    """target: weights decided at close of each day (rows sum<=1). Executed next open."""
    w=target.shift(1).fillna(0)            # held from open of day t
    wp=w.shift(1).fillna(0)                # held over the night into day t
    r=(wp*ON[w.columns]).sum(axis=1)+(w*ID[w.columns]).sum(axis=1)-COST*(w-wp).abs().sum(axis=1)
    return r.fillna(0), w
def M(r):
    r=r.dropna(); eq=(1+r).cumprod(); y=len(r)/252
    cagr=eq.iloc[-1]**(1/y)-1; mdd=(eq/eq.cummax()-1).min(); vol=r.std()*252**.5
    return dict(cagr=cagr,vol=vol,sharpe=r.mean()*252/vol if vol>0 else 0,mdd=mdd,calmar=cagr/abs(mdd) if mdd<0 else np.nan)
me=C.index.to_series().groupby([C.index.year,C.index.month]).max().values   # month-end trading days
we=C.index.to_series().groupby([C.index.isocalendar().year.values,C.index.isocalendar().week.values]).max().values
def hold(sig_w, days):   # keep weights decided on rebalance days until next rebalance
    x=sig_w.copy(); x.loc[~x.index.isin(days)]=np.nan; return x.ffill().fillna(0)
U={"8 行業":["XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"],
   "8 行業+QQQ+SMH":["XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY","QQQ","SMH"],
   "QQQ+SMH":["QQQ","SMH"],"QQQ+SMH+XLK+SOXX":["QQQ","SMH","XLK","SOXX"]}
def mom(L):
    if L=="blend": return (C.pct_change(63)+C.pct_change(126)+C.pct_change(252))/3
    return C.pct_change(L)
S={}  # name -> (family, returns, weights)
sma200=C.rolling(200).mean(); 
for un,u in U.items():
    for L in [21,63,126,252,"blend"]:
        m=mom(L)[u]
        for K in [1,2,3]:
            if K>len(u)-1 and len(u)>2: continue
            if K>1 and len(u)==2: continue
            for flt in ["無","SMA200","絕對動能"]:
                for fq,days in [("月",me),("週",we)]:
                    rk=m.rank(axis=1,ascending=False); w=(rk<=K).astype(float)/K
                    if flt=="SMA200": w=w*(C[u]>sma200[u])
                    if flt=="絕對動能": w=w*(m>0)
                    w[m.isna().any(axis=1)]=0
                    r,ww=run(hold(w,days)); S[f"輪動|{un}|動能{L}|前{K}|濾網{flt}|{fq}"]=("輪動",r,ww)
for a in ["QQQ","SMH","SOXX","XLK"]:
    c=C[a]
    rules={"收盤>SMA200":c>c.rolling(200).mean(),"收盤>SMA100":c>c.rolling(100).mean(),"SMA50>SMA200":c.rolling(50).mean()>c.rolling(200).mean(),
           "SMA20>SMA50":c.rolling(20).mean()>c.rolling(50).mean(),"12月動能>0":c.pct_change(252)>0,"收盤>SMA200(±2%緩衝)":None}
    b=pd.Series(np.nan,c.index); s=c.rolling(200).mean(); b[c>s*1.02]=1; b[c<s*0.98]=0; rules["收盤>SMA200(±2%緩衝)"]=b.ffill().fillna(0)>0
    for rn,sig in rules.items():
        for fq,days in [("日",C.index),("月",me)]:
            w=pd.DataFrame({a:sig.astype(float)}); r,ww=run(hold(w,days)); S[f"趨勢|{a}|{rn}|{fq}"]=("趨勢",r,ww)
START=C.index[0]+pd.DateOffset(days=380); END=C.index[-1]; MID=END-pd.DateOffset(years=5)
bh={t:C[t].pct_change().fillna(0) for t in T}
rows=[]
for n,(fam,r,w) in S.items():
    a,b,f=M(r[START:MID]),M(r[MID:]),M(r[START:])
    rows.append(dict(name=n,fam=fam,is_cagr=a["cagr"],is_sharpe=a["sharpe"],is_mdd=a["mdd"],oos_cagr=b["cagr"],oos_sharpe=b["sharpe"],oos_mdd=b["mdd"],oos_calmar=b["calmar"],
                     full_cagr=f["cagr"],full_sharpe=f["sharpe"],full_mdd=f["mdd"],expo=w[START:].sum(axis=1).mean(),turn=(w-w.shift(1)).abs().sum(axis=1)[START:].sum()/((END-START).days/365.25)))
R=pd.DataFrame(rows).set_index("name")
B=pd.DataFrame({t:{**{"is_"+k:v for k,v in M(bh[t][START:MID]).items()},**{"oos_"+k:v for k,v in M(bh[t][MID:]).items()},**{"full_"+k:v for k,v in M(bh[t][START:]).items()}} for t in T}).T
pd.set_option("display.width",260,"display.max_rows",300,"display.max_colwidth",70,"display.float_format","{:.3f}".format)
print("period",START.date(),MID.date(),END.date(),"n strategies",len(R))
print(B[["is_cagr","is_sharpe","is_mdd","oos_cagr","oos_sharpe","oos_mdd","full_cagr","full_sharpe","full_mdd"]])
q=B.loc["QQQ"]
R["beat_is"]=R.is_cagr>q.is_cagr; R["beat_oos"]=R.oos_cagr>q.oos_cagr; R["sh_is"]=R.is_sharpe>q.is_sharpe; R["sh_oos"]=R.oos_sharpe>q.oos_sharpe
R["uni"]=[n.split("|")[1] for n in R.index]
print(R.groupby(["fam","uni"]).agg(n=("beat_is","size"),beat_is=("beat_is","mean"),beat_oos=("beat_oos","mean"),both=("beat_is",lambda s:(s&R.loc[s.index,"beat_oos"]).mean()),sh_oos=("sh_oos","mean"),med_oos_cagr=("oos_cagr","median"),med_oos_mdd=("oos_mdd","median")))
cols=["is_cagr","is_sharpe","is_mdd","oos_cagr","oos_sharpe","oos_mdd","full_cagr","full_mdd","expo","turn"]
for uni in R.uni.unique():
    x=R[R.uni==uni]; print("\n== top5 by IS sharpe |",uni); print(x.sort_values("is_sharpe",ascending=False).head(5)[cols])
print("\nIS-OOS rank corr cagr",R.is_cagr.rank().corr(R.oos_cagr.rank()),"sharpe",R.is_sharpe.rank().corr(R.oos_sharpe.rank()))
R.to_pickle("R.pkl"); pd.to_pickle({n:v[1] for n,v in S.items()},"rets.pkl"); pd.to_pickle(bh,"bh.pkl")
