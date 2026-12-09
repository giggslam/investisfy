import numpy as np, pandas as pd
src=open("hs.py").read(); exec(src[:src.index("# --- zigzag")]); EX=pd.read_pickle("ex.pkl")["EX"]
sma=lambda n:q.rolling(n).mean()
d=q.diff(); rsi=100-100/(1+d.clip(lower=0).ewm(alpha=1/14).mean()/(-d.clip(upper=0)).ewm(alpha=1/14).mean())
FAST={"無":None,"收盤>SMA20":q>sma(20),"收盤>SMA50":q>sma(50),"10日新高":q>=q.rolling(10).max(),"20日新高":q>=q.rolling(20).max(),"RSI14>55":rsi>55,"低位反彈8%":"reb8","低位反彈12%":"reb12"}
qa=q.values
def pos(E,F):
    e=E.values; n=len(e); p=np.ones(n); inn=True; lock=False; lo=np.inf
    f=None if F is None or isinstance(F,str) else F.values; rb=float(F[3:])/100 if isinstance(F,str) else None
    for i in range(n):
        if inn:
            if lock:
                if not e[i]: lock=False
            elif e[i]: inn=False; lo=qa[i]
        else:
            lo=min(lo,qa[i])
            if not e[i]: inn=True
            elif (f is not None and f[i]) or (rb is not None and qa[i]>=lo*(1+rb)): inn=True; lock=True
        p[i]=inn
    return pd.Series(p,q.index)
m126=C.pct_change(126); strong=(m126.SMH>m126.QQQ)
OUT={"現金":[], "XLP":["XLP"],"XLV":["XLV"],"XLU":["XLU"],"防守三檔":["XLP","XLV","XLU"]}
qr=q.pct_change().fillna(0)
rng=np.random.default_rng(7); N=3000; n=len(q[S0:]); H=rng.uniform(1,20,N); L=np.minimum((H*252).astype(int),n-1); st=(rng.uniform(0,1,N)*(n-L)).astype(int)
cq=np.concatenate([[0],np.cumsum(np.log1p(qr[S0:].values))])
def mc(r):
    cs=np.concatenate([[0],np.cumsum(np.log1p(r[S0:].values))]); return ((cs[st+L]-cs[st])>(cq[st+L]-cq[st])).mean()
rows=[]; RET={}
for en,E in EX.items():
  for fn,F in FAST.items():
    p=pos(E,F)
    for inn in ["QQQ","QQQ或SMH較強者"]:
      for on,oa in OUT.items():
        w=pd.DataFrame(0.0,index=q.index,columns=["QQQ","SMH","XLP","XLV","XLU"])
        if inn=="QQQ": w["QQQ"]=p
        else: w["SMH"]=p*strong; w["QQQ"]=p*(~strong)
        for a in oa: w[a]=(1-p)/len(oa)
        r=run(w); i,o,f=M(r[S0:MID]),M(r[MID:]),M(r[S0:]); nm=f"{en}|{fn}|{inn}|{on}"; RET[nm]=r
        rows.append(dict(name=nm,ex=en,fast=fn,inn=inn,out=on,IS=i[0],OOS=o[0],full=f[0],sh=f[1],mdd=f[2],ISsh=i[1],OOSsh=o[1],win=mc(r),tr=(p.diff().abs().sum())/21.4,outpct=1-p[S0:].mean()))
R=pd.DataFrame(rows).set_index("name"); R.to_pickle("R.pkl"); pd.to_pickle(RET,"RET.pkl")
pd.set_option("display.width",250,"display.max_rows",500,"display.float_format","{:.3f}".format,"display.max_colwidth",70)
QI,QO,QF=0.11336,0.19476,0.15261
R["both"]=(R.IS>QI)&(R.OOS>QO); R["bf"]=R.full>QF
print(len(R),"both",R.both.sum(),"full>QQQ",R.bf.sum(),"win>50%",(R.win>.5).sum())
for k in ["inn","out","fast","ex"]: print(R.groupby(k).agg(n=("both","size"),both=("both","mean"),bf=("bf","mean"),full=("full","median"),sh=("sh","median"),mdd=("mdd","median"),win=("win","median")).to_string())
c=["IS","OOS","full","sh","mdd","win","tr","outpct"]
for inn in ["QQQ","QQQ或SMH較強者"]:
    x=R[R.inn==inn]; print("\n==",inn,"top by MC win"); print(x.sort_values("win",ascending=False).head(15)[c].to_string())
    print("both-half winners:",x.both.sum()); print(x[x.both].sort_values("win",ascending=False).head(15)[c].to_string())
    x=x[x.out=="現金"]; print("cash only top by full"); print(x.sort_values("full",ascending=False).head(8)[c].to_string())
