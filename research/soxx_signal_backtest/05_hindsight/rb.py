import numpy as np, pandas as pd
s=open("st.py").read(); exec(s[:s.index("rows=[]; RET={}")])
R=pd.read_pickle("R.pkl"); RET=pd.read_pickle("RET.pkl")
pd.set_option("display.width",250,"display.max_rows",500,"display.float_format","{:.3f}".format,"display.max_colwidth",70)
QI,QO,QF=0.11336,0.19476,0.15261
# 1 selection test
for lab,x in [("QQQ/現金",R[(R.inn=="QQQ")&(R.out=="現金")]),("QQQ/任何",R[R.inn=="QQQ"]),("全部",R)]:
    for key in ["IS","ISsh"]:
        t=x.sort_values(key,ascending=False).head(20); print(lab,"top20 by",key,": OOS beat cagr",(t.OOS>QO).mean(),"mean OOS",t.OOS.mean(),"OOS sharpe>QQQ",(t.OOSsh>0.889).mean(),"| all: OOS beat",(x.OOS>QO).mean(),"n",len(x))
    print(lab,"rank corr IS-OOS",x.IS.rank().corr(x.OOS.rank()))
# OOS-only MC win for top-IS picks
n2=len(q[MID:]); rng2=np.random.default_rng(3); H2=rng2.uniform(1,10,2000); L2=np.minimum((H2*252).astype(int),n2-1); s2=(rng2.uniform(0,1,2000)*(n2-L2)).astype(int)
cq2=np.concatenate([[0],np.cumsum(np.log1p(qr[MID:].values))])
def mc2(r): cs=np.concatenate([[0],np.cumsum(np.log1p(r[MID:].values))]); return ((cs[s2+L2]-cs[s2])>(cq2[s2+L2]-cq2[s2])).mean()
x=R[(R.inn=="QQQ")]; t=x.sort_values("IS",ascending=False).head(10)
print(pd.DataFrame({"IS":t.IS,"OOS":t.OOS,"oos_mc_win":[mc2(RET[n]) for n in t.index]}).to_string())
# 2 grid: vol exit
print("\nvol exit grid, QQQ/cash: window, thr, fast -> IS OOS full sh mdd win")
for wdw in [10,20,30,40]:
  for th in [.22,.25,.28,.30,.33,.36,.40]:
    rv=q.pct_change().rolling(wdw).std()*252**.5; E=(rv>th)
    out=[]
    for fn in ["無","RSI14>55","低位反彈8%","收盤>SMA20"]:
        p=pos(E,FAST[fn]); r=run(pd.DataFrame({"QQQ":p})); i,o,f=M(r[S0:MID]),M(r[MID:]),M(r[S0:]); out.append(f"{fn}: {i[0]:.3f} {o[0]:.3f} {f[0]:.3f} {f[1]:.2f} {f[2]:.2f} w{mc(r):.2f}")
    print(wdw,th," | ".join(out))
# 3 yearly and episodes for candidate
for nm in ["20日波動>30%|RSI14>55|QQQ|現金","20日波動>30%|低位反彈8%|QQQ|現金","20日波動>30%|無|QQQ|現金"]:
    r=RET[nm][S0:]; y=pd.DataFrame({"s":(1+r).groupby(r.index.year).prod()-1,"q":(1+qr[S0:]).groupby(r.index.year).prod()-1}); y["d"]=y.s-y.q
    print(nm); print(y.T.round(2).to_string())
E=EX["20日波動>30%"]; p=pos(E,FAST["RSI14>55"])[S0:]; ch=p.diff().fillna(0); ex=ch[ch<0].index; en=ch[ch>0].index
print("trades (exit date, px, re-entry date, px, saved%)")
for a in ex:
    b=en[en>a]; b=b[0] if len(b) else None
    print(a.date(),round(q[a],1),b.date() if b is not None else None,round(q[b],1) if b is not None else None, f"{(q[a]/q[b]-1):+.1%}" if b is not None else "")
print("now state",E.iloc[-1],p.iloc[-1],(q.pct_change().rolling(20).std()*252**.5).iloc[-1])
