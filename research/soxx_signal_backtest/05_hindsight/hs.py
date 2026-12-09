import sys, numpy as np, pandas as pd
COST=0.0005
T=["QQQ","SMH","SOXX","SPY","XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]
def ld(t):
    d=pd.read_csv(f"/tmp/d20/{t}.csv",index_col=0,parse_dates=True)[["Open","High","Low","Close"]].apply(pd.to_numeric,errors="coerce").dropna()
    return d[~d.index.duplicated()].sort_index()
D={t:ld(t) for t in T}; C=pd.DataFrame({t:D[t].Close for t in T}).dropna(); O=pd.DataFrame({t:D[t].Open for t in T}).reindex(C.index)
ON=O/C.shift(1)-1; ID=C/O-1
def run(target):
    w=target.shift(1).fillna(0); wp=w.shift(1).fillna(0)
    return ((wp*ON[w.columns]).sum(axis=1)+(w*ID[w.columns]).sum(axis=1)-COST*(w-wp).abs().sum(axis=1)).fillna(0)
def M(r):
    eq=(1+r).cumprod(); y=len(r)/252; v=r.std()*252**.5
    return eq.iloc[-1]**(1/y)-1, r.mean()*252/v, (eq/eq.cummax()-1).min()
q=C.QQQ; S0=pd.Timestamp("2006-12-07"); MID=pd.Timestamp("2016-12-07")
# --- zigzag episodes on QQQ closes, 15%
def zz(c,th):
    piv=[];d=0;hi=lo=c.iloc[0];hd=ld_=c.index[0]
    for t,v in c.items():
        if v>hi: hi=v;hd=t
        if v<lo: lo=v;ld_=t
        if d>=0 and v<=hi*(1-th): piv.append((hd,hi,"top")); d=-1; lo=v; ld_=t
        elif d<=0 and v>=lo*(1+th):
            if d==0: d=1; hi=v;hd=t; continue
            piv.append((ld_,lo,"bot")); d=1; hi=v; hd=t
    return piv
P=zz(q["2005-07":],0.15); eps=[]
for i in range(len(P)-1):
    if P[i][2]=="top" and P[i+1][2]=="bot": eps.append((P[i][0],P[i+1][0],P[i+1][1]/P[i][1]-1))
if P[-1][2]=="top": eps.append((P[-1][0],q["%s"%P[-1][0].date():].idxmin(),q[P[-1][0]:].min()/P[-1][1]-1))
print("QQQ episodes >=15%:"); [print(a.date(),b.date(),f"{d:.1%}") for a,b,d in eps]
# --- risk-off states
sma=lambda n:q.rolling(n).mean()
def band(n,b):
    s=sma(n); x=pd.Series(np.nan,q.index); x[q<s*(1-b)]=1; x[q>s*(1+b)]=0; return x.ffill().fillna(0)>0
rv=q.pct_change().rolling(20).std()*252**.5
def ratio_below(a,b,n): r=C[a]/C[b]; return r<r.rolling(n).mean()
wk=q.resample("W-FRI").last(); wm=(wk.ewm(span=12).mean()-wk.ewm(span=26).mean()); wh=(wm-wm.ewm(span=9).mean())
EX={"收盤<SMA200":q<sma(200),"收盤<SMA200(2%帶)":band(200,.02),"收盤<SMA150":q<sma(150),"收盤<SMA100":q<sma(100),"SMA50<SMA200":sma(50)<sma(200),"SMA20<SMA100":sma(20)<sma(100),
 "12月動能<0":q.pct_change(252)<0,"6月動能<0":q.pct_change(126)<0,"自高位回落>10%":q/q.rolling(252).max()-1<-.10,"自高位回落>15%":q/q.rolling(252).max()-1<-.15,
 "20日波動>25%":rv>.25,"20日波動>30%":rv>.30,"<SMA200且波動>20%":(q<sma(200))&(rv>.20),"<SMA100且波動>25%":(q<sma(100))&(rv>.25),
 "SMH/QQQ<SMA100":ratio_below("SMH","QQQ",100),"XLY/XLP<SMA200":ratio_below("XLY","XLP",200),"XLY/XLP<SMA100":ratio_below("XLY","XLP",100),"<SMA200且XLY/XLP<SMA200":(q<sma(200))&ratio_below("XLY","XLP",200),
 "SPY<SMA200":C.SPY<C.SPY.rolling(200).mean(),"週MACD柱<0":(wh<0).reindex(q.index,method="ffill").fillna(False),"週MACD<0":(wm<0).reindex(q.index,method="ffill").fillna(False),
 "QQQ與SMH皆<SMA200":(q<sma(200))&(C.SMH<C.SMH.rolling(200).mean())}
EX={k:v.astype(bool) for k,v in EX.items()}
# hindsight lag table: for each episode, first day state turns on after top (or already on within 10d before), loss already taken, loss avoided; first day off after bottom, rebound missed
rows=[]
for k,s in EX.items():
    av=[];mi=[];caught=0
    for a,b,d in eps:
        on=s[a:b]; on=on[on]
        if len(on)==0: av.append(0);mi.append(0);continue
        caught+=1; x=on.index[0]; px=q[x]; after=s[b:]; off=after[~after]
        y=off.index[0] if len(off) else q.index[-1]
        av.append(q[b]/px-1); mi.append(q[y]/q[b]-1)
        rows.append
    days=s[S0:]; flips=(days.astype(int).diff()==1).sum()
    # exits outside episodes = false alarms
    st=days.index[(days.astype(int).diff()==1)]; fa=sum(1 for t in st if not any(a<=t<=b for a,b,_ in eps))
    r=run(pd.DataFrame({"QQQ":(~s).astype(float)})); m=M(r[S0:]); i=M(r[S0:MID]); o=M(r[MID:])
    rows.append(dict(sig=k,caught=f"{caught}/{len(eps)}",avoid=np.mean(av),missed=np.mean(mi),exits=flips,false=fa,out=days.mean(),IS=i[0],OOS=o[0],full=m[0],sharpe=m[1],mdd=m[2]))
pd.set_option("display.width",250,"display.float_format","{:.3f}".format)
print(pd.DataFrame(rows).set_index("sig").to_string())
print("QQQ",M(q.pct_change().fillna(0)[S0:MID]),M(q.pct_change().fillna(0)[MID:]),M(q.pct_change().fillna(0)[S0:]))
pd.to_pickle(dict(EX=EX,eps=eps),"ex.pkl")
