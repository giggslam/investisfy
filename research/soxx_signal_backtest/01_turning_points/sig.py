import sys; sys.path.insert(0,'/tmp/ta')
import warnings; warnings.filterwarnings("ignore")
from load import load
from piv import zigzag
import pandas as pd, numpy as np, talib, pandas_ta_classic as pta
def xup(a,b): return (a>b)&(a.shift(1)<=b.shift(1) if hasattr(b,'shift') else a.shift(1)<=b)
def xdn(a,b): return (a<b)&(a.shift(1)>=b.shift(1) if hasattr(b,'shift') else a.shift(1)>=b)
def signals(df):
    o,h,l,c,v=[df[k].astype(float) for k in["Open","High","Low","Close","Volume"]]
    S={}  # name -> (bull series, bear series)
    rsi=pd.Series(talib.RSI(c,14),c.index)
    lo20=c<=c.rolling(20).min(); hi20=c>=c.rolling(20).max()
    # divergence: new 20d closing extreme, but oscillator not beyond its extreme of the prior 5-25 bars
    def div(osc):
        pmin=osc.shift(3).rolling(25).min(); pmax=osc.shift(3).rolling(25).max()
        return lo20&(osc>pmin+1e-9), hi20&(osc<pmax-1e-9)
    S["RSI 背離"]=div(rsi)
    S["RSI 脫離超賣/超買 (30/70)"]=(xup(rsi,30), xdn(rsi,70))
    m,ms,mh=[pd.Series(x,c.index) for x in talib.MACD(c,12,26,9)]
    S["MACD 交叉"]=(xup(m,ms),xdn(m,ms))
    S["MACD 柱狀轉向"]=((mh<0)&(mh>mh.shift(1))&(mh.shift(1)<=mh.shift(2)), (mh>0)&(mh<mh.shift(1))&(mh.shift(1)>=mh.shift(2)))
    S["MACD 柱狀背離"]=div(mh)
    up,mid,dn=[pd.Series(x,c.index) for x in talib.BBANDS(c,20,2,2)]
    S["布林通道 回到帶內"]=((c>dn)&(c.shift(1)<=dn.shift(1)),(c<up)&(c.shift(1)>=up.shift(1)))
    pdi=pd.Series(talib.PLUS_DI(h,l,c,14),c.index); mdi=pd.Series(talib.MINUS_DI(h,l,c,14),c.index); adx=pd.Series(talib.ADX(h,l,c,14),c.index)
    S["DMI 交叉 (+DI/-DI)"]=(xup(pdi,mdi),xdn(pdi,mdi))
    S["ADX 高檔回落 (>30 後轉跌)"]=((adx.shift(1)>30)&(adx<adx.shift(1))&(adx.shift(1)>=adx.shift(2))&(mdi>pdi),(adx.shift(1)>30)&(adx<adx.shift(1))&(adx.shift(1)>=adx.shift(2))&(pdi>mdi))
    st=pta.supertrend(h,l,c,length=10,multiplier=3); d=st.iloc[:,1]
    S["SuperTrend(10,3) 翻轉"]=((d==1)&(d.shift(1)==-1),(d==-1)&(d.shift(1)==1))
    obv=pd.Series(talib.OBV(c,v),c.index)
    S["OBV 背離"]=(lo20&(obv>obv.rolling(20).min()),hi20&(obv<obv.rolling(20).max()))
    vr=v/v.rolling(20).mean()
    S["爆量 (>1.8x 均量) 下跌/上漲日"]=((vr>1.8)&(c<c.shift(1))&lo20.rolling(3).max().astype(bool),(vr>1.8)&(c<c.shift(1))&hi20.rolling(3).max().astype(bool))
    e5=pd.Series(talib.EMA(c,5),c.index);e10=pd.Series(talib.EMA(c,10),c.index);e20=pd.Series(talib.EMA(c,20),c.index);s50=pd.Series(talib.SMA(c,50),c.index);s20=pd.Series(talib.SMA(c,20),c.index)
    S["收盤穿越 EMA10"]=(xup(c,e10),xdn(c,e10))
    S["EMA5/EMA20 交叉"]=(xup(e5,e20),xdn(e5,e20))
    S["SMA20/SMA50 交叉"]=(xup(s20,s50),xdn(s20,s50))
    k,dd=[pd.Series(x,c.index) for x in talib.STOCH(h,l,c,14,3,0,3,0)]
    S["KD 交叉 (超賣<25/超買>75)"]=(xup(k,dd)&(dd<25),xdn(k,dd)&(dd>75))
    mfi=pd.Series(talib.MFI(h,l,c,v,14),c.index)
    S["MFI 背離"]=div(mfi)
    bull=["CDLENGULFING","CDLHAMMER","CDLMORNINGSTAR","CDLPIERCING","CDLMORNINGDOJISTAR","CDLINVERTEDHAMMER","CDL3WHITESOLDIERS","CDLHARAMI","CDLDRAGONFLYDOJI"]
    bear=["CDLENGULFING","CDLSHOOTINGSTAR","CDLEVENINGSTAR","CDLDARKCLOUDCOVER","CDLEVENINGDOJISTAR","CDLHANGINGMAN","CDL3BLACKCROWS","CDLHARAMI","CDLGRAVESTONEDOJI"]
    cb=sum((pd.Series(getattr(talib,n)(o,h,l,c),c.index)>0).astype(int) for n in bull)>0
    cs=sum((pd.Series(getattr(talib,n)(o,h,l,c),c.index)<0).astype(int) for n in bear)>0
    S["K 線反轉型態 (TA-Lib CDL，近低/高點)"]=(cb&(l.rolling(3).min()<=l.rolling(10).min()),cs&(h.rolling(3).max()>=h.rolling(10).max()))
    return {k:(a.fillna(False).astype(bool),b.fillna(False).astype(bool)) for k,(a,b) in S.items()}
TH={"SOXX":.12,"QQQ":.06,"XLK":.08,"XLF":.05,"XLE":.07}
def offsets(sig,idx,T,w=5):
    i=idx.get_loc(T); out=[j-i for j in range(max(0,i-w),min(len(idx),i+w+1)) if sig.iloc[j]]
    return out
def stats(sig,c,bull,n=10):
    s=sig["2026-01-01":]; f=(c.shift(-n)/c-1).reindex(s.index)[s]; f=f.dropna()
    if len(f)==0: return 0,np.nan,np.nan
    return int(s.sum()), float(((f>0) if bull else (f<0)).mean()), float(f.mean())
if __name__=="__main__":
    rows=[]
    for t in TH:
        df=load(t)[0]; S=signals(df); c=df.Close; pv=zigzag(c["2025-12-09":],TH[t])
        for name,(b,s) in S.items():
            for T,p,k in pv:
                if T<pd.Timestamp("2026-02-01") or T==c.index[-1] : continue
                sg=b if k=="L" else s
                rows.append(dict(t=t,sig=name,ev=str(T.date()),k=k,off=offsets(sg,c.index,T)))
            nb,hb,mb=stats(b,c,True); ns,hs,ms_=stats(s,c,False)
            rows.append(dict(t=t,sig=name,ev="STAT",k="",off=[nb,hb,mb,ns,hs,ms_]))
    pd.DataFrame(rows).to_pickle("rows.pkl")
    R=pd.DataFrame(rows)
    pd.set_option("display.width",250,"display.max_rows",500,"display.max_colwidth",60)
    for t in ["SOXX"]:
        x=R[(R.t==t)&(R.ev.isin(["2026-03-30","2026-06-22","2026-10-05","STAT"]))].pivot(index="sig",columns="ev",values="off")
        print(t);print(x)
