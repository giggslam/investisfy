import pandas as pd, numpy as np
R=pd.read_pickle("rows.pkl")
EV={"T1 升浪起點(低點)":{"SOXX":"2026-03-30","QQQ":"2026-03-30","XLK":"2026-03-30","XLF":"2026-03-27","XLE":"2026-04-17"},
    "T2 SOXX 見頂(6月)":{"SOXX":"2026-06-22","QQQ":"2026-06-15","XLK":"2026-06-22"},
    "T3 次高點/下降軌起點(10月)":{"SOXX":"2026-10-05","QQQ":"2026-10-06","XLK":"2026-10-06"}}
def lead(off):
    a=[o for o in off if -3<=o<=-1]; 
    if a: return max(a)
    if 0 in off: return 0
    b=[o for o in off if 1<=o<=3]
    return min(b) if b else None
out=[]
for sig in R.sig.unique():
    row={"sig":sig}
    for e,m in EV.items():
        for t,d in m.items():
            x=R[(R.sig==sig)&(R.t==t)&(R.ev==d)]
            row[(e,t)]=lead(x.off.iloc[0]) if len(x) else None
    st=R[(R.sig==sig)&(R.ev=="STAT")]
    nb=sum(o[0] for o in st.off); ns=sum(o[3] for o in st.off)
    hb=np.nansum([o[0]*o[1] for o in st.off if o[0]])/max(nb,1); hs=np.nansum([o[3]*o[4] for o in st.off if o[3]])/max(ns,1)
    row.update(nb=nb,hb=round(hb,2),ns=ns,hs=round(hs,2))
    s=st[st.t=="SOXX"].off.iloc[0]; row.update(soxx_nb=s[0],soxx_hb=s[1],soxx_ns=s[3],soxx_hs=s[4])
    out.append(row)
D=pd.DataFrame(out).set_index("sig"); D.to_pickle("summ.pkl")
pd.set_option("display.width",300,"display.max_columns",40)
D2=D.copy(); D2.columns=[c if isinstance(c,str) else c[0][:2]+c[1] for c in D.columns]; print(D2.to_string())
