import sys; sys.path.insert(0,'/tmp/ta')
from load import load
import pandas as pd, numpy as np
def zigzag(c,th):
    piv=[];d=0;ext=c.iloc[0];exti=c.index[0]
    for i,p in c.items():
        if d>=0 and p>ext and d==1 or (d==0 and p>ext*(1+th)): 
            if d==0: piv.append((exti,ext,'L')) if False else None; d=1
            ext=p;exti=i
        elif d==1 and p<ext*(1-th): piv.append((exti,ext,'H'));d=-1;ext=p;exti=i
        elif d==-1 and p<ext: ext=p;exti=i
        elif d==-1 and p>ext*(1+th): piv.append((exti,ext,'L'));d=1;ext=p;exti=i
        elif d==0 and p<ext*(1-th): d=-1;ext=p;exti=i
    piv.append((exti,ext,'H' if d==1 else 'L')); return piv
if __name__=="__main__":
    for t,th in [("SOXX",.12),("QQQ",.06),("XLK",.08),("XLF",.05),("XLE",.07)]:
        df=load(t)[0]; c=df.Close["2025-12-09":]
        print(t,[(str(a.date()),b,k) for a,b,k in zigzag(c,th)])
