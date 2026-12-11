import numpy as np
import pandas as pd
from engine import prepare,analyze,NAMES
from pathlib import Path
root=Path(__file__).parent
rng=np.random.default_rng(123)
for name,n,freq,y,expected in [('annual',30,'YS',100+4*np.arange(30)+rng.normal(0,1,30),NAMES[1]),('monthly',60,'MS',100+0.6*np.arange(60)+15*np.sin(2*np.pi*np.arange(60)/12)+rng.normal(0,0.8,60),NAMES[2])]:
    df=pd.DataFrame({'Date':pd.date_range('1995-01-01',periods=n,freq=freq),'Value':y})
    df.to_csv(root/'examples'/f'{name}.tsv',sep='\t',index=False)
    s,f,m=prepare(df,'Date','Value'); h=n//5
    result,scores,winner,params,k,failures=analyze(s,f,m,h)
    assert winner==expected,(winner,scores,failures)
    assert len(result)==h and np.isfinite(result.to_numpy()).all()
    assert (result.iloc[:,1]<=result.iloc[:,2]).all() and result.index[0]>s.index[-1]
    print(name, f, 'm=',m,'h=',h,'scores=',scores,'winner=',winner,'params=',params)
    print(result.head(2).to_string())
    if name=='monthly': df.to_excel(root/'examples'/'monthly.xlsx',index=False)
