from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import periodogram
d=Path(__file__).resolve().parent
z=np.load(d/'arrays.npz')
ids=pd.read_csv(d/'sites.csv')
methods=['bandpass','swt','deepdenoiser','uam','cdiffsd','proposed']
rows=[]
def db(a,b):
 with np.errstate(divide='ignore',invalid='ignore'):return 10*np.log10(a/b)
def ratio(a,b):
 with np.errstate(divide='ignore',invalid='ignore'):return 100*a/b
for site in ['excavation','fracturing']:
 x=z[site+'_input'].astype(float)
 assert x.shape==(300,1024)
 rec=ids[ids.site==site].sort_values('position').record_id.to_numpy().repeat(12)
 for region,l,h in [('activity',308,717),('background',0,154)]:
  def spec(v):return periodogram(v[:,l:h],fs=1024,window='hann',detrend=False,nfft=1024)
  f,p=spec(x)
  for method in methods:
   y=z[site+'_'+method].astype(float)
   _,q=spec(y);_,r=spec(x-y)
   assert np.isfinite(q).all()
   for width in [5,10,15,20]:
    c1=abs(f-200)<=width;c2=abs(f-400)<=width
    mask=c1|c2
    def e(v,c):return v[:,c].sum(1)
    a=db(e(p,mask),e(q,mask))
    b=db(e(q,~mask),e(p,~mask))
    df=pd.DataFrame(dict(site=site,region=region,method=method,width=width,record=rec,channel=np.tile(np.arange(1,13),25),
       input_pct=ratio(e(p,mask),p.sum(1)),attenuation=a,att200=db(e(p,c1),e(q,c1)),att400=db(e(p,c2),e(q,c2)),outside=b,abs_outside=abs(b),residual_in_pct=ratio(e(r,mask),r.sum(1)),residual_out_pct=ratio(e(r,~mask),e(p,~mask)),zero_output=q.sum(1)==0))
    rows.append(df)
t=pd.concat(rows,ignore_index=True)
keys=['site','region','method','width']
cols=list(t.columns[6:-1])
g=t.groupby(keys+['record'],sort=False)[cols].median().reset_index()
s=g.groupby(keys,sort=False)[cols].median().reset_index()
s['zero_traces']=t.groupby(keys,sort=False).zero_output.sum().values
s['inf_records']=g.assign(inf=np.isinf(g.attenuation)).groupby(keys,sort=False).inf.sum().values
assert len(g)==2400 and len(t)==28800
pairs=[]
for (site,region,w),v in g.groupby(['site','region','width']):
 pr=v[v.method=='proposed'].set_index('record')
 for k,u in v.groupby('method'):
  if k=='proposed':continue
  a=u.set_index('record').loc[pr.index]
  high=pr.attenuation>a.attenuation
  low=pr.abs_outside<a.abs_outside
  pairs.append([site,region,w,k,high.sum(),low.sum(),(high&low).sum(),((a.attenuation>pr.attenuation)&(a.abs_outside<pr.abs_outside)).sum(),(pr.residual_out_pct<a.residual_out_pct).sum()])
pairs=pd.DataFrame(pairs,columns=keys[:2]+['width','baseline','higher_att','smaller_abs_outside','both','both_baseline','less_outside_residual'])
for name,tab in [('traces',t),('records',g),('summary',s),('paired',pairs)]:tab.to_csv(d/('bands_'+name+'.csv'),index=False)
print(s.query("width==10 and region=='activity'").round(3).to_string(index=False))
print(pairs.query("site=='excavation' and region=='activity' and width==10").to_string(index=False))
