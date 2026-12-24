import numpy as np,pandas as pd,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import periodogram
d=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Times New Roman','font.size':12,'pdf.fonttype':42})
z=np.load(d/'arrays.npz')
tab=pd.read_csv(d/'bands_traces.csv')
def save(fig,k):
 fig.savefig(d/f'Fig{k}.pdf',bbox_inches='tight',pad_inches=.04)
 fig.savefig(d/f'Fig{k}.png',bbox_inches='tight',pad_inches=.04,dpi=85)
colors=['#243957','#008371','#ba501c']
G,B=plt.subplots(2,2,figsize=(9,5),sharex=True,sharey=True)
for i,site in enumerate(['excavation','fracturing']):
 x=z[site+'_input'].astype(float);y=z[site+'_proposed'].astype(float)
 for k,(l,u) in enumerate([(0,154),(308,717)]):
  a=B[i,k]
  for n,(name,v) in enumerate(zip(['Input','Output','Removed'],[x,y,x-y])):
   f,p=periodogram(v[:,l:u],fs=1024,nfft=1024,window='hann',detrend=False)
   if n==0:ref=p.sum(1)
   val=np.median(np.median((p/ref[:,None]).reshape(25,12,-1),1),0)
   a.plot(f,10*np.log10(np.maximum(val,1e-30)),color=colors[n],lw=1.2,ls='--' if n==2 else '-',label=name)
  for hz in [200,400]:a.axvspan(hz-10,hz+10,color='#e3e8ed',zorder=-2)
  a.set(xlim=(0,512),ylim=(-180,0),yticks=np.arange(-180,1,45),title='('+ 'abcd'[2*i+k]+') '+['Excavation','Fracturing'][i]+[' background',' activity'][k])
  if not k:a.set_ylabel('Power (dB/Hz)')
  if i:a.set_xlabel('Frequency (Hz)')
  a.spines[['top','right']].set_visible(False)

G.legend(*B[0,0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False)
G.tight_layout(rect=(0,0,1,.93));save(G,9)
