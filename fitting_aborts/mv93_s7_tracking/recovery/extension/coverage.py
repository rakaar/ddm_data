# %% Fraction of all mapped trials, by numerical RT and session. No outcome weighting.
from pathlib import Path
import os
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

dest = Path(os.environ['MV93_RUN'])/'recovery'/'extension'
s = pd.read_csv(dest/'trial_index.csv')
s['original'] = s.tier.eq('original')
s['first'] = s.tier.isin(['original','first_recovery'])
s['bin'] = pd.cut(s.rt_ms,bins=np.arange(0,601,25),labels=False,include_lowest=True)
fields = ['original','first','has_center','has_motion']
styles = [('#788592','Original  ·  6,119'),('#a35c14','First recovery  ·  6,736'),('#3248af','All center tracks  ·  8,001'),('#00866f','All movement  ·  8,149')]
rt = s.groupby('bin')[fields].mean()
rt['n'] = s.groupby('bin').size()
rt['end_ms'] = (rt.index+1)*25
rt['start_ms'] = rt.end_ms-25
rt.to_csv(dest/'by_rt25.csv',index=False)
session = s.groupby('session')[fields].mean()
assert rt.n.sum()==len(s) and len(rt)==24
fig = plt.figure(figsize=(13,6.35),facecolor='white')
gs = fig.add_gridspec(2,2,left=.068,right=.982,top=.72,bottom=.15,width_ratios=[1.12,1],height_ratios=[3,1],hspace=.09,wspace=.18)
ax = fig.add_subplot(gs[0,0])
hist = fig.add_subplot(gs[1,0],sharex=ax)
by_session = fig.add_subplot(gs[:,1])
fig.text(.032,.934,'How much of the sound-to-exit movement can we track?',fontweight='bold',size=20,color='#15273b')
fig.text(.034,.88,'LED7   /   Animal 93   /   S7   /   LED off   •   8,424 video-mapped choices   •   Each line includes the preceding groups',size=11,color='#455567')
fig.legend([Line2D([0],[0],lw=3,color=c) for c,_ in styles],[name for _,name in styles],loc='center left',bbox_to_anchor=(.026,.815),ncol=4,frameon=False,fontsize=10.4,columnspacing=2.3)
for a in [ax,hist,by_session]:
    a.spines[['right','top','left']].set_visible(False)
    a.spines['bottom'].set_color('#c5d0dc')
    a.tick_params(axis='both',length=0,pad=6,colors='#405368')
    a.grid(axis='y',color='#e0e6ec',lw=.8)
    a.set_axisbelow(True)
for a in [ax,by_session]:
    a.set_ylim(.40,1.025)
    a.set_yticks(np.arange(.4,1.01,.1))
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
for a in [ax,hist]:
    a.axvspan(200,350,color='#edf0fc',zorder=-1)
for field,(color,name) in zip(fields,styles):
    ax.stairs(rt[field],np.arange(0,601,25),baseline=None,lw=2.1,color=color)
    by_session.plot(session.index,session[field],color=color,lw=1.6,marker='o',ms=3.5)
ax.set_title('Coverage by reaction time',loc='left',size=13,pad=10,fontweight='bold',color='#15273b')
by_session.set_title('Coverage by session',loc='left',size=13,pad=10,fontweight='bold',color='#15273b')
ax.tick_params(labelbottom=False)
ax.set_xlim(0,600)
hist.bar(rt.end_ms-12.5,rt.n,width=22,color='#8194a6')
hist.set_ylabel('Trials',fontsize=10)
hist.set_xticks(np.arange(0,601,100))
hist.set_xlabel('Reaction time from scheduled sound (ms)',labelpad=7)
by_session.set_xlim(27.5,54.5)
by_session.set_xticks(np.arange(28,55,2))
by_session.set_xlabel('Session number',labelpad=7)
fig.text(.034,.022,'Shaded RT band  >200–350 ms    •    Center  2,249 / 2,418  (93.0%)    •    Movement  2,315 / 2,418  (95.7%)    •    Accuracy on MV93 remains unverified.',size=10.2,color='#455567')
fig.savefig(dest/'coverage.png',dpi=150)
fig.savefig(dest/'coverage_preview.png',dpi=82)
print(rt[['start_ms','end_ms','n','original','has_center','has_motion']].agg(['min','max']).to_string())
