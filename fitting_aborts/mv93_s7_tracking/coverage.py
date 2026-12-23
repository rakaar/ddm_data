# %% Trial counts and retention. Keep pilot and fresh trials pooled, one count per trial.
from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator

out = Path(os.environ['MV93_RUN'])/'all'
s = pd.read_csv(out/'trial_index.csv')
s['rt_band'] = pd.cut(s.rt_ms,[0,200,350,600],include_lowest=True,labels=['0–200','>200–350','>350–600'])
s['rt25_left'] = (s.rt_ms.clip(upper=599.99999)//25*25).astype(int)
s['outcome'] = np.where(s.success==1,'correct','incorrect')
s['all_trials'] = 'S7'
tables = {}
for group in [['all_trials'],['rt_band'],['choice'],['outcome'],['session'],['rt25_left'],['session','rt_band'],['choice','rt_band'],['reason']]:
    name = '_'.join(group)
    tab = s.groupby(group,observed=True).agg(trials=('trial','size'),anchored=('anchor_ok','sum'),
        through_exit=('through_exit','sum'),entire_clip=('whole_clip','sum'),
        last_frame=('reached_last_frame','sum'),sign_match=('choice_sign_match','sum'))
    tab['through_exit_pct'] = 100*tab.through_exit/tab.trials
    tab['whole_clip_pct'] = 100*tab.entire_clip/tab.trials
    tables[name] = tab
    tab.to_csv(out/('coverage_'+name+'.csv'),float_format='%.3f')
    if len(group)==1 and len(tab)<15:
        print(name,tab.round(1).to_string())
print('Session extremes',tables['session'].sort_values('through_exit_pct').iloc[[0,-1]].round(1))
# %% The top panel uses common counts, without separately normalizing the retained data.
ink,dim,blue,teal,grid = '#132c3d','#445b67','#385f89','#00836f','#dae2e6'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':grid,'xtick.color':dim,
                     'ytick.color':dim,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
fig = plt.figure(figsize=(12,8),facecolor='white')
fig.text(.072,.944,'MV93  /  LED7  /  S7  /  LED OFF',fontsize=11,color=teal,weight='bold')
fig.text(.072,.886,'How much of the reaction-time distribution can we track?',fontsize=20,weight='bold')
n = len(s)
k = int(s.through_exit.sum())
fig.text(.072,.84,f'{k:,} of {n:,} mapped choices ({100*k/n:.1f}%) had a continuous headpiece track from sound to center-port exit.',fontsize=12,color=dim)
a = fig.add_axes([.09,.511,.857,.238])
edges = np.arange(0,601,10)
for mask,label,color,fill in [(np.ones(n,bool),'Mapped trials',blue,True),(s.through_exit,'Tracked through exit',teal,False)]:
    vals = np.histogram(s.loc[mask,'rt_ms'],edges)[0]
    if fill:
        a.stairs(vals,edges,fill=True,color='#dfe9f3')
    a.stairs(vals,edges,baseline=None,color=color,linewidth=2,label=label)
a.legend(loc='upper right',frameon=False,ncol=2,fontsize=11)
a.set(xlim=(0,600),xticks=np.arange(0,601,50),ylabel='Trials per 10 ms')
a.set_xlabel('Reaction time from scheduled sound onset (ms)',labelpad=7)
a.grid(axis='y',color=grid,linewidth=.7)
a.yaxis.set_major_locator(MaxNLocator(5,integer=True))
b = fig.add_axes([.09,.159,.39,.2])
c = fig.add_axes([.563,.159,.384,.2])
for ax,tab,x,ttl,lab in [(b,tables['rt25_left'],tables['rt25_left'].index+12.5,'Tracking coverage by RT','RT (ms) · 25 ms bins'),(c,tables['session'],tables['session'].index,'Tracking coverage by session','Behavioral session number')]:
    ax.set_title(ttl,loc='left',fontsize=13,weight='bold',pad=10)
    ax.set(ylim=(0,104),yticks=[0,25,50,75,100],xlabel=lab)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.grid(axis='y',color=grid,linewidth=.7)
    ax.axhline(100*k/n,ls=(0,(4,4)),color=dim,linewidth=1.1)
    ax.plot(x,tab.through_exit_pct,color=teal,lw=1.6,marker='o',ms=4)
b.set(xlim=(0,600),xticks=np.arange(0,601,100))
c.set(xticks=np.arange(28,55,4),xlim=(27,55))
fig.text(.073,.057,'Dashed lines show overall retention. Each percentage uses all mapped choices in that bin or session.',color=dim,fontsize=10)
fig.text(.073,.031,'The tracking screen checks continuity. It cannot verify the anatomical location of the headpiece center.',color=dim,fontsize=10)
fig.savefig(out/'coverage.png',dpi=165)
plt.close(fig)
