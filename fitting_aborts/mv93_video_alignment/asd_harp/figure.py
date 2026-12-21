# %% Plot every sampled entry and the full session. Package the scored rows and source.
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
out = here/'outputs'
dest = here.parents[2]/'docs/assets/results/2026-12-21/mv93_video_alignment'
dest.mkdir(exist_ok=True,parents=True)
b = pd.read_csv(out/'all_793.csv')
sample = b[b.fold==1].copy()
miss = sample[sample.cnp_start_error_frames!=0]
teal, navy, muted, amber, blue = '#00796E','#113248','#4D6575','#BE4F24','#35649A'
plt.rcParams.update({'text.color':navy,'xtick.color':muted,'ytick.color':muted,
                     'axes.labelcolor':muted,'axes.edgecolor':'#c6d3da','font.size':11})

# %% Fixed random order. The performance metric uses the nearest predicted frame.
fig=plt.figure(figsize=(12,7.4),facecolor='white')
fig.text(.055,.939,'ASD0018    /    SESSION 41     •     1 DEC 2025     /     CENTER-PORT ENTRY',color=teal,weight='bold',size=11)
fig.text(.055,.865,'Does the clock fit recover the HARP trial?',weight='bold',size=23)
fig.text(.055,.803,'100 random trials held out together',weight='bold',size=14)
fig.text(.055,.755,'Each square is one trial in draw order. All 100 landed in the correct behavioral trial.',size=11.5,color=muted)
ax=fig.add_axes([.055,.415,.374,.304])
i=sample.draw.to_numpy()-1
ax.scatter(i%20,4-i//20,s=166,marker='s',c=np.where(sample.cnp_start_error_frames==0,teal,amber),edgecolors='none')
ax.set_xlim(-.58,19.58)
ax.set_ylim(-.5,4.5)
ax.set_aspect('equal')
ax.axis('off')
for j,(color,label) in enumerate([(teal,f'{len(sample)-len(miss)} exact frames'),(amber,f'{len(miss)} one frame late')]):
    x=.063+j*.186
    fig.add_artist(Line2D([x],[.452],color=color,lw=0,marker='s',ms=9))
    fig.text(x+.014,.452,label,size=11,va='center')
fig.text(.485,.666,'The three one-frame differences',size=13,weight='bold')
for x,name in zip([.485,.575,.70,.831],['Draw','Trial','Predicted','HARP']):
    fig.text(x,.610,name,weight='bold',size=10.5,color=muted)
for i,r in enumerate(miss.itertuples()):
    for x,label in zip([.485,.575,.70,.831],[f'#{r.draw}',str(r.trial),f'{r.cnp_start_pred:,}',f'{r.cnp_start_frame:,}']):
        fig.text(x,.56-.055*i,label,size=12,color=amber if x==.70 else navy)
fig.add_artist(Line2D([.055,.946],[.388,.388],lw=1,c='#CDDBE2'))
fig.text(.055,.33,'Full session  /  793 eligible trials in eight holdout groups',size=14,weight='bold')
ax=fig.add_axes([.172,.142,.732,.143])
minutes=b.pred_camera_s/60
for z,c in [(-1,blue),(0,teal),(1,amber)]:
    sel=b.cnp_start_error_frames==z
    ax.scatter(minutes[sel],np.full(sel.sum(),z),s=22 if z else 8,c=c,alpha=.90 if z else .40,
               edgecolor='none',clip_on=False)
    ax.text(122,z,str(sel.sum()),va='center',color=c,weight='bold',size=11)
ax.set_xlim(0,120)
ax.set_ylim(-1.5,1.5)
ax.set_xticks(np.arange(0,121,20))
ax.set_yticks([-1,0,1],['1 frame early','Exact frame','1 frame late'])
ax.tick_params(length=0,pad=8)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#DDE7EA')
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xlabel('Minutes from first video frame',labelpad=6)
fig.text(.055,.015,'ASD camera entry signals only. Inconsistent initial offsets removed before fitting. One frame is about 10 ms.',color=muted,size=10.5)
fig.savefig(dest/'asd0018_harp.png',dpi=165)
plt.close(fig)

# %% Downloads
shutil.copyfile(out/'random_100.csv',dest/'asd0018_random_100.csv')
with ZipFile(dest/'asd0018_harp.zip','w',compression=ZIP_DEFLATED) as z:
    for f in [here/'README.md',*sorted(here.glob('*.py')),*sorted(out.glob('*.csv'))]:
        z.write(f,f.relative_to(here.parent))
