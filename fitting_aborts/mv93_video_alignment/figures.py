# %% MV93 S7. Run after score.py and check_edges.py.
from pathlib import Path
import os, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# %% Inputs and figure settings
here = Path(__file__).resolve().parent
cache = Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))
out = here/'outputs'
dest = here.parents[1]/'docs/assets/results/2026-12-21/mv93_video_alignment'
dest.mkdir(exist_ok=True,parents=True)
b = pd.read_csv(out/'s7_check_100.csv').sort_values('draw')
ctrl = pd.read_csv(out/'same_file_control.csv')
entries = pd.read_csv(out/'heldout_entries.csv')
m = pd.read_csv(out/'s7_trial_video_map.csv').set_index('trial')
c = pd.read_csv(out/'validation_clocks.csv').set_index('filename')
navy,ink,muted,teal,rust,grey = '#112F42','#193B50','#506779','#00796E','#BD4D28','#9DAFBC'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
    'axes.labelcolor':ink,'axes.edgecolor':grey,'axes.spines.right':False,'axes.spines.top':False,
    'xtick.color':muted,'ytick.color':muted,'savefig.dpi':160,'figure.facecolor':'white'})

# %% Plot every measured pair and a close-up. The control panel uses identical denominators.
fig = plt.figure(figsize=(14,7.6))
fig.text(.05,.94,'MV93   /   LED7     •     SESSION TYPE 7     /     100 RANDOM CHOICE TRIALS',c=teal,weight='bold',size=11)
fig.text(.05,.867,'How closely did the video match the behavior log?',size=24,weight='bold',c=navy)
for x,val,label in [(.05,f'{b.choice_match.sum()} / 100','same choice'),
                    (.345,f'{b.both_within_50ms.sum()} / 100','same choice and RT within 50 ms'),
                    (.72,f'{b.abs_error_ms.median():.1f} ms','median absolute RT error')]:
    fig.text(x,.77,val,size=23,weight='bold',c=teal)
    fig.text(x,.728,label,size=12,c=muted)
fig.add_artist(Line2D([.05,.963],[.69,.69],color='#C9D7DD',lw=1))
for k,(cap,ticks,x) in enumerate([(2000,500,.073),(450,100,.39)]):
    ax=fig.add_axes([x,.196,.237,.437])
    ax.set_aspect('equal')
    ax.set_xlim(0,cap)
    ax.set_ylim(0,cap)
    ax.set_xticks(np.arange(0,cap+1,ticks))
    ax.set_yticks(np.arange(0,cap+1,ticks))
    ax.tick_params(labelsize=10,length=3)
    ax.grid(color='#e5edf0',lw=.8,zorder=-2)
    ax.set_axisbelow(True)
    ax.fill_between([0,cap],[-50,cap-50],[50,cap+50],color='#D7EEEA')
    ax.plot([0,cap],[0,cap],lw=1.1,color=muted,ls='--')
    for mask,color in [(b.abs_error_ms<=50,teal),(b.abs_error_ms>50,rust)]:
        ax.scatter(b.rt_ms[mask],b.video_rt_ms[mask],s=28,c=color,alpha=.84,linewidth=.45,edgecolor='white',zorder=4)
    if k==0:
        ax.add_patch(Rectangle((0,0),450,450,edgecolor=ink,facecolor='none',lw=.9))
        ax.annotate('Trial 23134',xy=(1016,66),xytext=(1200,420),fontsize=9.5,c=rust,
                    arrowprops={'arrowstyle':'-','color':rust,'lw':.9})
        ax.set_ylabel('Video RT (ms)',fontsize=11)
    ax.set_xlabel('Logged RT (ms)',fontsize=11)
    n=((b.rt_ms<=cap)&(b.video_rt_ms<=cap)).sum()
    ax.set_title('All 100 trials' if not k else f'First 450 ms  ·  {n} trials',loc='left',size=13,pad=11,weight='bold')
ax=fig.add_axes([.685,.196,.265,.437])
ax.set_xlim(0,115)
ax.set_ylim(-.3,3.8)
ax.axis('off')
ax.set_title('Same-file comparison',loc='left',size=13,pad=11,weight='bold')
for i,(label,a,z) in enumerate([('Choice matches','choice_match','wrong_choice_match'),
                               ('RT within 50 ms','within_50ms','wrong_within_50ms'),
                               ('Both match','both_within_50ms','wrong_both')]):
    y=3.12-1.28*i
    ax.text(0,y+.34,label,size=11,weight='bold')
    for j,key in enumerate([a,z]):
        val=100*ctrl[key].mean()
        col=teal if j==0 else grey
        ax.barh(y-.32*j,val,height=.20,color=col)
        ax.text(val+2,y-.32*j,f'{val:.1f}%',va='center',color=ink,fontsize=10)
ax.text(0,-.25,f'{len(ctrl)} trials with another draw in the same AVI',size=9.5,c=muted)
for xx,cc,lab in [(.074,teal,'Within 50 ms'),(.239,rust,'Over 50 ms'),(.394,muted,'Equal RT'),
                 (.686,teal,'Correct pairing'),(.846,grey,'Other trial')]:
    fig.add_artist(Line2D([xx,xx+.017],[.099,.099],color=cc,ls='--' if lab=='Equal RT' else '-',lw=1.4 if lab=='Equal RT' else 5))
    fig.text(xx+.025,.099,lab,va='center',size=10)
fig.text(.05,.029,'RT runs from scheduled sound onset to center-port withdrawal. The video estimates withdrawal from movement. There is no audio track.',size=11,c=muted)
fig.savefig(dest/'validation.png')
plt.close(fig)

# %% The first random draw, with neighboring entry times on the same clock.
def show_frame(ax,r,at):
    t = np.asarray(json.loads((cache/f'{r.trial}.json').read_text())['times'])
    img = np.load(cache/f'{r.trial}.npy',mmap_mode='r')
    i = abs(t-at).argmin()
    ax.imshow(np.clip(3.25*img[i],0,255),vmin=0,vmax=255,cmap='gray',interpolation='bilinear')
    ax.axis('off')
    return i+r.clip_first_frame, t[i]*1000

r=b.iloc[0]
clock=c.loc[r.filename]
meta = next(j for j in map(json.loads,(here/'inputs/camera.jsonl').read_text().splitlines()) if j['file']==r.filename)
edges=np.asarray(meta['edges0'][1:])[:,1]*clock.slope+clock.offset_s
group=m.loc[r.trial-2:r.trial+2]
log=(group.start_rel_s+group.time_to_CNP).to_numpy()
cam=np.array([edges[abs(edges-e).argmin()] for e in log])
fig=plt.figure(figsize=(13,7.45))
fig.text(.05,.936,f'Trial {r.trial}   /   From a session clock to a video frame',weight='bold',size=22,c=navy)
fig.text(.05,.878,f'First random draw    •    Session {r.session}    •    {r.filename}',size=12,c=muted)
ax=fig.add_axes([.173,.652,.765,.150])
ax.set_xlim(log[0]-2,log[-1]+2.5)
ax.set_ylim(-.35,1.56)
ax.axis('off')
for y,name,values,color in [(1,'Log entries',log,navy),(0,'Camera changes',cam,teal)]:
    ax.hlines(y,*ax.get_xlim(),lw=1,color=grey)
    ax.text(-.018,(y+.35)/1.91,name,va='center',ha='right',transform=ax.transAxes,weight='bold',size=11)
    ax.scatter(values,np.full(5,y),c=color,s=64,zorder=3)
for i,(x1,x2) in enumerate(zip(log,cam)):
    ax.plot([x1,x2],[1,0],lw=2 if i==2 else 1,c=rust if i==2 else grey,ls='-' if i==2 else ':',zorder=1)
    ax.text(x1,1.32,str(group.index[i]),ha='center',weight='bold',color=rust if i==2 else ink)
    if i<4:
        ax.text((log[i]+log[i+1])/2,.50,f'{log[i+1]-log[i]:.2f} s',ha='center',va='center',size=10,c=muted)
entry=entries.loc[entries.trial.eq(r.trial)].iloc[0]
fig.text(.05,.592,f'The change at frame {entry.nearest_edge_frame} was {entry.entry_minus_edge_ms:.1f} ms earlier than the logged entry after clock correction.',size=13,weight='bold',c=teal)
for j,(at,title) in enumerate([(0,'Scheduled sound'),(r.video_rt_ms/1000,'Estimated withdrawal'),
                                (r.video_rt_ms/1000+.1,'Turning left'),(r.video_rt_ms/1000+.55,'Toward the left port')]):
    x=.05+j*.231
    ax=fig.add_axes([x,.21,.213,.27])
    frame,actual=show_frame(ax,r,at)
    fig.text(x,.503,title,weight='bold',size=12)
    fig.text(x,.169,f'Frame {frame}   /   {actual:+.0f} ms',size=10.5,c=muted)
fig.text(.05,.082,f'Log     {r.rt_ms:.2f} ms  ·  {r.choice}          Video     {r.video_rt_ms:.2f} ms  ·  {r.video_choice}          Difference     {r.error_ms:+.2f} ms',size=15,weight='bold',c=navy)
fig.text(.05,.025,'Frame times are relative to scheduled sound onset. The withdrawal estimate lies halfway between two frames.',size=11,c=muted)
fig.savefig(dest/'trial_walkthrough.png')
plt.close(fig)

# %% Post-score review. These frames include the logged RT as an explicit reference.
fig=plt.figure(figsize=(13,7.4))
fig.text(.047,.941,'What happened in two large timing misses?',size=22,weight='bold',color=navy)
fig.text(.047,.886,'Each row runs forward from the scheduled sound. The last two columns use the behavior log for review.',size=11.5,c=muted)
for j,title in enumerate(['Scheduled sound','Video estimate','Logged withdrawal','1 s after logged exit']):
    fig.text(.047+.232*j,.816,title,size=11.7,weight='bold')
for k,r in enumerate([b.loc[~b.choice_match].iloc[0],b.loc[b.abs_error_ms.idxmax()]]):
    y=.512-k*.406
    for j,dt in enumerate([0,r.video_rt_ms/1000,r.rt_ms/1000,r.rt_ms/1000+1.]):
        x=.047+.232*j
        ax=fig.add_axes([x,y,.218,.274])
        frame,actual=show_frame(ax,r,dt)
        fig.text(x,y-.033,f'Frame {frame}   /   {actual:+.0f} ms',size=10.3,c=muted)
    fig.text(.047,y-.083,f'Trial {r.trial}      Video  {r.video_rt_ms:.0f} ms, {r.video_choice}       Log  {r.rt_ms:.0f} ms, {r.choice}       RT error  {r.error_ms:+.0f} ms',size=12.8,weight='bold',c=rust)
fig.savefig(dest/'misses.png')
plt.close(fig)
