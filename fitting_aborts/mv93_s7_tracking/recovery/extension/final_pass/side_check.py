# %% Compare each retained marker against the original DLC side landmark on the same recorded frames.
from video import pd,np,out
dest=out/'recovery'/'extension'/'final_pass'
s=pd.read_csv(dest/'trial_index.csv').set_index('trial')
f=pd.read_csv(out/'all/frames.csv.gz',usecols=lambda c:c in ['trial','frame0'] or c.startswith(('dlc_hp-l_','dlc_hp-r_')))
tables=[]
for name,code in [('left','l'),('right','r')]:
    p=pd.read_csv(dest/(name+'_fitting_paths.csv.gz'))
    q=p.merge(f,on=['trial','frame0'],validate='1:1')
    x,y,score=[q['dlc_hp-'+code+'_'+c] for c in ['x','y','score']]
    pos=np.hypot(x-q.x,y-q.y)
    disp=np.hypot(x-x.groupby(q.trial).transform('first')-q.dx_from_reference,y-y.groupby(q.trial).transform('first')-q.dy_from_reference)
    q['model_distance']=pos
    q['displacement_error']=disp
    q['confident']=score>=.5
    q['strong_error']=disp.where(q.confident & q.confident.groupby(q.trial).transform('first'))
    d=q.groupby('trial').agg(frames=('frame0','size'),confident=('confident','sum'),max_position=('model_distance','max'),max_displacement=('displacement_error','max'),strong_frames=('strong_error','count'),max_strong_difference=('strong_error','max'))
    d['marker']=name
    d['group']=np.select([s.loc[d.index,'role'].str.contains('control'),s.loc[d.index,'final_pass_target']],['control','target'],default='other')
    tables.append(d)
a=pd.concat(tables)
a.to_csv(dest/'side_comparison.csv')
print(a[a.group!='other'].groupby(['group','marker']).max_displacement.agg(['count','median',lambda x:x.quantile(.95)]).round(2))
print(a[(a.group!='other')&(a.strong_frames==a.frames)].groupby(['group','marker']).max_displacement.agg(['count','median',lambda x:x.quantile(.95)]).round(2))
