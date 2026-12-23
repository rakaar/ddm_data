# %% Two independent shifted grids. The key and tracker outputs are kept out of the model inputs.
from video import out, np, pd, cv2, read_clip, trials, clip_path
import json,shutil,os,math,sys,zlib
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
from concurrent.futures import ThreadPoolExecutor

round_name = sys.argv[1]
root = out / 'recovery'
b = root / round_name
b.mkdir(exist_ok=True)
c = out.parent/'MV93_context'
controls = pd.read_csv(out.parent/'MV93_sol_eval/human_controls.csv')
s = pd.read_csv(root/'screen.csv')
if round_name in ('pilot','anchors'):
    subset = s.pilot_sol if round_name=='pilot' else (s.sol_reference & ~s.pilot_sol)
    targets = s.loc[subset,['trial','reference_frame0']].rename(columns={'reference_frame0':'frame0'})
    targets['role'] = 'reference'
else:
    targets = pd.read_csv(root/(round_name+'_targets.csv'))
targets = targets.copy()
targets['uid'] = 'C'+targets.trial.astype(str)+'_'+targets.frame0.astype(str)
if round_name=='pilot':
    targets = pd.concat([targets,controls[['uid']].assign(role='control')],ignore_index=True)
assert targets.uid.is_unique
jobs = []
for k,v in enumerate(['A','B']):
    for j,g in enumerate(np.array_split(targets.sample(frac=1,random_state=293+k).index,math.ceil(len(targets)/10))):
        for i,idx in enumerate(g):
            jobs.append(dict(job=f'{v}{j+1:03d}',panel=f'F{i+1}',view=v,**targets.loc[idx].to_dict()))
plan = pd.DataFrame(jobs)
if (b/'plan.csv').exists():
    assert (b/'plan.csv').read_text()==plan.to_csv(index=False)
plan.to_csv(b/'plan.csv',index=False)
(b/'raw').mkdir(exist_ok=True)
shutil.copyfile(Path(__file__).with_name('task.txt'),b/'task.txt')
clips = {r.trial:r for r in trials('all').itertuples()}
def recover_images(t):
    if t.role=='control':
        return
    r = clips[t.trial]
    raw = read_clip(r)
    crc = np.load(out/'dlc'/(clip_path(r).stem+'.npz'))['gray_crc32']
    for off,name in zip([-1,0,1],['previous','center','next']):
        i = int(t.frame0)-r.start+off
        assert 0<=i<len(raw) and zlib.crc32(raw[i])==crc[i]
        assert cv2.imwrite(str(b/'raw'/f'{t.uid}_{name}.png'),raw[i],[cv2.IMWRITE_PNG_COMPRESSION,1])
with ThreadPoolExecutor(5) as pool:
    list(pool.map(recover_images, targets.itertuples()))
inp=b/'inputs'
inp.mkdir(exist_ok=True)
(b/'responses').mkdir(exist_ok=True)
for k in ['E01','E02','E03']:shutil.copyfile(c/'inputs'/f'{k}.png',inp/f'{k}.png')
bounds=json.loads((c/'bounds.json').read_text())
plan=pd.read_csv(b/'plan.csv')
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
def render(row):
    uid=row.uid; v=row.view
    d=inp/row.job
    d.mkdir(exist_ok=True)
    ref=uid.startswith('T')
    raw=c/'frames' if ref else b/'raw'
    xmid,ymid=(380,420) if not ref else ((bounds[uid][0]+bounds[uid][2])//2,(bounds[uid][1]+bounds[uid][3])//2)
    w,h,z,offset=(340,195,4,0) if v=='A' else (320,190,4,5)
    x0=int(np.clip(xmid-w//2+(0 if v=='A' else 6),0,700-w))
    y0=int(np.clip(ymid-h//2,0,500-h))
    pic=np.asarray(Image.open(raw/f'{uid}_center.png').convert('L'),dtype=float)
    low,high=np.percentile(pic,[1,99.5])
    im=Image.fromarray(np.clip((pic-low)*255/(high-low),0,255).astype('uint8')).crop((x0,y0,x0+w,y0+h))
    canvas=Image.new('RGB',(w*z+100,h*z+80),'#0c2032')
    canvas.paste(im.resize((w*z,h*z),Image.Resampling.BICUBIC),(50,40))
    p=ImageDraw.Draw(canvas,'RGBA')
    for axis,(origin,dim) in enumerate([(x0,w),(y0,h)]):
        for x in range(math.ceil((origin-offset)/10)*10+offset,origin+dim,10):
            coord=(x-origin+.5)*z-.5
            color=(175,217,253,77 if (x-offset)%20==0 else 45)
            if axis==0:
                u=50+coord
                p.line((u,40,u,40+h*z),fill=color)
                for q in [19,60+h*z]:p.text((u,q),str(x),anchor='mm',font=font,fill='#d8eefa')
            else:
                u=40+coord
                p.line((50,u,50+w*z,u),fill=color)
                for q in [24,w*z+76]:p.text((q,u),str(x),anchor='mm',font=font,fill='#d8eefa')
    p.text((4,5),row.panel,font=font,fill='#ffe668')
    canvas.save(d/f'{row.panel}.png',compress_level=2)
    ctx=Image.new('L',(900,270),40)
    for i,k in enumerate(['previous','next']):
        a=np.array(Image.open(raw/f'{uid}_{k}.png').convert('L'),dtype=float)
        view=Image.fromarray(((a-low)*255/(high-low)).clip(0,255).astype('uint8')).crop((x0,y0,x0+w,y0+h))
        ctx.paste(view.resize((445,round(445*h/w)),Image.Resampling.BICUBIC),(455*i,0))
    ctx.save(d/f'{row.panel}_neighbors.png',compress_level=1)
    return dict(job=row.job,panel=row.panel,uid=uid,x0=x0,y0=y0,w=w,h=h,z=z,grid_origin=offset)
with ThreadPoolExecutor(5) as pool:
    boxes=list(pool.map(render,plan.itertuples()))
pd.DataFrame(boxes).to_csv(b/'boxes.csv',index=False)
print('Panels',len(boxes))
