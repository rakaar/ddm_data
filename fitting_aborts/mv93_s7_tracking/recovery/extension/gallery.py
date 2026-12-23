# %% Fixed-camera crop shared by all columns for each trial, with raw and estimated centers.
from video import cv2, np, pd,out,stretch
from PIL import Image,ImageDraw,ImageFont
import sys
dest = out/'recovery'/'extension'
name = sys.argv[1]
a = pd.read_csv(dest/'checks.csv').set_index('trial')
b = pd.read_csv(dest/'registration.csv').set_index('trial')
a['reg'] = b.status
a = a[a.role=='target']
if name=='diverge':
    ids = a[a.status=='passed'].nlargest(6,'max_raw').index
elif name=='hard':
    ids = a[(a.status!='passed')&(a.reg=='drift')].sample(6,random_state=10).index
elif name=='short':
    ids = a[a.shortlist&(a.status!='passed')&(a.reg!='passed')].index
elif name=='stop':
    ids = a[(a.status=='motion_stop')&(a.reg=='disagree')].sample(6,random_state=93).index
else:
    ids = [int(i) for i in sys.argv[2:]]
p = pd.read_csv(dest/'inference.csv.gz')
p = p[p.trial.isin(ids)]
for field,file in [('first','measured'),('second','registration_points')]:
    v = pd.read_csv(dest/(file+'.csv.gz'),usecols=['trial','frame0','x','y'])
    p = p.merge(v.rename(columns={'x':field+'_x','y':field+'_y'}),on=['trial','frame0'],how='left')
meta = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score'])
p = p.merge(meta,on=['trial','frame0'])
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
canvas = Image.new('RGB',(960,40+len(ids)*161),'#102033')
pen = ImageDraw.Draw(canvas)
pen.text((6,7),'Green ring  forward track     Pink dot  model mean     Orange +  raw DLC     Blue square  patch tracking',font=font,fill='white')
for j,t in enumerate(ids):
    raw = np.load(dest/'clips'/f'{t}.npy')
    g = p[p.trial==t].reset_index(drop=True)
    mid = int(np.nanmedian(g.mean_x))-152
    err = np.hypot(g['dlc_hp-c_x']-g.mean_x,g['dlc_hp-c_y']-g.mean_y)
    if name!='diverge' and g.second_x.notna().all():
        err = np.hypot(g.second_x-g.mean_x,g.second_y-g.mean_y)
    for k,i in enumerate([0,err.idxmax(),len(g)-1]):
        r = g.iloc[i]
        pic = Image.fromarray(stretch(raw[i])[0]).convert('RGB').crop((mid-124,139,mid+124,256)).resize((316,148))
        draw = ImageDraw.Draw(pic)
        for marker in ['first','second','dlc_hp-c','mean']:
            x,y = r[marker+'_x'],r[marker+'_y']
            if not np.isfinite(x+y):
                continue
            x = (x-152-mid+124)*316/248
            y = (y-244-139)*148/117
            if marker=='first':
                draw.ellipse([x-9,y-9,x+9,y+9],outline='#31ffc4',width=2)
            elif marker=='second':
                draw.rectangle([x-6,y-6,x+6,y+6],outline='#37aaff',width=2)
            elif marker=='dlc_hp-c':
                draw.line([x-4,y,x+4,y],fill='#ffb43d',width=2)
                draw.line([x,y-4,x,y+4],fill='#ffb43d',width=2)
            else:
                draw.ellipse([x-2,y-2,x+2,y+2],fill='#ff57d2')
        draw.text((3,3),str(t)+' / '+str(i),font=font,fill='white',stroke_width=1,stroke_fill='black')
        canvas.paste(pic,(320*k,34+j*161))
canvas.save(dest/(name+'.jpg'),quality=94)
