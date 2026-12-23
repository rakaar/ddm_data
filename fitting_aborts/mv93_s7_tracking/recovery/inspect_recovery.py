# %% Visual audit of reference, greatest DLC divergence and final pre-exit frame.
from video import cv2, np,pd,out,read_clip,trials,stretch
from PIL import Image,ImageDraw,ImageFont
folder = out/'recovery'
s = pd.read_csv(folder/'trial_decisions.csv').set_index('trial')
p = pd.concat([pd.read_csv(folder/(k+'_paths.csv.gz')) for k in ('recovered','review_only')])
m = {r.trial:r for r in trials('all').itertuples()}
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
examples = s[~s.tier.eq('unresolved')].groupby(['decision','seed']).sample(n=2,random_state=9123)
for i,ids in enumerate(np.array_split(examples.index,3)):
    pic = Image.new('RGB',(960,50+len(ids)*185),'#101e2c')
    pen = ImageDraw.Draw(pic)
    for k,title in enumerate(['Sound reference','Largest gap from DLC','Last frame before exit']):
        pen.text((10+320*k,13),title,font=font,fill='#c4e7fa')
    for j,t in enumerate(ids):
        g = p[p.trial==t].reset_index(drop=True)
        a = read_clip(m[t])
        for k,r in enumerate([g.iloc[0],g.loc[g.offset.idxmax()],g.iloc[-1]]):
            im = Image.fromarray(stretch(a[int(r.frame0)-m[t].start])[0]).convert('RGB')
            x0,y0 = int(r.x)-155,min(int(r.y)-80,340)
            tile = im.crop((x0,y0,x0+310,y0+160))
            label = ImageDraw.Draw(tile)
            x,y = r.x-x0,r.y-y0
            u,v = r['dlc_hp-c_x']-x0,r['dlc_hp-c_y']-y0
            label.ellipse([x-9,y-9,x+9,y+9],outline='#2bffc3',width=2)
            label.line((u-5,v,u+5,v),fill='#ff9336',width=2)
            label.line((u,v-5,u,v+5),fill='#ff9336',width=2)
            pic.paste(tile,(k*320+5,45+j*185))
        pen.text((7,205+j*185),f'{t}   /   {s.at[t,"decision"]}   /   {s.at[t,"seed"]}   /   {s.at[t,"rt_ms"]:.0f} ms',font=font,fill='white')
    pic.save(folder/f'contacts_{i+1}.jpg',quality=94)
