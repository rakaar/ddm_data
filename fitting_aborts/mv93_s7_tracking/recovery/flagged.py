# %% Adjacent context for the largest discrepancies. Only the middle panel has Sol labels.
from video import np,pd,out,stretch,read_clip,trials
from PIL import Image,ImageDraw,ImageFont
folder = out/'recovery'
a = pd.read_csv(folder/'audit_locations.csv')
p = pd.concat([pd.read_csv(folder/(k+'_paths.csv.gz')) for k in ('recovered','review_only')])
m = {r.trial:r for r in trials('all').itertuples()}
rows = a[a.vs_track>20].sort_values('trial')
pic = Image.new('RGB',(1090,60+240*len(rows)),'#101e2c')
pen = ImageDraw.Draw(pic)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
pen.text((10,12),'Green circle   trajectory                Orange cross   raw DLC                 Pink square   mean of two Sol readings',font=font,fill='white')
for j,t in enumerate(rows.itertuples()):
    g = p[p.trial==t.trial].reset_index(drop=True)
    raw = read_clip(m[t.trial])
    for k,i in enumerate([0,int(t.frame0-g.frame0.iloc[0]),len(g)-1]):
        r = g.iloc[i]
        im = Image.fromarray(stretch(raw[int(r.frame0)-m[t.trial].start])[0]).convert('RGB')
        x0,y0 = int(r.x)-90,min(int(r.y)-51,395)
        tile = im.crop((x0,y0,x0+180,y0+105)).resize((360,210),Image.Resampling.BICUBIC)
        label = ImageDraw.Draw(tile)
        x,y = 2*(r.x-x0),2*(r.y-y0)
        u,v = 2*(r['dlc_hp-c_x']-x0),2*(r['dlc_hp-c_y']-y0)
        label.ellipse([x-12,y-12,x+12,y+12],outline='#2bffc3',width=2)
        label.line((u-7,v,u+7,v),fill='#ff9336',width=2)
        label.line((u,v-7,u,v+7),fill='#ff9336',width=2)
        if k==1:
            x,y = 2*(t.sol_x-x0),2*(t.sol_y-y0)
            label.rectangle([x-10,y-10,x+10,y+10],outline='#fe75e0',width=2)
        pic.paste(tile,(k*364,42+j*240))
    pen.text((6,254+j*240),f'{t.trial}     {t.tier}     /     Sound reference                               Audit frame                                Last pre-exit frame',font=font,fill='white')
pic.save(folder/'flagged.jpg',quality=95)
