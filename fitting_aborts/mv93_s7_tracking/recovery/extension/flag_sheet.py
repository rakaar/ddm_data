# %% Show each new flag at its most informative frame, with the selected path and the raw DLC estimate.
from video import np,pd,cv2,out,stretch
from PIL import Image,ImageDraw,ImageFont
dest = out/'recovery'/'extension'
s = pd.read_csv(dest/'flagged.csv').set_index('trial')
p = pd.read_csv(dest/'review_coordinates.csv.gz')
prior = pd.read_csv(out/'recovery/audit_locations.csv').set_index('trial')
p = p[p.trial.isin(s.index)]
candidates = pd.read_csv(dest/'registration_points.csv.gz')
alternative = pd.read_csv(dest/'measured.csv.gz')
dual = candidates.merge(alternative,on=['trial','frame0'])
dual['disagreement'] = np.hypot((dual.x_x-dual.x_y)-(dual.x_x-dual.x_y).groupby(dual.trial).transform('first'),
                                (dual.y_x-dual.y_y)-(dual.y_x-dual.y_y).groupby(dual.trial).transform('first'))
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13)
pic = Image.new('RGB',(1100,36+5*144),'#132331')
pen = ImageDraw.Draw(pic)
pen.text((8,8),'Ring = selected center (green) or motion feature (yellow)      Pink dot = detector mean      Orange cross = raw DLC if in view',font=font,fill='white')
for j,(t,g) in enumerate(p.groupby('trial')):
    r = g.loc[g.raw_distance.idxmax()]
    if s.at[t,'prior_flag']:
        r = g[g.frame0==prior.at[t,'frame0']].iloc[0]
    elif s.at[t,'two_method_delta']>4:
        v = dual[dual.trial==t]
        r = g[g.frame0==v.loc[v.disagreement.idxmax(),'frame0']].iloc[0]
    a = np.load(dest/'clips'/f'{t}.npy',mmap_mode='r')
    im = Image.fromarray(stretch(a[int(r.frame0-s.at[t,'reference_frame0'])])[0]).convert('RGB')
    x0 = int(r.x)-152-108
    tile = im.crop((x0,135,x0+216,256))
    mark = ImageDraw.Draw(tile)
    x,y = r.x-x0-152,r.y-379
    mark.ellipse([x-9,y-9,x+9,y+9],outline='#2bffc3' if s.at[t,'has_center'] else '#ffe461',width=2)
    x,y = r['dlc_hp-c_x']-x0-152,r['dlc_hp-c_y']-379
    mark.line((x-5,y,x+5,y),fill='#ff9336',width=2)
    mark.line((x,y-5,x,y+5),fill='#ff9336',width=2)
    x,y = r.mean_x-x0-152,r.mean_y-379
    mark.ellipse([x-2,y-2,x+2,y+2],fill='#ff60bf')
    i,k = (j%5)*220,36+(j//5)*144
    pic.paste(tile,(i,k))
    pen.text((i+2,k+122),f'{t}   /   frame {int(r.frame0)}',font=font,fill='white')
pic.save(dest/'new_flags.jpg',quality=95)
