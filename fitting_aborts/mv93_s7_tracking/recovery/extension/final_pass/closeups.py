# %% Identity review for the nine timing-complete residual clips.
from cohort import *
targets={24524:'inner',27929:'left',29028:'left',30501:'right',30675:'right',33099:'right',33508:'right',33736:'right',35093:'right'}
for t,name in targets.items():
    raw=images(t)
    g=network[t]
    p=g[[name+'_x',name+'_y']].to_numpy() if name!='inner' else np.array([[355.,421.] for _ in raw])
    rows=[]
    for i,pt in enumerate(p):
        c=np.rint(pt-offset).astype(int)
        b=cv2.getRectSubPix(raw[i],(83,83),tuple(c.astype(float)))
        b=cv2.cvtColor(cv2.resize(cv2.convertScaleAbs(b,alpha=3.0),(166,166)),cv2.COLOR_GRAY2BGR)
        for k in (-1,1):
            cv2.line(b,(82+k*12,82),(82+k*20,82),(0,195,255),1)
            cv2.line(b,(82,82+k*12),(82,82+k*20),(0,195,255),1)
        cv2.putText(b,str(i),(3,15),0,.45,(200,220,255),1)
        rows.append(b)
    rows+=[np.zeros_like(rows[0]) for _ in range(-len(rows)%8)]
    cv2.imwrite(str(dest/f'eye_{t}.jpg'),np.vstack([np.hstack(rows[i:i+8]) for i in range(0,len(rows),8)]))
# %% Exact tiles used to choose the coil and cap search locations in coil.py.
for t in (35093,30675):
    g=network[t]
    raw=images(t)
    pts=(g[['mean_x','mean_y']].values+[18,-4] if t==30675 else .5*(g[['left_x','left_y']].values+g[['mean_x','mean_y']].values))-offset
    tiles=[]
    for i,pt in enumerate(pts):
        size=(76,70) if t==30675 else (108,96)
        resized=(152,140) if t==30675 else (162,144)
        v=cv2.getRectSubPix(raw[i],size,tuple(pt))
        b=cv2.cvtColor(cv2.resize(cv2.convertScaleAbs(v,alpha=3.0),resized),cv2.COLOR_GRAY2BGR)
        cv2.putText(b,str(i),(3,15),0,.45,(0,255,255),1)
        tiles.append(b)
    columns=6 if t==30675 else 8
    tiles+=[np.zeros_like(tiles[0]) for _ in range(-len(tiles)%columns)]
    name='hub' if t==30675 else 'spring'
    cv2.imwrite(str(dest/f'{name}_{t}.jpg'),np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0,len(tiles),columns)]))
