# %% Show start, greatest raw model discrepancy and exit for every new center-region flag.
from cohort import *
p=pd.read_csv(dest/'review_coordinates.csv.gz')
rows=[]
for t,g in p[p.audit_flag].groupby('trial'):
    peak=np.hypot(g.x-g['dlc_hp-c_x'],g.y-g['dlc_hp-c_y']).to_numpy().argmax()
    tiles=[]
    for i in [0,peak,len(g)-1]:
        r=g.iloc[i]
        b=cv2.cvtColor(cv2.convertScaleAbs(images(t)[i],alpha=3.5),cv2.COLOR_GRAY2BGR)
        pt=tuple(np.rint([r.x,r.y]-offset).astype(int))
        other=tuple(np.rint([r['dlc_hp-c_x'],r['dlc_hp-c_y']]-offset).astype(int))
        cv2.circle(b,pt,9,(0,255,140),1)
        cv2.drawMarker(b,other,(0,115,255),cv2.MARKER_CROSS,12,2)
        b=b[72:,50:370].copy()
        cv2.putText(b,f'{t}   {r.sound_ms:.0f} ms',(7,16),0,.46,(150,240,255),1)
        tiles.append(b)
    rows.append(np.hstack(tiles))
cv2.imwrite(str(dest/'new_flags.jpg'),np.vstack(rows))
