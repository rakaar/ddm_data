# %% Two local displacement checks per link.
from video import cv2, np
from motion import peak
settings = dict(winSize=(25,25),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
def link(a,b,base,other):
    # Detector A centers an image patch, detector B locates features in the following image for the inverse measurement.
    # Neither detector's change in coordinates contributes to the displacement.
    shifts = []
    corrs = []
    for radius in (12,19):
        fit = peak(a,b,base,radius)
        if fit is None:
            continue
        back = peak(b,a,np.rint(base)+fit[0],radius)
        if back is None or np.linalg.norm(fit[0]+back[0])>1.5:
            continue
        shifts.append((fit[0]-back[0])/2)
        corrs.append(min(fit[1],back[1]))
    if not shifts or np.linalg.norm(shifts[0]-shifts[-1])>2:
        return None,'patch'
    delta = np.mean(shifts,axis=0)
    # Reverse Lucas-Kanade on a small cross centered on the second reading.
    points = (other+np.array([[0,0],[6,0],[-6,0],[0,6],[0,-6]])).astype('float32').reshape(-1,1,2)
    q,st,_ = cv2.calcOpticalFlowPyrLK(b,a,points,None,**settings)
    rev,rb,_ = cv2.calcOpticalFlowPyrLK(a,b,q,None,**settings)
    ok = st.ravel().astype(bool)&rb.ravel().astype(bool)&(np.linalg.norm((rev-points)[:,0],axis=1)<=1.)
    moves = (points-q)[ok,0]
    if len(moves)<3:
        return None,'return'
    alt = np.median(moves,axis=0)
    if np.linalg.norm(delta)>40 or np.linalg.norm(alt-delta)>1.5 or (np.linalg.norm(moves-alt,axis=1)<=1.5).sum()<3:
        return None,'disagree'
    return (delta,alt,min(corrs),len(shifts)),'ok'
