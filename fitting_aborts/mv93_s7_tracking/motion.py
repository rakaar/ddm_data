# %% Headpiece center in the native 700 x 500 view. +x right, +y down.
from video import cv2, np

RADII = (12, 20)
SEARCH = 45
MIN_PEAK = .80
MAX_RETURN = 2.
MAX_DISAGREEMENT = 2.
MAX_STEP = 40.
MAX_OFFSET = 20.
ANCHOR_SCORE = .50
MIN_SCORE = .35
LAG = 6

def peak(a, b, point, radius):
    # Estimate subpixel translation around the integer correlation maximum.
    x,y = np.rint(point).astype(int)
    h,w = a.shape
    if not (radius<=x<w-radius and radius<=y<h-radius):
        return None
    patch = a[y-radius:y+radius+1,x-radius:x+radius+1]
    if patch.std()<2:
        return None
    pad = SEARCH+radius
    left, top = max(x-pad,0), max(y-pad,0)
    region = b[top:y+pad+1,left:x+pad+1]
    scores = cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
    _,best,_,(u,v) = cv2.minMaxLoc(scores)
    if best<MIN_PEAK or min(u,v,scores.shape[1]-1-u,scores.shape[0]-1-v)==0:
        return None
    # Fit a parabola in each dimension, with edge and flat maxima rejected.
    before = np.array([scores[v,u-1],scores[v-1,u]],float)
    after = np.array([scores[v,u+1],scores[v+1,u]],float)
    curvature = 2*best-before-after
    if min(curvature)<=1e-6:
        return None
    displacement = np.array([left+u+radius-x,top+v+radius-y])+.5*(after-before)/curvature
    return displacement,best

def patch_motion(a, b, point):
    if not np.isfinite(point).all():
        return None
    estimates = []
    min_score = 1.
    for radius in RADII:
        forward = peak(a,b,point,radius)
        if forward is None:
            return None
        back = peak(b,a,np.rint(point)+forward[0],radius)
        if back is None or np.linalg.norm(forward[0]+back[0])>MAX_RETURN:
            return None
        min_score = min(min_score,forward[1],back[1])
        estimates.append((forward[0]-back[0])/2)
    if np.linalg.norm(estimates[0]-estimates[1])>MAX_DISAGREEMENT:
        return None
    return np.mean(estimates,axis=0),min_score

def track(raw, center, ms, counter):
    # No RT, choice, success or post-exit information is used to locate the center.
    n = len(ms)
    origin = np.flatnonzero(ms<=0)[-1]
    pos = center[:,:2].astype(float)
    score = center[:,2]
    delta = np.diff(pos,axis=0,prepend=pos[:1])
    step = np.linalg.norm(delta,axis=1)
    gap = np.r_[False,(np.diff(counter)!=1)|(np.diff(ms)>13)]
    flow = np.full((n,2),np.nan)
    corr = np.full(n,np.nan)
    lag_error = np.full(n,np.nan)
    for i in range(1,n):
        if gap[i]:
            continue
        fit = patch_motion(raw[i-1],raw[i],pos[i-1])
        if fit is not None:
            flow[i],corr[i] = fit
        # A longer comparison can veto drift. A failed long match alone is inconclusive.
        if i>=LAG and np.isfinite(flow[i-LAG+1:i+1]).all():
            longer = patch_motion(raw[i-LAG],raw[i],pos[i-LAG])
            if longer is not None:
                lag_error[i] = np.linalg.norm(longer[0]-flow[i-LAG+1:i+1].sum(axis=0))
    mismatch = np.linalg.norm(delta-flow,axis=1)
    valid = np.isfinite(pos).all(axis=1) & (score>=MIN_SCORE)
    reason = np.select([gap, ~valid | ~np.r_[False,valid[:-1]],step>MAX_STEP,
                        ~np.isfinite(corr),np.linalg.norm(flow,axis=1)>MAX_STEP,mismatch>10,lag_error>3],
                       ['camera_gap','weak_dlc','dlc_jump','patch_failed','patch_jump','step_disagreement','drift'],default='ok')
    reason[0] = 'first'
    # Anchor the last pre-sound frame. Project up to five preceding DLC readings
    # onto that frame by image motion. No future samples enter the reference.
    candidate = []
    for i in range(origin,max(-1,origin-5),-1):
        if i<origin and reason[i+1]!='ok':
            break
        if valid[i] and score[i]>=ANCHOR_SCORE:
            candidate.append(pos[i]+flow[i+1:origin+1].sum(axis=0))
    position = np.full((n,2),np.nan)
    anchor = None
    if len(candidate)>=3:
        median = np.median(candidate,axis=0)
        close = np.linalg.norm(np.array(candidate)-median,axis=1)<=10
        if close.sum()>=3 and np.linalg.norm(median-pos[origin])<=10 and -ms[origin]<=13:
            anchor = np.median(np.asarray(candidate)[close],axis=0)
    path_reason = np.full(n,'disconnected',dtype='U24')
    if anchor is None:
        path_reason[:] = 'no_anchor'
    else:
        position[origin] = anchor
        path_reason[origin] = 'ok'
        # Stop in each direction at the first unreliable link. Never splice a later point across a gap.
        for direction,end in [(1,n),(-1,-1)]:
            for j in range(origin+direction,end,direction):
                link = max(j,j-direction)
                if reason[link]!='ok':
                    path_reason[j] = reason[link]
                    break
                estimate = position[j-direction]+direction*flow[link]
                if np.linalg.norm(estimate-pos[j])>MAX_OFFSET:
                    path_reason[j] = 'dlc_offset'
                    break
                position[j] = estimate
                path_reason[j] = 'ok'
    step[0] = np.nan
    relative = position-position[origin]
    return dict(gap_before=gap,dlc_step_px=step,patch_dx=flow[:,0],patch_dy=flow[:,1],
                min_corr=corr,step_error_px=mismatch,lag_error_px=lag_error,pair_reason=reason,
                reference=np.arange(n)==origin,path_reason=path_reason,x=position[:,0],y=position[:,1],
                dx_from_reference=relative[:,0],dy_from_reference=relative[:,1])
