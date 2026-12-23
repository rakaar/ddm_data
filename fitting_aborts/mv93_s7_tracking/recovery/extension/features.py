# %% Propagate a center using multiple forward/backward optical-flow features and a local similarity fit.
from video import cv2, np

grid = np.mgrid[-18:19:6,-18:19:6].reshape(2,-1).T.astype('float32')
grid = grid[np.linalg.norm(grid,axis=1)<=21]
opts = dict(winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.01))
def feature_step(a,b,center):
    # Input and output in crop coordinates. No DLC or network output inside this estimator.
    p = (grid+np.asarray(center,dtype='float32')).reshape(-1,1,2)
    h,w = a.shape
    valid = (p[:,0,:]>=8).all(axis=1)&(p[:,0,:]<[w-8,h-8]).all(axis=1)
    p = p[valid]
    if len(p)<12:
        return None
    q,st,_ = cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    rev,rb,_ = cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    ok = st.ravel().astype(bool)&rb.ravel().astype(bool)&(np.linalg.norm((rev-p)[:,0],axis=1)<=.8)
    ok &= (q[:,0,:]>=5).all(axis=1)&(q[:,0,:]<[w-5,h-5]).all(axis=1)
    if ok.sum()<10:
        return None
    x = p[ok,0]-center
    y = q[ok,0]-center
    # Fit translation, rotation and uniform scale to a consensus of nearby features.
    mat,mask = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.25,maxIters=100,confidence=.995,refineIters=8)
    if mat is None:
        return None
    hit = mask.ravel().astype(bool)
    if hit.sum()<10 or hit.mean()<.55 or np.linalg.norm(x[hit].mean(axis=0))>10:
        return None
    transform = mat[:,:2]
    shift = mat[:,2]
    if not (.83<=np.linalg.norm(transform[:,0])<=1.17) or np.linalg.norm(shift)>40:
        return None
    # Verify the fitted warp over the central hardware, in both images.
    u = center[0]; v = center[1]
    if not (9<=u<w-9 and 9<=v<h-9):
        return None
    xx,yy = np.meshgrid(np.arange(-10,11,dtype='float32'),np.arange(-10,11,dtype='float32'))
    tx = np.asarray(u+shift[0]+transform[0,0]*xx+transform[0,1]*yy,dtype='float32')
    ty = np.asarray(v+shift[1]+transform[1,0]*xx+transform[1,1]*yy,dtype='float32')
    if tx.min()<0 or tx.max()>=w-1 or ty.min()<0 or ty.max()>=h-1:
        return None
    patch = cv2.getRectSubPix(a,(21,21),(float(u),float(v)))
    warped = cv2.remap(b,tx,ty,cv2.INTER_LINEAR)
    if min(patch.std(),warped.std())<2:
        return None
    corr = cv2.matchTemplate(warped,patch,cv2.TM_CCOEFF_NORMED).item()
    if corr<.80:
        return None
    return shift,corr,int(hit.sum())

offset = np.array([152.,244.])
def follow(raw,anchor):
    path = [np.array(anchor,dtype=float)-offset]
    quality = [(1.,0)]
    for a,b in zip(raw,raw[1:]):
        step = feature_step(a,b,path[-1])
        if step is None:
            break
        delta,corr,count = step
        path.append(path[-1]+delta)
        quality.append((corr,count))
    return np.array(path)+offset,np.array(quality)
