# %% Controlled translations of hard frames. Test image measurement, without assuming correct landmark identity.
from locator_net import dest,cv2,device,torch,Locator,predict,pd,np
from patch_link import link
from features import offset
from concurrent.futures import ThreadPoolExecutor

s = pd.read_csv(dest/'trial_index.csv').set_index('trial')
f = pd.read_csv(dest/'inference.csv.gz')
rng = np.random.default_rng(20261222)
# Each target contributes its single largest disagreement between the two trained center models.
f = f[f.trial.isin(s.index[s.role.eq('target')])]
q = f.loc[f.groupby('trial').ab.idxmax()].sort_values('trial').reset_index(drop=True)
angles = rng.uniform(-np.pi,np.pi,len(q))
magnitude = np.tile([0.,.5,1.,2.,4.,8.,12.,16.],len(q)//8)
rng.shuffle(magnitude)
shifts = np.column_stack([np.cos(angles),np.sin(angles)])*magnitude[:,None]
gain = rng.uniform(.86,1.14,len(q))
imgs = []
for k,r in enumerate(q.itertuples()):
    image = np.load(dest/'clips'/f'{r.trial}.npy',mmap_mode='r')[int(r.frame0-s.at[r.trial,'reference_frame0'])].copy()
    mat = np.eye(2,3,dtype='float32')
    mat[:,2] = shifts[k]
    new = cv2.warpAffine(image,mat,(448,256),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    imgs.append((image,np.clip(new*gain[k]+2,0,255).round().astype('uint8')))
data = torch.from_numpy(np.stack([cv2.resize(b,(224,128),interpolation=cv2.INTER_AREA) for a,b in imgs])).to(device)
pred = []
for which in ['A','B']:
    net = Locator(which).to(device)
    net.load_state_dict(torch.load(dest/f'locator_{which}.pt',map_location=device,weights_only=True))
    net.eval()
    pred.append(predict(data,net)[:,:2])
orig = q[['A_x','A_y']].to_numpy()
def check(k):
    ret,kind = link(*imgs[k],orig[k]-offset,pred[1][k]-offset)
    e = np.nan if ret is None else np.linalg.norm(ret[0]-shifts[k])
    return kind,e
with ThreadPoolExecutor(5) as pool:
    results = list(pool.map(check,range(len(q))))
o = q[['trial','frame0']].copy()
o['tier'] = o.trial.map(s.tier)
o['amplitude'] = magnitude
o[['shift_x','shift_y']] = shifts
o['gain'] = gain
o['pair_status'],o['link_error'] = zip(*results)
o['model_error'] = np.linalg.norm((pred[0]+pred[1])/2-q[['mean_x','mean_y']].to_numpy()-shifts,axis=1)
o.to_csv(dest/'translation_test.csv',index=False)
print(o.groupby('tier').link_error.agg(['size','count','median','max']))
print(o[['link_error','model_error']].quantile([.50,.95,.99,1.]))
print(o.groupby('amplitude').link_error.agg(['size','count','median','max']).round(3))
