# %% Apply the frozen side locator to all remaining trials. No new fitting.
from locator_net import np,pd,out,torch,device,normalize,Locator,nn,bs,offset,grid,cv2,split
import time
base=out/'recovery'/'extension'
dest=base/'final_pass'
model=Locator('A')
model.result[-1]=nn.Conv2d(32,2,1)
model.load_state_dict(torch.load(base/'fittings.pt',weights_only=True,map_location='cpu'))
model.to(device,memory_format=torch.channels_last)
model.eval()
tables=[pd.read_csv(base/'fittings.csv.gz')]
order=split.index[split.role.isin(['fit_A','fit_B','first_pass'])]
then=time.monotonic()
for chunk in np.array_split(order,16):
    imgs=[]
    keys=[]
    for t in chunk:
        x=np.load(dest/'full'/f'{t}.npy')
        imgs.append(cv2.resize(x.reshape(-1,448),(224,128*len(x)),interpolation=cv2.INTER_AREA).reshape(-1,128,224))
        keys.extend((t,k) for k in range(split.at[t,'reference_frame0'],split.at[t,'exit_last_frame0']+1))
    test=torch.from_numpy(np.concatenate(imgs)).to(device)
    assert len(test)==len(keys)
    result = []
    with torch.inference_mode():
        for batch in test.split(bs):
            x = normalize(batch)
            obs = []
            for flip in [False,True]:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits = model(x.flip(-1) if flip else x).reshape(len(x),2,-1)
                if flip:
                    logits = logits.flip(1)
                peak = grid[logits.argmax(dim=2)]
                dist = ((grid[None,None]-peak[:,:,None])**2).sum(3)
                point = logits.masked_fill(dist>24**2,-10000).softmax(2)@grid
                if flip:
                    point[:,:,0] = 447-point[:,:,0]
                mass = (logits.softmax(2)*(dist<=20**2)).sum(2)
                obs.append(torch.cat([point+offset,mass[:,:,None]],2))
            a,b = obs
            result.append(torch.cat([(a[:,:,:2]+b[:,:,:2])/2,(a[:,:,:2]-b[:,:,:2]).norm(dim=2,keepdim=True),
                                     torch.minimum(a[:,:,2:],b[:,:,2:])],dim=2).flatten(1))
    table = pd.DataFrame(keys,columns=['trial','frame0'])
    table[[part+'_'+k for part in ['left','right'] for k in ['x','y','flip','mass']]] = torch.cat(result).cpu().numpy()
    tables.append(table)
    print(len(tables),round(time.monotonic()-then,1),flush=True)
table=pd.concat(tables,ignore_index=True)
assert len(table)==(split.exit_last_frame0-split.reference_frame0+1).sum() and table.trial.nunique()==8424
table.to_csv(dest/'outer_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
