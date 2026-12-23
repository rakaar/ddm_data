# %% Separate detector for the two outer fittings, trained only on geometrically plausible high-score examples.
from locator_net import (np,pd,out,torch,sys,time,F,dest,split,device,images,normalize,Locator,nn,labels,
                         epochs,bs,offset,base,scale,grid,primary)
cols = ['dlc_hp-'+part+'_'+k for part in ['l','r'] for k in ['x','y','score']]
outer = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0']+cols)
p = primary.merge(outer,on=['trial','frame0'],validate='1:1')
left = p[cols[0]]+1j*p[cols[1]]
right = p[cols[3]]+1j*p[cols[4]]
uv = (p.x+1j*p.y-(left+right)/2)/(left-right)
p['u'],p['v'] = np.real(uv),np.imag(uv)
p['valid'] = ((p[cols[2]]>=.5)&(p[cols[5]]>=.5)&abs(left-right).between(96,130)&
              p.u.between(-.22,.10)&p.v.between(.23,.49))
p = p[p.trial.map(split.role).str.startswith('fit')]
p[p.valid].groupby('session')[['u','v']].median().to_csv(dest/'fitting_geometry.csv')
print('Median training geometry',p[p.valid][['u','v']].median().to_dict(),flush=True)
label_rows = []
for t,g in p.groupby('trial',sort=False):
    arr = g[[cols[0],cols[1],cols[3],cols[4],'valid']].to_numpy(dtype=float)
    labels[t] = arr
    idx = np.unique(np.linspace(0,len(arr)-1,7).round().astype(int))
    z = arr[idx]
    label_rows.append(z[z[:,4]==1,:4].reshape(-1,2,2))
    labels[t] = arr[:,[0,1,4]]
torch.manual_seed(93017)
start = time.monotonic()
data,check,_ = images(p.trial.unique(),True)
label = torch.tensor(np.concatenate(label_rows),device=device,dtype=torch.float32)
assert torch.equal(label[:,0],check)
model = Locator('A')
model.result[-1] = nn.Conv2d(32,2,1)
model = model.to(device,memory_format=torch.channels_last)
epochs = 17
opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,fused=True)
schedule = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,epochs=epochs,steps_per_epoch=len(data)//bs,pct_start=.1)
print('fittings',len(data),'examples',flush=True)
for epoch in range(epochs):
    model.train()
    losses = []
    order = torch.randperm(len(data),device=device)
    for ids in order[:len(order)//bs*bs].split(bs):
        x = normalize(data[ids])
        target = label[ids]-offset
        rand = torch.rand((bs,6),device=device)
        theta = (rand[:,0]-.5)*.24
        flip = rand[:,1]<.5
        target = torch.where(flip[:,None,None],target.flip(1),target)
        signs = torch.where(flip,-1.,1.)
        sc = 1+.12*(rand[:,2]-.5)
        c,sn = torch.cos(theta)*sc,torch.sin(theta)*sc
        mat = torch.stack([c*signs,-sn,sn*signs,c],1).view(-1,2,2)
        trans = (rand[:,3:5]-.5)*torch.tensor([58.,28.],device=device)
        new = torch.bmm(target-base,mat.transpose(1,2))+base+trans[:,None]
        inv = mat.transpose(1,2)/(sc[:,None,None]**2)
        proj = torch.cat([inv*scale[None,None,:]/scale[None,:,None],
                          -2*torch.bmm(inv,trans.unsqueeze(2))/scale[None,:,None]],2)
        x = F.grid_sample(x,F.affine_grid(proj,x.shape,align_corners=False),padding_mode='border',align_corners=False)
        x = x*(.8+.4*rand[:,5,None,None,None])+torch.randn_like(x)*.04
        y = (-((grid[None,None]-new[:,:,None])**2).sum(3)/72.).softmax(2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(x.contiguous(memory_format=torch.channels_last)).reshape(bs,2,-1)
        loss = -(y*logits.log_softmax(2)).sum(2).mean()
        loss.backward()
        opt.step()
        schedule.step()
        losses.append(loss.detach())
    print(epoch+1,round(torch.stack(losses).mean().item(),4),round(time.monotonic()-start,1),flush=True)
torch.save(model.state_dict(),dest/'fittings.pt')
model.eval()
test,_,keys = images(split.index[split.role.isin(['trial_control','session_control','target'])])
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
table.to_csv(dest/'fittings.csv.gz',index=False)
print('saved',len(table),flush=True)
