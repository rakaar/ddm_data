# %% Fit on separate trials with the two fixed architectures.
from locator_net import (np,pd,out,torch,sys,time,F,dest,split,device,images,predict,Locator,
                         epochs,bs,offset,base,scale,grid)

# %% Train to a fixed epoch count. No selection using the target or comparison trials.
start = time.monotonic()
test_ids = split.index[split.role.isin(['trial_control','session_control','target'])]
test,_,keys = images(test_ids)
for which in sys.argv[1:] or ['A','B']:
    assert which in ['A','B']
    torch.manual_seed(93014 if which=='A' else 93015)
    data,label,_ = images(split.index[split.role=='fit_'+which],True)
    model = Locator(which).to(device,memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,epochs=epochs,steps_per_epoch=len(data)//bs,pct_start=.1)
    print(which,'train',len(data),'predict',len(test),flush=True)
    for epoch in range(epochs):
        model.train()
        losses = []
        order = torch.randperm(len(data),device=device)
        for ids in order[:len(order)//bs*bs].split(bs):
            x = normalize(data[ids])
            target = label[ids]-offset
            rand = torch.rand((bs,6),device=device)
            theta = (rand[:,0]-.5)*.24
            signs = torch.where(rand[:,1]<.5,-1.,1.)
            sc = 1+.16*(rand[:,2]-.5)
            c,sn = torch.cos(theta)*sc,torch.sin(theta)*sc
            mat = torch.stack([c*signs,-sn,sn*signs,c],1).view(-1,2,2)
            trans = (rand[:,3:5]-.5)*torch.tensor([70.,32.],device=device)
            new = torch.bmm(mat,(target-base).unsqueeze(2)).squeeze(2)+base+trans
            trans += new.clamp(min=6).minimum(scale-7)-new
            new = new.clamp(min=6).minimum(scale-7)
            inv = mat.transpose(1,2)/(sc[:,None,None]**2)
            proj = torch.cat([inv*scale[None,None,:]/scale[None,:,None],
                              -2*torch.bmm(inv,trans.unsqueeze(2))/scale[None,:,None]],2)
            coords = F.affine_grid(proj,x.shape,align_corners=False)
            x = F.grid_sample(x,coords,padding_mode='border',align_corners=False)
            x = x*(.8+.4*rand[:,5,None,None,None])+torch.randn_like(x)*.04
            y = (-((grid[None]-new[:,None])**2).sum(2)/(2*(6. if which=='A' else 7.)**2)).softmax(1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = -(y*logits.log_softmax(1)).sum(1).mean()
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        print(which,epoch+1,round(torch.stack(losses).mean().item(),4),round(time.monotonic()-start,1),flush=True)
    torch.save(model.state_dict(),dest/f'locator_{which}.pt')
    model.eval()
    pred = predict(test,model)
    table = pd.DataFrame(keys,columns=['trial','frame0'])
    table[[which+'_'+k for k in ('x','y','flip','mass')]] = pred
    table.to_csv(dest/f'locator_{which}.csv.gz',index=False)
    print(which,'saved',len(table),round(time.monotonic()-start,1),flush=True)
