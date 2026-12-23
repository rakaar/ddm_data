# %% Fit two compact spatial heatmap detectors on separate trials. No behavioral covariates or target DLC outputs.
from video import cv2, np, pd, out
from pathlib import Path
import torch, time, sys, os
from torch import nn
from torch.nn import functional as F
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
primary = pd.read_csv(out/'all/retained_paths.csv.gz')
labels = {t:g[['x','y','dlc_hp-c_score']].to_numpy() for t,g in primary.groupby('trial',sort=False)}
device = 'cuda'
epochs = 20
bs = 128
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
# Centers of the output cells in native camera coordinates.
yy,xx = torch.meshgrid(torch.arange(32,device=device),torch.arange(56,device=device),indexing='ij')
grid = torch.stack([xx,yy],-1).float().reshape(-1,2)*8+3.5
offset = torch.tensor([152.,244.],device=device)
scale = torch.tensor([448.,256.],device=device)
base = (scale-1)/2

def block(a,b,k=3,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,dilation*(k//2),dilation=dilation,bias=False),
                         nn.BatchNorm2d(b),nn.SiLU())
class Locator(nn.Module):
    def __init__(self,which):
        super().__init__()
        self.stem = nn.Sequential(block(1,16,5 if which=='A' else 7,2),block(16,24),block(24,32,3,2),block(32,32))
        if which=='A':
            self.context = nn.Sequential(block(32,48,3,2),block(48,64),block(64,64),block(64,64),block(64,48))
        else:
            self.context = nn.Sequential(block(32,48),block(48,48,dilation=2),block(48,48,dilation=3),block(48,48,dilation=2))
        self.result = nn.Sequential(block(80,48),block(48,32),nn.Conv2d(32,1,1))
    def forward(self,x):
        a = self.stem(x)
        b = self.context(a)
        if b.shape[-1]!=a.shape[-1]:
            b = F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
        return self.result(torch.cat([a,b],1)).flatten(1).float()
def images(ids,fit=False):
    data = []
    lab = []
    keys = []
    for t in ids:
        path = dest/'clips'/f'{t}.npy'
        a = np.load(path)
        if fit:
            positions = labels[t]
            idx = np.unique(np.linspace(0,len(positions)-1,7).round().astype(int))
            assert len(a)==len(idx)
            good = positions[idx,2]>=.50
            lab.extend(positions[idx[good],:2])
            a = a[good]
        else:
            assert len(a)==split.at[t,'exit_last_frame0']-split.at[t,'reference_frame0']+1
            keys.extend((t,split.at[t,'reference_frame0']+j) for j in range(len(a)))
        if len(a):
            small = cv2.resize(a.reshape(-1,448),(224,128*len(a)),interpolation=cv2.INTER_AREA).reshape(-1,128,224)
            data.append(small)
    x = torch.from_numpy(np.concatenate(data)).to(device)
    return x,torch.tensor(np.asarray(lab),device=device,dtype=torch.float32),keys
def normalize(x):
    x = x.float()[:,None]
    return ((x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp(min=3)).clamp(-3,4)
def predict(data,model):
    pred = []
    with torch.inference_mode():
        for batch in data.split(bs):
            x = normalize(batch)
            readings = []
            for flip in [False,True]:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits = model(x.flip(-1) if flip else x)
                peak = grid[logits.argmax(dim=1)]
                dist = ((grid[None]-peak[:,None])**2).sum(2)
                weights = logits.masked_fill(dist>24**2,-10000).softmax(1)
                point = weights@grid
                if flip:
                    point[:,0] = 447-point[:,0]
                mass = (logits.softmax(1)*(dist<=20**2)).sum(1)
                readings.append(torch.cat([point+offset,mass[:,None]],1))
            a,b = readings
            pred.append(torch.cat([(a[:,:2]+b[:,:2])/2,(a[:,:2]-b[:,:2]).norm(dim=1,keepdim=True),
                                   torch.minimum(a[:,2:],b[:,2:])],dim=1))
    return torch.cat(pred).cpu().numpy()
