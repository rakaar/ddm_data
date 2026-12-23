# %% Out-of-domain human labels are for a transfer check only. They are never used as training targets.
from locator_net import dest,out,cv2,torch,device,np,pd,Locator,predict,split
human = pd.read_csv(out.parent/'MV93_sol_eval/human_controls.csv').set_index('uid')
raw = []
keys = []
for uid in human.index:
    im = cv2.imread(str(out.parent/'MV93_context/frames'/f'{uid}_center.png'),cv2.IMREAD_GRAYSCALE)
    assert im.shape==(500,700)
    raw.append(cv2.resize(im[244:,152:600],(224,128),interpolation=cv2.INTER_AREA))
    keys.append((uid,0))
for t in split.index[split.role.isin(['trial_control','session_control','target'])]:
    a = np.load(dest/'pre'/f'{t}.npy')
    small = cv2.resize(a.reshape(-1,448),(224,128*len(a)),interpolation=cv2.INTER_AREA).reshape(-1,128,224)
    raw.extend(small)
    keys.extend((t,k-len(a)) for k in range(len(a)))
data = torch.from_numpy(np.stack(raw)).to(device)
pred = pd.DataFrame(keys,columns=['trial','relative_frame'])
for which in ['A','B']:
    net = Locator(which).to(device)
    net.load_state_dict(torch.load(dest/f'locator_{which}.pt',map_location=device,weights_only=True))
    net.eval()
    pred[[which+'_'+k for k in ('x','y','flip','mass')]] = predict(data,net)
pred['ab'] = np.hypot(pred.A_x-pred.B_x,pred.A_y-pred.B_y)
for k in ['x','y']:
    pred[k] = (pred['A_'+k]+pred['B_'+k])/2
pred['stable'] = (pred.ab<=10)&(pred.A_flip<=10)&(pred.B_flip<=10)&(pred.A_mass>=.70)&(pred.B_mass>=.70)
pred.iloc[len(human):].to_csv(dest/'pre_inference.csv.gz',index=False)
h = human.join(pred.iloc[:len(human)].set_index('trial'))
h['error'] = np.hypot(h.x-h['hp-c_x'],h.y-h['hp-c_y'])
h.to_csv(dest/'external_controls.csv')
print(h[['animal','stable','ab','error']].round(1).to_string())
print('within 20',sum(h.error<=20),'of',len(h),'median',h.error.median(),'stable',h.stable.sum(),'stable within20',sum(h.stable&(h.error<=20)))
