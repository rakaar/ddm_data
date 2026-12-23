# %% Rotation- and scale-aware position inferred from the two outer attachments.
from video import np,pd,out
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
geom = pd.read_csv(dest/'fitting_geometry.csv').set_index('session')
f = pd.read_csv(dest/'fittings.csv.gz')
f['session'] = f.trial.map(split.session)
f['role'] = f.trial.map(split.role)
l = f.left_x+1j*f.left_y
r = f.right_x+1j*f.right_y
f['width'] = abs(l-r)
uv = f.session.map(geom.u).fillna(-.06486188)+1j*f.session.map(geom.v).fillna(.36257313)
center = (l+r)/2+uv*(l-r)
f['cx'],f['cy'] = center.values.real,center.values.imag
f['clear'] = (f.left_mass>=.70)&(f.right_mass>=.70)&(f.left_flip<=10)&(f.right_flip<=10)&f.width.between(96,130)
f.to_csv(dest/'geometry.csv.gz',index=False)
print(f.groupby('role')[['width','left_flip','right_flip','left_mass','right_mass']].quantile([.01,.5,.99]).round(2).to_string())
p = f.merge(pd.read_csv(out/'all/retained_paths.csv.gz'),on=['trial','frame0'])
p['delta'] = np.hypot(p.x-p.cx,p.y-p.cy)
print(p.groupby('role').delta.quantile([.5,.9,.95,.99]).round(2))
