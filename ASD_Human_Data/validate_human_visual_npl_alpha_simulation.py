# %% Compare independent discretized Wiener first passages to conditional human NPL+alpha.
import os
os.environ.setdefault('JAX_PLATFORM_NAME','cpu')
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import human_visual_npl_alpha as visual

root=visual.OUTPUT/'synthetic_recovery'
root.mkdir(parents=True,exist_ok=True)
_,selected,_,_=visual.wide.load_data()
conditions,data=visual.prepare(selected[selected.Group.eq('Control')])
truth=dict(rate_lambda=2.4,rate_norm_l=.92,alpha=2.6,T_0=.06,theta_E=4.5,
           delay_mu=.31,delay_sigma=.072,w=.48,lapse_prob=.025,lapse_prob_right=.57)
(root/'truth.json').write_text(json.dumps(truth,indent=2))
times=np.linspace(0.,1.8,361)
pr=visual.wide.prediction_components(visual.expand(truth,data),times)
rng=np.random.default_rng(742)
summaries=[]; trials=[]
dt=.0002; n=3000
for i,row in conditions.iterrows():
    # Evaluate the two rates independently in linear units.
    left=(row.L-7.72)**truth['rate_lambda']; right=(row.R-7.72)**truth['rate_lambda']
    rr=right/(right**truth['rate_norm_l']+truth['alpha']*left**truth['rate_norm_l'])
    rl=left/(left**truth['rate_norm_l']+truth['alpha']*right**truth['rate_norm_l'])
    gamma=truth['theta_E']*(rr-rl)/(rr+rl)
    omega=(rr+rl)/(truth['T_0']*truth['theta_E']**2)
    kept_rt=[]; kept_y=[]
    while sum(map(len,kept_rt))<n:
        batch=max(n-sum(map(len,kept_rt))+300,500)
        delays=truncnorm.rvs(-truth['delay_mu']/truth['delay_sigma'],np.inf,loc=truth['delay_mu'],
                             scale=truth['delay_sigma'],size=batch,random_state=rng)
        x=np.full(batch,2*truth['w']-1.)
        active=np.arange(batch)
        for step in range(1,round(1.8/dt)+1):
            t=step*dt
            active=active[delays[active]+t<=1.8]
            if not active.size: break
            x[active]+=gamma*omega*dt+np.sqrt(omega*dt)*rng.normal(size=len(active))
            hit=np.abs(x[active])>=1.
            if hit.any():
                idx=active[hit];kept_rt.append(t+delays[idx]);kept_y.append(np.sign(x[idx]).astype(int))
                active=active[~hit]
    # Shuffle before selecting n because hits were appended in time order.
    all_rt=np.concatenate(kept_rt);all_y=np.concatenate(kept_y)
    idx=rng.choice(len(all_rt),n,replace=False);rt=all_rt[idx];y=all_y[idx]
    lapses=rng.random(n)<truth['lapse_prob']
    rt[lapses]=rng.uniform(0,1.8,lapses.sum())
    y[lapses]=np.where(rng.random(lapses.sum())<truth['lapse_prob_right'],1,-1)
    gap=np.max(abs(np.searchsorted(np.sort(rt),times,side='right')/n-pr['cdf'][:,i]))
    err=abs(np.mean(y==1)-pr['p_right'][i])
    # Two-sided DKW union bound over 20 conditions plus Euler first-passage overshoot scale.
    tol=np.sqrt(np.log(2*20/.01)/(2*n))+np.sqrt(omega*dt)
    summaries.append(dict(condition=i,n=n,dt=dt,cdf_gap=gap,p_right_error=err,tolerance=tol))
    assert max(gap,err)<tol,(i,gap,err,tol)
    trials.append(pd.DataFrame(dict(Group='Control',ASL_cd=row.ASL_cd,signed_delta=row.signed_delta,
        Stim_left_cdm2=row.L,Stim_right_cdm2=row.R,Stim_left_dB=10*np.log10(row.L-7.72),
        Stim_right_dB=10*np.log10(row.R-7.72),RT_s=rt[:300],Choice=y[:300],ChoseRight=(y[:300]==1).astype(int))))
pd.DataFrame(summaries).to_csv(root/'simulation_validation.csv',index=False)
pd.concat(trials,ignore_index=True).to_csv(root/'simulated_trials.csv',index=False,float_format='%.17g')
print('Simulation passed:',pd.DataFrame(summaries)[['cdf_gap','p_right_error']].max().to_dict(),flush=True)
