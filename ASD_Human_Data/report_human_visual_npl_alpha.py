# %% Common-trial comparison and grid-free publication figures.
import os
os.environ.setdefault('JAX_PLATFORM_NAME','cpu')
os.environ.setdefault('MPLBACKEND','Agg')
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import trapezoid
import jax
import jax.numpy as jnp
import human_visual_npl_alpha as visual
from gaussian_delay_likelihood_wide import gaussian_delay_trial_logpdf

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--fit-dir',type=Path,default=visual.OUTPUT)
args=parser.parse_args()
root=args.fit_dir
base=visual.BASELINE
colors={'Control':'#4D4D4D','ASD':'#C24A7A'}
t=np.linspace(0,1.8,3601);d_abs=[.1,.3,.65,1.3,2.]
edges=np.linspace(0,1.8,91)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
                     'font.size':10,'pdf.fonttype':42,'savefig.facecolor':'white'})
_,selected,_,_=visual.wide.load_data()
measures=[]; psych=[]; chrono=[]; hist=[]; curves=[]; weights=[]; cond_metrics=[]; parameters=[]; derived=[]; alpha_diag=[]
condition_curves=[]

@jax.jit
def scores(params,data):
    grid=jnp.linspace(0,1.8,3601)
    p,q=params['lapse_prob'],params['lapse_prob_right']
    floor=p*jnp.minimum(q,1-q)/1.8
    joint=[]
    for choices in (data['choice'],-data['choice']):
        logr,_=gaussian_delay_trial_logpdf(params,dict(data,choice=choices),grid,8,24,lapse_floor=floor)
        joint.append(jnp.logaddexp(jnp.log1p(-p)+logr,jnp.log(p*jnp.where(choices==1,q,1-q)/1.8)))
    return joint[0],jnp.logaddexp(*joint)

for group in colors:
    folder=root/group.lower()
    priors=json.loads((folder/'run_config.json').read_text())['priors']
    sub=selected.loc[selected.Group.eq(group)].copy()
    cs,data=visual.prepare(sub)
    sub=sub.merge(cs[['ASL_cd','signed_delta','condition_index']],on=['ASL_cd','signed_delta'],validate='many_to_one',sort=False)
    assert np.array_equal(sub.source_row,pd.read_csv(folder/'selected_trials.csv').source_row)
    summary=pd.read_csv(folder/'posterior_summary.csv',float_precision='round_trip').set_index('parameter')
    old=pd.read_csv(base/group.lower()/'posterior_summary.csv',float_precision='round_trip').set_index('parameter')['mean']
    means=summary['mean'].to_dict()
    old_g=old.iloc[:10].to_numpy()
    old_params=dict(gamma=np.tile(old_g,2),omega=np.full(20,old['omega']),**{n:old[n] for n in visual.NUISANCE})
    for n in ['delay_mu','delay_sigma']:old_params[n]=np.full(20,old[n])
    with np.load(folder/'posterior_samples.npz') as post:
        for n,s in summary.iterrows():
            lo,hi=priors[n]['hard'];a,b=priors[n]['plausible']
            prior=trapezoid((a-lo)/(hi-lo),(b-lo)/(hi-lo),loc=lo,scale=hi-lo)
            row=dict(Group=group,parameter=n,**s.to_dict(),lower=lo,upper=hi,flat_lower=a,flat_upper=b,
                fraction_below_flat=np.mean(post[n]<a),fraction_above_flat=np.mean(post[n]>b),
                prior_sd=prior.std(),sd_ratio=s['sd']/prior.std(),prior95_width=np.diff(prior.ppf([.025,.975])).item(),
                lower_distance_fraction=(s.q005-lo)/(hi-lo),upper_distance_fraction=(hi-s.q995)/(hi-lo))
            parameters.append(row)
            if n=='alpha':
                corr=pd.read_csv(folder/'correlation.csv',index_col=0)
                alpha_diag.append(dict(**row,posterior_fraction_above_one=np.mean(post[n]>1),
                                      **{'correlation_'+k:corr.loc[n,k] for k in visual.SENSORY_START if k!=n}))
    new=visual.expand(means,data)
    with np.load(folder/'derived_posterior_draws.npz') as draw:
        for i,c in cs.iterrows():
            r=dict(Group=group,**c.to_dict())
            for k in ['gamma','omega']:
                a=draw[k][:,i];r[k+'_at_mean_params']=float(new[k][i]);r[k+'_mean']=a.mean()
                r[k+'_q025'],r[k+'_q975']=np.quantile(a,[.025,.975])
            derived.append(r)
    for label,evidence in [('NPL+alpha',new),('Gamma-Omega',old_params)]:
        pred=visual.wide.prediction_components(evidence,t)
        assert np.max(abs(np.trapz(pred['density'],t,axis=0)-1))<1e-4
        joint,marginal=map(np.asarray,scores(evidence,data))
        if label=='NPL+alpha':
            for i,c in cs.iterrows():
                condition_curves.append(pd.DataFrame(dict(Group=group,condition_index=i,ASL_cd=c.ASL_cd,signed_delta=c.signed_delta,
                    time_s=t,density=pred['density'][:,i],cdf=pred['cdf'][:,i],p_right=pred['p_right'][i])))
        for level in ['pooled',20,40]:
            terms=cs if level=='pooled' else cs[cs.ASL_cd.eq(level)]
            incl=np.ones(len(sub),bool) if level=='pooled' else sub.ASL_cd.eq(level).to_numpy()
            s=sub.loc[incl]
            cdf_gaps=[]; p_errors=[];mean_errors=[]
            for d,comp in terms.groupby('signed_delta',sort=True):
                obs=s[s.signed_delta.eq(d)]
                ids=comp.condition_index.to_numpy();ws=comp.n.to_numpy()/len(obs)
                assert np.isclose(ws.sum(),1.)
                model_p=float(pred['p_right'][ids]@ws);emp=obs.ChoseRight.mean()
                f=np.interp(np.sort(obs.RT_s),t,pred['cdf'][:,ids]@ws);ecdf=np.arange(1,len(obs)+1)/len(obs)
                gap=float(max(abs(f-ecdf).max(),abs(f-ecdf+1/len(obs)).max()))
                cdf_gaps.append(gap);p_errors.append(model_p-emp)
                cond_metrics.append(dict(Group=group,model=label,ASL=level,signed_delta=d,n=len(obs),empirical_p=emp,
                    model_p=model_p,cdf_gap=gap))
                if level=='pooled' and label=='NPL+alpha':
                    psych.append(dict(Group=group,signed_delta=d,n=len(obs),data=emp,model=model_p,
                                      sem=obs.groupby('Participant').ChoseRight.mean().sem()))
                    weights.extend(dict(Group=group,panel='psychometric',difference=d,condition=int(i),weight=w) for i,w in zip(ids,ws))
            for d,comp in terms.groupby(terms.signed_delta.abs(),sort=True):
                obs=s[s.signed_delta.abs().eq(d)]
                ids=comp.condition_index.to_numpy(); ws=comp.n.to_numpy()/len(obs)
                assert np.isclose(ws.sum(),1.)
                den=pred['density'][:,ids]@ws; cdf=pred['cdf'][:,ids]@ws
                model_mean=np.trapz(t*den,t); obs_mean=obs.RT_s.mean()
                np.testing.assert_allclose(model_mean,np.trapz(1-cdf,t),atol=1e-4)
                mean_errors.append(model_mean-obs_mean)
                if level=='pooled' and label=='NPL+alpha':
                    chrono.append(dict(Group=group,abs_delta=d,n=len(obs),data=obs_mean,model=model_mean,
                                      sem=obs.groupby('Participant').RT_s.mean().sem()))
                    weights.extend(dict(Group=group,panel='rtd_and_mean',difference=d,condition=int(i),weight=w) for i,w in zip(ids,ws))
                    curves.append(pd.DataFrame(dict(Group=group,abs_delta=d,time_s=t,density=den,cdf=cdf)))
                    count,_=np.histogram(obs.RT_s,bins=edges)
                    assert count.sum()==len(obs)
                    hist.append(pd.DataFrame(dict(Group=group,abs_delta=d,low=edges[:-1],high=edges[1:],count=count,
                        density=count/(len(obs)*np.diff(edges)))))
            measures.append(dict(Group=group,model=label,ASL=level,n=len(s),joint_log_likelihood=joint[incl].sum(),
                marginal_rt_log_likelihood=marginal[incl].sum(),psychometric_rmse=np.sqrt(np.mean(np.square(p_errors))),
                mean_signed_cdf_gap=np.mean(cdf_gaps),max_signed_cdf_gap=max(cdf_gaps),
                chronometric_rmse_ms=1000*np.sqrt(np.mean(np.square(mean_errors)))))
quality=pd.DataFrame(measures)
for group in colors:
    old=quality.query("Group==@group and model=='Gamma-Omega' and ASL=='pooled'").iloc[0]
    expected=pd.read_csv(base/'fit_quality.csv').set_index('Group').loc[group]
    for k in ['joint_log_likelihood','marginal_rt_log_likelihood','psychometric_rmse']:
        np.testing.assert_allclose(old[k],expected[k],atol=1e-7)
    np.testing.assert_allclose(old['mean_signed_cdf_gap'],expected['mean_condition_cdf_gap'],atol=1e-6)
    for label in ['NPL+alpha','Gamma-Omega']:
        ss=quality[(quality.Group==group)&(quality.model==label)]
        np.testing.assert_allclose(ss[ss.ASL!='pooled'][['joint_log_likelihood','marginal_rt_log_likelihood']].sum(),
            ss[ss.ASL=='pooled'][['joint_log_likelihood','marginal_rt_log_likelihood']].iloc[0],atol=1e-8)
tables={'fit_quality':quality,'condition_metrics':pd.DataFrame(cond_metrics),'derived_parameters':pd.DataFrame(derived),
        'parameter_summary':pd.DataFrame(parameters),'alpha_diagnostics':pd.DataFrame(alpha_diag),'mixture_weights':pd.DataFrame(weights),
        'psychometric':pd.DataFrame(psych),'chronometric':pd.DataFrame(chrono),'histograms':pd.concat(hist),
        'pooled_curves':pd.concat(curves),'condition_curves':pd.concat(condition_curves)}
for name,table in tables.items():table.to_csv(root/(name+'.csv'),index=False,float_format='%.17g')

# %% Comparison at arithmetic means of the ten physical parameters.
fig,axes=plt.subplots(1,7,figsize=(20,3.9),gridspec_kw={'width_ratios':[1,1,1,1,1,1.4,1.4]})
fig.subplots_adjust(left=.04,right=.995,bottom=.21,top=.72,wspace=.44)
for j,d in enumerate(d_abs):
    ax=axes[j]
    for group,color in colors.items():
        h=tables['histograms'].query('Group==@group and abs_delta==@d')
        c=tables['pooled_curves'].query('Group==@group and abs_delta==@d')
        ax.stairs(h.density,edges,color=color,alpha=.52,linewidth=1.)
        ax.plot(c.time_s,c.density,color=color,lw=2.)
    ax.set(xlim=(0,1.8),xticks=[0,.6,1.2,1.8],xlabel='RT (s)',title=f'|ΔdB| = {d:g}')
    if j==0:ax.set_ylabel('Density (s⁻¹)')
    else:ax.tick_params(labelleft=False)
ymax=max(a.get_ylim()[1] for a in axes[:5])
for a in axes[:5]:a.set_ylim(0,ymax)
for ax,key,x,title,ylabel in [(axes[5],'psychometric','signed_delta','Psychometric','P(right)'),
                              (axes[6],'chronometric','abs_delta','Chronometric','Mean RT (s)')]:
    for group,col in colors.items():
        a=tables[key].loc[lambda z:z.Group.eq(group)].sort_values(x)
        ax.errorbar(a[x],a.data,yerr=a['sem'],fmt='o',ms=3.5,capsize=2,color=col)
        ax.plot(a[x],a.model,lw=2,color=col)
    ax.set(title=title,xlabel=('Signed ΔdB' if key=='psychometric' else '|ΔdB|'),ylabel=ylabel)
axes[5].set(ylim=(-.04,1.04),xticks=[-2,-1,0,1,2]);axes[6].set_xticks([.1,.65,1.3,2.])
fig.suptitle('Human simultaneous RT · visual NPL + alpha · both brightness levels pooled for display',y=.98,fontsize=17)
fig.legend(handles=[Line2D([],[],color=c,lw=2,label=g) for g,c in colors.items()]+[
    Line2D([],[],color='.55',drawstyle='steps-mid',label='Data · 20 ms bins'),
    Line2D([],[],color='.4',marker='o',ls='',label='Data · pooled trials ± participant SEM'),
    Line2D([],[],color='.25',lw=2,label='Model · posterior means')],loc='upper center',bbox_to_anchor=(.5,.90),ncol=5,frameon=False)
fig.text(.5,.045,'Control 6,574 trials (11 participants)   ·   ASD 4,770 trials (8 participants)   ·   RT window 0–1.8 s   ·   Predictions weighted by retained trials',ha='center')
for ext in ['pdf','png']:fig.savefig(root/f'visual_npl_alpha_data_model.{ext}',dpi=180)
plt.close(fig)

# %% All ten panels use the same physical square plotting area.
labels={'rate_lambda':'Sensory exponent λ','rate_norm_l':'Normalization exponent ℓ','alpha':'Cross-square weight α',
        'T_0':'Time constant T₀ (ms)','theta_E':'Bound θ','delay_mu':'Gaussian delay μ (ms)',
        'delay_sigma':'Gaussian delay σ (ms)','w':'Starting bias w','lapse_prob':'Lapse probability p','lapse_prob_right':'Lapse-right probability q'}
fig,axes=plt.subplots(2,5,figsize=(16,7.5))
fig.subplots_adjust(left=.05,right=.99,bottom=.09,top=.85,wspace=.42,hspace=.52)
for ax,(name,label) in zip(axes.flat,labels.items()):
    k=1000 if name in ['T_0','delay_mu','delay_sigma'] else 1
    for i,(group,col) in enumerate(colors.items()):
        a=tables['parameter_summary'].query('Group==@group and parameter==@name').iloc[0]
        ax.errorbar(i,k*a['mean'],yerr=k*np.array([[a['mean']-a.q025],[a.q975-a['mean']]]),color=col,fmt='o',capsize=4)
    if name=='alpha':ax.axhline(1,color='.47',ls='--',lw=1)
    ax.set(title=label,xticks=[0,1],xticklabels=list(colors),xlim=(-.5,1.5));ax.set_box_aspect(1)
    ax.ticklabel_format(axis='y',useOffset=False)
fig.suptitle('Visual NPL + alpha · parameter comparisons',y=.975,fontsize=18)
fig.text(.5,.907,'Means and 95% pooled-trial variational intervals   ·   Dashed line marks equal normalization weights (α = 1)',ha='center')
for ext in ['pdf','png']:fig.savefig(root/f'visual_npl_alpha_parameters.{ext}',dpi=180)
plt.close(fig)
print(quality.to_string(index=False),flush=True)
