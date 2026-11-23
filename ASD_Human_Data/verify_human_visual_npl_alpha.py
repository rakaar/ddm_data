# %% Independent stimulus identities, physical parameter mapping and simulation recovery.
import argparse
from pathlib import Path
import os
os.environ.setdefault('JAX_PLATFORM_NAME','cpu')
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
import human_visual_npl_alpha as visual
from numpyro_npl_alpha_svi_utils import gamma_omega_alpha_jax

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage',choices=['mapping','recovery','human','final'],required=True)
parser.add_argument('--fit-dir',type=Path,default=visual.OUTPUT)
args=parser.parse_args()
root=args.fit_dir
_,selected,excluded,_=visual.wide.load_data()
groups=['Control','ASD']
ct,data=visual.prepare(selected[selected.Group.eq('Control')])
B=(10*np.log10(data['x_left'])+10*np.log10(data['x_right']))/2
D=ct.signed_delta.to_numpy()
errors=[]
for lam,ell,alpha in [(2.,.8,.5),(1.8,.9,1.),(2.4,.92,2.6)]:
    p=dict(visual.initial_parameters('Control'),rate_lambda=lam,rate_norm_l=ell,alpha=alpha,T_0=.1,theta_E=5.)
    out=visual.expand(p,data)
    # The rat utility uses 17.37 rounded. Convert the exact visual log-ratio to its argument.
    g,o=gamma_omega_alpha_jax(2*B,17.37*np.log(10)*D/20,lam,.1,5.,ell,alpha)
    for observed,expected in [(out['gamma'],g),(out['omega'],o)]:
        errors.append(float(np.max(abs(observed-expected))))
    swapped=visual.expand(p,dict(data,x_right=data['x_left'],x_left=data['x_right']))
    np.testing.assert_allclose(out['gamma'],-swapped['gamma'],atol=1e-12)
    np.testing.assert_allclose(out['omega'],swapped['omega'],atol=1e-12)
    scaled=visual.expand(p,dict(data,x_right=2*data['x_right'],x_left=2*data['x_left']))
    np.testing.assert_allclose(out['gamma'],scaled['gamma'],atol=1e-12)
    np.testing.assert_allclose(out['omega']*2**(lam*(1-ell)),scaled['omega'],atol=1e-12)
    if alpha==1:
        lr=np.log(np.asarray(data['x_right'])/data['x_left'])/2
        gm=np.sqrt(np.asarray(data['x_right']*data['x_left']))
        np.testing.assert_allclose(out['gamma'],5*np.tanh(lam*lr),atol=1e-12)
        np.testing.assert_allclose(out['omega'],gm**(lam*(1-ell))*np.cosh(lam*lr)/np.cosh(lam*ell*lr)/2.5,atol=1e-12)
    if alpha==.5:
        index=ct.index[(ct.ASL_cd==40)&(ct.signed_delta==.65)][0]
        np.testing.assert_allclose([out['gamma'][index],out['omega'][index]],[.5474232599361035,2.140070055433747],atol=1e-12)
        other=visual.expand(dict(p,alpha=2.),data)
        assert np.max(abs(out['gamma']-other['gamma']))>.1 and np.max(abs(out['omega']-other['omega']))>.1
assert max(errors)<1e-12
for group,count in zip(groups,[6574,4770]):
    old=pd.read_csv(visual.BASELINE/group.lower()/'selected_trials.csv')
    sub=selected[selected.Group.eq(group)]
    assert len(sub)==count and np.array_equal(old.source_row,sub.source_row)
mapping=dict(retained=len(selected),excluded=len(excluded),sub_200ms=int(selected.RT_s.lt(.2).sum()),condition_count=len(ct),
             rate_mapping_test_sets=3,max_error_vs_rat_equations=max(errors),worked_example=True,side_swap=True,
             equal_weight_NPL=True,common_luminance_scaling=True,alpha_changes_predictions=True)
(root/'mapping_validation.json').write_text(json.dumps(mapping,indent=2))
print('Mapping and trial identities passed',flush=True)

if args.stage in ('recovery','final'):
    sroot=root/'synthetic_recovery'
    truth=json.loads((sroot/'truth.json').read_text())
    # Noise-free sensitivity of this 20-pair stimulus design. Match reference
    # evidence curves only for this diagnostic; all participant fits use RT and choice.
    fit_names=['rate_lambda','rate_norm_l','T_0','theta_E']
    def physical_rates(values,alpha):
        lam,ell,t0,theta=values
        sl=(ct.L.to_numpy()-visual.OFFSET)**lam
        sr=(ct.R.to_numpy()-visual.OFFSET)**lam
        rr=sr/(sr**ell+alpha*sl**ell)
        rl=sl/(sl**ell+alpha*sr**ell)
        return theta*(rr-rl)/(rr+rl),(rr+rl)/(t0*theta**2)
    true_vec=[truth[k] for k in fit_names]
    target_g,target_o=physical_rates(true_vec,truth['alpha'])
    fixed=[]
    for a in [.5,1.,1.5,2.,2.6,3.,3.5]:
        def discrepancy(values):
            g,o=physical_rates(values,a)
            return np.r_[g-target_g,np.log(o/target_o)]
        solution=least_squares(discrepancy,true_vec,bounds=np.array([visual.PRIORS[k]['hard'] for k in fit_names]).T,
                               gtol=1e-13,xtol=1e-13,ftol=1e-13,max_nfev=5000)
        g,o=physical_rates(solution.x,a)
        fixed.append(dict(fixed_alpha=a,**dict(zip(fit_names,solution.x)),success=solution.success,
                          max_abs_gamma_error=np.max(abs(g-target_g)),max_relative_omega_error=np.max(abs(o/target_o-1))))
    pd.DataFrame(fixed).to_csv(sroot/'noiseless_alpha_sensitivity.csv',index=False)
    cases=[sroot]
    if args.stage=='final':
        cases.append(sroot/'confirmed')
    for case in cases:
        report=json.loads((case/'control/convergence_summary.json').read_text())
        estimates=pd.read_csv(case/'control/posterior_summary.csv').set_index('parameter')
        estimates['truth']=pd.Series(truth)
        estimates['truth_in_interval']=estimates.truth.between(estimates.q025,estimates.q975)
        estimates.to_csv(case/'recovery_parameters.csv')
        avg=estimates['mean'].to_dict()
        grid=np.linspace(0.,1.8,901)
        correct=visual.wide.prediction_components(visual.expand(truth,data),grid)
        fitted=visual.wide.prediction_components(visual.expand(avg,data),grid)
        recovery=dict(alpha_truth=truth['alpha'],alpha_mean=avg['alpha'],alpha95=estimates.loc['alpha',['q025','q975']].tolist(),
                      alpha_truth_in_interval=bool(estimates.loc['alpha','truth_in_interval']),
                      max_p_right_error=float(np.max(abs(correct['p_right']-fitted['p_right']))),
                      mean_cdf_gap=float(np.max(abs(correct['cdf']-fitted['cdf']),axis=0).mean()),
                      small_run_steps=report['completed_steps'],loss_confirmed=report['confirmed'])
        (case/'recovery_validation.json').write_text(json.dumps(recovery,indent=2))
        print('Synthetic recovery',recovery,flush=True)
        # Predictions screen for a broken fitter; exact identification of alpha is itself under study.
        assert recovery['max_p_right_error']<.12 and recovery['mean_cdf_gap']<.12
if args.stage in ('human','final'):
    for group in groups:
        folder=root/group.lower()
        s=pd.read_csv(folder/'posterior_summary.csv',float_precision='round_trip').set_index('parameter')
        with np.load(folder/'posterior_samples.npz') as sample:
            assert set(sample.files)==set(visual.NAMES)
            for n in visual.NAMES:
                a=sample[n]
                assert a.shape==(10000,) and np.all(np.isfinite(a))
                np.testing.assert_allclose(s.loc[n,['mean','sd','q005','q025','q975','q995']],
                    [a.mean(),a.std(ddof=1),*np.quantile(a,[.005,.025,.975,.995])],rtol=2e-12)
            left=(ct.L.to_numpy()-7.72)[None,:];right=(ct.R.to_numpy()-7.72)[None,:]
            fl=left**sample['rate_lambda'][:,None]; fr=right**sample['rate_lambda'][:,None]
            tr=fr**sample['rate_norm_l'][:,None]; tl=fl**sample['rate_norm_l'][:,None]
            rr=fr/(tr+sample['alpha'][:,None]*tl);rl=fl/(tl+sample['alpha'][:,None]*tr)
            with np.load(folder/'derived_posterior_draws.npz') as derived:
                np.testing.assert_allclose(derived['gamma'],sample['theta_E'][:,None]*(rr-rl)/(rr+rl),atol=1e-12)
                np.testing.assert_allclose(derived['omega'],(rr+rl)/(sample['T_0']*sample['theta_E']**2)[:,None],rtol=1e-12)
        rec=pd.read_csv(folder/'convergence.csv')
        check=json.loads((folder/'convergence_summary.json').read_text())
        np.testing.assert_allclose(np.load(folder/'losses.npy').reshape(-1,1000).mean(1),rec.mean_negative_elbo)
        assert check['restored_best_step']==rec.loc[rec.mean_negative_elbo.idxmin(),'step']
        assert check['confirmed']==(check['completed_steps']-check['restored_best_step']>=25000 and check['completed_steps']>=50000)
    (root/'posterior_validation.json').write_text(json.dumps(dict(groups=groups,draws=10000,parameters=10,
        derived_conditions=20,intervals_checked=True,loss_restoration_checked=True),indent=2))
    # Independent quadrature over delay with the SciPy image-series CDF.
    from human_plain_ddm_diagnostics_utils import scipy_ddm
    nodes,weights=leggauss(128)
    probes=np.array([.1,.3,.45,.6,1.,1.8])
    quadrature=[]
    for group in groups:
        folder=root/group.lower()
        _,d=visual.prepare(selected[selected.Group.eq(group)])
        avg=pd.read_csv(folder/'posterior_summary.csv').set_index('parameter')['mean'].to_dict()
        for kind,pars in [('initial',visual.initial_parameters(group)),('posterior_mean',avg)]:
            p=visual.expand(pars,d)
            predicted=visual.wide.prediction_components(p,probes)
            mu,sd=pars['delay_mu'],pars['delay_sigma']
            for i in [0,4,9,10,15,19]:
                g,o=float(p['gamma'][i]),float(p['omega'][i])
                density=np.zeros((len(probes),2));cdf=np.zeros_like(density)
                for j,t in enumerate(probes):
                    # Split at the delay peak, tails and the DDM series switch.
                    cuts=np.unique(np.clip([0,t,t-.6/o,*[mu+n*sd for n in [-8,-3,0,3,8]]],0,t))
                    half=np.diff(cuts)[:,None]/2
                    delay=cuts[:-1,None]+half*(nodes[None,:]+1)
                    weighted=weights[None,:]*half*np.exp(-.5*((delay-mu)/sd)**2)/(sd*np.sqrt(2*np.pi)*ndtr(mu/sd))
                    for b,side in enumerate([-1,1]):
                        for cumulative,values in [(True,cdf),(False,density)]:
                            values[j,b]=np.sum(weighted*scipy_ddm(t-delay,g,o,pars['w'],0.,cumulative,side))
                z=cdf[-1].sum()
                lapse=pars['lapse_prob']; q=pars['lapse_prob_right']
                f=(1-lapse)*density/z+lapse*np.array([1-q,q])/1.8
                c=(1-lapse)*cdf/z+lapse*probes[:,None]*np.array([1-q,q])/1.8
                errors=dict(density=float(np.max(abs(f-np.column_stack([predicted[k][:,i] for k in ['left_density','right_density']])))),
                    cdf=float(np.max(abs(c.sum(1)-predicted['cdf'][:,i]))),right=float(abs(c[-1,1]-predicted['p_right'][i])),
                    retained_mass=float(abs(z-predicted['retained_mass'][i])))
                assert max(errors.values())<1e-4,(group,kind,i,errors)
                quadrature.append(dict(group=group,parameters=kind,condition=i,**errors))
    pd.DataFrame(quadrature).to_csv(root/'independent_quadrature.csv',index=False)
    # Rebuild empirical centers, weights and SEM using the raw RT export.
    raw=pd.read_csv(visual.HUMAN/'simultaneous_rt_trials.csv',float_precision='round_trip')
    raw=raw[raw.Valid.eq(1)&raw.Condition.eq('RT')&raw.RT_s.between(0,1.8)].copy()
    raw['D']=raw.Delta_dB.round(2)
    raw['abs_D']=raw.D.abs()
    def read_table(name):
        return pd.read_csv(root/(name+'.csv'),float_precision='round_trip')
    hist=read_table('histograms'); curve=read_table('pooled_curves')
    signed=read_table('condition_curves');psy=read_table('psychometric');chrono=read_table('chronometric')
    weights=read_table('mixture_weights')
    end_cdf_error=0.
    for group in groups:
        s=raw.loc[raw.Group.eq(group)]
        cs=pd.read_csv(root/group.lower()/'conditions.csv',float_precision='round_trip').set_index('condition_index')
        for d in sorted(s.D.unique()):
            obs=s.loc[s.D.eq(d)];p=psy[(psy.Group==group)&(psy.signed_delta==d)].iloc[0]
            assert p.n==len(obs)
            by_person=obs.groupby('Participant').Choice.apply(lambda y:y.eq(1).mean())
            np.testing.assert_allclose([p['data'],p['sem']],[obs.Choice.eq(1).mean(),by_person.std()/np.sqrt(len(by_person))],atol=1e-12)
            pr=0.
            for (asl,D),rows in obs.groupby(['ASL_cd','D']):
                k=cs.index[(cs.ASL_cd==asl)&(cs.signed_delta==D)][0]
                w=len(rows)/len(obs)
                record=weights.query("Group==@group and panel=='psychometric' and condition==@k").iloc[0]
                np.testing.assert_allclose(record.weight,w)
                pr+=w*signed[(signed.Group==group)&(signed.condition_index==k)].p_right.iloc[0]
            np.testing.assert_allclose(pr,p.model,atol=1e-12)
        for d in sorted(s.abs_D.unique()):
            obs=s.loc[s.abs_D.eq(d)]
            h=hist[(hist.Group==group)&(hist.abs_delta==d)]
            counts,_=np.histogram(obs.RT_s,np.linspace(0.,1.8,91))
            np.testing.assert_array_equal(h['count'],counts)
            np.testing.assert_allclose(h.density,counts/len(obs)/.02,atol=1e-12)
            y=chrono[(chrono.Group==group)&(chrono.abs_delta==d)].iloc[0]
            by_person=obs.groupby('Participant').RT_s.mean()
            np.testing.assert_allclose([y['data'],y['sem']],[obs.RT_s.mean(),by_person.std()/np.sqrt(len(by_person))],atol=1e-12)
            c=curve[(curve.Group==group)&(curve.abs_delta==d)]
            rebuilt=np.zeros(len(c));cdf=np.zeros(len(c))
            for (asl,D),rows in obs.groupby(['ASL_cd','D']):
                k=cs.index[(cs.ASL_cd==asl)&(cs.signed_delta==D)][0]
                cond=signed[(signed.Group==group)&(signed.condition_index==k)]
                w=len(rows)/len(obs)
                record=weights.query("Group==@group and panel=='rtd_and_mean' and condition==@k").iloc[0]
                np.testing.assert_allclose(record.weight,w)
                rebuilt+=w*cond.density.to_numpy();cdf+=w*cond.cdf.to_numpy()
            np.testing.assert_allclose(c.density,rebuilt,atol=1e-12)
            np.testing.assert_allclose(y.model,np.trapz(rebuilt*c.time_s,c.time_s),atol=1e-12)
            end_cdf_error=max(end_cdf_error,abs(np.trapz(1-cdf,c.time_s)-y.model))
    assert end_cdf_error<1e-4
    (root/'figure_validation.json').write_text(json.dumps(dict(empirical_trials=len(raw),histogram_bins=len(hist),
        pooled_rtds=10,psychometric_points=len(psy),chronometric_points=len(chrono),sem_reconstructed=True,
        largest_density_vs_cdf_mean_difference_s=end_cdf_error,weights_reconstructed=True),indent=2))
