# %% Human simultaneous RT and choice. Set backend before importing JAX.
import os
os.environ.setdefault('JAX_PLATFORM_NAME','gpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import argparse
from pathlib import Path
import json
import pickle
import time
import numpy as np
import pandas as pd
import jax
import numpyro
from numpyro import handlers
import human_visual_npl_alpha as visual
from human_shared_gaussian_delay_svi_utils import loss_stop_status, sha256

parser=argparse.ArgumentParser(description='Fit visual NPL+alpha with a shared truncated-Gaussian delay.')
parser.add_argument('--group',choices=['Control','ASD','all'],default='all')
parser.add_argument('--prior-profile',choices=['original','wide'],default='original')
parser.add_argument('--output-dir',type=Path)
parser.add_argument('--seed',type=int,default=0)
parser.add_argument('--min-steps',type=int,default=50000)
parser.add_argument('--max-steps',type=int,default=1000000)
parser.add_argument('--confirmation-windows',type=int,default=25)
parser.add_argument('--preflight-only',action='store_true')
parser.add_argument('--resume-existing',action='store_true')
parser.add_argument('--synthetic-trials',type=Path,help='Use simulated trials in an independent recovery run.')
args=parser.parse_args()
if args.prior_profile=='wide':
    visual.PRIORS=visual.WIDE_PRIORS
default_dir=visual.WIDE_OUTPUT if args.prior_profile=='wide' else visual.OUTPUT
args.output_dir=args.output_dir or default_dir
if not (1000<=args.min_steps<=args.max_steps and args.min_steps%1000==args.max_steps%1000==0 and args.confirmation_windows>=1):
    parser.error('Use whole 1,000-update windows and positive confirmation count.')
if args.synthetic_trials and args.output_dir.resolve() in (visual.OUTPUT.resolve(),visual.WIDE_OUTPUT.resolve()):
    parser.error('Synthetic recovery requires a separate output directory.')
args.output_dir.mkdir(parents=True,exist_ok=True)
if args.synthetic_trials:
    selected=pd.read_csv(args.synthetic_trials,float_precision='round_trip')
    provenance={'synthetic_trials_sha256':sha256(args.synthetic_trials)}
else:
    _,selected,excluded,provenance=visual.wide.load_data()
    assert np.array_equal(selected.source_row,pd.read_csv(visual.BASELINE/'selected_trials.csv',usecols=['source_row']).source_row)
    assert set(excluded.source_row)==set(pd.read_csv(visual.BASELINE/'excluded_trials.csv',usecols=['source_row']).source_row)
sources=[Path(__file__),Path(visual.__file__),Path(visual.wide.__file__),
         visual.HUMAN/'gaussian_delay_likelihood_wide.py',visual.HUMAN/'human_plain_ddm_diagnostics_utils.py']
config=dict(priors=visual.PRIORS, seed=args.seed, min_steps=args.min_steps,max_steps=args.max_steps,
    confirmation_windows=args.confirmation_windows, free_parameters=list(visual.NAMES),offset_cdm2=visual.OFFSET,
    selection='Valid simultaneous RT 0-1.8 s inclusive; all choices' if not args.synthetic_trials else 'synthetic',
    normalization='truncated Gaussian, then reactive either-bound mass per ASL and signed difference; p among retained trials',
    backend=jax.default_backend(),devices=[str(d) for d in jax.devices()],jax=jax.__version__,numpyro=numpyro.__version__,
    float64=bool(jax.config.x64_enabled),guide='AutoMultivariateNormal',guide_scale=.1,particles=1,
    optimizer='ClippedAdam',learning_rate=.0002,clip_norm=1.,batch='full',source_hashes={p.name:sha256(p) for p in sources},
    provenance=provenance)
assert config['float64']

# %% Each checkpoint contains optimizer, RNG, best state and its loss history together.
for group in (['Control','ASD'] if args.group=='all' else [args.group]):
    folder=args.output_dir/group.lower()
    folder.mkdir(exist_ok=True)
    sub=selected.loc[selected.Group.eq(group)].copy()
    conditions,data=visual.prepare(sub)
    initial=visual.initial_parameters(group)
    config.update(group=group,trials=len(sub),initialization=initial,initialization_sha256=sha256(visual.BASELINE/group.lower()/'initialization.json'))
    config_path=folder/'run_config.json'
    encoded=json.dumps(config,indent=2)
    if config_path.exists() and config_path.read_text()!=encoded and (folder/'latest_checkpoint.pkl').exists():
        raise ValueError('Different run configuration at '+str(folder))
    config_path.write_text(encoded)
    complete=folder/'convergence_summary.json'
    if complete.exists() and args.resume_existing: continue
    latest=folder/'latest_checkpoint.pkl'
    if (latest.exists() or complete.exists()) and not (args.resume_existing or args.preflight_only):
        raise FileExistsError('Use --resume-existing for '+str(folder))
    sub.to_csv(folder/'selected_trials.csv',index=False,float_format='%.17g')
    if not args.synthetic_trials:
        excluded.loc[excluded.Group.eq(group)].to_csv(folder/'excluded_trials.csv',index=False,float_format='%.17g')
    conditions.to_csv(folder/'conditions.csv',index=False,float_format='%.17g')
    guide,svi=visual.inference(initial)
    state=svi.init(jax.random.PRNGKey(args.seed),data)
    trace=handlers.trace(handlers.seed(handlers.substitute(visual.model,data=initial),rng_seed=0)).get_trace(data)
    sites=[n for n,s in trace.items() if s['type']=='sample' and not s.get('is_observed',False)]
    assert sites==list(visual.NAMES) and guide.latent_dim==10 and np.isfinite(svi.evaluate(state,data))
    preflight=visual.numerical_checks(initial,data)
    (folder/'preflight.json').write_text(json.dumps(dict(**preflight,free_sites=sites),indent=2))
    print(group,'passed preflight',flush=True)
    if args.preflight_only: continue
    rows=[]; losses=[]; best_loss=np.inf; best_step=0; current=0; elapsed=0.
    if latest.exists():
        with latest.open('rb') as stream: record=pickle.load(stream)
        state=jax.tree.map(jax.device_put,record['state'])
        rows,losses,best_state=record['rows'],record['losses'],record['best_state']
        best_loss,best_step,current,elapsed=record['best_loss'],record['best_step'],rows[-1]['step'],rows[-1]['elapsed_s']
        assert int(state.optim_state[0])==len(losses)==current

    @jax.jit
    def update_window(state):
        def update(current_state,_):
            return svi.stable_update(current_state,data)
        return jax.lax.scan(update,state,None,length=1000)

    start=time.monotonic()
    stop,confirmed=loss_stop_status(current,best_step,args.min_steps,args.max_steps,args.confirmation_windows)
    while not stop:
        state,chunk=update_window(state)
        chunk=np.asarray(chunk)
        current+=len(chunk)
        assert np.isfinite(chunk).all(), (group,current)
        loss=float(chunk.mean())
        losses.extend(chunk.tolist())
        if loss<best_loss:
            best_step,best_loss,best_state=current,loss,jax.device_get(state)
        row=dict(step=current,mean_negative_elbo=loss,best_loss=best_loss,best_step=best_step,
                 confirmation_windows=(current-best_step)//1000,elapsed_s=elapsed+time.monotonic()-start)
        rows.append(row)
        temp=latest.with_suffix('.tmp')
        with temp.open('wb') as f:
            pickle.dump(dict(state=jax.device_get(state),best_state=best_state,rows=rows,losses=losses,
                             best_step=best_step,best_loss=best_loss),f,protocol=pickle.HIGHEST_PROTOCOL)
        temp.replace(latest)
        pd.DataFrame(rows).to_csv(folder/'convergence.csv',index=False)
        print(group,current,'mean loss',round(loss,3),'best',best_step,'follow-up',row['confirmation_windows'],flush=True)
        stop,confirmed=loss_stop_status(current,best_step,args.min_steps,args.max_steps,args.confirmation_windows)
    assert best_step==rows[int(np.argmin([r['mean_negative_elbo'] for r in rows]))]['step']
    with (folder/'best_checkpoint.pkl').open('wb') as stream: pickle.dump(best_state,stream)
    best_params=svi.get_params(jax.tree.map(jax.device_put,best_state))
    draws=guide.sample_posterior(jax.random.PRNGKey(args.seed+100000),best_params,sample_shape=(10000,))
    matrix=np.column_stack([np.asarray(draws[n]) for n in visual.NAMES])
    assert matrix.shape==(10000,10) and np.isfinite(matrix).all()
    np.savez_compressed(folder/'posterior_samples.npz',**draws)
    np.savez_compressed(folder/'guide_parameters.npz',**best_params)
    np.save(folder/'losses.npy',losses)
    summary=pd.DataFrame(dict(parameter=visual.NAMES,mean=matrix.mean(0),sd=matrix.std(0,ddof=1)))
    for q in [.005,.025,.5,.975,.995]: summary[f'q{int(round(q*1000)):03d}']=np.quantile(matrix,q,axis=0)
    summary.to_csv(folder/'posterior_summary.csv',index=False,float_format='%.17g')
    for name,values in [('covariance',np.cov(matrix,rowvar=False)),('correlation',np.corrcoef(matrix,rowvar=False))]:
        pd.DataFrame(values,index=visual.NAMES,columns=visual.NAMES).to_csv(folder/f'{name}.csv')
    means=dict(zip(visual.NAMES,matrix.mean(0)))
    numerical=visual.numerical_checks(means,data)
    evidence=jax.vmap(lambda p: {k:v for k,v in visual.expand(p,data).items() if k in ('gamma','omega')})(draws)
    np.savez_compressed(folder/'derived_posterior_draws.npz',**evidence)
    criteria=dict(confirmed=bool(confirmed),completed_steps=current,restored_best_step=best_step,best_loss=best_loss,
                  confirmation_windows=(current-best_step)//1000,elapsed_s=rows[-1]['elapsed_s'],numerical=numerical)
    complete.write_text(json.dumps(criteria,indent=2))
    print(group,'finished',current,'restored',best_step,flush=True)
