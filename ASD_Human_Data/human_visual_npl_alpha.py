# %% Reactive NPL+alpha for simultaneous visual discriminations.
from pathlib import Path
import json
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import numpyro
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoMultivariateNormal
from numpyro.infer.initialization import init_to_value
from numpyro.optim import ClippedAdam

import human_gaussian_delay_svi_utils_wide as wide
import human_shared_gaussian_delay_svi_utils as baseline
from human_gamma_omega_delay500_svi_utils import sample_trapezoid

HUMAN = Path(__file__).resolve().parent
OUTPUT = HUMAN/'visual_npl_alpha_shared_gaussian_delay_rt_choice_lapse_0_1p8s'
WIDE_OUTPUT = OUTPUT.with_name(OUTPUT.name+'_wide_lambda_t0')
BASELINE = baseline.OUTPUT
OFFSET = 7.72
WINDOW = 1.8
SENSORY_START = dict(rate_lambda=1.8, rate_norm_l=.9, alpha=1., T_0=.15, theta_E=5.)
PRIORS = {
    'rate_lambda': dict(hard=(.5,5.), plausible=(1.,3.)),
    'rate_norm_l': dict(hard=(0.,2.), plausible=(.75,1.05)),
    'alpha': dict(hard=(0.,4.), plausible=(.1,3.8)),
    'T_0': dict(hard=(.02,.8), plausible=(.04,.4)),
    'theta_E': dict(hard=(1.,15.), plausible=(1.5,10.)),
}
NUISANCE = ('delay_mu','delay_sigma','w','lapse_prob','lapse_prob_right')
PRIORS.update({k: baseline.PRIORS[k] for k in NUISANCE})
NAMES = tuple(PRIORS)
WIDE_PRIORS = {**PRIORS, 'rate_lambda': dict(hard=(.5,15.), plausible=(1.,12.)),
               'T_0': dict(hard=(.0005,.8), plausible=(.003,.4))}


def prepare(frame):
    keys = ['ASL_cd','signed_delta']
    conditions = frame.groupby(keys,sort=True).agg(
        L=('Stim_left_cdm2','first'), R=('Stim_right_cdm2','first'),
        n=('Choice','size'), right=('ChoseRight','sum')).reset_index()
    conditions['condition_index'] = np.arange(len(conditions))
    assert len(conditions) == 20
    trials = frame.merge(conditions[keys+['condition_index','L','R']],on=keys,validate='many_to_one',sort=False)
    for side,col in [('left','L'),('right','R')]:
        np.testing.assert_allclose(trials[col],trials['Stim_'+side+'_cdm2'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(trials[col]-OFFSET,10**(trials['Stim_'+side+'_dB']/10),rtol=0,atol=1e-10)
    data = dict(x_left=jnp.asarray(conditions.L.to_numpy()-OFFSET), x_right=jnp.asarray(conditions.R.to_numpy()-OFFSET),
                condition=jnp.asarray(trials.condition_index.to_numpy()), rt=jnp.asarray(trials.RT_s.to_numpy()),
                choice=jnp.asarray(trials.Choice.to_numpy()), window_low=0.,window_high=WINDOW)
    return conditions, data


def initial_parameters(group):
    saved = json.loads((BASELINE/group.lower()/'initialization.json').read_text())
    return {**SENSORY_START, **{n:saved[n] for n in NUISANCE}}


def expand(params, data):
    left = params['rate_lambda'] * jnp.log(data['x_left'])
    right = params['rate_lambda'] * jnp.log(data['x_right'])
    ell, log_alpha = params['rate_norm_l'], jnp.log(params['alpha'])
    log_r = right-jnp.logaddexp(ell*right, log_alpha+ell*left)
    log_l = left-jnp.logaddexp(ell*left, log_alpha+ell*right)
    return dict(gamma=params['theta_E']*jnp.tanh((log_r-log_l)/2),
                omega=jnp.exp(jnp.logaddexp(log_r,log_l))/(params['T_0']*params['theta_E']**2),
                delay_mu=jnp.broadcast_to(params['delay_mu'],left.shape),
                delay_sigma=jnp.broadcast_to(params['delay_sigma'],left.shape),
                w=params['w'],lapse_prob=params['lapse_prob'],lapse_prob_right=params['lapse_prob_right'])


def model(data, *, with_observations=True):
    p = {n:sample_trapezoid(n, v['hard'],v['plausible']) for n,v in PRIORS.items()}
    if with_observations:
        numpyro.factor('retained_joint_rt_choice',wide.log_likelihood(expand(p,data),data))


def inference(initial):
    from functools import partial
    guide = AutoMultivariateNormal(partial(model,with_observations=False),
                                   init_loc_fn=init_to_value(values=initial),init_scale=.1)
    return guide, SVI(model,guide,ClippedAdam(.0002,clip_norm=1.),Trace_ELBO(num_particles=1))


def numerical_checks(p,data):
    evidence=expand(p,data)
    check=wide.numerical_check(evidence,data)
    gradient=jax.jit(jax.grad(lambda values: wide.log_likelihood(expand(values,data),data)))(p)
    assert np.isfinite([float(gradient[n]) for n in NAMES]).all()
    times=np.linspace(0.,WINDOW,3601)
    predictions=wide.prediction_components(evidence,times)
    mass=np.trapz(predictions['density'],times,axis=0)
    right=np.trapz(predictions['right_density'],times,axis=0)
    cdf=np.cumsum((predictions['density'][:-1]+predictions['density'][1:])*.00025,axis=0)
    check.update(max_unit_mass_error=float(np.max(abs(mass-1))),
                 max_right_probability_error=float(np.max(abs(right-predictions['p_right']))),
                 max_integrated_cdf_error=float(np.max(abs(cdf-predictions['cdf'][1:]))),
                 constrained_gradients={n:float(gradient[n]) for n in NAMES})
    assert max(check[k] for k in ['max_unit_mass_error','max_right_probability_error','max_integrated_cdf_error'])<1e-4
    return check
