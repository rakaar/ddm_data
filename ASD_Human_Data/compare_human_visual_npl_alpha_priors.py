# %% Matched-trial sensitivity to the lambda ceiling and T0 floor.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

human = Path(__file__).resolve().parent
original = human/'visual_npl_alpha_shared_gaussian_delay_rt_choice_lapse_0_1p8s'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--original', type=Path, default=original)
parser.add_argument('--refit', type=Path, default=original.with_name(original.name+'_wide_lambda_t0'))
args = parser.parse_args()
fits = {'original': args.original, 'widened': args.refit}

posterior_rows, scores = [], []
receipt = {'fits': {label: str(root.resolve()) for label, root in fits.items()}, 'groups': {}}
for group, count in [('Control', 6574), ('ASD', 4770)]:
    previous, current = [root/group.lower() for root in fits.values()]
    configs = [json.loads((folder/'run_config.json').read_text()) for folder in (previous, current)]
    assert {k for k in configs[0] if configs[0][k] != configs[1][k]} <= {'priors', 'source_hashes'}
    assert {n for n in configs[0]['priors'] if configs[0]['priors'][n] != configs[1]['priors'][n]} == {'rate_lambda','T_0'}
    hashes = {}
    for file in ['selected_trials.csv', 'excluded_trials.csv', 'conditions.csv']:
        pair = [hashlib.sha256((folder/file).read_bytes()).hexdigest() for folder in (previous, current)]
        assert pair[0] == pair[1], (group, file)
        hashes[file] = pair[0]
    assert len(pd.read_csv(current/'selected_trials.csv', usecols=['source_row'])) == count
    receipt['groups'][group] = dict(trials=count, identical_trial_and_condition_hashes=hashes)
    for label, folder, config in zip(fits, (previous, current), configs):
        receipt['groups'][group][label+'_posterior_sha256'] = hashlib.sha256((folder/'posterior_samples.npz').read_bytes()).hexdigest()
        with np.load(folder/'posterior_samples.npz') as draws:
            for name, bounds in config['priors'].items():
                low, high = bounds['hard']
                a, b = bounds['plausible']
                original_low, original_high = configs[0]['priors'][name]['hard']
                x = draws[name]
                assert len(x) == 10000 and ((x > low) & (x < high)).all()
                q005, q995 = np.quantile(x, [.005,.995])
                width = high-low
                posterior_rows.append(dict(Group=group, fit=label, parameter=name, mean=x.mean(), sd=x.std(ddof=1),
                    hard_low=low, flat_low=a, flat_high=b, hard_high=high, q005=q005, q995=q995,
                    fraction_below_flat=np.mean(x<a), fraction_above_flat=np.mean(x>b),
                    fraction_below_original_hard=np.mean(x<original_low), fraction_above_original_hard=np.mean(x>original_high),
                    fraction_bottom_2pct=np.mean(x<low+.02*width), fraction_top_2pct=np.mean(x>high-.02*width),
                    lower_distance_fraction=(q005-low)/width, upper_distance_fraction=(high-q995)/width))

for label, root in fits.items():
    table = pd.read_csv(root/'fit_quality.csv', dtype={'ASL': str}).query("model == 'NPL+alpha'").drop(columns='model')
    scores.append(table.set_index(['Group','ASL','n']).sort_index())
assert scores[0].index.equals(scores[1].index)
comparison = pd.concat([scores[0].add_suffix('_original'), scores[1].add_suffix('_widened'),
                        (scores[1]-scores[0]).add_suffix('_change')], axis=1)
comparison.to_csv(args.refit/'original_vs_widened_fit_quality.csv')
pd.DataFrame(posterior_rows).to_csv(args.refit/'original_vs_widened_posteriors.csv', index=False)
(args.refit/'prior_comparison_validation.json').write_text(json.dumps(receipt, indent=2))
