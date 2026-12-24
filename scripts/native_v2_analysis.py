#!/usr/bin/env python3
"""research_v2 native analysis: every method on one mini-batch axis, NATS GT.

Per native run (unique archs, first evaluation kept):
  * LC methods (sotl, sotl_e, early_stop, lce_m, lc_pfn): summary.json ``<m>@eK`` at
    K = 1..20 epochs -> x = K * epoch_len mini-batches (157 CIFAR, 593 IN16)
  * nap2 (75-mb, Alon's single-dataset predictors): re-score chunks
    ``rescore_<tgt>_chunk*.json`` -> the run's predictor at steps 1..31 -> x = 75 * k
  * zero-cost (synflow, grad_norm, snip): at init -> x = 0
Kendall tau against: NATS 200-epoch test accuracy (primary GT), the NATS epoch-20
state, and the run's own 20-epoch valid_acc. KT vs GT also on the "clean" subset
(archs the nap2 predictors were not fitted on, per arch_index.json).

Writes per run ``nap2_x75.json`` side files (to copy next to summary.json), a long
CSV, a per-run xlsx, 9-panel plots and a README with matched-budget tables.

    python scripts/native_v2_analysis.py --runs data/research_v2/native/seed_42 \
        --rescore data/research_v2/nap2_rescore/seed_42 --gt data/nb201_nats_gt.json \
        --arch-index data/nb201_lut_snap75/arch_index.json --out <dir>
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy.stats import kendalltau

ARCH_RE = re.compile(r"arch_str='([^']+)'")
PRED_TOKEN = {'cifar1042': 'c10', 'cifar10042': 'c100', 'imagenet42': 'in16'}
EPOCH_LEN = {'c10': 157, 'c100': 157, 'in16': 593}
GT_FIELD = {'c10': 'cifar10_test', 'c100': 'cifar100_test', 'in16': 'imagenet16_test'}
GT20_FIELD = {'c10': 'cifar10_ep20', 'c100': 'cifar100_ep20', 'in16': 'imagenet16_ep20'}
LC = ['sotl', 'sotl_e', 'early_stop', 'lce_m', 'lc_pfn']
ZC = ['synflow', 'grad_norm', 'snip']
STEPS = list(range(1, 32))
EPOCHS = list(range(1, 21))
COL = {'nap2': '#d62728', 'sotl_e': '#1f77b4', 'sotl': '#17becf', 'lc_pfn': '#2ca02c', 'lce_m': '#9467bd',
       'early_stop': '#ff7f0e', 'synflow': '#8c8c8c', 'grad_norm': '#bcbcbc', 'snip': '#d9d9d9'}


def discover(root):
    runs = []
    for p in sorted(glob.glob(os.path.join(root, '*', '*', 'search-*', 'summary.json'))):
        kind, cell, run = p.split(os.sep)[-4:-1]
        m = re.match(r'search-(c10|c100|in16)_pred-(\w+?)_native', run)
        tgt, pred = m.group(1), PRED_TOKEN[m.group(2)]
        runs.append({'kind': kind, 'cell': cell, 'run': run, 'path': p, 'target': tgt, 'predictor': pred,
                     'label': f'{tgt} in-dataset' if kind == 'in_dataset' else cell.replace('_to_', '->')})
    return runs


def unique_archs(summary):
    rows = {}
    for aid in sorted(summary['architectures'], key=int):
        a = summary['architectures'][aid]
        m = ARCH_RE.search(a.get('genotype', ''))
        if not m or m.group(1) in rows:
            continue
        rows[m.group(1)] = {'valid_acc': 100.0 * a['valid_acc'] if a.get('valid_acc') is not None else None,
                            'fit': a.get('fitness') or {}}
    return rows


def kt(pairs):
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    if len(pairs) < 3:
        return None, len(pairs)
    xs, ys = zip(*pairs)
    if np.ptp(xs) == 0 or np.ptp(ys) == 0:
        return None, len(pairs)
    return round(float(kendalltau(xs, ys).correlation), 4), len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--rescore', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--arch-index', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gt = {a: v for a, v in json.load(open(args.gt)).items() if not a.startswith('_')}
    index = json.load(open(args.arch_index))
    rescore = {}
    for tgt in EPOCH_LEN:
        rescore[tgt] = {}
        for f in sorted(glob.glob(os.path.join(args.rescore, f'rescore_{tgt}_chunk*.json'))):
            rescore[tgt].update({a: v for a, v in json.load(open(f)).items() if not a.startswith('_')})

    long_rows, per_run = [], {}
    for r in discover(args.runs):
        tgt, pred = r['target'], r['predictor']
        rows = unique_archs(json.load(open(r['path'])))
        side = {'_meta': {'source': 'research_v2/nap2_rescore (scripts/nap2_rescore_archs.py)', 'predictor': pred,
                          'target': tgt, 'snapshot_interval': 75, 'steps': STEPS}}
        n_leak = n_missing = 0
        for arch, row in rows.items():
            row['split'] = index.get(arch, {}).get('split', 'unknown')
            n_leak += row['split'] in ('train', 'val')
            row['gt'] = gt.get(arch, {}).get(GT_FIELD[tgt])
            row['gt20'] = gt.get(arch, {}).get(GT20_FIELD[tgt])
            sc = rescore[tgt].get(arch, {}).get(pred)
            if sc is None:
                n_missing += 1
            row['nap2'] = {k: (sc[str(k)] if sc else None) for k in STEPS}
            side[arch] = {str(k): row['nap2'][k] for k in STEPS}
        rel = os.path.join(r['kind'], r['cell'], r['run'])
        os.makedirs(os.path.join(args.out, 'runs', rel), exist_ok=True)
        json.dump(side, open(os.path.join(args.out, 'runs', rel, 'nap2_x75.json'), 'w'))
        per_run[r['label']] = {'target': tgt, 'predictor': pred, 'n': len(rows), 'n_leaked': n_leak,
                               'n_missing_nap2': n_missing, 'rel': rel}
        clean = [a for a, row in rows.items() if row['split'] not in ('train', 'val')]

        def emit(method, point, mb, score_of):
            kt_gt, n = kt([(score_of(row), row['gt']) for row in rows.values()])
            kt_gt_c, n_c = kt([(score_of(rows[a]), rows[a]['gt']) for a in clean])
            kt_20, _ = kt([(score_of(row), row['gt20']) for row in rows.values()])
            kt_va, _ = kt([(score_of(row), row['valid_acc']) for row in rows.values()])
            long_rows.append({'run': r['label'], 'target': tgt, 'predictor': pred, 'method': method, 'point': point,
                              'mini_batches': mb, 'kt_gt200': kt_gt, 'kt_gt200_clean': kt_gt_c, 'kt_gt20': kt_20,
                              'kt_valid20': kt_va, 'n': n, 'n_clean': n_c})
        for k in STEPS:
            emit('nap2', f'step {k}', 75 * k, lambda row, k=k: row['nap2'][k])
        for m in LC:
            for K in EPOCHS:
                emit(m, f'epoch {K}', EPOCH_LEN[tgt] * K, lambda row, m=m, K=K: row['fit'].get(f'{m}@e{K}'))
        for m in ZC:
            emit(m, 'init', 0, lambda row, m=m: row['fit'].get(m))

    fields = ['run', 'target', 'predictor', 'method', 'point', 'mini_batches', 'kt_gt200', 'kt_gt200_clean', 'kt_gt20', 'kt_valid20', 'n', 'n_clean']
    with open(os.path.join(args.out, 'kt_minibatch_axis.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(long_rows)
    json.dump({'runs': per_run, 'rows': long_rows}, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)

    # README: matched-budget table vs NATS GT200 (all archs; clean in parentheses for nap2)
    def get(run, method, point, col='kt_gt200'):
        for x in long_rows:
            if x['run'] == run and x['method'] == method and x['point'] == point:
                return x[col]
        return None

    def f(v):
        return 'n/a' if v is None else f'{v:.3f}'
    L = ['# research_v2 native runs — all methods on one mini-batch axis, NATS GT (seed 42)', '',
         'Unique archs per run (first evaluation kept). Kendall tau vs NATS 200-epoch test accuracy (seed average). '
         'nap2 = Alon\'s 75-mb single-dataset predictor of the run (in parentheses: KT on the archs it was not fitted on); '
         'LC methods at epoch ends (157 mb/epoch CIFAR, 593 IN16); zero-cost at init. Full table: `kt_minibatch_axis.csv` '
         '(also KT vs NATS epoch-20 state and vs the run\'s own 20-epoch valid_acc). Plots: `kt_vs_minibatches_gt200.png`, '
         '`kt_vs_minibatches_valid20.png`. Per-run side files: `runs/<kind>/<cell>/<run>/nap2_x75.json`.', '']
    for tgt, el in EPOCH_LEN.items():
        steps_cols = [1, 2, 3, 5, 7, 11, 17, 23, 31]
        ep_cols = [1, 2, 3, 5, 7, 11, 15, 20] if tgt != 'in16' else [1, 2, 3, 4, 5]
        L += [f'## Target {tgt} (epoch = {el} mb)', '',
              '**nap2 (75-mb) by step** — KT vs GT200, all archs (clean)', '',
              '| run | n (fitted) | ' + ' | '.join(f's{k} = {75 * k} mb' for k in steps_cols) + ' |',
              '|---|---|' + '---|' * len(steps_cols)]
        for run, info in per_run.items():
            if info['target'] != tgt:
                continue
            L.append(f"| {run} | {info['n']} ({info['n_leaked']}) | " + ' | '.join(
                f"{f(get(run, 'nap2', f'step {k}'))} ({f(get(run, 'nap2', f'step {k}', 'kt_gt200_clean'))})" for k in steps_cols) + ' |')
        L += ['', '**LC methods by epoch** — KT vs GT200 (mean over the 3 runs of this target; zero-cost in the last column)', '',
              '| method | ' + ' | '.join(f'e{K} = {el * K} mb' for K in ep_cols) + ' | init |', '|---|' + '---|' * (len(ep_cols) + 1)]
        runs_t = [run for run, info in per_run.items() if info['target'] == tgt]
        for m in LC + ZC:
            cells = []
            for K in ep_cols:
                vals = [get(run, m, f'epoch {K}') for run in runs_t] if m in LC else [None]
                vals = [v for v in vals if v is not None]
                cells.append(f'{np.mean(vals):.3f}' if vals else ('' if m in ZC else 'n/a'))
            init = [get(run, m, 'init') for run in runs_t] if m in ZC else []
            init = [v for v in init if v is not None]
            L.append(f'| {m} | ' + ' | '.join(cells) + f" | {f(np.mean(init)) if init else ''} |")
        L.append('')
    open(os.path.join(args.out, 'README.md'), 'w').write('\n'.join(L) + '\n')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for col, fname, ylabel in [('kt_gt200', 'kt_vs_minibatches_gt200.png', 'KT vs NATS 200-epoch test acc'),
                               ('kt_valid20', 'kt_vs_minibatches_valid20.png', "KT vs run's 20-epoch valid_acc")]:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11)); axes = axes.ravel()
        for ax, (run, info) in zip(axes, per_run.items()):
            el = EPOCH_LEN[info['target']]
            for m in LC:
                pts = [(x['mini_batches'], x[col]) for x in long_rows if x['run'] == run and x['method'] == m and x[col] is not None]
                if pts: ax.plot(*zip(*pts), 'o-', ms=3, lw=1.1, color=COL[m], label=m)
            pts = [(x['mini_batches'], x[col]) for x in long_rows if x['run'] == run and x['method'] == 'nap2' and x[col] is not None]
            if pts: ax.plot(*zip(*pts), 's-', ms=3, lw=1.8, color=COL['nap2'], label='nap2 (75 mb)', zorder=5)
            for m in ZC:
                v = get(run, m, 'init', col)
                if v is not None: ax.axhline(v, ls=':', lw=0.9, color=COL[m], label=m)
            ax.set_title(f"{run} (n={info['n']}, pred {info['predictor']})", fontsize=9)
            ax.set_xlim(0, 20 * el if info['target'] != 'in16' else 6 * el); ax.set_ylim(0, 0.9); ax.grid(alpha=.3)
            ax.set_xlabel('mini-batches of training (batch 256)', fontsize=8); ax.set_ylabel(ylabel, fontsize=8); ax.tick_params(labelsize=7)
            sec = ax.secondary_xaxis('top', functions=(lambda x, el=el: x / el, lambda e, el=el: e * el)); sec.set_xlabel('epochs', fontsize=7); sec.tick_params(labelsize=6)
        axes[0].legend(fontsize=6, ncol=2)
        fig.suptitle('research_v2: one mini-batch axis, no normalization (nap2 every 75 mb, LC methods every epoch, zero-cost at init)', fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, fname), dpi=130); plt.close(fig)
    print('wrote', sorted(os.listdir(args.out)))
    for run, info in per_run.items():
        print(f"{run:16} n={info['n']} fitted={info['n_leaked']} missing_nap2={info['n_missing_nap2']}  nap2 s5/s11/s31: "
              f"{f(get(run, 'nap2', 'step 5'))}/{f(get(run, 'nap2', 'step 11'))}/{f(get(run, 'nap2', 'step 31'))}  "
              f"sotl_e e3/e7/e20: {f(get(run, 'sotl_e', 'epoch 3'))}/{f(get(run, 'sotl_e', 'epoch 7'))}/{f(get(run, 'sotl_e', 'epoch 20'))}  synflow {f(get(run, 'synflow', 'init'))}")


if __name__ == '__main__':
    main()
