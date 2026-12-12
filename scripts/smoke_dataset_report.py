#!/usr/bin/env python3
"""Report for scripts/smoke_dataset_eval.py outputs: KT of every method vs the reference validation accuracy,
plus pick@1 / pick@5 (reference accuracy of the method's top picks) over the sampled archs.

    python scripts/smoke_dataset_report.py --inputs <dir>/smoke_chunk*.json [--budgets 1,2,4,8]
"""
import argparse
import glob
import json

import numpy as np
from scipy.stats import kendalltau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--budgets', default='1,2,3,4,8')
    args = ap.parse_args()
    files = [f for pat in args.inputs for f in glob.glob(pat)]
    rows = {}
    for f in files:
        rows.update({k: v for k, v in json.load(open(f)).items() if not k.startswith('_')})
    archs = [a for a in rows if rows[a].get('valid_acc') is not None]
    gt = np.array([rows[a]['valid_acc'] for a in archs])
    print(f'{len(archs)} archs; reference valid_acc: mean {gt.mean():.2f} std {gt.std():.2f} min {gt.min():.2f} max {gt.max():.2f}')
    methods = {'nap2@5': lambda r: r.get('pred_acc')}
    budgets = [int(b) for b in args.budgets.split(',')]
    for m in ['synflow', 'grad_norm', 'snip']:
        methods[m] = (lambda m: lambda r: (r.get('fitness_scores') or {}).get(m))(m)
    for m in ['sotl', 'sotl_e', 'early_stop', 'lce_m', 'lc_pfn']:
        for b in budgets:
            methods[f'{m}@e{b}'] = (lambda m, b: lambda r: (r.get('fitness_scores') or {}).get(f'{m}@e{b}'))(m, b)
    by_gt = np.argsort(-gt)
    print(f"{'method':14} {'n':>3} {'KT':>7} {'pick@1':>8} {'pick@5':>8}   (oracle pick@1 {gt[by_gt[0]]:.2f}, pick@5 {gt[by_gt[:5]].mean():.2f})")
    for name, fn in methods.items():
        s = np.array([fn(rows[a]) if fn(rows[a]) is not None else np.nan for a in archs], dtype=float)
        ok = ~np.isnan(s)
        if ok.sum() < 3:
            print(f'{name:14} {ok.sum():>3}  n/a'); continue
        kt = kendalltau(s[ok], gt[ok]).correlation
        order = np.argsort(-s[ok]); g = gt[ok]
        print(f'{name:14} {ok.sum():>3} {kt:>7.3f} {g[order[0]]:>8.2f} {g[order[:5]].mean():>8.2f}')


if __name__ == '__main__':
    main()
