#!/usr/bin/env python3
"""Spherical CIFAR-100, Part A: nap2 (own sph model + c100 model, steps 1..31) vs LC baselines (epochs 1..20) vs
zero-cost on the same 250 fold-1 held-out archs, scored against the 20-epoch seed-42 label. Shared budget axis in
mini-batches (sph epoch = 157 mb, nap2 step = 75 mb). The seed-123 20-epoch accuracy gives the seed-noise ceiling.

    python scripts/sph_eval_report.py --dir ~/Downloads/research_v2/sph_eval --out ~/Downloads/research_v2/analysis/sph_eval
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr

EPOCH_MB = 157
STEP_MB = 75
LC = ['sotl_e', 'sotl', 'early_stop', 'lce_m', 'lc_pfn']
ZC = ['synflow', 'grad_norm', 'snip']


def metrics(score, y, k=10):
    ok = ~np.isnan(score)
    s, g = score[ok], y[ok]
    top = max(1, len(g) // 10)
    tp, tt = set(np.argsort(-s)[:top]), set(np.argsort(-g)[:top])
    return dict(n=int(ok.sum()), kt=kendalltau(s, g).correlation, rho=spearmanr(s, g).correlation,
                top10=len(tp & tt) / top, pick10=g[np.argsort(-s)[:k]].mean() * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = {}
    for f in glob.glob(os.path.join(args.dir, 'base250_e20_chunk*.json')):
        base.update({k: v for k, v in json.load(open(f)).items() if not k.startswith('_')})
    nap = {m: json.load(open(os.path.join(args.dir, f'nap2_{m}model_sph250_steps.json'))) for m in ['sph', 'c100']}
    archs = sorted(set(base) & set(nap['sph']))
    y = np.array([nap['sph'][a]['label'] for a in archs])
    print(f'{len(archs)} archs; label (20 ep, seed 42): mean {y.mean()*100:.2f} std {y.std()*100:.2f} '
          f'min {y.min()*100:.2f} max {y.max()*100:.2f}')
    rows = []  # (method, budget_mb, metrics)
    seed123 = np.array([base[a]['valid_acc'] / 100 for a in archs])
    rows.append(('seed123_acc@e20', 20 * EPOCH_MB, metrics(seed123, y)))
    for m in ['sph', 'c100']:
        P = np.array([nap[m][a]['pred'] for a in archs])
        for s in range(P.shape[1]):
            rows.append((f'nap2_{m}', (s + 1) * STEP_MB, metrics(P[:, s], y)))
    for m in LC:
        for e in range(1, 21):
            sc = np.array([(base[a]['fitness_scores'] or {}).get(f'{m}@e{e}', np.nan) for a in archs], dtype=float)
            rows.append((m, e * EPOCH_MB, metrics(sc, y)))
    for m in ZC:
        sc = np.array([(base[a]['fitness_scores'] or {}).get(m, np.nan) for a in archs], dtype=float)
        rows.append((m, 0, metrics(sc, y)))

    with open(os.path.join(args.out, 'sph_partA_metrics.csv'), 'w') as f:
        f.write('method,budget_mb,n,kt,spearman,top10_precision,pick10_acc\n')
        for m, b, r in rows:
            f.write(f"{m},{b},{r['n']},{r['kt']:.4f},{r['rho']:.4f},{r['top10']:.3f},{r['pick10']:.3f}\n")

    def at(m, b):
        return next(r for mm, bb, r in rows if mm == m and bb == b)
    oracle10 = np.sort(y)[-10:].mean() * 100
    print(f"\noracle pick@10 {oracle10:.2f}  |  seed-noise ceiling (seed 123 acc@e20 vs label): "
          f"KT {at('seed123_acc@e20', 20*EPOCH_MB)['kt']:.3f}  top10 {at('seed123_acc@e20', 20*EPOCH_MB)['top10']:.2f}")
    print(f"\n{'method':18}{'budget':>9} {'KT':>7} {'rho':>7} {'top10%':>7} {'pick@10':>8}")
    show = [('nap2_sph', s * STEP_MB) for s in (1, 2, 5, 10, 20, 31)] + [('nap2_c100', s * STEP_MB) for s in (5, 31)]
    show += [(m, e * EPOCH_MB) for m in LC for e in (1, 2, 5, 10, 20)] + [(m, 0) for m in ZC]
    for m, b in show:
        r = at(m, b)
        print(f"{m:18}{b:>7}mb {r['kt']:>7.3f} {r['rho']:>7.3f} {r['top10']:>7.2f} {r['pick10']:>8.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, key, lab in [(axes[0], 'kt', 'Kendall tau vs 20-ep label'), (axes[1], 'pick10', 'pick@10: mean label acc (%) of top-10 picks')]:
        for m, st in [('nap2_sph', dict(color='C3', lw=2.5)), ('nap2_c100', dict(color='C3', lw=1.5, ls=':')),
                      ('sotl_e', dict(color='C0')), ('sotl', dict(color='C0', ls='--')), ('early_stop', dict(color='C2')),
                      ('lce_m', dict(color='C4')), ('lc_pfn', dict(color='C1'))]:
            pts = sorted((b, r[key]) for mm, b, r in rows if mm == m)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=3, label=m, **st)
        for m, c in zip(ZC, ['grey', 'silver', 'darkgrey']):
            ax.axhline(at(m, 0)[key], color=c, ls=':', lw=1, label=f'{m} (init)')
        ref = at('seed123_acc@e20', 20 * EPOCH_MB)[key] if key == 'kt' else oracle10
        ax.axhline(ref, color='k', ls='--', lw=1, label='seed-noise ceiling' if key == 'kt' else 'oracle pick@10')
        for e in (1, 2, 5, 10, 20):
            ax.axvline(e * EPOCH_MB, color='0.9', lw=0.8)
        ax.set_xscale('log'); ax.set_xlabel('training budget (mini-batches, log); grey lines = sph epochs 1,2,5,10,20')
        ax.set_title(lab); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle('Spherical CIFAR-100: 250 held-out archs, label = 20-epoch val acc (seed 42); baselines from seed-123 runs')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'sph_partA_budget.png'), dpi=130)
    print('\nwrote', os.path.join(args.out, 'sph_partA_budget.png'))
    part_b(args, base, nap)


def part_b(args, base, nap):
    """50 stratified held-out archs trained 200 epochs (seed 42): every method vs the 200-epoch accuracy, and the
    within-run epoch-N signals of the 200-epoch schedule vs its own final accuracy (what a shorter label would buy)."""
    g = {}
    for f in glob.glob(os.path.join(args.dir, 'gt50_e200_chunk*.json')) + glob.glob(os.path.join(args.dir, 'gt100_e200_chunk*.json')):
        g.update({k: v for k, v in json.load(open(f)).items() if not k.startswith('_')})
    archs = sorted(set(g) & set(base) & set(nap['sph']))
    y200 = np.array([g[a]['valid_acc'] for a in archs])
    print(f'\n=== Part B: {len(archs)} archs, 200-ep acc mean {y200.mean():.1f} std {y200.std():.1f} '
          f'range {y200.min():.1f}-{y200.max():.1f}; per-arch time {np.mean([g[a]["time_s"] for a in archs])/60:.0f} min')
    kt = lambda s: kendalltau(np.asarray(s, float), y200, nan_policy='omit').correlation
    rows = [('20-ep label (seed 42)', kt([nap['sph'][a]['label'] for a in archs])),
            ('20-ep acc (seed 123)', kt([base[a]['valid_acc'] for a in archs])),
            ('nap2 sph @5', kt([nap['sph'][a]['pred'][4] for a in archs])),
            ('nap2 sph @31', kt([nap['sph'][a]['pred'][30] for a in archs])),
            ('nap2 c100 @31', kt([nap['c100'][a]['pred'][30] for a in archs]))]
    rows += [(f'{m} @e{e} (20-ep run, seed 123)', kt([(base[a]['fitness_scores'] or {}).get(f'{m}@e{e}') for a in archs]))
             for m in ['sotl_e', 'lc_pfn'] for e in (2, 5, 10, 20)]
    rows += [(f'{m} (init)', kt([(base[a]['fitness_scores'] or {}).get(m) for a in archs])) for m in ZC]
    print(f"{'signal':38} KT vs 200-ep acc")
    for n, v in rows:
        print(f'{n:38} {v:.3f}')
    print('\nwithin the 200-ep run: KT of the epoch-N signal vs the final accuracy')
    es = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200]
    curves = {m: [kt([g[a]['fitness_scores'].get(f'{m}@e{e}') for a in archs]) for e in es] for m in ['early_stop', 'sotl_e', 'sotl', 'lc_pfn', 'lce_m']}
    print(f"{'epoch':12}" + ''.join(f'{e:>6}' for e in es))
    for m, c in curves.items():
        print(f'{m:12}' + ''.join(f'{v:>6.2f}' for v in c))
    with open(os.path.join(args.out, 'sph_partB_metrics.csv'), 'w') as f:
        f.write('signal,kt_vs_200ep\n' + ''.join(f'{n},{v:.4f}\n' for n, v in rows))
        f.write('within_run_signal,' + ','.join(f'e{e}' for e in es) + '\n' + ''.join(f'{m},' + ','.join(f'{v:.4f}' for v in c) + '\n' for m, c in curves.items()))
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, c in curves.items():
        ax.plot(es, c, marker='o', label=m)
    for n, v, st in [('20-ep label (seed 42)', rows[0][1], dict(color='k', ls='--')), ('nap2 sph @31', rows[3][1], dict(color='C3', ls='--'))]:
        ax.axhline(v, label=n, lw=1.2, **st)
    ax.set_xscale('log'); ax.set_xlabel('epoch N of the 200-epoch schedule (log)'); ax.set_ylabel('Kendall tau vs 200-epoch accuracy')
    ax.set_title(f'Spherical CIFAR-100, {len(archs)} archs: how early does a signal rank the final accuracy?'); ax.grid(alpha=.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, 'sph_partB_epochN.png'), dpi=130)
    print('wrote', os.path.join(args.out, 'sph_partB_epochN.png'))
    # 50-epoch cosine schedule as a cheaper label: same 50 archs, seed 42
    g50 = {}
    for f in glob.glob(os.path.join(args.dir, 'gt50_e50_chunk*.json')):
        g50.update({k: v for k, v in json.load(open(f)).items() if not k.startswith('_')})
    both = sorted(set(g50) & set(g))
    if both:
        a50 = np.array([g50[a]['valid_acc'] for a in both]); a200 = np.array([g[a]['valid_acc'] for a in both])
        print(f'\n50-ep schedule vs 200-ep ({len(both)} archs): acc mean {a50.mean():.1f} vs {a200.mean():.1f}; '
              f'KT {kendalltau(a50, a200).correlation:.3f}  rho {spearmanr(a50, a200).correlation:.3f}; '
              f'per-arch time {np.mean([g50[a]["time_s"] for a in both])/60:.0f} min')


if __name__ == '__main__':
    main()
