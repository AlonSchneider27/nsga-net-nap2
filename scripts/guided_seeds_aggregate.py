#!/usr/bin/env python3
"""Aggregate guided-run metrics over search seeds: mean and std per (target, method, predictor).

Reuses the per-run metrics of guided_summary_html.analyse (pick@k, oracle@k, unique ratio,
fidelity KT, top-10% KT, best visited) and writes a CSV plus a small self-contained HTML
with per-target tables (mean ± std, n seeds) and a pick@k chart with error bars.

    python scripts/guided_seeds_aggregate.py --root data/research_v2/guided --seeds 42,123,456,789 \
        --gt data/nb201_nats_gt.json --out ~/Downloads/research_v2/analysis/guided/seeds_aggregate
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guided_summary_html import analyse, KEY, NAME, KS, METHOD_ORDER  # noqa: E402
from compare_guided_runs import random_baseline  # noqa: E402

METRICS = ['unique_ratio', 'pick@1', 'pick@5', 'pick@10', 'pick@20', 'oracle@20', 'gap@20', 'best_visited', 'fid_kt', 'fid_kt_top10',
           'visited_flops', 'visited_params', 'pick1_flops', 'pick1_params', 'top20_flops', 'top20_params',
           'kt_score_flops', 'kt_score_params', 'kt_gt_flops_visited', 'kt_within_flops_q',
           'pick_capq', 'oracle_capq', 'pick_caph', 'oracle_caph', 'pick_capf', 'oracle_capf',
           'front_n', 'front_flops_min', 'front_flops_max', 'front_best_gt', 'front_mean_gt', 'front_regret', 'hv_ratio']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='<...>/guided containing seed_<S>/ trees')
    ap.add_argument('--seeds', default='42,123,456,789')
    ap.add_argument('--gt', required=True)
    ap.add_argument('--out', required=True, help='output directory')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    os.makedirs(args.out, exist_ok=True)

    gt_all = {a: v for a, v in json.load(open(args.gt)).items() if not a.startswith('_')}
    GT = {ds: {a: v[KEY[ds]] for a, v in gt_all.items()} for ds in KEY}
    opt = {ds: round(max(GT[ds].values()), 2) for ds in KEY}
    rb = {ds: random_baseline(GT[ds], 620) for ds in KEY}

    import re
    ARCH_RE = re.compile(r"arch_str='([^']+)'")
    NB_FLO = {a: v['flop'] for a, v in gt_all.items()}
    space = {ds: {'flops_mean': float(np.mean(list(NB_FLO.values()))), 'params_mean': float(np.mean([v['params'] for v in gt_all.values()])),
                  'kt_gt_flops': float(kendalltau(list(NB_FLO.values()), [GT[ds][a] for a in NB_FLO]).correlation),
                  'kt_gt_params': float(kendalltau([gt_all[a]['params'] for a in NB_FLO], [GT[ds][a] for a in NB_FLO]).correlation)} for ds in KEY}
    # whole-space true accuracy/FLOPs front (NB-201 FLOPs; only reference that needs the table)
    space_front = {}
    for ds in KEY:
        pts = sorted(((NB_FLO[a], GT[ds][a]) for a in NB_FLO)); best = -1; fr = []
        for f, g in pts:
            if g > best: best = g; fr.append((f, g))
        space_front[ds] = fr

    def kt(x, y):
        return float(kendalltau(x, y).correlation) if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else float('nan')

    def hv(points, ref):
        """2-D hypervolume of a (flops, gt) front: maximise gt, minimise flops; ref = (flops_max, gt_min)."""
        pts = sorted(set((f, g) for f, g in points if f <= ref[0] and g >= ref[1])); area = 0.0; best = ref[1]
        for f, g in pts[::-1]:
            pass
        # sweep flops descending: each point adds (ref_f - f) * (g - best_so_far_gt) for g above the running max from the right? simpler: sort by flops asc and accumulate
        pts = sorted(pts); prev_f = None; cur = ref[1]; area = 0.0
        # staircase: for ascending flops the attainable gt is the running max; integrate (ref_f - f) slices
        xs = [f for f, _ in pts] + [ref[0]]; running = ref[1]; prev = pts[0][0] if pts else ref[0]
        for i, (f, g) in enumerate(pts):
            nxt = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
            running = max(running, g)
            area += (nxt - f) * (running - ref[1])
        return area

    def size_metrics(r, run_dir, ds):
        """Sizes from the GA logs (summary.json flops / param_size_mb), fronts from final_pop.json."""
        s = json.load(open(os.path.join(run_dir, 'summary.json')))
        logged = {}
        for aid in sorted(s['architectures'], key=int):
            a = s['architectures'][aid]; m = ARCH_RE.search(a.get('genotype', ''))
            if m and m.group(1) not in logged:
                logged[m.group(1)] = (a.get('flops'), a.get('param_size_mb'))
        A = r['_archs']; sc = r['_scores']; g = r['_gt']
        fl = np.array([logged.get(a, (np.nan, np.nan))[0] for a in A], dtype=float)
        pa = np.array([logged.get(a, (np.nan, np.nan))[1] for a in A], dtype=float)
        ok = ~np.isnan(fl); A2 = [a for a, o in zip(A, ok) if o]; sc2, g2, fl2, pa2 = sc[ok], g[ok], fl[ok], pa[ok]
        by_score = np.argsort(-sc2)
        q = np.quantile(fl2, [0.25, 0.5, 0.75]); bins = np.digitize(fl2, q); within = []
        for b in range(4):
            m = bins == b
            if m.sum() >= 10:
                v = kt(sc2[m], g2[m])
                if not np.isnan(v): within.append(v)
        r.update({'visited_flops': float(fl2.mean()), 'visited_params': float(pa2.mean()),
                  'pick1_flops': float(fl2[by_score[0]]), 'pick1_params': float(pa2[by_score[0]]),
                  'top20_flops': float(fl2[by_score[:20]].mean()), 'top20_params': float(pa2[by_score[:20]].mean()),
                  'kt_score_flops': kt(sc2, fl2), 'kt_score_params': kt(sc2, pa2), 'kt_gt_flops_visited': kt(g2, fl2),
                  'kt_within_flops_q': float(np.mean(within)) if within else float('nan')})
        # capped picks: best-scored visited arch with logged FLOPs <= cap, vs the visited oracle under the same cap
        # caps = quarter / half / full of the dataset's max logged FLOPs (IN16 inputs are 16x16, so its FLOPs are ~4x smaller)
        capmax = {'c10': 200.0, 'c100': 200.0, 'in16': 50.0}[ds]
        for name, frac in (('q', 0.125), ('h', 0.25), ('f', 0.5)):
            cap = capmax * frac; m = fl2 <= cap
            if m.sum() >= 1:
                r[f'pick_cap{name}'] = float(g2[m][np.argmax(sc2[m])]); r[f'oracle_cap{name}'] = float(g2[m].max())
            else:
                r[f'pick_cap{name}'] = float('nan'); r[f'oracle_cap{name}'] = float('nan')
        # final front (score x FLOPs Pareto set of the final population) evaluated in GT space
        fp_path = os.path.join(run_dir, 'final_pop.json')
        front = []
        if os.path.exists(fp_path):
            fp = json.load(open(fp_path))
            for e in fp['population']:
                if e.get('on_pareto_front') and e.get('arch_str') in GT[ds]:
                    front.append((float(e['F'][1]), GT[ds][e['arch_str']]))
        gt_pts = list(zip(fl2.tolist(), g2.tolist()))
        ref = (float(max(f for f, _ in gt_pts)), float(min(gv for _, gv in gt_pts)))
        hv_front = hv(front, ref) if front else float('nan'); hv_oracle = hv(gt_pts, ref)
        # constrained regret of the front vs the visited oracle (same FLOPs or less)
        regs = []
        for f, gv in front:
            m = fl2 <= f + 1e-9
            if m.any(): regs.append(float(g2[m].max() - gv))
        r.update({'front_n': len(front), 'front_flops_min': float(min(f for f, _ in front)) if front else float('nan'),
                  'front_flops_max': float(max(f for f, _ in front)) if front else float('nan'),
                  'front_best_gt': float(max(gv for _, gv in front)) if front else float('nan'),
                  'front_mean_gt': float(np.mean([gv for _, gv in front])) if front else float('nan'),
                  'front_regret': float(np.mean(regs)) if regs else float('nan'),
                  'hv_ratio': float(hv_front / hv_oracle) if (front and hv_oracle > 0) else float('nan'),
                  '_front': sorted(front)})
        return r

    cells = {}  # (target, predictor, method) -> list of row dicts (one per seed)
    for seed in seeds:
        base = os.path.join(args.root, f'seed_{seed}')
        for ds in KEY:
            for d in sorted(glob.glob(os.path.join(base, 'in_dataset', ds, 'search-*'))):
                r = size_metrics(analyse(d, ds, ds, GT[ds]), d, ds); r['seed'] = seed
                cells.setdefault((ds, ds, r['method']), []).append(r)
        for d in sorted(glob.glob(os.path.join(base, 'cross_dataset', '*', 'search-*'))):
            pair = d.split(os.sep)[-2]; src, tgt = pair.split('_to_')
            r = size_metrics(analyse(d, tgt, src, GT[tgt]), d, tgt); r['seed'] = seed
            cells.setdefault((tgt, src, r['method']), []).append(r)

    rows = []
    for (tgt, pred, method), rs in cells.items():
        row = {'target': tgt, 'predictor': pred, 'method': method, 'n_seeds': len(rs), 'seeds': ' '.join(str(r['seed']) for r in rs)}
        rep = next((r for r in rs if r['seed'] == 42), rs[0]); row['_front42'] = rep.get('_front', []); row['_front_seed'] = rep['seed']
        for m in METRICS:
            vals = np.array([r[m] for r in rs if r.get(m) is not None and not (isinstance(r[m], float) and np.isnan(r[m]))], dtype=float)
            row[f'{m}_mean'] = round(float(vals.mean()), 3) if len(vals) else None
            row[f'{m}_std'] = round(float(vals.std(ddof=1)), 3) if len(vals) > 1 else None
        row['vs_random_mean'] = round(row['pick@1_mean'] - rb[tgt]['mean_best'], 2) if row['pick@1_mean'] is not None else None
        rows.append(row)
    rows.sort(key=lambda r: (r['target'], r['predictor'] != r['target'], METHOD_ORDER.index(r['method']) if r['method'] in METHOD_ORDER else 99, r['predictor']))
    fields = [k for k in rows[0].keys() if not k.startswith('_')]
    with open(os.path.join(args.out, 'guided_seeds_aggregate.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

    def ms(r, m, nd=2):
        if r[f'{m}_mean'] is None:
            return 'n/a'
        s = r[f'{m}_std']
        return f"{r[f'{m}_mean']:.{nd}f}" + (f" ± {s:.{nd}f}" if s is not None else '')
    html = ['<!DOCTYPE html><html><head><meta charset="utf-8"><title>Guided NAS — seeds aggregate</title>',
            '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>',
            '<style>body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f7f7f9;color:#222}header{background:#1f3a5f;color:#fff;padding:14px 24px}header h1{margin:0;font-size:20px}header p{margin:4px 0 0;font-size:13px}'
            '.card{background:#fff;border:1px solid #e1e4ea;border-radius:8px;padding:14px 16px;margin:16px 24px}table{border-collapse:collapse;font-size:13px;width:100%}th,td{border:1px solid #e5e7eb;padding:5px 7px;text-align:right;white-space:nowrap}th{background:#f0f2f5}td:first-child,td:nth-child(2){text-align:left}td.best{font-weight:700;color:#0b6b2e}.small{font-size:12px;color:#555}dl{font-size:13px}dt{font-weight:600;margin-top:6px}dd{margin:0}</style></head><body>',
            f'<header><h1>Method-guided NAS on NAS-Bench-201 — aggregate over search seeds {", ".join(map(str, seeds))}</h1>'
            '<p>Mean ± standard deviation across seeds (n = number of seeds with a completed run). Same runs and definitions as the per-seed pages: 620 evaluations, --epochs 0, '
            'NATS 200-epoch test accuracy as ground truth, nap2 = 75-mb single-dataset predictors (seed-42 models) at budget 5 x 75 mb.</p></header>',
            '<div class="card"><dl><dt>Pick@k</dt><dd>mean ground truth of the k architectures the method scores highest (k=1 is the deploy choice); Oracle@20 = true best 20 among visited; Gap@20 = Oracle − Pick.</dd>'
            '<dt>vs random</dt><dd>Pick minus the mean best of 620 random architectures (1,000 draws); negative = worse than blind search.</dd>'
            '<dt>KT (all) / KT (top 10%)</dt><dd>Kendall tau of the method score vs ground truth over the visited archs, overall and within the best decile by ground truth.</dd>'
            '<dt>Unique ratio</dt><dd>unique architectures / 620 (convergence diagnostic).</dd><dt>Green</dt><dd>best mean in the column (direction-aware).</dd></dl></div>']
    cols = [('unique_ratio', 'Unique ratio', 3, 0), ('pick@1', 'Pick@1', 2, 1), ('pick@5', 'Pick@5', 2, 1), ('pick@10', 'Pick@10', 2, 1), ('pick@20', 'Pick@20', 2, 1),
            ('oracle@20', 'Oracle@20', 2, 1), ('gap@20', 'Gap@20', 2, -1), ('best_visited', 'Best visited', 2, 1), ('fid_kt', 'KT (all)', 3, 1), ('fid_kt_top10', 'KT (top 10%)', 3, 1)]
    for tgt in KEY:
        for cross in (False, True):
            sub = [r for r in rows if r['target'] == tgt and ((r['predictor'] != tgt) if cross else (r['predictor'] == tgt))]
            if not sub:
                continue
            title = f'{NAME[tgt]} — cross-dataset nap2 (predictor → {tgt})' if cross else f'{NAME[tgt]} — in-dataset'
            best = {}
            for m, _, _, d in cols:
                if d:
                    vals = [r[f'{m}_mean'] for r in sub if r[f'{m}_mean'] is not None]
                    if vals:
                        best[m] = max(vals) if d > 0 else min(vals)
            html.append(f'<div class="card"><h2 style="font-size:16px;margin:0 0 6px">{title}</h2><p class="small">optimum {opt[tgt]}, random-620 mean best {rb[tgt]["mean_best"]:.2f} (5–95%: {rb[tgt]["p05"]:.2f}–{rb[tgt]["p95"]:.2f})</p><div style="overflow-x:auto"><table><thead><tr><th>method</th><th>predictor</th><th>n</th>'
                        + ''.join(f'<th>{lab}</th>' for _, lab, _, _ in cols) + '<th>Pick@1 vs random</th></tr></thead><tbody>')
            for r in sub:
                html.append(f"<tr><td>{r['method']}</td><td>{r['predictor'] if (cross or r['method']=='nap2') else '—'}</td><td>{r['n_seeds']}</td>"
                            + ''.join(f"<td{' class=best' if r[f'{m}_mean'] is not None and best.get(m) == r[f'{m}_mean'] else ''}>{ms(r, m, nd)}</td>" for m, _, nd, _ in cols)
                            + f"<td>{r['vs_random_mean']:+.2f}</td></tr>")
            html.append('</tbody></table></div></div>')
    # ---- size analysis (FLOPs / params) ----
    scols = [('visited_flops', 'visited FLOPs (M)', 1, 0), ('visited_params', 'visited params (M)', 3, 0), ('pick1_flops', 'pick@1 FLOPs', 1, 0),
             ('pick1_params', 'pick@1 params', 3, 0), ('top20_flops', 'top-20 FLOPs', 1, 0), ('kt_score_flops', 'KT(score, FLOPs)', 3, 0),
             ('kt_score_params', 'KT(score, params)', 3, 0), ('kt_gt_flops_visited', 'KT(GT, FLOPs) visited', 3, 0),
             ('fid_kt', 'KT(score, GT)', 3, 1), ('kt_within_flops_q', 'KT(score, GT) within FLOPs quartiles', 3, 1)]
    html.append('<div class="card"><h2 style="font-size:16px;margin:0 0 6px">Size analysis: FLOPs and parameters</h2><dl>'
                '<dt>Data source</dt><dd>FLOPs and parameter counts are the values logged by the GA runs themselves (summary.json: flops = MFLOPs measured on the built network at the dataset\'s input size; param_size_mb = parameters in millions). Only the whole-space references use the NB-201 table (its params are identical to ours; its FLOPs count differently by ~3%, rank correlation 0.97).</dd>'
                '<dt>visited FLOPs / params</dt><dd>mean logged FLOPs (M) and parameters (M) of the architectures each search visited; compare with the whole-space means to see whether the guidance drifts toward large or small networks.</dd>'
                '<dt>pick@1 / top-20 size</dt><dd>size of the deploy pick and mean size of the method\'s top-20 shortlist.</dd>'
                '<dt>KT(score, FLOPs), KT(score, params)</dt><dd>Kendall tau between the method\'s score and network size over the visited archs: the method\'s size bias. For reference, KT(GT, FLOPs) is the true size-accuracy relation on the same visited set, and the whole-space value is given per target.</dd>'
                '<dt>KT(score, GT) within FLOPs quartiles</dt><dd>fidelity after controlling for size: the visited archs are split into four FLOPs quartiles and KT(score, GT) is averaged within them. A method whose fidelity collapses here mostly ranks by size; one that keeps it carries information beyond size.</dd></dl></div>')
    for tgt in KEY:
        sp = space[tgt]
        for cross in (False, True):
            sub = [r for r in rows if r['target'] == tgt and ((r['predictor'] != tgt) if cross else (r['predictor'] == tgt))]
            if not sub:
                continue
            title = f'{NAME[tgt]} — size analysis, ' + ('cross-dataset nap2' if cross else 'in-dataset')
            html.append(f'<div class="card"><h2 style="font-size:16px;margin:0 0 6px">{title}</h2><p class="small">whole space: mean FLOPs {sp["flops_mean"]:.1f} M, mean params {sp["params_mean"]:.3f} M, KT(GT, FLOPs) = {sp["kt_gt_flops"]:.3f}, KT(GT, params) = {sp["kt_gt_params"]:.3f}</p>'
                        '<div style="overflow-x:auto"><table><thead><tr><th>method</th><th>predictor</th><th>n</th>' + ''.join(f'<th>{lab}</th>' for _, lab, _, _ in scols) + '</tr></thead><tbody>')
            for r in sub:
                html.append(f"<tr><td>{r['method']}</td><td>{r['predictor'] if (cross or r['method']=='nap2') else '—'}</td><td>{r['n_seeds']}</td>" + ''.join(f'<td>{ms(r, m, nd)}</td>' for m, _, nd, _ in scols) + '</tr>')
            html.append('</tbody></table></div></div>')
    # chart: size bias vs fidelity (in-dataset, mean over seeds)
    d3 = []
    for tgt in KEY:
        sub = [r for r in rows if r['target'] == tgt and r['predictor'] == tgt]
        d3.append({'type': 'scatter', 'mode': 'markers+text', 'name': NAME[tgt], 'x': [r['kt_score_flops_mean'] for r in sub], 'y': [r['fid_kt_mean'] for r in sub],
                   'text': [r['method'] for r in sub], 'textposition': 'top center', 'marker': {'size': 9}})
    html.append('<div class="card"><h2 style="font-size:16px;margin:0 0 6px">Size bias vs fidelity (in-dataset, mean over seeds)</h2>'
                '<p class="small">x = KT(score, FLOPs): how strongly the method\'s score tracks network size; y = KT(score, GT). Points near the diagonal rank mostly by size; points high and left carry information beyond size.</p><div id="c3" style="height:440px"></div></div>'
                f'<script>Plotly.newPlot("c3", {json.dumps(d3)}, {{margin:{{t:10}}, xaxis:{{title:"KT(score, FLOPs)", range:[-0.1,1]}}, yaxis:{{title:"KT(score, ground truth)", range:[0,0.9]}}, shapes:[{{type:"line",x0:0,y0:0,x1:0.9,y1:0.9,line:{{dash:"dot",color:"#999",width:1}}}}]}}, {{responsive:true}});</script>')
    # ---- bi-objective: score and FLOPs together ----
    bcols = [('front_n', 'front size', 0, 0), ('front_flops_min', 'front FLOPs min', 1, 0), ('front_flops_max', 'front FLOPs max', 1, 0),
             ('front_best_gt', 'front best GT', 2, 1), ('front_mean_gt', 'front mean GT', 2, 1), ('front_regret', 'front regret', 2, -1), ('hv_ratio', 'HV ratio', 3, 1),
             ('pick_capq', 'pick GT, FLOPs ≤ 25 (IN16: 6)', 2, 1), ('oracle_capq', 'oracle ≤ 25 (6)', 2, 0), ('pick_caph', 'pick GT, FLOPs ≤ 50 (12.5)', 2, 1), ('oracle_caph', 'oracle ≤ 50 (12.5)', 2, 0),
             ('pick_capf', 'pick GT, FLOPs ≤ 100 (25)', 2, 1), ('oracle_capf', 'oracle ≤ 100 (25)', 2, 0)]
    html.append('<div class="card"><h2 style="font-size:16px;margin:0 0 6px">Score and FLOPs together: what the bi-objective GA actually delivers</h2>'
                '<p class="small">NSGA-II minimises (−method score, FLOPs). Its product is the final Pareto front in (score, FLOPs); the question is how good that front is once the score is replaced by the ground truth. All FLOPs are the values logged by the runs.</p><dl>'
                '<dt>front size / FLOPs range</dt><dd>architectures on the final front (non-dominated in score vs FLOPs among the last population) and the FLOPs span they cover.</dd>'
                '<dt>front best / mean GT</dt><dd>ground truth of the best front architecture and the mean over the front: the quality of the trade-off set the search hands back.</dd>'
                '<dt>front regret</dt><dd>for each front architecture, the best ground truth among ALL visited architectures with the same or fewer FLOPs, minus the front architecture\'s ground truth; averaged over the front. 0 = at every cost level the front holds the best architecture the search ever saw. This is the cleanest "score + FLOPs" quality measure: it penalises both ranking errors and a front that sits in the wrong size region.</dd>'
                '<dt>HV ratio</dt><dd>hypervolume (accuracy vs FLOPs) of the final front in ground-truth space divided by the hypervolume of the visited-set oracle front (same reference point); 1 = the front is as good as the best possible front from what was visited.</dd>'
                '<dt>pick GT under a FLOPs cap</dt><dd>ground truth of the highest-scored visited architecture with logged FLOPs ≤ 25 / 50 / 100 M on CIFAR (≤ 6 / 12.5 / 25 M on ImageNet16-120, whose 16×16 inputs make all FLOPs ~4× smaller): what you would deploy under a compute budget, next to the oracle under the same cap.</dd></dl></div>')
    for tgt in KEY:
        for cross in (False, True):
            sub = [r for r in rows if r['target'] == tgt and ((r['predictor'] != tgt) if cross else (r['predictor'] == tgt))]
            if not sub:
                continue
            best = {}
            for m, _, _, d in bcols:
                if d:
                    vals = [r[f'{m}_mean'] for r in sub if r[f'{m}_mean'] is not None]
                    if vals: best[m] = max(vals) if d > 0 else min(vals)
            title = f'{NAME[tgt]} — score × FLOPs, ' + ('cross-dataset nap2' if cross else 'in-dataset') + ' (mean ± std over seeds)'
            html.append(f'<div class="card"><h2 style="font-size:16px;margin:0 0 6px">{title}</h2><div style="overflow-x:auto"><table><thead><tr><th>method</th><th>predictor</th><th>n</th>'
                        + ''.join(f'<th>{lab}</th>' for _, lab, _, _ in bcols) + '</tr></thead><tbody>')
            for r in sub:
                html.append(f"<tr><td>{r['method']}</td><td>{r['predictor'] if (cross or r['method']=='nap2') else '—'}</td><td>{r['n_seeds']}</td>"
                            + ''.join(f"<td{' class=best' if r[f'{m}_mean'] is not None and best.get(m) == r[f'{m}_mean'] else ''}>{ms(r, m, nd)}</td>" for m, _, nd, _ in bcols) + '</tr>')
            html.append('</tbody></table></div></div>')
    # chart: final fronts in GT space (seed 42), in-dataset, with the whole-space true front (NB-201 FLOPs) as reference
    for tgt in KEY:
        sub = [r for r in rows if r['target'] == tgt and r['predictor'] == tgt]
        tr = []
        for r in sub:
            fr = r['_front42']
            if fr: tr.append({'type': 'scatter', 'mode': 'lines+markers', 'name': r['method'], 'x': [f for f, _ in fr], 'y': [g for _, g in fr], 'marker': {'size': 6}})
        sf = space_front[tgt]
        tr.append({'type': 'scatter', 'mode': 'lines', 'name': 'whole-space true front (NB-201 FLOPs)', 'x': [f for f, _ in sf], 'y': [g for _, g in sf], 'line': {'color': '#000', 'dash': 'dot', 'width': 1}})
        html.append(f'<div class="card"><h2 style="font-size:16px;margin:0 0 6px">{NAME[tgt]} — final fronts in ground-truth space (seed {sub[0]["_front_seed"] if sub else 42}, in-dataset)</h2>'
                    '<p class="small">Each line: the architectures on a method\'s final (score, FLOPs) front, plotted as logged FLOPs vs ground-truth accuracy. The dotted line is the best accuracy attainable at each FLOPs level anywhere in the space. A good method\'s front hugs the dotted line across the FLOPs range.</p>'
                    f'<div id="fr-{tgt}" style="height:420px"></div></div><script>Plotly.newPlot("fr-{tgt}", {json.dumps(tr)}, {{margin:{{t:10}}, xaxis:{{title:"FLOPs (M, logged)"}}, yaxis:{{title:"ground-truth accuracy"}}, legend:{{font:{{size:11}}}}}}, {{responsive:true}});</script>')
    html.append('__BIFINDINGS__')
    html.append('__FINDINGS__')
    # charts (in-dataset): pick@1 minus random-620 best; gap@20 = oracle@20 - pick@20 (mean ± std over seeds)
    d1, d2 = [], []
    for tgt in KEY:
        sub = [r for r in rows if r['target'] == tgt and r['predictor'] == tgt]
        d1.append({'type': 'bar', 'name': NAME[tgt], 'x': [r['method'] for r in sub], 'y': [r['vs_random_mean'] for r in sub],
                   'error_y': {'type': 'data', 'array': [r['pick@1_std'] or 0 for r in sub], 'visible': True}})
        d2.append({'type': 'bar', 'name': NAME[tgt], 'x': [r['method'] for r in sub], 'y': [r['gap@20_mean'] for r in sub],
                   'error_y': {'type': 'data', 'array': [r['gap@20_std'] or 0 for r in sub], 'visible': True}})
    html.append('<div class="card"><h2 style="font-size:16px;margin:0 0 6px">Pick@1 minus random-620 mean best, in-dataset (mean ± std over seeds; clipped at −8)</h2>'
                '<p class="small">Above 0 = the deploy pick beats the best of 620 random architectures on average.</p><div id="c1" style="height:400px"></div></div>'
                '<div class="card"><h2 style="font-size:16px;margin:0 0 6px">Gap@20 = Oracle@20 − Pick@20, in-dataset (mean ± std over seeds; clipped at 12)</h2>'
                '<p class="small">How much the method\'s top-20 shortlist loses against the true best 20 of the same visited set; 0 = perfect ranking at the top.</p><div id="c2" style="height:400px"></div></div>'
                f'<script>Plotly.newPlot("c1", {json.dumps(d1)}, {{barmode:"group", margin:{{t:10}}, yaxis:{{title:"accuracy points", range:[-8,1.5]}}, shapes:[{{type:"line",xref:"paper",x0:0,x1:1,y0:0,y1:0,line:{{color:"#000",width:1}}}}]}}, {{responsive:true}});'
                f'Plotly.newPlot("c2", {json.dumps(d2)}, {{barmode:"group", margin:{{t:10}}, yaxis:{{title:"accuracy points", range:[0,12]}}}}, {{responsive:true}});</script>')
    html.append('</body></html>')
    findings = os.environ.get('SIZE_FINDINGS_HTML', ''); bif = os.environ.get('BI_FINDINGS_HTML', '')
    open(os.path.join(args.out, 'guided_seeds_aggregate.html'), 'w').write('\n'.join(html).replace('__FINDINGS__', findings).replace('__BIFINDINGS__', bif))
    print(f'wrote {args.out}: {len(rows)} cells')
    print('whole space:', {ds: {k: round(v, 3) for k, v in sp.items()} for ds, sp in space.items()})
    for r in rows:
        if r['predictor'] == r['target']:
            print(f"SIZE {r['target']:5} {r['method']:11} visitedFLOPs {ms(r,'visited_flops',1)} pick1FLOPs {ms(r,'pick1_flops',1)} top20FLOPs {ms(r,'top20_flops',1)} "
                  f"KT(s,FLOPs) {ms(r,'kt_score_flops',3)} KT(s,par) {ms(r,'kt_score_params',3)} KT(GT,FLOPs)vis {ms(r,'kt_gt_flops_visited',3)} KTwithinQ {ms(r,'kt_within_flops_q',3)} KT(s,GT) {ms(r,'fid_kt',3)}")
    for r in rows:
        if r['predictor'] == r['target']:
            print(f"BI {r['target']:5} {r['method']:11} front n {ms(r,'front_n',0)} FLOPs {ms(r,'front_flops_min',1)}-{ms(r,'front_flops_max',1)} bestGT {ms(r,'front_best_gt')} meanGT {ms(r,'front_mean_gt')} regret {ms(r,'front_regret')} HV {ms(r,'hv_ratio',3)} capQ {ms(r,'pick_capq')}/{ms(r,'oracle_capq')} capH {ms(r,'pick_caph')}/{ms(r,'oracle_caph')} capF {ms(r,'pick_capf')}/{ms(r,'oracle_capf')}")
    for r in rows:
        if r['predictor'] == r['target'] or r['method'] == 'nap2':
            print(f"{r['target']:5} {r['method']:11} pred={r['predictor']:5} n={r['n_seeds']}  pick@1 {ms(r,'pick@1')}  pick@20 {ms(r,'pick@20')}  oracle@20 {ms(r,'oracle@20')}  KT {ms(r,'fid_kt',3)}  KTtop {ms(r,'fid_kt_top10',3)}  vsRand@1 {r['vs_random_mean']:+.2f}")


if __name__ == '__main__':
    main()
