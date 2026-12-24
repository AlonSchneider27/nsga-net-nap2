#!/usr/bin/env python3
"""Self-contained interactive HTML summary of the guided (method-driven) GA runs.

For every run (unique architectures, first evaluation kept) it computes pick@k
(mean ground truth of the k architectures the method scores highest), the
oracle counterpart (mean GT of the true best k among the visited archs), the
uniqueness ratio, fidelity Kendall tau (all visited archs and the top-10% GT
band), reach and regret, plus score-vs-GT scatter data and convergence curves,
and renders tabs per target dataset with sortable tables and Plotly charts.

    python scripts/guided_summary_html.py --runs data/research_v2/guided/seed_42 \
        --gt data/nb201_nats_gt.json --seed 42 --out summary_seed42_guided.html
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_guided_runs import load_run, dedupe_keep_first, random_baseline  # noqa: E402

KEY = {'c10': 'cifar10_test', 'c100': 'cifar100_test', 'in16': 'imagenet16_test'}
NAME = {'c10': 'CIFAR-10', 'c100': 'CIFAR-100', 'in16': 'ImageNet16-120'}
KS = [1, 5, 10, 20]
METHOD_ORDER = ['nap2', 'synflow', 'sotl_e', 'sotl', 'early_stop', 'lce_m', 'lc_pfn', 'grad_norm', 'snip']


def kt(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return round(float(kendalltau(x, y).correlation), 3)


def analyse(run_dir, target, predictor, gt):
    run = load_run(run_dir)
    method = run['method']
    uniq = [(a, s) for a, s in dedupe_keep_first(run['visited']) if s is not None and a in gt]
    scores = np.array([s for _, s in uniq]); g = np.array([gt[a] for a, _ in uniq])
    by_score = np.argsort(-scores); by_gt = np.argsort(-g)
    row = {'method': method, 'target': target, 'predictor': predictor, 'n_unique': len(uniq),
           'unique_ratio': round(len(uniq) / len(run['visited']), 3), 'best_visited': round(float(g.max()), 2),
           'fid_kt': kt(scores, g)}
    band = by_gt[:max(20, len(uniq) // 10)]
    row['fid_kt_top10'] = kt(scores[band], g[band])
    for k in KS:
        row[f'pick@{k}'] = round(float(g[by_score[:k]].mean()), 2)
        row[f'oracle@{k}'] = round(float(g[by_gt[:k]].mean()), 2)
        row[f'gap@{k}'] = round(row[f'oracle@{k}'] - row[f'pick@{k}'], 2)
    # convergence: best GT so far per evaluation (all 620, repeats included)
    best, curve = -1.0, []
    for a, _ in run['visited']:
        v = gt.get(a)
        if v is not None and v > best:
            best = v
        curve.append(round(best, 2))
    row['_curve'] = curve
    row['_scatter'] = {'score': [round(float(s), 5) for s in scores], 'gt': [round(float(v), 2) for v in g]}
    row['_archs'] = [a for a, _ in uniq]          # same order as _scatter (not serialized into the page)
    row['_scores'] = scores; row['_gt'] = g
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True, help='<...>/guided/seed_<S> with in_dataset/ and cross_dataset/')
    ap.add_argument('--gt', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    gt_all = {a: v for a, v in json.load(open(args.gt)).items() if not a.startswith('_')}
    GT = {ds: {a: v[KEY[ds]] for a, v in gt_all.items()} for ds in KEY}
    opt = {ds: round(max(GT[ds].values()), 2) for ds in KEY}
    rb = {ds: random_baseline(GT[ds], 620) for ds in KEY}

    rows = []
    for ds in KEY:
        for d in sorted(glob.glob(os.path.join(args.runs, 'in_dataset', ds, 'search-*'))):
            rows.append(analyse(d, ds, ds, GT[ds]))
    for d in sorted(glob.glob(os.path.join(args.runs, 'cross_dataset', '*', 'search-*'))):
        pair = d.split(os.sep)[-2]; src, tgt = pair.split('_to_')
        rows.append(analyse(d, tgt, src, GT[tgt]))
    rows.sort(key=lambda r: (r['target'], METHOD_ORDER.index(r['method']) if r['method'] in METHOD_ORDER else 99, r['predictor']))

    for r in rows:
        for k in ('_archs', '_scores', '_gt'):
            r.pop(k, None)
    payload = {'seed': args.seed, 'ks': KS, 'opt': opt, 'names': NAME,
               'random': {ds: {'mean': round(rb[ds]['mean_best'], 2), 'p05': round(rb[ds]['p05'], 2), 'p95': round(rb[ds]['p95'], 2)} for ds in KEY},
               'rows': rows}
    html = TEMPLATE.replace('__DATA__', json.dumps(payload, separators=(',', ':')))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, 'w').write(html)
    print(f'wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB), {len(rows)} runs')
    for r in rows:
        print(f"{r['target']:5} {r['method']:11} pred={r['predictor']:5} uniq={r['unique_ratio']:.2f} pick@1={r['pick@1']:.2f} pick@5={r['pick@5']:.2f} "
              f"pick@20={r['pick@20']:.2f} oracle@20={r['oracle@20']:.2f} KT={r['fid_kt']} KTtop10={r['fid_kt_top10']}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Guided NAS runs — seed __SEED__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f7f7f9;color:#222}
 header{background:#1f3a5f;color:#fff;padding:14px 24px}
 header h1{margin:0;font-size:20px} header p{margin:4px 0 0;font-size:13px;opacity:.9}
 .tabs{display:flex;gap:4px;padding:10px 24px 0;background:#e9ecf1}
 .tab{padding:8px 16px;border:1px solid #cfd4dc;border-bottom:none;border-radius:6px 6px 0 0;background:#dde2ea;cursor:pointer;font-size:14px}
 .tab.active{background:#fff;font-weight:600}
 .panel{display:none;padding:16px 24px} .panel.active{display:block}
 .card{background:#fff;border:1px solid #e1e4ea;border-radius:8px;padding:14px 16px;margin-bottom:16px}
 .card h2{font-size:16px;margin:0 0 8px} .card h3{font-size:14px;margin:12px 0 6px;color:#444}
 table{border-collapse:collapse;width:100%;font-size:13px} th,td{border:1px solid #e5e7eb;padding:5px 7px;text-align:right;white-space:nowrap}
 th{background:#f0f2f5;cursor:pointer;position:sticky;top:0} th:first-child,td:first-child,td:nth-child(2),td:nth-child(3),td:nth-child(4){text-align:left}
 td.best{font-weight:700;color:#0b6b2e} td.worst{color:#9a1b1b} tr:hover td{background:#f6f9ff}
 .legend{font-size:13px;line-height:1.45} .legend dt{font-weight:600;margin-top:6px} .legend dd{margin:0 0 2px 0}
 .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px} .small{font-size:12px;color:#555}
 .ref{display:inline-block;background:#eef3ff;border:1px solid #c9d6f5;border-radius:4px;padding:2px 8px;margin:2px 6px 2px 0;font-size:12px}
 details summary{cursor:pointer;font-weight:600;font-size:14px}
</style></head><body>
<header><h1>Method-guided NAS on NAS-Bench-201 — search seed __SEED__, 75-mb NAP2</h1>
<p>NSGA-II, 620 evaluations per run (pop 40, 20 offspring, 30 generations), <code>--epochs 0</code>: the guiding method's score replaces training.
Ground truth = NATS-Bench 200-epoch test accuracy, mean over trials. nap2 = Alon's 75-mb single-dataset predictors (seed-42 models), budget 5 snapshots = 375 mini-batches.
Learning-curve methods: one 500-mini-batch partial training; zero-cost proxies: one batch at init.</p></header>
<div class="tabs" id="tabs"></div>
<div id="panels"></div>
<script>
const D = __DATA__;
const KS = D.ks;
const COLS = [
 ['method','Method','The guiding method (its score is objective 1 of the GA; FLOPs is objective 2).'],
 ['predictor','Predictor','Dataset the nap2 model was trained on (for nap2 rows only; "—" otherwise).'],
 ['target','Target','Dataset the search runs on (and whose ground truth is used).'],
 ['n_unique','Unique','Distinct architectures among the 620 evaluations (first evaluation of each kept).'],
 ['unique_ratio','Unique ratio','Unique / 620. Low = the population converged and re-proposed known genomes; high = still exploring (or weak selection pressure).'],
 ['pick@1','Pick@1','Ground-truth accuracy of the single architecture the method scores highest = the deploy choice.'],
 ['pick@5','Pick@5 mean','Mean ground truth of the 5 highest-scored architectures (the method\'s shortlist).'],
 ['pick@10','Pick@10 mean','Mean ground truth of the 10 highest-scored architectures.'],
 ['pick@20','Pick@20 mean','Mean ground truth of the 20 highest-scored architectures.'],
 ['oracle@20','Oracle@20','Mean ground truth of the TRUE best 20 among the visited architectures = the ceiling a perfect ranker would reach on the same visited set.'],
 ['gap@20','Gap@20','Oracle@20 − Pick@20: what the method\'s ranking loses on its own visited set (0 = perfect top-20).'],
 ['best_visited','Best visited','Highest ground truth among all visited architectures (search reach, independent of the ranking).'],
 ['vs_random','Pick@1 vs random','Pick@1 minus the mean best of 620 random architectures (1,000 draws). Negative = worse than blind search.'],
 ['regret','Regret','Space optimum − Pick@1.'],
 ['fid_kt','KT (all)','Kendall tau between the method\'s score and ground truth over all visited architectures.'],
 ['fid_kt_top10','KT (top 10%)','Kendall tau restricted to the top 10% of visited architectures by ground truth: ranking quality where picking happens.'],
];
const HIGHER_BETTER = {pick:1, oracle:1, best_visited:1, vs_random:1, fid_kt:1, fid_kt_top10:1, unique_ratio:0, gap:-1, regret:-1};
const COLORS = {nap2:'#d62728',synflow:'#8c564b',sotl_e:'#1f77b4',sotl:'#17becf',early_stop:'#ff7f0e',lce_m:'#9467bd',lc_pfn:'#2ca02c',grad_norm:'#7f7f7f',snip:'#bcbd22'};
function label(r){ return r.predictor===r.target ? r.method : r.method+' ('+r.predictor+'→'+r.target+')'; }
function enrich(r){ r.vs_random = +(r['pick@1'] - D.random[r.target].mean).toFixed(2); r.regret = +(D.opt[r.target]-r['pick@1']).toFixed(2); return r; }
D.rows.forEach(enrich);
const groups = {c10: D.rows.filter(r=>r.target==='c10'&&r.predictor==='c10'), c100: D.rows.filter(r=>r.target==='c100'&&r.predictor==='c100'),
                in16: D.rows.filter(r=>r.target==='in16'&&r.predictor==='in16'), cross: D.rows.filter(r=>r.predictor!==r.target)};
const TITLES = {c10:'CIFAR-10', c100:'CIFAR-100', in16:'ImageNet16-120', cross:'Cross-dataset nap2 (predictor → target)'};
function fmt(v){ return v===null||v===undefined ? 'n/a' : (typeof v==='number' ? (Number.isInteger(v)? v : v.toFixed(v<2&&v>-2?3:2)) : v); }
function fmtc(col,v){ if(v===null||v===undefined) return 'n/a'; if(typeof v!=='number') return v; if(col==='n_unique') return v; return v.toFixed((col.startsWith('fid_kt')||col==='unique_ratio')?3:2); }
function better(col){ for (const k in HIGHER_BETTER) if (col.startsWith(k)) return HIGHER_BETTER[k]; return 0; }
function table(rows, id){
  const cols = COLS.filter(c => rows.some(r=>r[c[0]]!==undefined));
  let h = '<table id="'+id+'"><thead><tr>'+cols.map((c,i)=>'<th title="'+c[2].replace(/"/g,'&quot;')+'" onclick="sortT(\''+id+'\','+i+')">'+c[1]+'</th>').join('')+'</tr></thead><tbody>';
  const bestOf = {}, worstOf = {};
  cols.forEach(c=>{ const dir=better(c[0]); if(!dir) return; const vals=rows.map(r=>r[c[0]]).filter(v=>typeof v==='number'); if(!vals.length) return;
    bestOf[c[0]] = dir>0? Math.max(...vals): Math.min(...vals); worstOf[c[0]] = dir>0? Math.min(...vals): Math.max(...vals); });
  rows.forEach(r=>{ h+='<tr>'+cols.map(c=>{ let v=r[c[0]]; if(c[0]==='predictor'&&r.predictor===r.target&&r.method!=='nap2') v='—';
     const cls = (bestOf[c[0]]!==undefined && r[c[0]]===bestOf[c[0]])?' class="best"':((worstOf[c[0]]!==undefined && r[c[0]]===worstOf[c[0]])?' class="worst"':'');
     return '<td'+cls+' data-v="'+(typeof v==='number'?v:'')+'">'+fmtc(c[0],v)+'</td>'; }).join('')+'</tr>'; });
  return h+'</tbody></table>';
}
function ktTable(rows){ const sorted=[...rows].sort((a,b)=>(b.fid_kt||-9)-(a.fid_kt||-9)); const bestAll=Math.max(...rows.map(r=>r.fid_kt??-9)), bestTop=Math.max(...rows.map(r=>r.fid_kt_top10??-9));
  return '<h3>Kendall tau summary (sorted by KT all)</h3><table><thead><tr><th style="text-align:left">Run</th><th>n</th><th title="KT(score, GT) over all visited archs">KT (all)</th><th title="KT within the top 10% of visited archs by GT">KT (top 10%)</th><th title="KT (all) − KT (top 10%)">drop at the top</th></tr></thead><tbody>'
   + sorted.map(r=>'<tr><td style="text-align:left">'+label(r)+'</td><td>'+r.n_unique+'</td><td'+(r.fid_kt===bestAll?' class="best"':'')+'>'+fmt(r.fid_kt)+'</td><td'+(r.fid_kt_top10===bestTop?' class="best"':'')+'>'+fmt(r.fid_kt_top10)+'</td><td>'+((r.fid_kt!=null&&r.fid_kt_top10!=null)?(r.fid_kt-r.fid_kt_top10).toFixed(3):'n/a')+'</td></tr>').join('')
   + '</tbody></table><p class="small">KT = Kendall tau between the method\'s own score and the NATS ground truth. "Drop at the top" is how much the ranking quality falls when only the best decile is considered.</p>'; }
function colDefs(rows){ const cols=COLS.filter(c=>rows.some(r=>r[c[0]]!==undefined)); return '<details open><summary>Column definitions</summary><dl class="legend">'+cols.map(c=>'<dt>'+c[1]+'</dt><dd>'+c[2]+'</dd>').join('')+'</dl></details>'; }
function sortT(id, col){ const t=document.getElementById(id); const tb=t.tBodies[0]; const rows=[...tb.rows]; const asc = t.dataset.sc==col && t.dataset.dir!=='asc';
  rows.sort((a,b)=>{ const x=a.cells[col].dataset.v, y=b.cells[col].dataset.v; if(x!==''&&y!=='') return asc? x-y : y-x; return asc? a.cells[col].textContent.localeCompare(b.cells[col].textContent): b.cells[col].textContent.localeCompare(a.cells[col].textContent); });
  rows.forEach(r=>tb.appendChild(r)); t.dataset.sc=col; t.dataset.dir=asc?'asc':'desc'; }
function refs(ds){ const r=D.random[ds]; return '<span class="ref">space optimum '+D.opt[ds]+'</span><span class="ref">random-620 best: mean '+r.mean+' (5–95%: '+r.p05+'–'+r.p95+')</span>'; }
const LEGEND = `<details open><summary>How to read this page</summary><dl class="legend">
<dt>Pick@k mean</dt><dd>Take the k architectures the method itself scores highest and average their ground-truth accuracy. k=1 is the deploy choice; k=5/10/20 smooth its noise and describe the quality of the method's shortlist. This is the number that matters in practice.</dd>
<dt>Oracle@k</dt><dd>Same but using the true best k among the architectures the run visited: the ceiling for that run. Gap@k = Oracle − Pick: the price of the method's ranking errors on its own visited set.</dd>
<dt>Best visited vs Pick</dt><dd>A search can visit a great architecture (reach) and still not pick it (ranking). Both are shown; convergence curves show reach only.</dd>
<dt>Random-620</dt><dd>Reference for the same budget: draw 620 random architectures, keep the best, repeat 1,000 times. The gray band in the charts is its 5–95% range; inside the band = indistinguishable from blind search.</dd>
<dt>Unique ratio</dt><dd>Unique architectures / 620 evaluations. A convergence diagnostic, not a quality measure: fast convergence on the right region lowers it; a flat or noisy score raises it.</dd>
<dt>KT (all) / KT (top 10%)</dt><dd>Kendall tau between method score and ground truth over the visited architectures; the top-10% version restricts to the best decile by ground truth, i.e. where picking happens. A method can have a high overall KT and a low top-10% KT: it ranks the space well but not its top.</dd>
<dt>Score-vs-GT scatter</dt><dd>One point per visited architecture: x = the method's own score (its native scale), y = ground truth. The ideal is a monotone cloud; a flat or inverted top-right corner explains poor picks.</dd>
<dt>Colors</dt><dd>Green bold = best value in the column; red = worst (direction-aware: gaps and regret are better when small).</dd></dl></details>`;
const tabs=document.getElementById('tabs'), panels=document.getElementById('panels');
Object.keys(groups).forEach((g,i)=>{
  const t=document.createElement('div'); t.className='tab'+(i===0?' active':''); t.textContent=TITLES[g]; t.onclick=()=>show(g); t.id='tab-'+g; tabs.appendChild(t);
  const p=document.createElement('div'); p.className='panel'+(i===0?' active':''); p.id='panel-'+g;
  const rows=groups[g]; const ds = g==='cross'? null : g;
  p.innerHTML = '<div class="card">'+LEGEND+'</div>'
   + '<div class="card"><h2>'+TITLES[g]+' — '+rows.length+' runs</h2>'+(ds?refs(ds):['c10','c100','in16'].map(d=>'<div class="small"><b>'+D.names[d]+':</b> '+refs(d)+'</div>').join(''))+'<div style="overflow-x:auto">'+table(rows,'t-'+g)+'</div><p class="small">Click a header to sort.</p>'+colDefs(rows)+'</div>'
   + '<div class="card"><h2>Pick@k vs Oracle@k</h2><p class="small">Solid = Pick@k (mean GT of the method\'s top-k), dashed = Oracle@k (true best k among visited). The closer the solid line to its dashed twin, the better the ranking at the top.</p><div id="pk-'+g+'" style="height:420px"></div></div>'
   + (ds? '<div class="card"><h2>Convergence — best ground truth visited so far</h2><p class="small">Reach only (not the pick). Gray band = random-620 5–95%; dotted = space optimum. First 40 evaluations are the random initial population.</p><div id="cv-'+g+'" style="height:420px"></div></div>' : '')
   + '<div class="card"><h2>Method score vs ground truth</h2><p class="small">One point per visited architecture. Title shows KT over all points and within the top-10% band.</p><div class="grid" id="sc-'+g+'"></div>'+ktTable(rows)+'</div>';
  panels.appendChild(p);
});
function show(g){ document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active',t.id==='tab-'+g)); document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('active',p.id==='panel-'+g)); draw(g); }
const drawn={};
function draw(g){ if(drawn[g]) return; drawn[g]=1; const rows=groups[g]; const ds=g==='cross'?null:g;
  const tr=[]; rows.forEach(r=>{ const c=COLORS[r.method]||'#333'; const dash = r.predictor===r.target? 'solid' : (r.predictor==='c10'?'solid':(r.predictor==='c100'?'dot':'dashdot'));
    tr.push({x:KS,y:KS.map(k=>r['pick@'+k]),name:label(r)+' pick',mode:'lines+markers',line:{color:c,dash:dash},legendgroup:label(r)});
    tr.push({x:KS,y:KS.map(k=>r['oracle@'+k]),name:label(r)+' oracle',mode:'lines',line:{color:c,dash:'dash',width:1},legendgroup:label(r),showlegend:false,opacity:.6}); });
  Plotly.newPlot('pk-'+g,tr,{margin:{t:10},xaxis:{title:'k',tickvals:KS},yaxis:{title:'mean ground-truth accuracy of top-k'},legend:{font:{size:11}}},{responsive:true});
  if(ds){ const r=D.random[ds]; const ct=rows.map(x=>({y:x._curve,x:x._curve.map((_,i)=>i+1),name:label(x),mode:'lines',line:{color:COLORS[x.method]||'#333'}}));
    const lay={margin:{t:10},xaxis:{title:'evaluation'},yaxis:{title:'best ground truth so far'},shapes:[{type:'rect',xref:'paper',x0:0,x1:1,y0:r.p05,y1:r.p95,fillcolor:'gray',opacity:.18,line:{width:0}},{type:'line',xref:'paper',x0:0,x1:1,y0:D.opt[ds],y1:D.opt[ds],line:{dash:'dot',color:'#000',width:1}},{type:'line',xref:'paper',x0:0,x1:1,y0:r.mean,y1:r.mean,line:{dash:'dash',color:'gray',width:1}}],legend:{font:{size:11}}};
    Plotly.newPlot('cv-'+ds,ct,lay,{responsive:true}); }
  const grid=document.getElementById('sc-'+g); rows.forEach((x,i)=>{ const d=document.createElement('div'); d.id='sc-'+g+'-'+i; d.style.height='300px'; grid.appendChild(d);
    Plotly.newPlot(d.id,[{x:x._scatter.score,y:x._scatter.gt,mode:'markers',marker:{size:4,color:COLORS[x.method]||'#333',opacity:.55},hovertemplate:'score %{x}<br>GT %{y}<extra></extra>'}],
      {title:{text:label(x)+'  —  KT '+fmt(x.fid_kt)+' · top-10% KT '+fmt(x.fid_kt_top10),font:{size:12}},margin:{t:32,l:45,r:10,b:35},xaxis:{title:x.method+' score'},yaxis:{title:'ground truth'}},{responsive:true,displayModeBar:false}); });
}
draw('c10');
</script></body></html>"""
TEMPLATE = TEMPLATE.replace('__SEED__', '{seed}')


if __name__ == '__main__':
    # inject seed into the template before main() replaces __DATA__
    _args = [a for a in sys.argv[1:]]
    if '--seed' in _args:
        TEMPLATE = TEMPLATE.replace('{seed}', _args[_args.index('--seed') + 1])
    main()
