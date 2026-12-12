#!/usr/bin/env python3
"""Presentation report: the five core metrics of the nap2-guided GA budget sweep (steps 1-31, lookup runs).

Reads the per-run CSVs written by guided_lut_aggregate.py and writes one clean HTML page (large fonts, one row
per metric, one panel per dataset, 4-seed mean with ±1 std band). Optional SoTL-E overlay at epoch budgets.

    .venv/bin/python scripts/guided_lut_report5.py --analysis ~/Downloads/research_v2/analysis/guided_lut \
        --gt data/nb201_nats_gt.json --out ~/Downloads/research_v2/analysis/guided_lut/nap2_sweep_report.html
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guided_summary_html import KEY, NAME  # noqa: E402
from compare_guided_runs import random_baseline  # noqa: E402

MB_PER_EPOCH = {'c10': 157, 'c100': 157, 'in16': 593}
INTERVAL = 75
METRICS = [
    ('pick@10', 'Pick@10', 'Mean ground-truth accuracy (%) of the 10 architectures the method scores highest. The shortlist quality. Higher is better.'),
    ('gap@10', 'Gap@10', 'Oracle@10 minus pick@10: how much the ranking errors cost, in accuracy points, on the same visited set. Lower is better.'),
    ('fid_kt_top10', 'KT top-10%', 'Kendall tau between score and ground truth within the best 10% of visited architectures: ranking quality where picking happens. Higher is better.'),
    ('front_regret', 'Front regret', 'Mean over the final Pareto front (score x FLOPs) of: best visited accuracy at the same or lower FLOPs minus the front point. Lower is better.'),
    ('kt_score_flops', 'Size bias: KT(score, FLOPs)', 'Kendall tau between the score and logged FLOPs on the visited set. Grey line = the true KT between accuracy and FLOPs on the same set. Closer to the grey line is better.'),
]
HIGHER = {'pick@10': True, 'gap@10': False, 'fid_kt_top10': True, 'front_regret': False, 'kt_score_flops': None}


def agg(rows, key, col):
    """rows -> {key_value: (mean, std, n)} of col."""
    out = {}
    for k in sorted({r[key] for r in rows}):
        v = np.array([float(r[col]) for r in rows if r[key] == k and r[col] not in ('', 'nan')], dtype=float)
        v = v[~np.isnan(v)]
        out[k] = (float(v.mean()), float(v.std()), int(len(v))) if len(v) else (None, None, 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', required=True)
    ap.add_argument('--gt', default='data/nb201_nats_gt.json')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs = list(csv.DictReader(open(os.path.join(args.analysis, 'guided_lut_runs.csv'))))
    base = list(csv.DictReader(open(os.path.join(args.analysis, 'guided_lut_baseline_runs.csv'))))
    for r in runs + base:
        r['gap@10'] = str(float(r['oracle@10']) - float(r['pick@10']))
        r['step'] = int(r.get('step') or 0); r['epoch'] = int(r.get('epoch') or 0)
    gt_all = {a: v for a, v in json.load(open(args.gt)).items() if not a.startswith('_')}
    rb = {ds: random_baseline({a: v[KEY[ds]] for a, v in gt_all.items()}, 620)['mean_best'] for ds in KEY}

    D = {'name': NAME, 'mbpe': MB_PER_EPOCH, 'interval': INTERVAL, 'rb': rb, 'metrics': METRICS, 'higher': HIGHER,
         'nap2': {}, 'base': {}, 'kt_gt_flops': {}, 'summary': {}}
    BASELINES = ['sotl_e', 'sotl', 'early_stop', 'lce_m', 'lc_pfn', 'synflow', 'grad_norm', 'snip']
    for ds in KEY:
        rs = [r for r in runs if r['tgt'] == ds and r['pred'] == ds]
        D['nap2'][ds] = {m: {str(k): v for k, v in agg(rs, 'step', m).items()} for m, _, _ in METRICS}
        D['kt_gt_flops'][ds] = agg(rs, 'tgt', 'kt_gt_flops_visited')[ds][0]
        D['base'][ds] = {}
        for meth in BASELINES:
            bs = [r for r in base if r['tgt'] == ds and r['method'] == meth]
            if bs:
                D['base'][ds][meth] = {m: {str(k): v for k, v in agg(bs, 'epoch', m).items()} for m, _, _ in METRICS}
        s = {}
        for m, _, _ in METRICS:
            series = D['nap2'][ds][m]; vals = [series[str(k)][0] for k in range(1, 32)]
            best = (max if HIGHER[m] else min)(vals) if HIGHER[m] is not None else None
            s[m] = {'s1': vals[0], 's5': vals[4], 's31': vals[30], 'best': best,
                    'best_step': (vals.index(best) + 1) if best is not None else None}
        D['summary'][ds] = s
    n_seeds = len({r['seed'] for r in runs})
    D['n_seeds'] = n_seeds
    html = HTML.replace('__DATA__', json.dumps(D))
    open(args.out, 'w').write(html)
    print('wrote', args.out)


HTML = r'''<!doctype html><html><head><meta charset="utf-8"><title>nap2 budget sweep: core metrics</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
body{font-family:-apple-system,"Helvetica Neue",Helvetica,Arial,sans-serif;margin:0;background:#fff;color:#1a1a1a;font-size:18px;line-height:1.45}
.wrap{max-width:1480px;margin:0 auto;padding:28px 32px 60px}
h1{font-size:30px;margin:0 0 6px}h2{font-size:24px;margin:44px 0 4px;padding-top:18px;border-top:2px solid #e5e5e5}
.sub{color:#555;font-size:17px;margin:0 0 10px}.expl{font-size:17px;color:#333;margin:0 0 14px;max-width:1200px}
.row{display:flex;gap:16px;flex-wrap:wrap}.p{flex:1 1 440px;min-width:420px;max-width:600px;height:390px}
table{border-collapse:collapse;font-size:17px;margin:10px 0 6px}th,td{border:1px solid #ddd;padding:7px 12px;text-align:right}
th{background:#f4f4f4;font-weight:600}td:first-child,th:first-child{text-align:left}
.best{font-weight:700;color:#0a6}
.bar{position:sticky;top:0;z-index:5;background:#fafafa;border:1px solid #e3e3e3;border-radius:8px;padding:10px 14px;margin:8px 0 6px;font-size:17px}
.secbar{background:#fafafa;border:1px solid #e3e3e3;border-radius:8px;padding:8px 14px;margin:4px 0 10px;font-size:17px}
.bar label,.secbar label{margin-right:18px;white-space:nowrap}.bar input,.secbar input{transform:scale(1.25);margin-right:6px}
button.rst{font-size:16px;padding:4px 14px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer;margin-left:6px}button.rst:hover{background:#eee}
.lg{font-size:16px;color:#444;margin:6px 0 0}
.p.fs{position:fixed;top:8px;left:16px;right:16px;bottom:12px;z-index:50;width:auto!important;max-width:none!important;height:auto!important;background:#fff;padding:0}
body.hasfs::before{content:"";position:fixed;inset:0;background:#fff;z-index:40}
.fsbar{display:none;position:fixed;top:12px;left:24px;z-index:60}.fsbar button{font-size:17px;padding:6px 18px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
body.hasfs .fsbar{display:block}
.legend{font-size:16px;color:#444;margin:4px 0 0}
.k{display:inline-block;width:26px;height:4px;vertical-align:middle;margin:0 6px 0 2px;border-radius:2px}
</style></head><body><div class="wrap">
<h1>nap2-guided GA: core metrics vs training budget</h1>
<p class="sub" id="hdr"></p>
<p class="expl">Each panel: nap2 with the in-dataset predictor, scored from the 31-step lookup tables, run through the same NSGA-II search (620 evaluations, objectives: score and FLOPs). x axis = nap2 budget in snapshots (one snapshot = 75 mini-batches of 256). Lines are the mean over search seeds, bands are ±1 standard deviation. Ground truth = NATS-Bench 200-epoch accuracy, seed-averaged.</p>
<p class="expl">Toggles: <b>SoTL-E</b> overlays the strongest baseline at epoch budgets (epoch = 157 mb on CIFAR, 593 mb on IN16, placed at the equivalent snapshot count). <b>All baselines</b> adds SoTL, Early-stop, LCE-m, LC-PFN and the budget-free SynFlow / GradNorm / SNIP. With an overlay on, the y axis is zoomed to nap2's range and off-scale points are clipped. Each plot has zoom / pan / reset / save buttons in its top-right corner; <b>Reset</b> redraws a section at its default view.</p>
<div class="bar" id="topbar"></div>
<div class="fsbar"><button onclick="exitFs()">Exit full screen (Esc)</button></div>
<h2>Summary</h2>
<p class="expl">nap2 at step 1, step 5 (the live-run budget) and step 31, and the best step per metric. Green = best value in the row.</p>
<div id="summary"></div>
<div id="sections"></div>
</div>
<script>
const D=__DATA__;const T=['c10','c100','in16'];const COL={c10:'#1f77b4',c100:'#e8710a',in16:'#c0392b'};const STEPS=[...Array(31).keys()].map(i=>i+1);
document.getElementById('hdr').textContent=`Lookup-table runs only. ${D.n_seeds} search seeds per cell. Datasets: CIFAR-10, CIFAR-100, ImageNet16-120.`;
function fmt(v,m){return v==null?'n/a':(m==='pick@10'||m==='gap@10'||m==='front_regret')?v.toFixed(2):v.toFixed(3);}
function summary(){let h='';D.metrics.forEach(([m,label])=>{h+=`<table><tr><th style="min-width:200px">${label}</th><th>step 1</th><th>step 5</th><th>step 31</th><th>best</th><th>at step</th></tr>`;
 T.forEach(t=>{const s=D.summary[t][m];const cells=[s.s1,s.s5,s.s31];const hi=D.higher[m];let bi=-1;if(hi!==null){bi=cells.indexOf(hi?Math.max(...cells):Math.min(...cells));}
  h+=`<tr><td>${D.name[t]}</td>`+cells.map((v,i)=>`<td class="${i===bi?'best':''}">${fmt(v,m)}</td>`).join('')+`<td>${s.best==null?'—':fmt(s.best,m)}</td><td>${s.best_step==null?'—':s.best_step}</td></tr>`;});h+='</table>';});
 document.getElementById('summary').innerHTML=h;}
function series(src,t,m,xs){const o=src[t][m];const mu=xs.map(k=>o[String(k)]?o[String(k)][0]:null),sd=xs.map(k=>o[String(k)]?o[String(k)][1]:null);return {mu,sd};}
const BLABEL={sotl_e:'SoTL-E',sotl:'SoTL',early_stop:'Early-stop',lce_m:'LCE-m',lc_pfn:'LC-PFN',synflow:'SynFlow (budget-free)',grad_norm:'GradNorm (budget-free)',snip:'SNIP (budget-free)'};
const BSTYLE={sotl_e:['#2c3e50','dash','square'],sotl:['#16a085','dash','diamond'],early_stop:['#8e44ad','dot','circle'],lce_m:['#7f6000','dashdot','triangle-up'],lc_pfn:['#d63384','longdash','cross'],synflow:['#7f8c8d','dot',null],grad_norm:['#b7950b','dot',null],snip:['#e67e22','dot',null]};
function addBase(tr,t,m,meth){const o=(D.base[t]||{})[meth];if(!o)return;const [col,dash,sym]=BSTYLE[meth];const ser=o[m];const eps=Object.keys(ser).map(Number).sort((a,b)=>a-b);
 if(eps.length===1&&eps[0]===0){const v=ser['0'][0];if(v==null)return;tr.push({x:[1,31],y:[v,v],name:meth+' (budget-free)',mode:'lines',line:{color:col,dash:dash,width:2},hovertemplate:meth+': %{y:.3f}<extra></extra>'});return;}
 const e2=eps.filter(e=>e>0);const xs=e2.map(e=>e*D.mbpe[t]/D.interval);const keep=xs.map((x,i)=>x<=31.5?i:-1).filter(i=>i>=0);
 tr.push({x:keep.map(i=>xs[i]),y:keep.map(i=>ser[String(e2[i])][0]),name:meth,mode:'lines+markers',marker:{size:7,symbol:sym},line:{color:col,dash:dash,width:2.5},text:keep.map(i=>'epoch '+e2[i]),hovertemplate:'%{text}: %{y:.3f}<extra>'+meth+'</extra>'});}
function dashCss(d){return d==='dash'?'dashed':(d==='dot'?'dotted':'dashed');}
const S={ov:false,others:false,bands:true};
function legendHtml(){const ms=[...(S.ov?['sotl_e']:[]),...(S.others?['sotl','early_stop','lce_m','lc_pfn','synflow','grad_norm','snip']:[])];
 let h='<div class="lg">'+T.map(t=>`<span class="k" style="background:${COL[t]}"></span>${D.name[t]} (nap2)`).join(' &nbsp; ')+' &nbsp; <span class="k" style="background:#999"></span>reference (random-620 best / true KT(acc, FLOPs))';
 if(ms.length)h+='<br>'+ms.map(m=>`<span class="k" style="background:none;border-top:3px ${dashCss(BSTYLE[m][1])} ${BSTYLE[m][0]};height:0"></span>${BLABEL[m]}`).join(' &nbsp; ');
 return h+'</div>';}
function barHtml(scope){return `<label><input type="checkbox" class="tg" data-k="ov" ${S.ov?'checked':''}> SoTL-E overlay</label>`+
 `<label><input type="checkbox" class="tg" data-k="others" ${S.others?'checked':''}> all baselines overlay</label>`+
 `<label><input type="checkbox" class="tg" data-k="bands" ${S.bands?'checked':''}> ±1 std bands</label>`+
 `<button class="rst" data-scope="${scope}">Reset ${scope==='all'?'all plots':'section'}</button>`+legendHtml();}
function wire(el){el.querySelectorAll('input.tg').forEach(i=>i.onchange=e=>{S[e.target.dataset.k]=e.target.checked;drawFit();});
 el.querySelectorAll('button.rst').forEach(b=>b.onclick=()=>drawFit());}
function draw(){const ov=S.ov,others=S.others,bands=S.bands;const tb=document.getElementById('topbar');tb.innerHTML=barHtml('all');wire(tb);const root=document.getElementById('sections');root.innerHTML='';
 D.metrics.forEach(([m,label,expl])=>{const h2=document.createElement('h2');h2.textContent=label;root.appendChild(h2);const p=document.createElement('p');p.className='expl';p.textContent=expl;root.appendChild(p);
  const sb=document.createElement('div');sb.className='secbar';sb.innerHTML=barHtml(label);root.appendChild(sb);wire(sb);
  const row=document.createElement('div');row.className='row';root.appendChild(row);
  T.forEach(t=>{const d=document.createElement('div');d.className='p';row.appendChild(d);const tr=[];const {mu,sd}=series(D.nap2,t,m,STEPS);
   if(bands)tr.push({x:[...STEPS,...STEPS.slice().reverse()],y:[...mu.map((v,i)=>v+sd[i]),...mu.map((v,i)=>v-sd[i]).reverse()],fill:'toself',fillcolor:COL[t]+'26',line:{color:'transparent'},hoverinfo:'skip',showlegend:false});
   tr.push({x:STEPS,y:mu,name:'nap2',mode:'lines+markers',marker:{size:5},line:{color:COL[t],width:3},text:STEPS.map(s=>(s*D.interval/D.mbpe[t]).toFixed(2)+' epochs'),hovertemplate:'step %{x} (%{text}): %{y:.3f}<extra>nap2</extra>'});
   if(m==='pick@10')tr.push({x:[1,31],y:[D.rb[t],D.rb[t]],name:'random-620 best',mode:'lines',line:{color:'#999',dash:'dot',width:2},hoverinfo:'skip'});
   if(m==='kt_score_flops')tr.push({x:[1,31],y:[D.kt_gt_flops[t],D.kt_gt_flops[t]],name:'true KT(acc, FLOPs)',mode:'lines',line:{color:'#999',dash:'dot',width:2},hoverinfo:'skip'});
   if(ov)addBase(tr,t,m,'sotl_e');
   if(others)['sotl','early_stop','lce_m','lc_pfn','synflow','grad_norm','snip'].forEach(b=>addBase(tr,t,m,b));
   const lay={title:{text:D.name[t],font:{size:20}},font:{size:15},margin:{t:48,l:64,r:14,b:56},
    xaxis:{title:{text:'nap2 step (x75 mini-batches)',font:{size:15}},tickmode:'array',tickvals:STEPS.filter(s=>s%2===1),tickfont:{size:13},range:[0.5,31.5],minor:{dtick:1,showgrid:true,gridcolor:'#f0f0f0'}},
    yaxis:{title:{text:label,font:{size:15}}},showlegend:false};
   if(ov||others){const lo=Math.min(...mu.map((v,i)=>v-(sd[i]||0))),hi=Math.max(...mu.map((v,i)=>v+(sd[i]||0)));const pad=Math.max((hi-lo)*0.6,1e-6);
    let ylo=lo-pad,yhi=hi+pad;if(m==='pick@10'){ylo=Math.min(ylo,D.rb[t]-pad*0.3);yhi=Math.max(yhi,D.rb[t]+pad*0.3);}lay.yaxis.range=[ylo,yhi];}
   Plotly.newPlot(d,tr,lay,{responsive:true,displayModeBar:true,displaylogo:false,modeBarButtons:[[FS_BTN,'zoom2d','pan2d','resetScale2d','toImage']],toImageButtonOptions:{format:'png',scale:2,filename:'nap2_'+m+'_'+t}});});});}
function fit(){document.querySelectorAll('.js-plotly-plot').forEach(d=>Plotly.Plots.resize(d));}
const FS_ICON={width:24,height:24,path:'M3 3h7v2H5v5H3V3zm11 0h7v7h-2V5h-5V3zM3 14h2v5h5v2H3v-7zm16 0h2v7h-7v-2h5v-5z'};
function enterFs(gd){exitFs();gd.classList.add('fs');document.body.classList.add('hasfs');Plotly.Plots.resize(gd);}
function exitFs(){const cur=document.querySelector('.p.fs');if(!cur)return;cur.classList.remove('fs');document.body.classList.remove('hasfs');Plotly.Plots.resize(cur);}
function toggleFs(gd){gd.classList.contains('fs')?exitFs():enterFs(gd);}
document.addEventListener('keydown',e=>{if(e.key==='Escape')exitFs();});
const FS_BTN={name:'fullscreen',title:'Full screen on / off (Esc exits)',icon:FS_ICON,click:toggleFs};
function drawFit(){draw();requestAnimationFrame(fit);setTimeout(fit,300);}
summary();drawFit();window.addEventListener('resize',fit);
</script></body></html>'''


if __name__ == '__main__':
    main()
