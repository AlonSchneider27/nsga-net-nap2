"""Final guided-search table (Alon 2026-12-13): nap2 (= nap2 + lc40i) vs the 8 baselines, in-dataset and cross-dataset, search seeds 42/123/456/789.
nap2 is shown twice: mean of the 4 predictor seeds, and the single best predictor seed (one seed for all 9 cells). LC baselines at 375 mb (nap2's budget) and 500 mb.
A baseline has one value per target, so its in-dataset and cross-dataset entries are the same runs. Metrics and code as in p24_compare.py.
Usage: python fg_table.py   -> experiments/final_guided/table.md"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, "/home/alonshn/newNSGA/nsga-net-nap2/scripts")
from guided_summary_html import analyse, KEY  # noqa
H = "/home/alonshn/newNSGA/sh_files/nap2_ablation"; E = "/home/alonshn/newNSGA/experiments/nap2_ablation"; RV = "/home/alonshn/newNSGA/research_v2/guided"
GT_ALL = {a: v for a, v in json.load(open("/home/alonshn/newNSGA/nsga-net-nap2/data/nb201_nats_gt.json")).items() if not a.startswith("_")}
ARCH_RE = re.compile(r"arch_str='([^']+)'")

def done_dir(pattern):  # latest search-* dir that finished (a requeued run leaves a partial dir behind)
    ds = [d for d in sorted(glob.glob(pattern)) if os.path.exists(f"{d}/summary.json") and os.path.exists(f"{d}/final_pop.json")]
    return ds[-1] if ds else None

def hv(points, ref):
    pts = sorted(set((f, g) for f, g in points if f <= ref[0] and g >= ref[1])); running = ref[1]; area = 0.0
    for i, (f, g) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else ref[0]; running = max(running, g); area += (nxt - f) * (running - ref[1])
    return area

def front_metrics(run_dir, r, GT):
    s = json.load(open(os.path.join(run_dir, "summary.json"))); logged = {}
    for aid in sorted(s["architectures"], key=int):
        a = s["architectures"][aid]; m = ARCH_RE.search(a.get("genotype", ""))
        if m and m.group(1) not in logged: logged[m.group(1)] = a.get("flops")
    fl = np.array([logged.get(a, np.nan) for a in r["_archs"]], dtype=float); ok = ~np.isnan(fl)
    fl2, g2 = fl[ok], r["_gt"][ok]
    fp = json.load(open(os.path.join(run_dir, "final_pop.json")))
    front = [(float(e["F"][1]), GT[e["arch_str"]]) for e in fp["population"] if e.get("on_pareto_front") and e.get("arch_str") in GT]
    gt_pts = list(zip(fl2.tolist(), g2.tolist())); ref = (max(f for f, _ in gt_pts), min(g for _, g in gt_pts))
    regs = [float(g2[fl2 <= f + 1e-9].max() - gv) for f, gv in front if (fl2 <= f + 1e-9).any()]
    return {"front_n": len(front), "front_best_gt": max(g for _, g in front), "front_mean_gt": float(np.mean([g for _, g in front])),
            "front_regret": float(np.mean(regs)), "hv_ratio": hv(front, ref) / hv(gt_pts, ref), "visited_flops": float(fl2.mean())}

FG = "/home/alonshn/newNSGA/experiments/final_guided"
DS = ("c10", "c100", "in16"); SEEDS = (42, 123, 456, 789); PS = (42, 123, 456, 789); LC = ("sotl", "sotl_e", "early_stop", "lce_m", "lc_pfn"); ZC = ("synflow", "grad_norm", "snip")
OCT = RV + "/seed_{s}/in_dataset/{t}/search-{t}_{m}_s5_e0_seed{s}-*"
def pattern(kind, m, src, t, s):
    if kind == "nap2": return f"{FG if t == 'in16' else E}/{'nap2_lc40i' if t == 'in16' else 'p15'}/lc40i_p{m}/{src}_to_{t}/steps_5/seed_{s}/search-*"
    if kind == "375": return f"{FG}/baselines_iv75/{m}/{t}/seed_{s}/search-*"
    if kind == "500" and t == "in16": return f"{FG}/baselines_iv100/{m}/{t}/seed_{s}/search-*"
    if kind == "zc" and t == "in16": return f"{FG}/baselines/{m}/{t}/seed_{s}/search-*"
    return OCT.format(s=s, t=t, m=m)
R = {}; problems = []
def load(kind, m, src, t, s, GT):
    d = done_dir(pattern(kind, m, src, t, s))
    if d is None: problems.append(f"missing {kind} {m} {src}->{t} s{s}"); return
    r = analyse(d, t, src, GT); r.update(front_metrics(d, r, GT)); r['pick@15'] = float(r['_gt'][np.argsort(-r['_scores'])[:15]].mean()); R[(kind, m, src, t, s)] = r
    log = open(f"{d}/log.txt").read(); a = re.search(r"pop_size=(\d+), n_gens=(\d+), n_offspring=(\d+).*?epochs=(\d+)", log)
    if not a or a.groups() != ("40", "30", "20", "0"): problems.append(f"GA settings {a and a.groups()} in {d}")
    if kind in ("375", "500"):
        b = set(re.findall(r"fitness\[\w+\] = @(\d+)mb", log))
        if b != {kind}: problems.append(f"budget {b} expected {kind} in {d}")
    if t == "in16" and "ImageNet16-120_clean" not in log[:6000]: problems.append(f"in16 run not on clean images: {d}")
for t in DS:
    GT = {a: v[KEY[t]] for a, v in GT_ALL.items()}
    for s in SEEDS:
        for src in DS:
            for p in PS: load("nap2", p, src, t, s, GT)
        for m in LC: load("375", m, t, t, s, GT); load("500", m, t, t, s, GT)
        for m in ZC: load("zc", m, t, t, s, GT)
C = ("pick@1", "pick@5", "pick@10", "pick@15", "pick@20", "best_visited", "fid_kt", "fid_kt_top10", "front_best_gt", "front_regret"); LOWER = ("front_regret",); K3 = ("fid_kt", "fid_kt_top10")
def per_seed(row, block, t, c):   # value per search seed (nap2: averaged over its predictor seeds and, in cross, over the 2 sources)
    kind, ms = row; srcs = [t] if (block == "in" or kind != "nap2") else [d for d in DS if d != t]
    return np.array([np.mean([R[(kind, m, a, t, s)][c] for m in ms for a in srcs]) for s in SEEDS])
def cell(row, block, t, c): return per_seed(row, block, t, c) if t != "avg" else np.mean([per_seed(row, block, d, c) for d in DS], axis=0)
P_ALL = {p: {b: float(np.mean(cell(("nap2", (p,)), b, "avg", "pick@10"))) for b in ("in", "cross")} for p in PS}
allc = {p: (3 * v["in"] + 6 * v["cross"]) / 9 for p, v in P_ALL.items()}; BEST = max(allc, key=allc.get)
NM = {"lce_m": "lce"}      # our lce_m is NASLib's LCE, not LCE-m (2026-12-16)
ROWS = [("nap2, mean of 4 predictor seeds", ("nap2", PS)), (f"nap2, best predictor seed ({BEST})", ("nap2", (BEST,)))] + [(f"{NM.get(m, m)} @375", ("375", (m,))) for m in LC] + [(m, ("zc", (m,))) for m in ZC] + [(f"{NM.get(m, m)} @500", ("500", (m,))) for m in LC]
f_ = lambda x, c: f"{x:.3f}" if c in K3 else f"{x:.2f}"
md = ["# Final guided-search table: nap2 (= nap2 + lc40i, 375 mb) vs 8 baselines", "", f"{len(R)} runs (expected 300). GA 620 evaluations; GT = NATS 200-epoch test accuracy; mean +- sd over the 4 search seeds.",
      "Baselines need no predictor, so the same runs appear in the in-dataset and the cross-dataset columns. Cross = mean of the two other sources.", "",
      "Predictor seed chosen by pick@10 over all 9 cells (that is, on the test metric itself): " + ", ".join(f"{p}: {allc[p]:.2f} (in {P_ALL[p]['in']:.2f}, cross {P_ALL[p]['cross']:.2f})" for p in PS), ""]
md += ["PROBLEMS: " + "; ".join(problems) if problems else "Checks passed: GA settings, baseline budgets (375 / 500), clean in16 images in every in16 run.", ""]
H_ = "| method | " + " | ".join(f"{b} {t}" for b in ("in", "cross") for t in DS + ("avg",)) + " |"
for c in C:
    md += [f"## {c}" + (" (lower is better)" if c in LOWER else ""), "", H_, "|---|" + "---|" * 8]
    for nm, row in ROWS: md.append(f"| {nm} | " + " | ".join(f"{f_(np.mean(v), c)} +-{f_(np.std(v, ddof=1), c)}" for b in ("in", "cross") for t in DS + ("avg",) for v in [cell(row, b, t, c)]) + " |")
    md.append("")
md += ["# nap2 (mean of 4 predictor seeds) minus each baseline, paired by search seed: mean +- standard error, n = 4 search seeds", ""]
for c in ("pick@1", "pick@5", "pick@10", "pick@15", "pick@20", "best_visited", "front_regret"):
    md += [f"## {c}", "", H_, "|---|" + "---|" * 8]
    for nm, row in ROWS[2:]:
        md.append(f"| vs {nm} | " + " | ".join(f"{np.mean(v):+.2f} +-{np.std(v, ddof=1) / 2:.2f}" for b in ("in", "cross") for t in DS + ("avg",) for v in [cell(ROWS[0][1], b, t, c) - cell(row, b, t, c)]) + " |")
    md.append("")
md += ["# pick@10 per cross cell and predictor seed (mean of 4 search seeds)", "", "| cell | " + " | ".join(f"seed {p}" for p in PS) + " |", "|---|" + "---|" * 4]
for t in DS:
    for a in DS: md.append(f"| {a} -> {t} | " + " | ".join(f"{np.mean([R[('nap2', p, a, t, s)]['pick@10'] for s in SEEDS]):.2f}" for p in PS) + " |")
open(f"{FG}/table.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
