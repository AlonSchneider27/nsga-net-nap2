"""Guided-search table at one other budget (Alon 2026-12-17): nap2 (= nap2 + lc40i) at K snapshots of 75 mb vs the 8 baselines, in- and cross-dataset.
Paired seeds: predictor seed = search seed (42/123/456/789), also for the 5-snapshot reference row. Zero-cost rows are the runs of table.md (they do not train).
Usage: python fg_budget_table.py <K = 2|8|12>   -> experiments/final_guided/table_k<K>.md"""
import sys
K = int(sys.argv[1]); MB = 75 * K
exec(open("/home/alonshn/newNSGA/sh_files/nap2_ablation/fg_table.py").read().split("\nFG = ")[0])   # imports, done_dir, front_metrics, GT
FG = "/home/alonshn/newNSGA/experiments/final_guided"
DS = ("c10", "c100", "in16"); SEEDS = (42, 123, 456, 789); ZC = ("synflow", "grad_norm", "snip")
LC = ("sotl", "early_stop", "lce_m") if K == 2 else ("sotl", "sotl_e", "early_stop", "lce_m", "lc_pfn")
def pattern(kind, m, src, t, s):
    if kind == "nap2" and m == 5: return f"{FG if t == 'in16' else E}/{'nap2_lc40i' if t == 'in16' else 'p15'}/lc40i_p{s}/{src}_to_{t}/steps_5/seed_{s}/search-*"
    if kind == "nap2": return f"{FG}/nap2_lc40i/lc40i_p{s}/{src}_to_{t}/steps_{m}/seed_{s}/search-*"
    if kind == "lc": return f"{FG}/baselines_iv75_k{K}/{m}/{t}/seed_{s}/search-*"
    if t == "in16": return f"{FG}/baselines/{m}/{t}/seed_{s}/search-*"
    return f"{RV}/seed_{s}/in_dataset/{t}/search-{t}_{m}_s5_e0_seed{s}-*"
R = {}; problems = []; bad = {t: [0, 0, 0] for t in DS}
def load(kind, m, src, t, s, GT):
    d = done_dir(pattern(kind, m, src, t, s))
    if d is None: problems.append(f"missing {kind} {m} {src}->{t} s{s}"); return
    r = analyse(d, t, src, GT); r.update(front_metrics(d, r, GT)); R[(kind, m, src, t, s)] = r
    if not np.isfinite(r["_scores"]).all(): problems.append(f"{(~np.isfinite(r['_scores'])).sum()} archs without a score in {d}")
    log = open(f"{d}/log.txt").read(); a = re.search(r"pop_size=(\d+), n_gens=(\d+), n_offspring=(\d+).*?epochs=(\d+)", log)
    if not a or a.groups() != ("40", "30", "20", "0"): problems.append(f"GA settings {a and a.groups()} in {d}")
    if kind == "lc":
        b = set(re.findall(r"fitness\[\w+\] = @(\d+)mb", log))
        if b != {str(MB)}: problems.append(f"budget {b} expected {MB} in {d}")
        if m == "lce_m":
            v = np.array([float(x) for x in re.findall(r"fitness\[lce_m\] = @\d+mb=(\S+)", log)]); bad[t][0] += len(v); bad[t][1] += int(((v < 0) | (v > 1)).sum()); bad[t][2] += int((v > 1).sum())
    if kind == "nap2":
        n = re.search(r"nap2_steps=(\d+)", log)
        if (n and int(n.group(1)) != m) or "snapshot interval=75 " not in log or "search_stats=init" not in log: problems.append(f"nap2 settings ({n and n.group(1)}) in {d}")
    if t == "in16" and "ImageNet16-120_clean" not in log[:6000]: problems.append(f"in16 run not on clean images: {d}")
for t in DS:
    GT = {a: v[KEY[t]] for a, v in GT_ALL.items()}
    for s in SEEDS:
        for src in DS:
            for k in (K, 5): load("nap2", k, src, t, s, GT)
        for m in LC: load("lc", m, t, t, s, GT)
        for m in ZC: load("zc", m, t, t, s, GT)
C = ("pick@1", "pick@5", "pick@10", "pick@20", "best_visited", "fid_kt", "fid_kt_top10", "front_best_gt", "front_regret"); K3 = ("fid_kt", "fid_kt_top10")
def per_seed(row, block, t, c):
    if t == "avg": return np.mean([per_seed(row, block, d, c) for d in DS], axis=0)
    srcs = [t] if (block == "in" or row[0] != "nap2") else [d for d in DS if d != t]
    return np.array([np.mean([R[(*row, a, t, s)][c] for a in srcs]) for s in SEEDS])
NM = {"lce_m": "lce (*)"}
ROWS = [(f"nap2 @{MB}", ("nap2", K))] + [(f"{NM.get(m, m)} @{MB}", ("lc", m)) for m in LC] + [(m, ("zc", m)) for m in ZC] + [("for reference: nap2 @375", ("nap2", 5))]
f_ = lambda x, c: f"{x:.3f}" if c in K3 else f"{x:.2f}"
COLS = [(b, t) for b in ("in", "cross") for t in DS + ("avg",)]
H_ = "| method | " + " | ".join(f"{b} {t}" for b, t in COLS) + " |\n|---|" + "---|" * 8
md = [f"# Guided search at {K} snapshots ({MB} mini-batches per architecture)", "", f"{len(R)} runs (expected {72 + 12 * len(LC) + 36}). GA 620 evaluations; GT = NATS 200-epoch test accuracy; mean +- sd over 4 search seeds; nap2 predictor seed = search seed.",
      "Baselines need no predictor: same runs in the in and cross columns. Cross = mean of the two other sources. Zero-cost methods do not train, so they have no budget.", ""]
md += ["PROBLEMS: " + "; ".join(problems) if problems else "Checks passed: GA settings, budgets, every architecture scored, clean in16 images.", ""]
if K == 2: md += ["SoTL-E = SoTL at this budget (less than one epoch), so it was not run separately. LC-PFN needs 5 points and has only 2: no value.", ""]
md += ["(*) LCE: predicted accuracies outside 0-1 (used as they are), and above 1: " + ", ".join(f"{t} {100 * b[1] / b[0]:.1f}% / {100 * b[2] / b[0]:.1f}%" for t, b in bad.items() if b[0]) + ".", ""]
for c in C:
    md += [f"## {c}" + (" (lower is better)" if c == "front_regret" else ""), "", H_]
    for nm, row in ROWS:
        md.append(f"| {nm} | " + " | ".join(f"{f_(v.mean(), c)} +-{f_(v.std(ddof=1), c)}" for b, t in COLS for v in [per_seed(row, b, t, c)]) + " |")
        if K == 2 and nm.startswith("lce"): md.append("| lc_pfn | " + " | ".join(["-"] * 8) + " |")
    md.append("")
md += [f"# nap2 @{MB} minus each row, paired by search seed: mean +- standard error, n = 4", ""]
for c in ("pick@1", "pick@5", "pick@10", "pick@20", "best_visited", "front_regret"):
    md += [f"## {c}", "", H_]
    for nm, row in ROWS[1:]: md.append(f"| vs {nm} | " + " | ".join(f"{v.mean():+.2f} +-{v.std(ddof=1) / 2:.2f}" for b, t in COLS for v in [per_seed(ROWS[0][1], b, t, c) - per_seed(row, b, t, c)]) + " |")
    md.append("")
md += ["# pick@10 per cell (mean of 4 seeds)", "", f"| cell | nap2 @{MB} | nap2 @375 |", "|---|---|---|"]
for t in DS:
    for a in DS: md.append(f"| {a} -> {t} | " + " | ".join(f"{np.mean([R[('nap2', k, a, t, s)]['pick@10'] for s in SEEDS]):.2f}" for k in (K, 5)) + " |")
open(f"{FG}/table_k{K}.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
