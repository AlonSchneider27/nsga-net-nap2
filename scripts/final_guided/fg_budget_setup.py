"""Final guided table at other budgets (Alon 2026-12-16: 2 and 8 snapshots): lc40i model dirs for K snapshots = the 5-snapshot dirs (same BiGRU, same AEs)
with source_first = mean / sd of the SOURCE's L_E over its first K windows (stored training losses of the predictor's data, no retraining).
Usage: python fg_budget_setup.py 2,8  -> <abl>/<src>/p15_models/lc40i_k<K>_s<seed> and fg_budget_models.txt (K predictor_seed src model_dir)"""
import glob, json, os, pickle, sys
import numpy as np
A = "/groups/giladkz_group/alonshn/NAPv2_assets"; P = f"{A}/ae_lognorm_seed42_snap75_abl"; PL = f"{A}/ae_lognorm_pipeline_snap75_abl"; IV = 75; lines = []
for src in ("c10", "c100", "in16"):
    L = [np.asarray(pickle.load(open(f, "rb"))["minibatch_losses"], dtype=np.float64) for f in sorted(glob.glob(f"{PL}/{src}/snapshots/*_sharpness.pkl"))]
    def stats(K):
        le = np.array([l[:K * IV].reshape(K, IV).sum(1) for l in L if l.size >= K * IV]); assert np.isfinite(le).all()
        return {"steps": K, "mean": float(le.mean()), "std": float(le.std())}, len(le)
    for seed in (42, 123, 456, 789):
        old = f"{P}/{src}/p15_models/lc40i_s{seed}"; j = json.load(open(f"{old}/lstm/model_hyper_params.json")); ref, n = stats(5)
        assert all(abs(ref[k] - j["sharpness_norm"]["source_first"][k]) < 1e-6 for k in ref), (src, seed, ref)      # K = 5 reproduces the stored numbers
        for K in (int(k) for k in sys.argv[1].split(",")):
            first, n = stats(K); js = dict(j); js["sharpness_norm"] = dict(j["sharpness_norm"], source_first=first); dst = f"{P}/{src}/p15_models/lc40i_k{K}_s{seed}"
            if not os.path.exists(dst):
                os.makedirs(f"{dst}/lstm"); os.symlink(os.path.realpath(f"{old}/ae"), f"{dst}/ae"); os.symlink(os.path.realpath(f"{old}/lstm/cp"), f"{dst}/lstm/cp")
                json.dump(js, open(f"{dst}/lstm/model_hyper_params.json", "w"), indent=1)
            assert json.load(open(f"{dst}/lstm/model_hyper_params.json")) == js and os.path.exists(f"{dst}/lstm/cp/model_state_cp/model.pt") and os.path.exists(f"{dst}/ae/weights/best_ae_model.pt")
            lines.append(f"{K} {seed} {src} {dst}")
            if seed == 42: print(src, "K", K, n, "archs", first, "| K=5:", ref)
open("/home/alonshn/newNSGA/sh_files/nap2_ablation/fg_budget_models.txt", "w").write("\n".join(sorted(lines, key=lambda l: int(l.split()[0]))) + "\n"); print(len(lines), "model dirs")
