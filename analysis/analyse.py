"""Data checks and statistics for the road and bridge damage re-evaluation.

Reads inputs/ (copies of the Colab outputs) and writes analysis/outputs/ and
analysis/results_ledger.json. Every number quoted in the paper comes from the ledger."""
import os, json, datetime, itertools
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP, OUT = f"{ROOT}/inputs", f"{ROOT}/analysis/outputs"
TODAY = datetime.date.today().isoformat()
ORDER = ["EfficientNet-B1 (baseline)", "MobileNetV3-L (baseline)", "ResNet-152 (baseline)",
         "ConvNeXt V2-T", "EfficientNetV2-S", "Swin-T", "DINOv2 ViT-S/14", "MobileNetV4-M"]
SHORT = {m: m.replace(" (baseline)", "") for m in ORDER}
KEY = {m: SHORT[m].lower().replace(" ", "").replace("-", "").replace("/", "") for m in ORDER}
BASE = "EfficientNet-B1 (baseline)"
METRICS = ["accuracy", "precision", "recall", "f1", "auc", "mcc"]
N_IMG, K_FOLD, N_SEED = 820, 5, 3
N_TEST = N_IMG // K_FOLD           # 164 test images per fold
N_TRAINVAL = N_IMG - N_TEST        # 656 images used for training + inner validation

ledger = {}
def L(key, value, unit, n, desc, source):
    ledger[key] = {"value": value, "unit": unit, "n": n, "description": desc, "source": source, "date": TODAY}

fm = pd.read_csv(f"{INP}/fold_metrics.csv")
eff = pd.read_csv(f"{INP}/table4_efficiency.csv").set_index("model")
li = pd.read_csv(f"{INP}/li2026_table4.csv").set_index("model")
nb1 = pd.read_csv(f"{INP}/table1_notebook.csv").set_index("model")
nbstats = json.load(open(f"{INP}/stats_notebook.json"))
nem_nb = pd.read_csv(f"{INP}/table3_nemenyi_notebook.csv").set_index("model")

# ---------------- data checks ----------------
audit = []
audit.append(f"Rows: {len(fm)} (expected {len(ORDER)*K_FOLD*N_SEED})")
grid = fm.groupby(["model", "seed", "fold"]).size()
audit.append(f"Duplicate model-seed-fold keys: {(grid > 1).sum()}")
missing = [(m, s, f) for m in ORDER for s in range(N_SEED) for f in range(K_FOLD) if (m, s, f) not in grid.index]
audit.append(f"Missing model-seed-fold cells: {len(missing)}")
audit.append(f"Models in file: {sorted(fm.model.unique()) == sorted(ORDER)}")
rng_ok = ((fm[METRICS] >= -1) & (fm[METRICS] <= 1)).all().all()
audit.append(f"All metrics within [-1, 1]: {rng_ok}; any NaN: {fm[METRICS].isna().any().any()}")
# accuracy must be a multiple of 1/164 (164 test images per fold)
k_correct = fm.accuracy * N_TEST
audit.append(f"Accuracy x 164 is an integer for all runs: {np.allclose(k_correct, k_correct.round(), atol=1e-6)}")
low = fm[fm.accuracy < 0.93][["model", "seed", "fold", "epochs", "accuracy"]]
audit.append("Runs with accuracy < 0.93:\n" + low.to_string(index=False))
early = fm[fm.epochs <= 2][["model", "seed", "fold", "epochs", "accuracy"]]
audit.append("Runs whose best epoch was 1 or 2:\n" + early.to_string(index=False))
open(f"{OUT}/data_checks.txt", "w").write("\n\n".join(audit))
L("n_runs_total", int(len(fm)), "runs", None, "training runs (8 models x 3 seeds x 5 folds)", "fold_metrics.csv")
L("n_images", N_IMG, "images", None, "images after MD5 de-duplication (410 damaged, 410 undamaged)", "notebook cell 3 output")
L("n_images_damaged", 410, "images", None, "damaged images", "notebook cell 3 output")
L("n_images_undamaged", 410, "images", None, "undamaged images ('good' folder)", "notebook cell 3 output")
L("n_duplicate_files", 0, "files", None, "duplicate image files by MD5", "notebook cell 3 output")
L("n_test_per_fold", N_TEST, "images", None, "test images per fold", "derived: 820/5")
L("n_runs_acc_below_93", int(len(low)), "runs", 120, "runs with accuracy below 93%", "analyse.py")
L("n_runs_best_epoch_le2", int(len(early)), "runs", 120, "runs whose best validation epoch was 1 or 2", "analyse.py")
for m in ORDER:
    sub = fm[fm.model == m]
    L(f"epochs_median_{KEY[m]}", float(sub.epochs.median()), "epochs", 15, f"median best epoch, {SHORT[m]}", "analyse.py")
    L(f"epochs_min_{KEY[m]}", int(sub.epochs.min()), "epochs", 15, f"min best epoch, {SHORT[m]}", "analyse.py")
    L(f"epochs_max_{KEY[m]}", int(sub.epochs.max()), "epochs", 15, f"max best epoch, {SHORT[m]}", "analyse.py")
    L(f"n_perfect_runs_{KEY[m]}", int((sub.accuracy == 1.0).sum()), "runs", 15, f"runs with 100% test accuracy, {SHORT[m]}", "analyse.py")
    L(f"train_s_median_{KEY[m]}", float(sub.train_s.median()), "s", 15, f"median training time per run (T4 GPU), {SHORT[m]}", "analyse.py")

# ---------------- summary table ----------------
rows = []
for m in ORDER:
    sub = fm[fm.model == m]
    r = {"model": SHORT[m]}
    for c in METRICS:
        mu, sd = sub[c].mean() * 100, sub[c].std(ddof=1) * 100
        r[f"{c}_mean"], r[f"{c}_sd"] = mu, sd
        L(f"{c}_mean_{KEY[m]}", round(mu, 2), "%", 15, f"mean {c} over 15 runs, {SHORT[m]}", "analyse.py <- fold_metrics.csv")
        L(f"{c}_sd_{KEY[m]}", round(sd, 2), "%", 15, f"SD of {c} over 15 runs, {SHORT[m]}", "analyse.py <- fold_metrics.csv")
        # check against the notebook's Table 1
        nb_mu, nb_sd = [float(x) for x in nb1.loc[m, c].split(" ± ")]
        assert abs(round(mu, 2) - nb_mu) < 0.006 and abs(round(sd, 2) - nb_sd) < 0.006, (m, c, mu, nb_mu, sd, nb_sd)
    # per-seed means (stability across seeds)
    for s in range(N_SEED):
        r[f"acc_seed{s}"] = sub[sub.seed == s].accuracy.mean() * 100
        L(f"acc_mean_seed{s}_{KEY[m]}", round(r[f"acc_seed{s}"], 2), "%", 5, f"mean accuracy over 5 folds, seed {s}, {SHORT[m]}", "analyse.py")
    r["acc_min"], r["acc_max"] = sub.accuracy.min() * 100, sub.accuracy.max() * 100
    L(f"accuracy_min_{KEY[m]}", round(r["acc_min"], 2), "%", 15, f"lowest run accuracy, {SHORT[m]}", "analyse.py")
    L(f"accuracy_max_{KEY[m]}", round(r["acc_max"], 2), "%", 15, f"highest run accuracy, {SHORT[m]}", "analyse.py")
    rows.append(r)
summ = pd.DataFrame(rows)
summ.to_csv(f"{OUT}/summary_by_model.csv", index=False)

# differences from Li et al. (single 600/220 split)
for m in li.index:
    for c in ["accuracy", "precision", "recall", "f1"]:
        L(f"li2026_{c}_{KEY[m]}", float(li.loc[m, c]), "%", 220, f"Li et al. (2026) Table 4 {c}, single 600/220 split, {SHORT[m]}", "Li et al. 2026, Table 4 (via notebook LI_2026)")
        ours = fm[fm.model == m][c].mean() * 100
        L(f"diff_vs_li_{c}_{KEY[m]}", round(ours - li.loc[m, c], 2), "percentage points", None, f"our mean minus Li et al. {c}, {SHORT[m]}", "analyse.py")

# ---------------- Friedman + ranks (F1; blocks = seed x fold) ----------------
wide = fm.pivot_table(index=["seed", "fold"], columns="model", values="f1")[ORDER]
N_BLK, K = wide.shape
ranks = wide.rank(axis=1, ascending=False)          # 1 = best, ties averaged
mean_rank = ranks.mean().sort_values()
chi2, p_fr = stats.friedmanchisquare(*[wide[c] for c in ORDER])
assert abs(chi2 - nbstats["friedman_chi2"]) < 1e-6
# Iman-Davenport F (less conservative form of the Friedman test)
F_id = (N_BLK - 1) * chi2 / (N_BLK * (K - 1) - chi2)
p_id = stats.f.sf(F_id, K - 1, (K - 1) * (N_BLK - 1))
# Kendall's W (agreement of the 15 runs on the model ranking)
W = chi2 / (N_BLK * (K - 1))
L("friedman_chi2", round(chi2, 2), "", N_BLK, "Friedman chi-square on F1, 8 models, 15 blocks", "analyse.py (matches notebook)")
L("friedman_df", K - 1, "", None, "Friedman df", "analyse.py")
L("friedman_p", float(f"{p_fr:.3g}"), "", N_BLK, "Friedman p", "analyse.py")
L("iman_davenport_F", round(F_id, 2), "", N_BLK, "Iman-Davenport F", "analyse.py")
L("iman_davenport_df1", K - 1, "", None, "", "analyse.py")
L("iman_davenport_df2", (K - 1) * (N_BLK - 1), "", None, "", "analyse.py")
L("iman_davenport_p", float(f"{p_id:.3g}"), "", N_BLK, "Iman-Davenport p", "analyse.py")
L("kendall_w", round(W, 3), "", N_BLK, "Kendall's W across 15 runs", "analyse.py")
for m in ORDER:
    L(f"mean_rank_{KEY[m]}", round(mean_rank[m], 2), "rank", N_BLK, f"mean Friedman rank on F1 (1 = best), {SHORT[m]}", "analyse.py")
    assert abs(mean_rank[m] - nbstats["mean_ranks"][m]) < 1e-9

# Nemenyi critical difference and pairwise p-values
q_crit = stats.studentized_range.ppf(0.95, K, np.inf) / np.sqrt(2)
se = np.sqrt(K * (K + 1) / (6 * N_BLK))
CD = q_crit * se
L("nemenyi_q005", round(q_crit, 3), "", None, "Nemenyi critical q (alpha 0.05, k = 8)", "scipy studentized_range")
L("nemenyi_cd", round(CD, 2), "rank", N_BLK, "Nemenyi critical difference (alpha 0.05)", "analyse.py")
nem = pd.DataFrame(index=ORDER, columns=ORDER, dtype=float)
for a, b in itertools.product(ORDER, ORDER):
    z = abs(mean_rank[a] - mean_rank[b]) / se
    nem.loc[a, b] = 1.0 if a == b else stats.studentized_range.sf(z * np.sqrt(2), K, np.inf)
nem.to_csv(f"{OUT}/nemenyi_p_recomputed.csv")
maxdiff = (nem.astype(float) - nem_nb.loc[ORDER, ORDER].astype(float)).abs().max().max()
L("nemenyi_check_maxdiff_vs_notebook", round(float(maxdiff), 4), "", None, "max |p| difference vs scikit-posthocs in Colab", "analyse.py")
for a, b in itertools.combinations(ORDER, 2):
    L(f"nemenyi_p_{KEY[a]}_vs_{KEY[b]}", float(f"{nem.loc[a, b]:.3g}"), "", N_BLK, f"Nemenyi p, {SHORT[a]} vs {SHORT[b]}", "analyse.py")

# ---------------- corrected resampled t-test (added after first results) ----------------
# Bouckaert & Frank (2004) corrected repeated k-fold CV t-test; variance factor 1/(k*r) + n_test/n_train
def corrected_t(d):
    n = len(d); mu = d.mean(); var = d.var(ddof=1)
    corr = 1 / n + N_TEST / N_TRAINVAL
    se_c = np.sqrt(corr * var) if var > 0 else np.nan
    t = mu / se_c; p = 2 * stats.t.sf(abs(t), n - 1)
    half = stats.t.ppf(0.975, n - 1) * se_c
    return mu, mu - half, mu + half, t, p
ct_rows = []
for m in ORDER:
    if m == BASE: continue
    d = (wide[m] - wide[BASE]).values * 100
    mu, lo, hi, t, p = corrected_t(d)
    ct_rows.append({"model": SHORT[m], "diff_f1_pp": mu, "ci_lo": lo, "ci_hi": hi, "t": t, "p": p})
ct = pd.DataFrame(ct_rows)
# Holm across the 7 comparisons with the baseline
order_p = np.argsort(ct.p.values); m_ = len(ct); adj = np.empty(m_); run = 0
for i, idx in enumerate(order_p):
    run = max(run, min(1, (m_ - i) * ct.p.values[idx])); adj[idx] = run
ct["p_holm"] = adj
ct.to_csv(f"{OUT}/corrected_t_vs_efficientnetb1.csv", index=False)
for _, r in ct.iterrows():
    k = KEY[[x for x in ORDER if SHORT[x] == r.model][0]]
    L(f"ct_diff_f1_{k}", round(r.diff_f1_pp, 2), "percentage points", 15, f"mean F1 difference vs EfficientNet-B1, {r.model}", "analyse.py corrected t")
    L(f"ct_ci_lo_{k}", round(r.ci_lo, 2), "percentage points", 15, "corrected 95% CI lower", "analyse.py")
    L(f"ct_ci_hi_{k}", round(r.ci_hi, 2), "percentage points", 15, "corrected 95% CI upper", "analyse.py")
    L(f"ct_t_{k}", round(r.t, 2), "", 15, "corrected t (df 14)", "analyse.py")
    L(f"ct_p_{k}", float(f"{r.p:.3g}"), "", 15, "corrected t p (two-sided)", "analyse.py")
    L(f"ct_pholm_{k}", float(f"{r.p_holm:.3g}"), "", 15, "Holm-adjusted p (7 comparisons)", "analyse.py")
# top three among themselves
top3 = ["ConvNeXt V2-T", "Swin-T", "ResNet-152 (baseline)"]
for a, b in itertools.combinations(top3, 2):
    d = (wide[a] - wide[b]).values * 100
    mu, lo, hi, t, p = corrected_t(d)
    L(f"ct_top3_diff_{KEY[a]}_vs_{KEY[b]}", round(mu, 2), "percentage points", 15, f"F1 difference {SHORT[a]} minus {SHORT[b]}", "analyse.py")
    L(f"ct_top3_p_{KEY[a]}_vs_{KEY[b]}", float(f"{p:.3g}"), "", 15, f"corrected t p, {SHORT[a]} vs {SHORT[b]}", "analyse.py")
    L(f"ct_top3_ci_{KEY[a]}_vs_{KEY[b]}", f"{lo:.2f} to {hi:.2f}", "percentage points", 15, "corrected 95% CI", "analyse.py")

# ---------------- McNemar + bootstrap (from Colab outputs, seed 0) ----------------
mc = nbstats["mcnemar"]
L("mcnemar_b_convnext_right_b1_wrong", mc["table"][0][1], "images", 820, "images ConvNeXt V2 right, EfficientNet-B1 wrong (seed 0, pooled out-of-fold)", "Colab stats.json")
L("mcnemar_c_b1_right_convnext_wrong", mc["table"][1][0], "images", 820, "images EfficientNet-B1 right, ConvNeXt V2 wrong (seed 0)", "Colab stats.json")
L("mcnemar_both_right", mc["table"][0][0], "images", 820, "both right (seed 0)", "Colab stats.json")
L("mcnemar_both_wrong", mc["table"][1][1], "images", 820, "both wrong (seed 0)", "Colab stats.json")
L("mcnemar_p", float(f"{mc['p']:.2g}"), "", 820, "exact McNemar p, ConvNeXt V2 vs EfficientNet-B1 (seed 0)", "Colab stats.json")
# exact binomial check of the McNemar p
pb = stats.binomtest(mc["table"][0][1], mc["table"][0][1] + mc["table"][1][0], 0.5).pvalue
assert abs(pb - mc["p"]) < 1e-9
boot = pd.read_csv(f"{INP}/table2_bootstrap_ci_seed0.csv").set_index("model")
for m in ORDER:
    for c in boot.columns:
        L(f"boot_seed0_{c.split()[0].lower()}_ci_{KEY[m]}", boot.loc[m, c], "%", 820, f"bootstrap 95% CI (2000 resamples, seed-0 pooled out-of-fold), {c}, {SHORT[m]}", "Colab table2_bootstrap_ci.csv")

# ---------------- efficiency ----------------
for m in ORDER:
    L(f"params_m_{KEY[m]}", float(eff.loc[m, "params_M"]), "million", None, f"parameters, {SHORT[m]}", "Colab table4_efficiency.csv")
    L(f"gmacs_{KEY[m]}", float(eff.loc[m, "GMACs"]), "GMACs", None, f"multiply-accumulates per 224x224 image, {SHORT[m]}", "Colab table4_efficiency.csv")
    L(f"cpu_ms_{KEY[m]}", float(eff.loc[m, "cpu_ms"]), "ms", 20, f"CPU latency, batch 1, mean of 20 passes, {SHORT[m]}", "Colab table4_efficiency.csv")
L("gmacs_ratio_convnext_to_mnv3", round(eff.loc["ConvNeXt V2-T", "GMACs"] / eff.loc["MobileNetV3-L (baseline)", "GMACs"], 1), "x", None, "ConvNeXt V2 GMACs / MobileNetV3-L GMACs", "analyse.py")
L("cpu_ratio_convnext_to_mnv3", round(eff.loc["ConvNeXt V2-T", "cpu_ms"] / eff.loc["MobileNetV3-L (baseline)", "cpu_ms"], 1), "x", None, "ConvNeXt V2 CPU ms / MobileNetV3-L CPU ms", "analyse.py")
# Spearman correlation between cost and mean F1 across the 8 models (descriptive)
mf1 = fm.groupby("model").f1.mean()
rho, prho = stats.spearmanr(eff.loc[ORDER, "GMACs"], mf1[ORDER])
L("spearman_gmacs_f1_rho", round(rho, 2), "", 8, "Spearman rho, GMACs vs mean F1 across 8 models (descriptive)", "analyse.py")
L("spearman_gmacs_f1_p", round(prho, 3), "", 8, "p for the above", "analyse.py")

# Values read from Li et al. (2026), their released code and the notebook figures,
# plus a few simple differences. They were recorded by hand and are kept in inputs/.
manual = json.load(open(f"{INP}/ledger_manual_entries.json"))
ledger.update({k: e for k, e in manual.items() if k not in ledger})

json.dump(ledger, open(f"{ROOT}/analysis/results_ledger.json", "w"), indent=1, default=float)
summ.round(2).to_csv(f"{OUT}/summary_by_model_rounded.csv", index=False)
print("ledger entries:", len(ledger))
print(summ[["model", "accuracy_mean", "accuracy_sd", "f1_mean", "mcc_mean", "acc_seed0", "acc_seed1", "acc_seed2", "acc_min"]].round(2).to_string(index=False))
print("\nmean ranks:\n", mean_rank.round(2).to_string())
print(f"\nFriedman chi2={chi2:.2f} p={p_fr:.3g}; Iman-Davenport F={F_id:.2f} p={p_id:.3g}; W={W:.3f}; CD={CD:.2f}; nemenyi maxdiff vs nb={maxdiff:.4f}")
print("\ncorrected t vs EfficientNet-B1:\n", ct.round(4).to_string(index=False))
print("\nspearman GMACs-F1:", round(rho, 2), round(prho, 3))
print("\n" + "\n\n".join(audit[-2:]))
