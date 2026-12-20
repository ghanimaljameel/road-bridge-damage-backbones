"""Figures 2, 3, 4 and 6 of the paper.

Figure 1 is drawn from Figure1_workflow.dot with Graphviz; Figures 5 and 7 were
made by the Colab training notebook."""
import os
import json, itertools
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "pdf.fonttype": 42,
    "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
MM = 1 / 25.4
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
ORDER = ["EfficientNet-B1 (baseline)", "MobileNetV3-L (baseline)", "ResNet-152 (baseline)",
         "ConvNeXt V2-T", "EfficientNetV2-S", "Swin-T", "DINOv2 ViT-S/14", "MobileNetV4-M"]
LABEL = {m: m.replace(" (baseline)", "*") for m in ORDER}       # * = backbone used by Li et al.
COLOR = {"EfficientNet-B1 (baseline)": "#000000", "MobileNetV3-L (baseline)": "#E69F00",
         "ResNet-152 (baseline)": "#56B4E9", "ConvNeXt V2-T": "#009E73", "EfficientNetV2-S": "#999999",
         "Swin-T": "#0072B2", "DINOv2 ViT-S/14": "#D55E00", "MobileNetV4-M": "#CC79A7"}
fm = pd.read_csv(f"{ROOT}/inputs/fold_metrics.csv")
eff = pd.read_csv(f"{ROOT}/inputs/table4_efficiency.csv").set_index("model")
li = pd.read_csv(f"{ROOT}/inputs/li2026_table4.csv").set_index("model")
ledger = json.load(open(f"{ROOT}/analysis/results_ledger.json"))
ct = pd.read_csv(f"{ROOT}/analysis/outputs/corrected_t_vs_efficientnetb1.csv")
wide = fm.pivot_table(index=["seed", "fold"], columns="model", values="f1")[ORDER]
mean_rank = wide.rank(axis=1, ascending=False).mean().sort_values()
BY_RANK = list(mean_rank.index)

def save(fig, stem, meta):
    fig.savefig(f"{ROOT}/figures/{stem}.pdf")
    fig.savefig(f"{ROOT}/figures/{stem}.png", dpi=600)
    mpath = f"{ROOT}/figures/figure_manifest.json"
    try: m = json.load(open(mpath))
    except FileNotFoundError: m = {}
    m[stem] = meta; json.dump(m, open(mpath, "w"), indent=2)
    plt.close(fig)

# ---------- Figure 2: run-level results, with Li et al. single-split values ----------
fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 78 * MM), layout="constrained")
rng = np.random.default_rng(1)
SEED_MK = {0: "o", 1: "s", 2: "^"}
for ax, col, lab, ylim in [(axes[0], "accuracy", "Test accuracy (%)", (80, 101)),
                           (axes[1], "mcc", "Matthews correlation coefficient (×100)", (78, 101))]:
    for i, m in enumerate(BY_RANK):
        sub = fm[fm.model == m]
        vals = sub[col].values * 100
        ax.boxplot(vals, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor="0.55", linewidth=0.6),
                   medianprops=dict(color="0.35", linewidth=0.8), whiskerprops=dict(color="0.55", linewidth=0.6),
                   capprops=dict(color="0.55", linewidth=0.6))
        for s in range(3):
            v = sub[sub.seed == s][col].values * 100
            x = i + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=9, marker=SEED_MK[s], facecolor=COLOR[m], edgecolor="white", linewidth=0.3, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [vals.mean()] * 2, color="k", lw=1.2, zorder=4)
        if col == "accuracy" and m in li.index:
            ax.scatter([i], [li.loc[m, "accuracy"]], marker="D", s=26, facecolor="white", edgecolor="#D55E00", linewidth=1.1, zorder=5)
    ax.set_xticks(range(len(BY_RANK)), [LABEL[m] for m in BY_RANK], rotation=35, ha="right")
    ax.set_ylabel(lab); ax.set_ylim(*ylim); ax.yaxis.grid(True, lw=0.3, color="0.88"); ax.set_axisbelow(True)
axes[0].set_title("a", loc="left", fontweight="bold"); axes[1].set_title("b", loc="left", fontweight="bold")
handles = [Line2D([], [], marker=SEED_MK[s], ls="", color="0.4", markersize=4, label=f"Seed {s}") for s in range(3)]
handles += [Line2D([], [], color="k", lw=1.2, label="Mean of 15 runs"),
            Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor="#D55E00", markersize=4.5,
                   label="Li et al. (2026), single 600/220 split")]
fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=7, handletextpad=0.3, columnspacing=1.2)
save(fig, "Figure2_run_level_results", {"figure": 2, "n": "15 runs per model (5 folds x 3 seeds); 164 test images per run",
     "shows": "box = IQR, whiskers = 1.5 IQR, line = mean; points = individual runs", "ledger": ["accuracy_mean_*", "mcc_mean_*", "li2026_accuracy_*"]})

# ---------- Figure 3: critical-difference diagram ----------
CD = ledger["nemenyi_cd"]["value"]; K = len(ORDER)
fig, ax = plt.subplots(figsize=(140 * MM, 46 * MM))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.axis("off")
ranks = mean_rank; vals = [ranks[m] for m in BY_RANK]
cliques = []
for i in range(K):
    j = i
    while j + 1 < K and vals[j + 1] - vals[i] < CD: j += 1
    if j > i and not any(a_ <= i and j <= b_ for a_, b_ in cliques): cliques.append((i, j))
y_axis = 0.0
ax.plot([1, K], [y_axis, y_axis], color="k", lw=0.8)
for r in range(1, K + 1):
    ax.plot([r, r], [y_axis, y_axis + 0.12], color="k", lw=0.8)
    ax.text(r, y_axis + 0.18, str(r), ha="center", va="bottom", fontsize=7.5)
# CD bar, top left
ax.plot([1, 1 + CD], [0.75, 0.75], color="k", lw=1.1)
for xx in (1, 1 + CD): ax.plot([xx, xx], [0.70, 0.80], color="k", lw=1.1)
ax.text(1 + CD / 2, 0.84, f"CD = {CD:.2f}", ha="center", va="bottom", fontsize=7)
for c, (i, j) in enumerate(cliques):
    yy = y_axis - 0.17 - c * 0.15
    ax.plot([vals[i] - 0.04, vals[j] + 0.04], [yy, yy], color="k", lw=2.4, solid_capstyle="butt")
y0 = y_axis - 0.17 - len(cliques) * 0.15 - 0.12
left = [m for m in BY_RANK if ranks[m] <= (K + 1) / 2]; right = [m for m in BY_RANK if m not in left]
def col(m): return COLOR[m] if COLOR[m] != "#999999" else "0.45"
for j, m in enumerate(left):
    yy = y0 - j * 0.3
    ax.plot([ranks[m], ranks[m], 0.75], [y_axis, yy, yy], color=col(m), lw=0.8)
    ax.text(0.7, yy, f"{LABEL[m]} ({ranks[m]:.2f})", ha="right", va="center", fontsize=7.5)
for j, m in enumerate(reversed(right)):
    yy = y0 - j * 0.3
    ax.plot([ranks[m], ranks[m], K + 0.25], [y_axis, yy, yy], color=col(m), lw=0.8)
    ax.text(K + 0.3, yy, f"({ranks[m]:.2f}) {LABEL[m]}", ha="left", va="center", fontsize=7.5)
ax.set_xlim(-2.1, K + 2.9); ax.set_ylim(y0 - (max(len(left), len(right)) - 1) * 0.3 - 0.15, 1.0)
save(fig, "Figure3_critical_difference", {"figure": 3, "n": "15 blocks (seed x fold), 8 models", "test": "Friedman + Nemenyi, alpha 0.05",
     "ledger": ["mean_rank_*", "nemenyi_cd", "friedman_chi2", "friedman_p"], "cliques": [[BY_RANK[i], BY_RANK[j]] for i, j in cliques]})

# ---------- Figure 6: accuracy vs computational cost ----------
fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 70 * MM), layout="constrained", sharey=True)
summ = fm.groupby("model").accuracy.agg(["mean", "std"]) * 100
POS = {"GMACs": {"EfficientNet-B1 (baseline)": "downR", "MobileNetV3-L (baseline)": "upL", "ResNet-152 (baseline)": "up",
             "ConvNeXt V2-T": "up", "EfficientNetV2-S": "down", "Swin-T": "left", "DINOv2 ViT-S/14": "down", "MobileNetV4-M": "up"},
       "cpu_ms": {"EfficientNet-B1 (baseline)": "downL", "MobileNetV3-L (baseline)": "upL", "ResNet-152 (baseline)": "up",
             "ConvNeXt V2-T": "up", "EfficientNetV2-S": "down", "Swin-T": "right", "DINOv2 ViT-S/14": "down", "MobileNetV4-M": "up"}}
from matplotlib.ticker import FuncFormatter, NullFormatter
for ax, col, xl in [(axes[0], "GMACs", "Multiply-accumulates per image (GMACs, log scale)"),
                    (axes[1], "cpu_ms", "CPU latency per image (ms, batch 1, log scale)")]:
    for m in ORDER:
        x, y, e = eff.loc[m, col], summ.loc[m, "mean"], summ.loc[m, "std"]
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=COLOR[m], elinewidth=0.7, capsize=1.8, capthick=0.7)
        ax.scatter(x, y, s=14 + 1.2 * eff.loc[m, "params_M"], color=COLOR[m],
                   marker="s" if "baseline" in m else "o", edgecolor="white", linewidth=0.4, zorder=3)
        pos = POS[col][m]
        if pos == "up":
            ax.annotate(LABEL[m], (x, y + e), xytext=(0, 3), textcoords="offset points", fontsize=6.8, ha="center", va="bottom")
        elif pos == "down":
            ax.annotate(LABEL[m], (x, y - e), xytext=(0, -3), textcoords="offset points", fontsize=6.8, ha="center", va="top")
        elif pos == "downR":
            ax.annotate(LABEL[m], (x, y - e), xytext=(4, -3), textcoords="offset points", fontsize=6.8, ha="right", va="top")
        elif pos == "downL":
            ax.annotate(LABEL[m], (x, y - e), xytext=(-3, -3), textcoords="offset points", fontsize=6.8, ha="left", va="top")
        elif pos == "upL":
            ax.annotate(LABEL[m], (x, y + e), xytext=(-4, 3), textcoords="offset points", fontsize=6.8, ha="left", va="bottom")
        elif pos == "left":
            ax.annotate(LABEL[m], (x, y - e), xytext=(-4, 0), textcoords="offset points", fontsize=6.8, ha="right", va="center")
        else:
            ax.annotate(LABEL[m], (x, y), xytext=(6, 3), textcoords="offset points", fontsize=6.8, ha="left", va="bottom")
    ax.set_xscale("log"); ax.set_xlabel(xl); ax.yaxis.grid(True, lw=0.3, color="0.88"); ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter())
axes[0].set_xticks([0.2, 0.5, 1, 2, 5, 10]); axes[1].set_xticks([20, 50, 100, 200, 500])
axes[0].set_xlim(0.15, 16); axes[1].set_xlim(18, 600)
axes[0].set_ylabel("Test accuracy (%), mean ± SD of 15 runs"); axes[0].set_ylim(92.0, 100.6)
axes[0].set_title("a", loc="left", fontweight="bold"); axes[1].set_title("b", loc="left", fontweight="bold")
leg = [Line2D([], [], marker="s", ls="", color="0.3", markersize=4, label="Backbone used by Li et al. (2026)"),
       Line2D([], [], marker="o", ls="", color="0.3", markersize=4, label="Newer backbone"),
       Line2D([], [], ls="", label="Marker size scales with parameters")]
axes[1].legend(handles=leg, loc="lower right", fontsize=6.8)
save(fig, "Figure6_accuracy_vs_cost", {"figure": 6, "n": "15 runs per model; efficiency: 1 measurement per model (20 timed passes)",
     "error bars": "SD over 15 runs", "ledger": ["accuracy_mean_*", "accuracy_sd_*", "gmacs_*", "cpu_ms_*", "params_m_*"]})

# ---------- Figure 4: corrected resampled t-test, difference in F1 vs EfficientNet-B1 ----------
c2 = ct.copy(); c2["full"] = [[x for x in ORDER if x.replace(" (baseline)", "") == r][0] for r in c2.model]
c2 = c2.set_index("full").loc[[m for m in BY_RANK if m != "EfficientNet-B1 (baseline)"]]
fig, ax = plt.subplots(figsize=(90 * MM, 68 * MM), layout="constrained")
for i, (m, r) in enumerate(c2.iterrows()):
    yy = len(c2) - 1 - i
    ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=COLOR[m] if COLOR[m] != "#999999" else "0.4", lw=1.2)
    ax.scatter(r.diff_f1_pp, yy, s=18, color=COLOR[m] if COLOR[m] != "#999999" else "0.4", zorder=3,
               marker="s" if "baseline" in m else "o")
    ax.text(5.6, yy, f"{r.p_holm:.2f}", va="center", ha="left", fontsize=7)
ax.axvline(0, color="0.3", lw=0.6, ls="--")
ax.set_yticks(range(len(c2)), [LABEL[m] for m in reversed(c2.index)])
ax.set_xlabel("Difference in F1 vs EfficientNet-B1*\n(percentage points, corrected 95% CI)")
ax.set_xlim(-5, 5.5); ax.text(5.6, len(c2) - 0.45, "Holm p", fontsize=7, ha="left", va="bottom")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xticks([-4, -2, 0, 2, 4])
fig.get_layout_engine().set(w_pad=0.02); fig.set_layout_engine("constrained"); ax.set_title(" ", fontsize=7)
save(fig, "Figure4_corrected_t_test", {"figure": 4, "n": "15 paired runs per comparison", "test": "corrected resampled t-test (Bouckaert & Frank 2004), df 14, Holm over 7",
     "ledger": ["ct_diff_f1_*", "ct_ci_lo_*", "ct_ci_hi_*", "ct_pholm_*"]})
print("figures done; cliques:", [[LABEL[BY_RANK[i]], LABEL[BY_RANK[j]]] for i, j in cliques])
