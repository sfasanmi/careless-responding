"""STEP 6 - Draws the tuning, learning-curve and importance figures (Figs. 3-5).
Needs steps 2 and 3 first.
"""
import sys, json
import numpy as np
from common import *

from config import RESULTS, FIGURES
W, FIG = str(RESULTS), str(FIGURES)
style()
tun = json.load(open(f"{W}/tuning.json"))
res = json.load(open(f"{W}/results.json"))

PRETTY = {"longstring": "Longstring", "irv": "Response variability (IRV)", "mahalanobis": "Mahalanobis D",
          "even_odd": "Even-odd consistency", "psych_syn": "Psychometric synonyms", "prop_mode": "Share of modal answer",
          "n_extreme": "No. of extreme answers", "age": "Age", "education": "Education", "big_screen": "Desktop device",
          "engnat_yes": "Native English speaker", "country_US": "Country: US", "country_MY": "Country: Malaysia",
          "source_1": "Source: front page", "source_2": "Source: Google", "n_real_words": "No. of real words known",
          "female": "Female", "familysize": "Family size", "urban": "Urban upbringing", "score_dep": "Depression score",
          "score_anx": "Anxiety score", "score_str": "Stress score", "t_log_median": "Median item time",
          "t_log_min": "Fastest item time", "t_cv": "Item-time variability (CV)", "t_last_first_ratio": "Late/early time ratio",
          "t_log_intro": "Intro-page time", "t_log_survey": "Demographics-page time", "t_log_test": "Total test time",
          "shared_network": "Shared network", "voted_yes": "Voted", "married_ever": "Ever married",
          "orient_hetero": "Heterosexual", "race_asian": "Race: Asian", "race_white": "Race: White",
          "relig_muslim": "Religion: Muslim"}


def pretty(f):
    if f in PRETTY:
        return PRETTY[f]
    if f.startswith("tipi"):
        return f"TIPI item {f[4:]}"
    if f.startswith("vcl"):
        return f"Vocabulary word {f[3:]}"
    if f.startswith("item"):
        return f"DASS item {f[4:]}"
    if f.startswith("country_"):
        return "Country: " + f[8:]
    return f


W = 3.33  # IEEE column width in inches; figures are inserted at this width, so text prints at its set size
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7.5, "savefig.bbox": "standard"})

# --- tuning curves: 2x2 panels, speed vs fake ---
fig, axs = plt.subplots(2, 2, figsize=(W, 3.45))
panels = [("knn_k", "k-NN", "Neighbors (k)", True), ("knn_feats", "k-NN", "Features kept", False),
          ("rf_depth", "Random forest", "Maximum depth", False), ("hgb_lr", "Gradient boosting", "Learning rate", True)]
for ax, (key, title, xl, logx) in zip(axs.ravel(), panels):
    for j, (task, lab) in enumerate([("speed", "Fast responding"), ("fake", "Fake word")]):
        d = tun[task][key]
        keys = list(d.keys())
        if key in ("knn_feats", "rf_depth"):
            xs = np.arange(len(keys))
            ax.set_xticks(xs)
            ax.set_xticklabels([("All" if k in ("all", "None") else k) for k in keys])
        else:
            xs = [float(k) for k in keys]
        ax.plot(xs, list(d.values()), color=COLORS[j], marker=MARKERS[j], ms=3.5, lw=1.3, label=lab)
    if logx:
        ax.set_xscale("log")
    ax.set_title(title, loc="left")
    ax.set_xlabel(xl)
    ax.set_ylim(0.15, 0.32)
for ax in axs[:, 0]:
    ax.set_ylabel("PR-AUC")
for ax in axs[:, 1]:
    ax.set_yticklabels([])
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=1.8)
fig.subplots_adjust(left=0.15, right=0.97, top=0.86, bottom=0.12, hspace=0.75, wspace=0.12)
fig.savefig(f"{FIG}/fig_tuning.png")
plt.close(fig)

# --- learning curves ---
fig, ax = plt.subplots(figsize=(W, 2.35))
for j, (task, lab) in enumerate([("speed", "Fast responding"), ("fake", "Fake word")]):
    lc = res["learning_curves"][task]
    s = np.array(lc["sizes"])
    te, sd = np.array(lc["test"]), np.array(lc["test_sd"])
    ax.plot(s, te, color=COLORS[j], marker=MARKERS[j], ms=3.5, label=f"{lab} (validation)")
    ax.plot(s, lc["train"], color=COLORS[j], ls="--", lw=1.0, label=f"{lab} (training)")
    ax.fill_between(s, te - sd, te + sd, color=COLORS[j], alpha=0.15, lw=0)
ax.set_xlabel("Training respondents")
ax.set_ylabel("PR-AUC")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v else "0"))
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.8, columnspacing=0.8)
fig.subplots_adjust(left=0.15, right=0.97, top=0.78, bottom=0.18)
fig.savefig(f"{FIG}/fig_learning.png")
plt.close(fig)

# --- permutation importance, both tasks ---
fig, axs = plt.subplots(2, 1, figsize=(W, 4.2))
for ax, (task, lab, c) in zip(axs, [("speed", "(a) Fast responding (no timing features)", COLORS[0]),
                                    ("fake", "(b) Fake-word endorsement (no vocabulary features)", COLORS[1])]):
    imp = res["importance"][task][:10][::-1]
    ax.barh([pretty(d["feature"]) for d in imp], [d["mean"] for d in imp], xerr=[d["sd"] for d in imp],
            color=c, height=0.65, error_kw={"elinewidth": 0.7, "ecolor": MUTED})
    ax.set_title(lab, loc="left", x=-0.62)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Drop in PR-AUC when feature is permuted")
fig.subplots_adjust(left=0.40, right=0.96, top=0.95, bottom=0.09, hspace=0.55)
fig.savefig(f"{FIG}/fig_importance.png")
plt.close(fig)
print("figs done")
