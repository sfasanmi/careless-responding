"""STEP 4 - Descriptive mining: exploratory figures, Apriori association rules,
k-means pacing clusters.
Output: outputs/results/desc.json, Figs. 1, 2, 6   (Table IV)
"""
import sys, json
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from common import *

from config import CLEAN_DATA, RESULTS, FIGURES
df = pd.read_pickle(CLEAN_DATA)
OUT, FIG = str(RESULTS), str(FIGURES)
style()
res = {}

# ---------- EDA ----------
spi = df.sec_per_item
cut = float(np.quantile(spi, 0.05))
res["time"] = {"median_spi": float(spi.median()), "cut5": cut, "p95": float(spi.quantile(.95)),
               "median_test_min": float((spi * 42 / 60).median())}
fig, ax = plt.subplots(figsize=(3.4, 2.2))
bins = np.logspace(np.log10(0.25), np.log10(60), 70)
ax.hist(spi.clip(upper=60), bins=bins, color=COLORS[0], edgecolor="white", linewidth=0.3)
ax.set_xscale("log")
ax.axvline(cut, ymax=0.78, color=COLORS[1], lw=1.4, ls="-", label=f"Fastest 5% (<{cut:.2f} s)")
ax.axvline(2.0, ymax=0.78, color=INK, lw=1.0, ls="--", label="2-s rule")
ax.set_ylim(0, 4300)
ax.legend(loc="upper left", fontsize=6.5)
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50+"])
ax.set_xlabel("Average seconds per item (log scale)")
ax.set_ylabel("Respondents")
fig.savefig(f"{FIG}/fig_time_hist.png")
plt.close(fig)

# fake-word rate by speed decile, and by device
dec = pd.qcut(spi, 10, labels=False) + 1
by_dec = df.groupby(dec).y_fake.mean() * 100
dev = df.big_screen.map({0: "Phone", 1: "Desktop"})
by_dev = pd.DataFrame({"fast": df.groupby(dev).y_fast.mean() * 100, "fake": df.groupby(dev).y_fake.mean() * 100})
res["fake_by_decile"] = by_dec.round(2).to_dict()
res["by_device"] = by_dev.round(2).to_dict()
res["device_share"] = (dev.value_counts(normalize=True) * 100).round(1).to_dict()
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.0), gridspec_kw={"width_ratios": [2.2, 1]})
axs[0].bar(by_dec.index, by_dec.values, color=COLORS[0], width=0.75)
axs[0].axhline(df.y_fake.mean() * 100, color=MUTED, lw=0.8, ls="--")
axs[0].set_xticks(range(1, 11))
axs[0].set_xlabel("Speed decile (1 = fastest)")
axs[0].set_ylabel("Fake-word endorsement (%)")
axs[0].set_title("(a)", loc="left")
x = np.arange(2)
w = 0.38
order = ["Phone", "Desktop"]
axs[1].bar(x - w / 2, by_dev.loc[order, "fast"], w, color=COLORS[1], label="Fastest 5%")
axs[1].bar(x + w / 2, by_dev.loc[order, "fake"], w, color=COLORS[0], label="Fake word")
axs[1].set_xticks(x)
axs[1].set_xticklabels(order)
axs[1].set_ylabel("Respondents (%)")
axs[1].set_title("(b)", loc="left")
axs[1].set_ylim(0, 25)
axs[1].legend(loc="upper left", fontsize=6, handlelength=1)
fig.tight_layout(w_pad=0.6)
fig.savefig(f"{FIG}/fig_eda_rates.png")
plt.close(fig)

# pacing across positions
T = df[[f"tpos{p}" for p in range(1, 43)]].values
med_pos = np.median(T, axis=0)
res["median_time_pos1"], res["median_time_pos42"] = float(med_pos[0]), float(med_pos[-1])
res["median_time_pos_2_10"] = float(np.median(med_pos[1:10]))
res["median_time_pos_33_42"] = float(np.median(med_pos[32:]))

# ---------- Apriori association rules (consequent = fast) ----------
def severity(score, cuts):  # DASS-42 cutoffs: normal | mild-moderate | severe+
    return np.where(score < cuts[0], "normal", np.where(score < cuts[1], "mild-mod", "severe+"))

items = pd.DataFrame(index=df.index)
items["Fast"] = df.y_fast == 1
items["Phone"] = df.big_screen == 0
items["Desktop"] = df.big_screen == 1
items["Male"] = df.female == 0
items["Female"] = df.female == 1
items["Age<20"] = df.age < 20
items["Age20-29"] = (df.age >= 20) & (df.age < 30)
items["Age30+"] = df.age >= 30
items["NativeEnglish"] = df.engnat_yes == 1
items["NonNativeEnglish"] = df.engnat_yes == 0
items["HighSchoolOrLess"] = df.education <= 2
items["Degree"] = df.education >= 3
items["Malaysia"] = df.country == "MY"
items["US"] = df.country == "US"
items["FromGoogle"] = df.source_2 == 1
items["FromFrontPage"] = df.source_1 == 1
items["SharedNetwork"] = df.shared_network == 1
items["FakeWord"] = df.y_fake == 1
items["Longstring15+"] = df.longstring >= 15
items["LowVariability"] = df.irv < df.irv.quantile(0.10)
for sc, cuts, nm in [("score_dep", (14, 21), "Dep"), ("score_anx", (10, 15), "Anx"), ("score_str", (19, 26), "Str")]:
    sev = severity(df[sc], cuts)
    for lv in ["normal", "severe+"]:
        items[f"{nm}_{lv}"] = sev == lv
items = items.fillna(False).astype(bool)
B = items.values
names = list(items.columns)
N = len(B)
MINSUP = 0.004
freq = {}
level = [(j,) for j in range(B.shape[1]) if B[:, j].mean() >= MINSUP]
for s in level:
    freq[s] = B[:, s[0]].mean()
k = 1
while level and k < 4:
    cand = set()
    for a, b in combinations(level, 2):
        u = tuple(sorted(set(a) | set(b)))
        if len(u) == k + 1 and all(tuple(sorted(sub)) in freq for sub in combinations(u, k)):
            cand.add(u)
    level = []
    for c in cand:
        s = B[:, list(c)].all(axis=1).mean()
        if s >= MINSUP:
            freq[c] = s
            level.append(c)
    k += 1
fi = names.index("Fast")
base_fast = B[:, fi].mean()
rules = []
for its, s in freq.items():
    if fi in its and len(its) > 1:
        ante = tuple(i for i in its if i != fi)
        if any(names[i] in ("Longstring15+",) for i in ante) and len(ante) > 2:
            pass
        conf = s / freq[ante]
        rules.append({"antecedent": [names[i] for i in ante], "support": s, "confidence": conf,
                      "lift": conf / base_fast, "count": int(round(s * N))})
rules = sorted(rules, key=lambda r: -r["lift"])
# keep non-redundant: drop a rule if a sub-antecedent already has >= its lift
kept = []
for r in rules:
    if any(set(k["antecedent"]) < set(r["antecedent"]) and k["lift"] >= r["lift"] * 0.95 for k in kept):
        continue
    kept.append(r)
PATTERN = {"Longstring15+", "LowVariability", "FakeWord", "Dep_severe+", "Anx_severe+", "Str_severe+",
           "Dep_normal", "Anx_normal", "Str_normal"}
res["apriori"] = {"n_frequent_itemsets": len(freq), "min_support": MINSUP, "n_rules_fast": len(rules),
                  "base_rate_fast": float(base_fast), "top_rules": kept[:12],
                  "top_rules_context": [r for r in kept if not set(r["antecedent"]) & PATTERN][:10],
                  "single_item_rules": sorted([r for r in rules if len(r["antecedent"]) == 1],
                                              key=lambda r: -r["lift"])}
print("frequent itemsets", len(freq), "fast rules", len(rules))
for r in kept[:12]:
    print(f"  {' & '.join(r['antecedent']):60s} sup={r['support']:.4f} conf={r['confidence']:.3f} lift={r['lift']:.2f}")
for r in res["apriori"]["top_rules_context"]:
    print(f"  CTX {' & '.join(r['antecedent']):55s} sup={r['support']:.4f} conf={r['confidence']:.3f} lift={r['lift']:.2f}")
print("single:", [(r["antecedent"][0], round(r["lift"], 2)) for r in res["apriori"]["single_item_rules"]])

# ---------- k-means on relative pacing profiles ----------
rel = np.log(np.clip(T, 0.2, None) / np.median(np.clip(T, 0.2, None), axis=1, keepdims=True))
rel = np.clip(rel, -2.5, 2.5)
# smooth over 3 adjacent positions to reduce noise
ker = np.ones(3) / 3
rel_s = np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 1, rel)
rng = np.random.RandomState(SEED)
sidx = rng.choice(len(rel_s), 6000, replace=False)
sil = {}
for kk in range(2, 7):
    km = KMeans(kk, n_init=10, random_state=SEED).fit(rel_s)
    sil[kk] = float(silhouette_score(rel_s[sidx], km.labels_[sidx]))
res["kmeans_silhouette"] = sil
print("silhouette", {k: round(v, 3) for k, v in sil.items()})
K = 2
km = KMeans(K, n_init=20, random_state=SEED).fit(rel_s)
lab = km.labels_
# order clusters by late/early slope
slope = km.cluster_centers_[:, 32:].mean(1) - km.cluster_centers_[:, :10].mean(1)
order = np.argsort(slope)
remap = {old: new for new, old in enumerate(order)}
lab = np.array([remap[l] for l in lab])
cent = km.cluster_centers_[order]
cl = []
for c in range(K):
    m = lab == c
    cl.append({"cluster": c, "n": int(m.sum()), "share": float(m.mean()),
               "median_spi": float(spi[m].median()), "fast_pct": float(df.y_fast[m].mean() * 100),
               "fake_pct": float(df.y_fake[m].mean() * 100), "phone_pct": float((df.big_screen[m] == 0).mean() * 100),
               "longstring_mean": float(df.longstring[m].mean()),
               "late_vs_early": float(np.exp(slope[order][c]))})
res["clusters"] = cl
for c in cl:
    print(" cluster", {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})
np.save(f"{OUT}/cluster_labels.npy", lab)

fig, ax = plt.subplots(figsize=(3.4, 2.2))
pos = np.arange(1, 43)
labels = ["Strong speed-up", "Mild speed-up"]
for c in range(K):
    ax.plot(pos, np.exp(cent[c]), color=COLORS[c], marker=MARKERS[c], markevery=6,
            label=f"{labels[c]} ({cl[c]['share']*100:.0f}%)")
ax.axhline(1, color=MUTED, lw=0.8, ls="--")
ax.set_xlabel("Item position in survey")
ax.set_ylabel("Time relative to own median")
ax.set_xlim(1, 42)
ax.legend(loc="upper right")
fig.savefig(f"{FIG}/fig_clusters.png")
plt.close(fig)

json.dump(res, open(f"{OUT}/desc.json", "w"), indent=1, default=float)
print("DESC DONE")
