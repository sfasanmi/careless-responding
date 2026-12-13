"""STEP 7 - Print the paper's key numbers and save its tables as CSV files.
Needs steps 1-5 first.  Output: outputs/results/table_*.csv
"""
import json
import pandas as pd
from config import RESULTS

r = json.load(open(RESULTS / "results.json"))
d = json.load(open(RESULTS / "desc.json"))
rel = json.load(open(RESULTS / "reliability.json"))
pd.set_option("display.width", 120)


def show(title, df, name):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
    print(df.to_string())
    df.to_csv(RESULTS / f"{name}.csv")


# Dataset and labels
t = d["time"]
print(f"Respondents analysed: {r['n']:,}")
print(f"Median seconds per item: {t['median_spi']:.2f}  |  fastest-5% cutoff: {t['cut5']:.2f} s")
print(f"Fast respondents: {r['speed']['positives']:,} ({r['speed']['prevalence']:.1%})   "
      f"Fake-word endorsers: {r['fake']['positives']:,} ({r['fake']['prevalence']:.1%})")
print(f"Features: speed task {r['feature_counts']['speed']}, fake-word task {r['feature_counts']['fake']}")

# Table III: model comparison
rows = []
for task, lab in [("speed", "Fast responding"), ("fake", "Fake word")]:
    for m, v in r[task]["models"].items():
        rows.append([lab, m, v["roc_auc"], v["pr_auc"], v["f1"], v["recall_at_5fpr"], v["roc_auc_sd"]])
    for b, v in r[task]["baselines"].items():
        rows.append([lab, "Baseline: " + b, v["roc_auc"], v["pr_auc"], None, None, None])
show("TABLE III - Cross-validated performance (10-fold)",
     pd.DataFrame(rows, columns=["Task", "Model", "ROC-AUC", "PR-AUC", "F1", "Recall@5%FPR", "ROC-AUC SD"]).round(3),
     "table3_models")

# Extra predictive results
print("\nClass weighting (gradient boosting):")
for task in ["speed", "fake"]:
    w, u = r[task]["models"]["Gradient boosting"], r[task]["gb_unweighted"]
    print(f"  {task}: weighted recall {w['recall']:.2f} precision {w['precision']:.2f} | "
          f"unweighted recall {u['recall']:.2f} precision {u['precision']:.2f} | "
          f"best threshold {r[task]['gb_best_threshold']['threshold']:.2f} -> F1 {r[task]['gb_best_threshold']['f1']:.3f}")
s2 = r["speed_2s"]
print(f"2-second rule: ROC-AUC {s2['roc_auc']:.3f}, PR-AUC {s2['pr_auc']:.3f}, prevalence {s2['prevalence']:.3%}, "
      f"recall@5%FPR {s2['recall_at_5fpr']:.2f}")
print("Feature-group ablation (speed task):")
for g, v in r["speed_ablation"].items():
    print(f"  {g:32s} ROC-AUC {v['roc_auc']:.3f}  PR-AUC {v['pr_auc']:.3f}")
c = r["cross_label"]
print(f"Cross-label: speed model->fast {c['y_fast->y_fast']['roc_auc']:.3f}, ->fake {c['y_fast->y_fake']['roc_auc']:.3f}; "
      f"fake model->fake {c['y_fake->y_fake']['roc_auc']:.3f}, ->fast {c['y_fake->y_fast']['roc_auc']:.3f}; "
      f"score correlation {c['score_spearman']:.2f}")
print(f"Overlap: {c['overlap']['both']} respondents carry both labels; fake-word rate {c['overlap']['p_fake_given_fast']:.1%} "
      f"among fast vs {c['overlap']['p_fake_given_notfast']:.1%} among others")

# Feature importance
for task in ["speed", "fake"]:
    show(f"Permutation importance - {task} task (top 10)",
         pd.DataFrame(r["importance"][task][:10]).round(4), f"importance_{task}")

# Table IV: association rules
a = d["apriori"]
print(f"\nApriori: {a['n_frequent_itemsets']:,} frequent itemsets, {a['n_rules_fast']} rules with consequent Fast")
rules = [[" & ".join(x["antecedent"]), x["support"], x["confidence"], x["lift"], x["count"]]
         for x in a["single_item_rules"] + a["top_rules"][:5] + a["top_rules_context"][:5]]
show("TABLE IV - Association rules (consequent: Fast)",
     pd.DataFrame(rules, columns=["Antecedent", "Support", "Confidence", "Lift", "Count"]).round(4), "table4_rules")

# Clusters
print("\nk-means silhouette by k:", {k: round(v, 3) for k, v in d["kmeans_silhouette"].items()})
show("Pacing clusters (k = 2)", pd.DataFrame(d["clusters"]).round(3), "clusters")

# Table V: reliability
rows = [["Full sample", 0, *rel["full"]["alpha"].values(), rel["full"]["mean_inter_r"]]]
for k, v in rel.items():
    if k in ("full", "model_flag_overlap"):
        continue
    rows.append(["- " + k, v["n_removed"], *v["alpha"].values(), v["mean_inter_r"]])
    rows.append(["  same n at random", v["n_removed"], *v["random_alpha_mean"].values(), None])
show("TABLE V - Cronbach's alpha after removing flagged respondents",
     pd.DataFrame(rows, columns=["Sample", "n removed", "Depression", "Anxiety", "Stress", "Mean subscale r"]).round(3),
     "table5_reliability")
print("\nDone. CSV tables are in", RESULTS)
