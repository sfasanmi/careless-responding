"""STEP 3 - Main experiments: 10-fold CV of four models on both tasks, baselines,
class weighting, 2-second rule, feature-group ablation, cross-label test,
permutation importance and learning curves.
Output: outputs/results/results.json   (Table III, Figs. 4-5)   -- the slowest step
"""
import sys, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split, learning_curve
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve, precision_score, recall_score
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from common import *

from config import CLEAN_DATA, RESULTS
df = pd.read_pickle(CLEAN_DATA)
OUT = str(RESULTS)
FS = feature_sets(df)
cv = StratifiedKFold(10, shuffle=True, random_state=SEED)
TUNED = dict(knn_k=101, knn_feats=30, rf_trees=300, rf_depth=24, hgb_lr=0.01, hgb_iter=600, lr_C=0.01)
res = {"n": len(df), "feature_counts": {k: len(v) for k, v in FS.items()}}
oof = {}


def metrics(y, p, folds=None):
    fpr, tpr, thr = roc_curve(y, p)
    rec5 = float(np.interp(0.05, fpr, tpr))
    pred = (p >= 0.5).astype(int)
    m = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "f1": f1_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
         "recall_at_5fpr": rec5}
    if folds is not None:
        aucs = [roc_auc_score(y[f], p[f]) for f in folds]
        prs = [average_precision_score(y[f], p[f]) for f in folds]
        m["roc_auc_sd"], m["pr_auc_sd"] = float(np.std(aucs)), float(np.std(prs))
    return {k: float(v) for k, v in m.items()}


def baselines(task, y):
    d = {}
    cand = {"Longstring": df.longstring, "Low IRV": -df.irv, "Mahalanobis D": df.mahalanobis,
            "Low even-odd": -df.even_odd, "Low psych. synonyms": -df.psych_syn}
    if task == "speed":
        cand["Fake-word flag"] = df.y_fake.astype(float)
    else:
        cand["Fast median item time"] = -df.t_log_median
        cand["Fast-responder flag"] = df.y_fast.astype(float)
    for name, s in cand.items():
        d[name] = {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}
    d["Majority class"] = {"roc_auc": 0.5, "pr_auc": float(y.mean())}
    return d


for task, ycol in [("speed", "y_fast"), ("fake", "y_fake")]:
    X, y = df[FS[task]], df[ycol].values
    folds = [te for _, te in cv.split(X, y)]
    r = {"prevalence": float(y.mean()), "positives": int(y.sum()), "baselines": baselines(task, y), "models": {}}
    for name, model in make_models(**TUNED).items():
        t = time.time()
        p = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        oof[(task, name)] = p
        r["models"][name] = metrics(y, p, folds)
        r["models"][name]["seconds"] = round(time.time() - t)
        print(task, name, {k: round(v, 3) for k, v in r["models"][name].items()}, flush=True)
    # class-imbalance handling: gradient boosting without class weights
    nw = clone(make_models(**TUNED)["Gradient boosting"]).set_params(m__class_weight=None)
    p = cross_val_predict(nw, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    r["gb_unweighted"] = metrics(y, p, folds)
    # best F1 threshold for weighted GB (reported, chosen on OOF for illustration)
    pw = oof[(task, "Gradient boosting")]
    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (pw >= t).astype(int)) for t in ths]
    r["gb_best_threshold"] = {"threshold": float(ths[int(np.argmax(f1s))]), "f1": float(max(f1s))}
    res[task] = r
    np.save(f"{OUT}/oof_{task}_gb.npy", pw)

# sensitivity: strict 2-seconds-per-item label
X, y = df[FS["speed"]], df.y_fast2s.values
p = cross_val_predict(make_models(**TUNED)["Gradient boosting"], X, y, cv=cv, method="predict_proba")[:, 1]
res["speed_2s"] = metrics(y, p) | {"prevalence": float(y.mean()), "positives": int(y.sum())}
print("2s", res["speed_2s"], flush=True)

# feature-group ablation for the speed task (gradient boosting)
abl = {}
groups = {"Answers + indices": ITEMS + SCORES + INDICES,
          "+ TIPI & demographics": ITEMS + SCORES + INDICES + TIPI + demo_cols(df),
          "+ vocabulary checklist (full)": FS["speed"]}
for g, cols in groups.items():
    p = cross_val_predict(make_models(**TUNED)["Gradient boosting"], df[cols], df.y_fast.values, cv=cv,
                          method="predict_proba")[:, 1]
    abl[g] = metrics(df.y_fast.values, p)
    print("abl", g, round(abl[g]["roc_auc"], 3), round(abl[g]["pr_auc"], 3), flush=True)
res["speed_ablation"] = abl

# cross-label: content-only models (no timing, no vocabulary)
cross = {}
pc = {}
for ycol in ["y_fast", "y_fake"]:
    pc[ycol] = cross_val_predict(make_models(**TUNED)["Gradient boosting"], df[FS["content"]], df[ycol].values,
                                 cv=cv, method="predict_proba")[:, 1]
for src in ["y_fast", "y_fake"]:
    for tgt in ["y_fast", "y_fake"]:
        cross[f"{src}->{tgt}"] = {"roc_auc": float(roc_auc_score(df[tgt], pc[src])),
                                  "pr_auc": float(average_precision_score(df[tgt], pc[src]))}
cross["score_spearman"] = float(pd.Series(pc["y_fast"]).corr(pd.Series(pc["y_fake"]), method="spearman"))
fast, fake = df.y_fast == 1, df.y_fake == 1
cross["overlap"] = {"both": int((fast & fake).sum()), "p_fake_given_fast": float(fake[fast].mean()),
                    "p_fake_given_notfast": float(fake[~fast].mean())}
res["cross_label"] = cross
print("cross", cross, flush=True)

# permutation importance (gradient boosting, 80/20 split)
imp = {}
for task, ycol in [("speed", "y_fast"), ("fake", "y_fake")]:
    Xtr, Xte, ytr, yte = train_test_split(df[FS[task]], df[ycol], test_size=0.2, stratify=df[ycol], random_state=SEED)
    m = clone(make_models(**TUNED)["Gradient boosting"]).fit(Xtr, ytr)
    pi = permutation_importance(m, Xte, yte, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
    s = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
    sd = pd.Series(pi.importances_std, index=Xte.columns)
    imp[task] = [{"feature": f, "mean": float(s[f]), "sd": float(sd[f])} for f in s.index[:15]]
    imp[task + "_test_pr_auc"] = float(average_precision_score(yte, m.predict_proba(Xte)[:, 1]))
    # direction: mean feature value in positive vs negative class
    imp[task + "_direction"] = {f: [float(df.loc[df[ycol] == 1, f].mean()), float(df.loc[df[ycol] == 0, f].mean())]
                                for f in s.index[:15]}
    print("imp", task, [(d["feature"], round(d["mean"], 4)) for d in imp[task][:10]], flush=True)
res["importance"] = imp

# learning curves (gradient boosting, 5-fold)
lc = {}
for task, ycol in [("speed", "y_fast"), ("fake", "y_fake")]:
    sizes, tr, te = learning_curve(make_models(**TUNED)["Gradient boosting"], df[FS[task]], df[ycol],
                                   train_sizes=[0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                   scoring="average_precision", n_jobs=1)
    lc[task] = {"sizes": sizes.tolist(), "train": tr.mean(1).tolist(), "test": te.mean(1).tolist(),
                "test_sd": te.std(1).tolist()}
    print("lc", task, [round(v, 3) for v in lc[task]["test"]], flush=True)
res["learning_curves"] = lc

json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
print("ALL DONE")
