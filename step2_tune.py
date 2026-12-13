"""STEP 2 - Parameter-tuning curves (5-fold CV on a 10,000-respondent sample).
Output: outputs/results/tuning.json   (Table II, Fig. 3)
"""
import sys, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.base import clone
from common import *

from config import CLEAN_DATA, RESULTS
df = pd.read_pickle(CLEAN_DATA)
OUT = str(RESULTS)
FS = feature_sets(df)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
res = {}

for task, ycol in [("speed", "y_fast"), ("fake", "y_fake")]:
    samp, _ = train_test_split(df, train_size=min(10000, int(len(df) * 0.6)), stratify=df[ycol], random_state=SEED)
    X, y = samp[FS[task]], samp[ycol]
    r = {}

    def score(model):
        return float(np.mean(cross_val_score(model, X, y, cv=cv, scoring="average_precision", n_jobs=1)))

    t = time.time()
    base = make_models()
    r["knn_k"] = {k: score(clone(base["k-NN"]).set_params(m__n_neighbors=k)) for k in [5, 15, 31, 51, 101, 201, 301]}
    r["knn_feats"] = {f: score(clone(base["k-NN"]).set_params(fs__k=f)) for f in [5, 10, 20, 30, 50, 80, "all"]}
    r["rf_depth"] = {d: score(clone(base["Random forest"]).set_params(m__max_depth=d, m__n_estimators=200))
                     for d in [4, 8, 12, 16, 24, None]}
    r["rf_trees"] = {n: score(clone(base["Random forest"]).set_params(m__n_estimators=n))
                     for n in [25, 50, 100, 200, 400]}
    r["hgb_lr"] = {lr: score(clone(base["Gradient boosting"]).set_params(m__learning_rate=lr))
                   for lr in [0.01, 0.03, 0.05, 0.1, 0.2]}
    r["lr_C"] = {c: score(clone(base["Logistic regression"]).set_params(m__C=c)) for c in [0.001, 0.01, 0.1, 1, 10]}
    r["prevalence"] = float(y.mean())
    res[task] = {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in r.items()}
    print(task, "done in", round(time.time() - t), "s")
    for k, v in res[task].items():
        print(" ", k, v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()})

json.dump(res, open(f"{OUT}/tuning.json", "w"), indent=1)
