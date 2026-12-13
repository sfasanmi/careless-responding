"""STEP 9 (verification) - Rebuild the two sample-based features INSIDE each training fold.

Addresses the review point that Mahalanobis distance (mean and covariance) and the
psychometric-synonym item pairs were estimated on all respondents before cross-validation.
Here both are re-estimated from each training fold only and then applied to that fold's
validation respondents. All five models are rerun for both tasks on the SAME 10 folds as
step 3, and the old and new results are printed side by side.

It also chooses the F1-optimal threshold for gradient boosting inside each training fold
(by an inner 3-fold CV), so the reported "best-threshold" F1 is no longer optimistic.

Needs steps 1 and 3 first (and step 8 for the XGBoost comparison).
Run:     python step9_foldwise_check.py          (about 20-40 minutes)
Output:  outputs/results/foldwise_check.csv, foldwise_check.json
"""
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from common import feature_sets, make_models, ITEMS, SEED
from config import CLEAN_DATA, RESULTS

warnings.filterwarnings("ignore")
TUNED = dict(knn_k=101, knn_feats=30, rf_trees=300, rf_depth=24, hgb_lr=0.01, hgb_iter=600, lr_C=0.01)
SAMPLE = None  # leave as None; a number (e.g. 4000) runs a quick test on a random sample


class FoldwisePsychFeatures(BaseEstimator, TransformerMixin):
    """Recomputes 'mahalanobis' and 'psych_syn' using statistics learned from the training fold only."""

    def __init__(self, r_threshold=0.60):
        self.r_threshold = r_threshold

    def fit(self, X, y=None):
        A = X[ITEMS].to_numpy(dtype=float)
        self.mean_ = A.mean(axis=0)
        self.cov_inv_ = np.linalg.pinv(np.cov(A - self.mean_, rowvar=False))
        R = np.corrcoef(A, rowvar=False)
        self.pairs_ = [(i, j) for i in range(A.shape[1]) for j in range(i + 1, A.shape[1]) if R[i, j] > self.r_threshold]
        return self

    def transform(self, X):
        X = X.copy()
        A = X[ITEMS].to_numpy(dtype=float)
        D = A - self.mean_
        X["mahalanobis"] = np.sqrt(np.einsum("ij,jk,ik->i", D, self.cov_inv_, D))
        P1 = A[:, [p[0] for p in self.pairs_]]
        P2 = A[:, [p[1] for p in self.pairs_]]
        P1c, P2c = P1 - P1.mean(1, keepdims=True), P2 - P2.mean(1, keepdims=True)
        den = np.sqrt((P1c ** 2).sum(1) * (P2c ** 2).sum(1))
        X["psych_syn"] = np.where(den > 0, (P1c * P2c).sum(1) / np.where(den > 0, den, 1), 0.0)
        return X


def with_foldwise(model):
    return Pipeline([("psych", FoldwisePsychFeatures())] + list(clone(model).steps))


df = pd.read_pickle(CLEAN_DATA)
if SAMPLE:
    df = df.sample(SAMPLE, random_state=SEED).reset_index(drop=True)
    print(f"QUICK TEST on {SAMPLE} respondents: numbers will not match the paper")
FS = feature_sets(df)
cv = StratifiedKFold(10, shuffle=True, random_state=SEED)  # same folds as step 3
old = json.load(open(RESULTS / "results.json"))
try:
    old_x = json.load(open(RESULTS / "extras.json")).get("xgboost", {})
except FileNotFoundError:
    old_x = {}

models = make_models(**TUNED)
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
    print("xgboost not installed: XGBoost is skipped (python -m pip install xgboost)")

rows, out = [], {}
for task, ycol, lab in [("speed", "y_fast", "Fast responding"), ("fake", "y_fake", "Fake word")]:
    X, y = df[FS[task]], df[ycol].values
    folds = list(cv.split(X, y))
    cands = dict(models)
    if XGBClassifier is not None:
        spw = (y == 0).sum() / (y == 1).sum()
        cands["XGBoost"] = Pipeline([("m", XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, scale_pos_weight=spw, tree_method="hist", eval_metric="logloss",
            n_jobs=-1, random_state=SEED))])
    print(f"\n{lab}: fold-wise features, 10-fold CV", flush=True)
    for name, model in cands.items():
        t = time.time()
        p = cross_val_predict(with_foldwise(model), X, y, cv=folds, method="predict_proba")[:, 1]
        new = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
        prev = old_x.get(task, {}) if name == "XGBoost" else old.get(task, {}).get("models", {}).get(name, {})
        r = [lab, name, prev.get("roc_auc"), new["roc_auc"], prev.get("pr_auc"), new["pr_auc"]]
        rows.append(r)
        d_roc = "" if r[2] is None else f"(change {new['roc_auc'] - r[2]:+.4f})"
        d_pr = "" if r[4] is None else f"(change {new['pr_auc'] - r[4]:+.4f})"
        print(f"  {name:20s} ROC-AUC {new['roc_auc']:.3f} {d_roc:18s} PR-AUC {new['pr_auc']:.3f} {d_pr}"
              f"   [{time.time() - t:.0f}s]", flush=True)

    # Single-index baselines with fold-wise estimates (direction fixed in advance, as in step 3)
    maha, syn = np.empty(len(y)), np.empty(len(y))
    for tr, te in folds:
        f = FoldwisePsychFeatures().fit(X.iloc[tr])
        Z = f.transform(X.iloc[te])
        maha[te], syn[te] = Z["mahalanobis"].to_numpy(), -Z["psych_syn"].to_numpy()
    base = {"Mahalanobis D": roc_auc_score(y, maha), "Low psych. synonyms": roc_auc_score(y, syn)}
    out[task + "_baselines_foldwise"] = base
    print("  Baselines (fold-wise): " + ", ".join(
        f"{k} ROC-AUC {v:.3f} (was {old[task]['baselines'][k]['roc_auc']:.3f})" for k, v in base.items()))

    # F1 threshold chosen inside each training fold (gradient boosting), no peeking at the test fold
    gb = with_foldwise(models["Gradient boosting"])
    preds, thr_used = np.empty(len(y)), []
    for tr, te in folds:
        inner = cross_val_predict(gb, X.iloc[tr], y[tr], cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                                  method="predict_proba")[:, 1]
        ths = np.linspace(0.05, 0.95, 91)
        best = ths[int(np.argmax([f1_score(y[tr], (inner >= t).astype(int)) for t in ths]))]
        thr_used.append(float(best))
        preds[te] = (clone(gb).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1] >= best).astype(int)
    f1_nested = f1_score(y, preds)
    out[task + "_gb_nested_threshold"] = {"f1": float(f1_nested), "thresholds": thr_used,
                                          "old_optimistic_f1": old[task]["gb_best_threshold"]["f1"]}
    print(f"  Gradient boosting F1 with threshold chosen inside training folds: {f1_nested:.3f} "
          f"(thresholds {min(thr_used):.2f}-{max(thr_used):.2f}; earlier optimistic value "
          f"{old[task]['gb_best_threshold']['f1']:.3f})", flush=True)

table = pd.DataFrame(rows, columns=["Task", "Model", "ROC-AUC (step 3/8)", "ROC-AUC (fold-wise)",
                                   "PR-AUC (step 3/8)", "PR-AUC (fold-wise)"])
table["ROC-AUC change"] = table["ROC-AUC (fold-wise)"] - table["ROC-AUC (step 3/8)"]
table["PR-AUC change"] = table["PR-AUC (fold-wise)"] - table["PR-AUC (step 3/8)"]
table.round(4).to_csv(RESULTS / "foldwise_check.csv", index=False)
out["table"] = table.round(4).to_dict(orient="records")
json.dump(out, open(RESULTS / "foldwise_check.json", "w"), indent=1, default=float)
print("\n" + table.round(4).to_string(index=False))
print(f"\nLargest absolute change: ROC-AUC {table['ROC-AUC change'].abs().max():.4f}, "
      f"PR-AUC {table['PR-AUC change'].abs().max():.4f}")
print("Saved outputs/results/foldwise_check.csv and foldwise_check.json")
