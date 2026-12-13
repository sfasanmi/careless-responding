"""STEP 8 (optional) - Methods named in the proposal that need extra packages:
  A. XGBoost on both tasks (same 10 folds as step 3)
  B. SMOTE oversampling vs. class weighting
  C. SHAP explanation plots for the XGBoost models

Install first (once):   python -m pip install xgboost shap imbalanced-learn
Needs steps 1 and 3 first.
Output: outputs/results/extras.json, table_extras.csv, shap_top_*.csv
        outputs/figures/fig_shap_speed.png, fig_shap_fake.png
Each part runs on its own: if one package fails to install, the other parts still run.
"""
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve, precision_score, recall_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from common import feature_sets, SEED, style, plt
from config import CLEAN_DATA, RESULTS, FIGURES

warnings.filterwarnings("ignore")
df = pd.read_pickle(CLEAN_DATA)
FS = feature_sets(df)
TASKS = [("speed", "y_fast", "Fast responding"), ("fake", "y_fake", "Fake word")]
cv = StratifiedKFold(10, shuffle=True, random_state=SEED)  # same folds as step 3
out = {}
rows = []

PRETTY = {"familysize": "Family size", "longstring": "Longstring", "irv": "Response variability (IRV)", "mahalanobis": "Mahalanobis D",
          "even_odd": "Even-odd consistency", "psych_syn": "Psychometric synonyms", "prop_mode": "Share of modal answer",
          "n_extreme": "No. of extreme answers", "age": "Age", "education": "Education", "big_screen": "Desktop device",
          "engnat_yes": "Native English speaker", "n_real_words": "No. of real words known", "female": "Female",
          "score_dep": "Depression score", "score_anx": "Anxiety score", "score_str": "Stress score",
          "t_log_median": "Median item time", "t_log_min": "Fastest item time", "t_cv": "Item-time variability (CV)",
          "t_last_first_ratio": "Late/early time ratio", "t_log_intro": "Intro-page time",
          "t_log_survey": "Demographics-page time", "t_log_test": "Total test time", "source_1": "Source: front page",
          "source_2": "Source: Google", "race_asian": "Race: Asian", "relig_muslim": "Religion: Muslim"}


def pretty(f):
    if f in PRETTY:
        return PRETTY[f]
    for pre, lab in [("tipi", "TIPI item "), ("vcl", "Vocabulary word "), ("item", "DASS item "), ("country_", "Country: ")]:
        if f.startswith(pre):
            return lab + f[len(pre):]
    return f


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    pred = (p >= 0.5).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "f1": f1_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "recall_at_5fpr": float(np.interp(0.05, fpr, tpr))}


def record(task_label, method, m):
    rows.append([task_label, method] + [round(float(m[k]), 3) for k in
                                        ["roc_auc", "pr_auc", "f1", "precision", "recall", "recall_at_5fpr"]])
    print(f"  {task_label:16s} {method:38s} ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
          f"F1 {m['f1']:.3f}  recall {m['recall']:.2f}  precision {m['precision']:.2f}", flush=True)


# Reference: scikit-learn gradient boosting from step 3
prev = json.load(open(RESULTS / "results.json"))
print("\nReference (step 3, scikit-learn gradient boosting):")
for task, ycol, lab in TASKS:
    record(lab, "Gradient boosting + class weights (step 3)", prev[task]["models"]["Gradient boosting"])
    record(lab, "Gradient boosting, no weights (step 3)", prev[task]["gb_unweighted"])

# ---------------- A. XGBoost ----------------
xgb_models = {}
try:
    from xgboost import XGBClassifier
    print("\nA. XGBoost (10-fold CV)")
    out["xgboost"] = {}
    for task, ycol, lab in TASKS:
        X, y = df[FS[task]], df[ycol].values
        spw = (y == 0).sum() / (y == 1).sum()  # class weighting, as in step 3

        def make():
            return XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=5, scale_pos_weight=spw,
                                 tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=SEED)
        t = time.time()
        p = cross_val_predict(make(), X, y, cv=cv, method="predict_proba")[:, 1]
        m = metrics(y, p)
        out["xgboost"][task] = {k: float(v) for k, v in m.items()} | {"seconds": round(time.time() - t)}
        record(lab, "XGBoost + scale_pos_weight", m)
        xgb_models[task] = make
except ImportError:
    print("\nA. Skipped: xgboost is not installed (python -m pip install xgboost)")

# ---------------- B. SMOTE ----------------
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    print("\nB. SMOTE oversampling (applied inside each training fold only)")
    out["smote"] = {}
    for task, ycol, lab in TASKS:
        X, y = df[FS[task]], df[ycol].values
        pipes = {
            "Gradient boosting + SMOTE": ImbPipeline([
                ("imp", SimpleImputer(strategy="median")), ("smote", SMOTE(random_state=SEED)),
                ("m", HistGradientBoostingClassifier(learning_rate=0.01, max_iter=600, random_state=SEED))]),
            "Logistic regression + SMOTE": ImbPipeline([
                ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)),
                ("m", LogisticRegression(C=0.01, max_iter=2000))]),
        }
        out["smote"][task] = {}
        for name, pipe in pipes.items():
            p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
            m = metrics(y, p)
            out["smote"][task][name] = {k: float(v) for k, v in m.items()}
            record(lab, name, m)
except ImportError:
    print("\nB. Skipped: imbalanced-learn is not installed (python -m pip install imbalanced-learn)")

# ---------------- C. SHAP ----------------
try:
    import shap
    if not xgb_models:
        raise ImportError("needs xgboost")
    print("\nC. SHAP values for XGBoost (fitted on 80%, explained on the held-out 20%)")
    style()
    out["shap_top10"] = {}
    for task, ycol, lab in TASKS:
        X, y = df[FS[task]], df[ycol]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        model = xgb_models[task]().fit(Xtr, ytr)
        sv = shap.TreeExplainer(model).shap_values(Xte)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        Xshow = Xte.rename(columns=pretty)
        imp = pd.Series(np.abs(sv).mean(axis=0), index=Xshow.columns).sort_values(ascending=False)
        imp.head(10).round(4).to_csv(RESULTS / f"shap_top_{task}.csv", header=["mean_abs_shap"])
        out["shap_top10"][task] = imp.head(10).round(4).to_dict()
        print(f"  {lab}: top features by mean |SHAP|:", ", ".join(imp.index[:6]))
        plt.figure()
        shap.summary_plot(sv, Xshow, max_display=12, show=False, plot_size=(5.5, 4.2))
        plt.title(f"SHAP values: {lab.lower()} (XGBoost)", fontsize=9)
        plt.savefig(FIGURES / f"fig_shap_{task}.png", dpi=300, bbox_inches="tight")
        plt.close("all")
    print("  Saved fig_shap_speed.png and fig_shap_fake.png in outputs/figures")
except ImportError as e:
    print(f"\nC. Skipped ({e}). Install with: python -m pip install shap xgboost")

# ---------------- Save ----------------
table = pd.DataFrame(rows, columns=["Task", "Method", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "Recall@5%FPR"])
table.to_csv(RESULTS / "table_extras.csv", index=False)
json.dump(out, open(RESULTS / "extras.json", "w"), indent=1)
print("\n" + table.to_string(index=False))
print("\nDone. Saved outputs/results/table_extras.csv and extras.json")
