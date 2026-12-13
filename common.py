"""Shared feature sets, models and plotting style."""
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
SEED = 42

ITEMS = [f"item{i}" for i in range(1, 43)]
SCORES = ["score_dep", "score_anx", "score_str"]
INDICES = ["longstring", "irv", "mahalanobis", "even_odd", "psych_syn", "prop_mode", "n_extreme"]
TIPI = [f"tipi{k}" for k in range(1, 11)]
VCL = [f"vcl{k}" for k in range(1, 17)] + ["n_real_words"]
TIME = ["t_log_median", "t_log_min", "t_cv", "t_last_first_ratio", "t_log_intro", "t_log_survey", "t_log_test"]


def demo_cols(df):
    base = ["age", "education", "urban", "familysize", "female", "engnat_yes", "left_hand", "voted_yes",
            "married_ever", "big_screen", "shared_network", "source_0", "source_1", "source_2", "orient_hetero"]
    return base + [c for c in df.columns if c.startswith(("race_", "relig_", "country_"))]


def feature_sets(df):
    content = ITEMS + SCORES + INDICES + TIPI + demo_cols(df)
    return {
        "speed": content + VCL,          # no timing variables
        "fake": content + TIME,          # no vocabulary checklist
        "content": content,              # neither (for cross-label analysis)
    }


# Tuned settings (chosen from the tuning curves in tune.py)
def make_models(knn_k=101, knn_feats=30, rf_trees=300, rf_depth=12, hgb_lr=0.05, hgb_iter=300, lr_C=0.1):
    imp = ("imp", SimpleImputer(strategy="median"))
    return {
        "Logistic regression": Pipeline([imp, ("sc", StandardScaler()),
                                         ("m", LogisticRegression(C=lr_C, class_weight="balanced", max_iter=2000))]),
        "k-NN": Pipeline([imp, ("sc", StandardScaler()), ("fs", SelectKBest(f_classif, k=knn_feats)),
                          ("m", KNeighborsClassifier(n_neighbors=knn_k, weights="distance"))]),
        "Random forest": Pipeline([imp, ("m", RandomForestClassifier(
            n_estimators=rf_trees, max_depth=rf_depth, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED))]),
        "Gradient boosting": Pipeline([("m", HistGradientBoostingClassifier(
            learning_rate=hgb_lr, max_iter=hgb_iter, class_weight="balanced", random_state=SEED))]),
    }


COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
    })
