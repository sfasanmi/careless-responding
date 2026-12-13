"""STEP 5 - Cronbach's alpha before/after removing flagged respondents.
Needs step 3 first.  Output: outputs/results/reliability.json   (Table V)
"""
import sys, json
import numpy as np
import pandas as pd
from common import *

from config import CLEAN_DATA, RESULTS
df = pd.read_pickle(CLEAN_DATA)
OUT = str(RESULTS)
DEP = [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]
ANX = [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]
STR = [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]
SUB = {"Depression": DEP, "Anxiety": ANX, "Stress": STR}


def alpha(M):
    k = M.shape[1]
    return k / (k - 1) * (1 - M.var(axis=0, ddof=1).sum() / M.sum(axis=1).var(ddof=1))


def alphas(mask):
    return {s: float(alpha(df.loc[mask, [f"item{i}" for i in it]].values.astype(float))) for s, it in SUB.items()}


def inter_r(mask):  # correlation between subscale totals (discriminant structure)
    d = df.loc[mask, ["score_dep", "score_anx", "score_str"]].corr().values
    return float(d[np.triu_indices(3, 1)].mean())


oof = np.load(f"{OUT}/oof_speed_gb.npy")
pred_flag = oof >= np.quantile(oof, 0.95)  # top 5% of model scores: usable when timing is unavailable
flags = {
    "Fastest 5% (timing)": df.y_fast == 1,
    "Model-flagged top 5% (no timing)": pd.Series(pred_flag, index=df.index),
    "Fake-word endorsers": df.y_fake == 1,
    "Fast or fake-word": (df.y_fast == 1) | (df.y_fake == 1),
}
res = {"full": {"n": len(df), "alpha": alphas(df.index == df.index), "mean_inter_r": inter_r(df.index == df.index)}}
rng = np.random.RandomState(SEED)
for name, f in flags.items():
    keep = ~f.values
    n_rm = int(f.sum())
    rand = []
    for _ in range(100):
        m = np.ones(len(df), bool)
        m[rng.choice(len(df), n_rm, replace=False)] = False
        rand.append(alphas(m))
    res[name] = {"n_removed": n_rm, "alpha": alphas(keep), "mean_inter_r": inter_r(keep),
                 "random_alpha_mean": {s: float(np.mean([r[s] for r in rand])) for s in SUB},
                 "random_alpha_sd": {s: float(np.std([r[s] for r in rand])) for s in SUB}}
    # alpha within the flagged group itself
    res[name]["alpha_flagged_group"] = alphas(f.values)
res["model_flag_overlap"] = {"precision_vs_fast": float(df.y_fast[pred_flag].mean()),
                             "fake_rate_in_flagged": float(df.y_fake[pred_flag].mean())}
json.dump(res, open(f"{OUT}/reliability.json", "w"), indent=1)
for k, v in res.items():
    print(k, json.dumps(v)[:400])
