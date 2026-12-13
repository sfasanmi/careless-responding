"""STEP 1 - Clean the data, compute careless-responding indices and build the labels.
Output: outputs/results/clean_data.pkl
"""
import sys
import numpy as np
import pandas as pd

from config import DATA_CSV as SRC, CLEAN_DATA as OUT, QUICK_TEST
import warnings
warnings.filterwarnings("ignore")
df = pd.read_csv(SRC, sep="\t", low_memory=False)
n0 = len(df)
if QUICK_TEST:
    df = df.sample(8000, random_state=42)
    n0 = len(df)
    print("QUICK TEST: using a random sample of 8,000 respondents")

Q = range(1, 43)
A = [f"Q{i}A" for i in Q]
E = [f"Q{i}E" for i in Q]
# drop records with impossible (negative) item times
df = df[(df[E] >= 0).all(axis=1)].reset_index(drop=True)
print("dropped negative-time rows:", n0 - len(df))
I = [f"Q{i}I" for i in Q]
DEP = [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]
ANX = [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]
STR = [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]

out = pd.DataFrame(index=df.index)
ans = df[A].values - 1  # 0-3 scoring
for i, c in enumerate(A):
    out[f"item{i+1}"] = ans[:, i]
for name, items in [("dep", DEP), ("anx", ANX), ("str", STR)]:
    out[f"score_{name}"] = df[[f"Q{i}A" for i in items]].sum(axis=1) - len(items)

# answers in presentation order (positions 1..42)
pos = df[I].values
order = np.argsort(pos, axis=1)
ans_ord = np.take_along_axis(ans, order, axis=1)
times = df[E].values.astype(float)
times_ord = np.take_along_axis(times, order, axis=1)


def longstring(row):
    best = cur = 1
    for a, b in zip(row[:-1], row[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


out["longstring"] = [longstring(r) for r in ans_ord]
out["irv"] = ans.std(axis=1)
X = ans - ans.mean(axis=0)
cov_inv = np.linalg.pinv(np.cov(X, rowvar=False))
out["mahalanobis"] = np.sqrt(np.einsum("ij,jk,ik->i", X, cov_inv, X))

# even-odd consistency: even/odd half scores per subscale, correlated across subscales
halves_e, halves_o = [], []
for items in (DEP, ANX, STR):
    cols = [f"Q{i}A" for i in items]
    halves_e.append(df[cols[1::2]].sum(axis=1).values)
    halves_o.append(df[cols[0::2]].sum(axis=1).values)
He, Ho = np.vstack(halves_e).T.astype(float), np.vstack(halves_o).T.astype(float)
He_c = He - He.mean(1, keepdims=True)
Ho_c = Ho - Ho.mean(1, keepdims=True)
den = np.sqrt((He_c ** 2).sum(1) * (Ho_c ** 2).sum(1))
eo = np.where(den > 0, (He_c * Ho_c).sum(1) / np.where(den > 0, den, 1), 0.0)
out["even_odd"] = eo

# psychometric synonyms: item pairs correlated > .60 in the sample
R = np.corrcoef(ans, rowvar=False)
pairs = [(i, j) for i in range(42) for j in range(i + 1, 42) if R[i, j] > 0.60]
P1 = ans[:, [p[0] for p in pairs]].astype(float)
P2 = ans[:, [p[1] for p in pairs]].astype(float)
P1c = P1 - P1.mean(1, keepdims=True)
P2c = P2 - P2.mean(1, keepdims=True)
den = np.sqrt((P1c ** 2).sum(1) * (P2c ** 2).sum(1))
out["psych_syn"] = np.where(den > 0, (P1c * P2c).sum(1) / np.where(den > 0, den, 1), 0.0)
out["prop_mode"] = [np.bincount(r, minlength=4).max() / 42 for r in ans]
out["n_extreme"] = ((ans == 0) | (ans == 3)).sum(axis=1)

# personality and vocabulary
for k in range(1, 11):
    out[f"tipi{k}"] = df[f"TIPI{k}"].replace(0, np.nan)
VCL = [f"VCL{k}" for k in range(1, 17)]
FAKE = ["VCL6", "VCL9", "VCL12"]
REAL = [c for c in VCL if c not in FAKE]
for c in VCL:
    out[c.lower()] = df[c]
out["n_real_words"] = df[REAL].sum(axis=1)

# demographics / technical
age = df["age"].astype(float)
age[(age < 13) | (age > 100)] = np.nan
out["age"] = age
for c in ["education", "urban"]:
    out[c] = df[c].replace(0, np.nan)
out["familysize"] = df["familysize"].clip(upper=15)
out["female"] = (df.gender == 2).astype(int)
out["engnat_yes"] = (df.engnat == 1).astype(int)
out["left_hand"] = (df.hand == 2).astype(int)
out["voted_yes"] = (df.voted == 1).astype(int)
out["married_ever"] = df.married.isin([2, 3]).astype(int)
out["big_screen"] = (df.screensize == 2).astype(int)
out["shared_network"] = (df.uniquenetworklocation == 2).astype(int)
for v in [0, 1, 2]:
    out[f"source_{v}"] = (df.source == v).astype(int)
for v, nm in [(10, "asian"), (60, "white"), (70, "other")]:
    out[f"race_{nm}"] = (df.race == v).astype(int)
for v, nm in [(1, "agnostic"), (2, "atheist"), (10, "muslim"), (4, "catholic"), (6, "protestant")]:
    out[f"relig_{nm}"] = (df.religion == v).astype(int)
out["orient_hetero"] = (df.orientation == 1).astype(int)
top = df.country.value_counts().index[:6]
for c in top:
    out[f"country_{c}"] = (df.country == c).astype(int)

# timing features (used only where allowed)
sec = times / 1000.0
out["t_log_median"] = np.log1p(np.median(sec, axis=1))
out["t_log_min"] = np.log1p(sec.min(axis=1))
out["t_cv"] = sec.std(axis=1) / sec.mean(axis=1)
first, last = times_ord[:, :14].sum(1), times_ord[:, -14:].sum(1)
out["t_last_first_ratio"] = np.log((last + 1) / (first + 1))
out["t_log_intro"] = np.log1p(df.introelapse.clip(lower=0))
out["t_log_survey"] = np.log1p(df.surveyelapse.clip(lower=0))
out["t_log_test"] = np.log1p(df.testelapse.clip(lower=0))

# labels
per_item = sec.sum(axis=1) / 42
out["sec_per_item"] = per_item
cut = np.quantile(per_item, 0.05)
out["y_fast"] = (per_item < cut).astype(int)
out["y_fast2s"] = (per_item < 2.0).astype(int)
out["y_fake"] = (df[FAKE] == 1).any(axis=1).astype(int)
out["country"] = df.country

# per-position time profile for clustering
for p in range(42):
    out[f"tpos{p+1}"] = times_ord[:, p] / 1000.0

out.to_pickle(OUT)
print("rows", n0, "cols out", out.shape[1], "synonym pairs", len(pairs))
print("fast cutoff s/item", round(cut, 3), "fast n", out.y_fast.sum(), "2s n", out.y_fast2s.sum(), "fake n", out.y_fake.sum())
print("missing age", out.age.isna().sum())
