# Detecting Careless Survey Responses Using Data Mining Techniques

Analysis code for the course paper *Detecting Careless Survey Responses Using Data Mining Techniques*.
The scripts reproduce every number, table and figure in the paper from the public
Depression Anxiety Stress Scales (DASS-42) data collected by OpenPsychometrics.

## 1. Install Python and the packages (once)

1. Install **Python 3.10 or newer** from python.org (on Windows, tick "Add Python to PATH").
2. Open a terminal in this folder and install the packages:
   ```
   pip install -r requirements.txt
   ```
   (On a Mac you may need `pip3` and `python3` instead of `pip` and `python`.)

## 2. Add the data

The data are not included in this repository. Download `DASS_data_21.02.19.zip` from
<https://openpsychometrics.org/_rawdata/>, unzip it, and copy **data.csv** into the `data` folder:
```
data/data.csv
```

## 3. (Optional) Quick test

Set `QUICK_TEST = True` in `config.py` to run everything on 8,000 respondents (about 15 minutes).
Results will differ from the paper. Set it back to `False` for the real run.

## 4. Run the analysis

Steps 1–7 (about 45–75 minutes on a typical laptop):
```
python run_all.py
```
Then the two optional steps:
```
python step8_extras.py
python step9_foldwise_check.py
```

| Step | Script | What it does | Paper output |
|---|---|---|---|
| 1 | `step1_prepare.py` | Cleans data, builds careless-responding indices and labels | Section III, Table I |
| 2 | `step2_tune.py` | Parameter-tuning curves (5-fold CV) | Table II, Fig. 3 |
| 3 | `step3_models.py` | 10-fold models, baselines, class weighting, 2-second rule, ablation, permutation importance, learning curves (slowest step) | Table III, Figs. 4–5 |
| 4 | `step4_descriptive.py` | Exploratory figures, Apriori association rules, k-means pacing clusters | Figs. 1, 2, 7; Table IV |
| 5 | `step5_reliability.py` | Cronbach's alpha before and after removing flagged respondents | Table V |
| 6 | `step6_figures.py` | Draws the tuning, learning-curve and importance figures | Figs. 3–5 |
| 7 | `step7_summary.py` | Prints key numbers and saves tables as CSV | All tables |
| 8 | `step8_extras.py` | XGBoost, SMOTE and SHAP (needs xgboost, shap, imbalanced-learn) | Table III (XGBoost), Fig. 6 |
| 9 | `step9_foldwise_check.py` | Re-estimates Mahalanobis distance and psychometric synonyms inside each training fold, and picks the F1 threshold inside each fold (verification) | Robustness check |

Steps 5 and 6 need step 3; steps 8 and 9 need steps 1 and 3.

## 5. Outputs

- `outputs/results/` — JSON results and CSV tables. The copies in this repository are the ones reported in the paper.
- `outputs/figures/` — the figures used in the paper.

The cleaned data and per-respondent model scores (`clean_data.pkl`, `*.npy`) are not included; the scripts recreate them.

## Files

- `config.py` — data location and quick-test switch (the only file you need to edit)
- `common.py` — shared feature lists, the four scikit-learn models and the plot style
- `step1` … `step9` — the analysis steps above

## Notes

The paper used scikit-learn 1.9.1, XGBoost 3.4.1, imbalanced-learn 0.14.2 and SHAP 0.54.1, with random seed 42.
Small differences (third decimal) can come from other package versions.
