"""Settings for the careless-responding analysis. Edit this file only."""
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Put the DASS file (data.csv from the DASS_data_21.02.19 zip) in the data folder.
DATA_CSV = BASE / "data" / "data.csv"

# Set to True for a fast test run on 8,000 respondents (results will differ from the paper).
QUICK_TEST = False

RESULTS = BASE / "outputs" / "results"   # JSON results, cleaned data, model scores
FIGURES = BASE / "outputs" / "figures"   # PNG figures for the paper
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
CLEAN_DATA = RESULTS / "clean_data.pkl"
