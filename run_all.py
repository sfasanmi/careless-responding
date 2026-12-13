"""Runs all seven steps in order and reports how long each took.
Usage:  python run_all.py
"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["step1_prepare.py", "step2_tune.py", "step3_models.py", "step4_descriptive.py",
         "step5_reliability.py", "step6_figures.py", "step7_summary.py"]

for step in STEPS:
    print(f"\n>>> Running {step} ...", flush=True)
    t = time.time()
    done = subprocess.run([sys.executable, str(HERE / step)], cwd=HERE)
    if done.returncode != 0:
        sys.exit(f"\n{step} stopped with an error (see the message above). Fix it, then rerun from this step.")
    print(f">>> {step} finished in {(time.time() - t) / 60:.1f} min", flush=True)
print("\nAll steps finished. Results: outputs/results   Figures: outputs/figures")
