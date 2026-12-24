"""Run the archived research pipeline with locally supplied private inputs."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def run(script, *args):
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    subprocess.run([sys.executable, str(ROOT / "src" / script), *map(str, args)],
                   cwd=ROOT, env=env, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true",
                        help="Use privately supplied high-toxicity predictions.")
    args = parser.parse_args()
    data = ROOT / "data"
    required = ["s1_model_input.csv", "daphnia_acute_observations.csv"]
    required += (["predictions.csv", "risk_predictions.csv"] if args.archived else
                 ["baseline_predictions.csv", "pointblend_inner.csv"])
    missing = [name for name in required if not (data / name).is_file()]
    if missing:
        parser.error("Missing private inputs in data/: " + ", ".join(missing))
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    if not args.archived:
        run("ra_control.py", "--data", data / "s1_model_input.csv",
            "--archive", data / "baseline_predictions.csv", "--out", work / "ra_control")
        run("high_ra.py")
        shutil.copytree(results, work / "high_ra", dirs_exist_ok=True)
        for filename in ["predictions.csv", "risk_predictions.csv"]:
            shutil.copy2(results / filename, data / filename)
    run("priority.py")
    run("scope_sensitivity.py")

if __name__ == "__main__":
    main()
