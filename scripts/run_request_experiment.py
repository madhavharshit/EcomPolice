"""Rebuild the classroom experiment and atomically publish the fitted bundle."""
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
import joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.returns_lab.experiment import ARTIFACT, fit_experiment

def build_experiment():
    bundle = fit_experiment()
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ARTIFACT.parent, delete=False) as temp:
        joblib.dump(bundle, temp, compress=3)
    Path(temp.name).replace(ARTIFACT)
    return bundle


if __name__ == "__main__":
    bundle = build_experiment()
    print(bundle["winner"], bundle["ap_interval"])
    print(bundle["metrics"].round(3).to_string(index=False))
