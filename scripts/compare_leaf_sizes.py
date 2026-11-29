"""Compare three leaf sizes on validation, then check the winner against the previous 16-request forest."""
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.returns_lab.experiment import ARTIFACT, INPUTS, raw_signal, score, simulate


def main():
    fresh_seed = 107
    entries = joblib.load(ARTIFACT)["entries"]
    current = entries["Random forest"]
    train = simulate(101, 4500)
    calibration = simulate(102, 1500)
    validation = simulate(103, 1500)
    models = {}
    validation_ap = {}
    for size in (8, 16, 32):
        model = clone(current["model"]).set_params(randomforestclassifier__min_samples_leaf=size)
        model.fit(train[INPUTS], train.Truth)
        calibrator = clone(current["calibrator"]).fit(raw_signal(model, calibration), calibration.Truth)
        models[size] = {"model": model, "calibrator": calibrator}
        predictions = score(models[size], validation)
        if size == current["model"].steps[-1][1].min_samples_leaf:
            np.testing.assert_allclose(predictions, score(current, validation), rtol=0, atol=1e-12)
        validation_ap[size] = average_precision_score(validation.Truth, predictions)
        print(f"Leaf {size} validation AP {validation_ap[size]:.6f}")
    winner = max(validation_ap, key=validation_ap.get)
    print(f"Validation winner {winner}; logistic regression AP {entries['Logistic regression']['validation_ap']:.6f}")
    test = simulate(fresh_seed, 2000)
    print(f"Fresh seed {fresh_seed}, {len(test)} returns, {test.Truth.sum()} fraudulent")
    for label, entry in [("Previous leaf 16", models[16]), ("Validation winner", models[winner])]:
        print(label, average_precision_score(test.Truth, score(entry, test)))


if __name__ == "__main__":
    main()
