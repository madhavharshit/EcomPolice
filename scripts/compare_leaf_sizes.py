"""Compare three leaf sizes on validation, then check the winner against the previous 16-request forest."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.returns_lab.experiment import ARTIFACT, ROOT, INPUTS, raw_signal, score, simulate


def main():
    fresh_seed = 107
    entries = joblib.load(ARTIFACT)["entries"]
    current = entries["Random forest"]
    train = simulate(101, 4500)
    calibration = simulate(102, 1500)
    validation = simulate(103, 1500)
    cutoffs = {}
    models = {}
    validation_ap = {}
    for size in (8, 16, 32):
        model = clone(current["model"]).set_params(randomforestclassifier__min_samples_leaf=size)
        model.fit(train[INPUTS], train.Truth)
        calibrator = clone(current["calibrator"]).fit(raw_signal(model, calibration), calibration.Truth)
        models[size] = {"model": model, "calibrator": calibrator}
        predictions = score(models[size], validation)
        precision, recall, thresholds = precision_recall_curve(validation.Truth, predictions)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        cutoffs[size] = thresholds[f1.argmax()]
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

    reference = simulate(104, 2000)
    scores = {size: score(models[size], reference) for size in (16, 32)}
    budgets = [int((scores[size] >= cutoffs[size]).sum()) for size in (16, 32)]
    rows = []
    for budget in budgets:
        row = {"Reviews per model": budget}
        for size, probabilities in scores.items():
            order = np.lexsort((reference.Request.to_numpy(), -probabilities))
            caught = int(reference.Truth.iloc[order[:budget]].sum())
            row[f"Caught · leaf {size}"] = caught
            row[f"F1 · leaf {size}"] = 2 * caught / (budget + reference.Truth.sum())
        rows.append(row)
    results = pd.DataFrame(rows)
    destination = ROOT / "artifacts/evaluation/equal_budget_reference.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination, index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
