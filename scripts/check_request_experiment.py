"""Replay the independent reference test and check for answer-key leakage."""
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.returns_lab.experiment import ARTIFACT, simulate, score


def main():
    bundle = joblib.load(ARTIFACT)
    reference = simulate(104, 2000)
    model = bundle["entries"][bundle["winner"]]
    predictions = score(model, reference)
    stored = bundle["samples"].query("Population == 'Reference'")
    assert reference.Request.tolist() == stored.Request.tolist()
    np.testing.assert_allclose(predictions, stored.Score, atol=1e-12, rtol=0)
    np.testing.assert_allclose(score(model, reference.assign(Truth=1-reference.Truth)),
                               predictions, atol=1e-12, rtol=0)
    assert reference.groupby("Shopper").Truth.nunique().gt(1).any()
    rng = np.random.default_rng(77)
    null = [average_precision_score(rng.permutation(reference.Truth), predictions)
            for _ in range(100)]
    print(f"Actual average precision {average_precision_score(reference.Truth, predictions):.3f}. "
          f"Mean across 100 shuffled answer keys {np.mean(null):.3f}.")
    print("Stored predictions reproduced. Flipping the hidden answers left scores unchanged.")


if __name__ == "__main__":
    main()
