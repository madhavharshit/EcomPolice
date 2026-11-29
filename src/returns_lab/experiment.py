"""Return-request experiment. All probabilities in the simulator are assumptions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/models/return_request_v1.joblib"
NUM = ["Value_INR", "Days_after_delivery", "Earlier_requests", "Earlier_defect_claims"]
CAT = ["Category", "Reason"]
INPUTS = NUM + CAT
REGIMES = ["Reference", "Rarer fraud", "Weaker signals"]
CATALOG = [
    ("Electronics", "Wireless noise-cancelling headphones", 5999, "🎧"),
    ("Clothing", "Cotton Oxford shirt", 1499, "👕"),
    ("Footwear", "Everyday running shoes", 2999, "👟"),
    ("Home", "Stoneware coffee mug set", 849, "☕"),
    ("Bags", "Everyday commuter backpack", 1899, "🎒"),
    ("Sports", "Indoor basketball", 1199, "🏀"),
]
REASONS = ["Defective", "Item differs from listing", "Changed mind", "Fit or size"]


def simulate(seed, shoppers=1000, regime="Reference"):
    """An independent population of return requests. IDs are namespaced by seed."""
    if regime not in REGIMES:
        raise ValueError("Unknown simulation regime")
    rng = np.random.default_rng(seed)
    records = []
    for shopper in range(shoppers):
        tendency = rng.normal()
        count = 1 + rng.poisson(np.exp(.75 + .32 * tendency))
        days = np.sort(rng.choice(365, size=min(count, 365), replace=False))
        earlier_defects = 0
        for prior, day in enumerate(days):
            category, product, price, _ = CATALOG[rng.integers(len(CATALOG))]
            amount = round(price * rng.lognormal(0, .24), 2)
            # Hidden intent varies per event. Customer propensity is never a feature.
            log_odds = -2.45 + .95*tendency + .45*np.log(amount/2000)
            if regime == "Rarer fraud":
                log_odds -= 1.2
            fraud = rng.random() < 1 / (1 + np.exp(-log_odds))
            signal = fraud and (regime != "Weaker signals" or rng.random() < .35)
            mix = [.53, .29, .12, .06] if signal else [.16, .16, .38, .30]
            reason = rng.choice(REASONS, p=mix)
            late = rng.random() < (.60 if signal else .19)
            elapsed = rng.integers(22, 31) if late else rng.integers(1, 26)
            records.append((f"R{seed}-{shopper:05}-{prior+1}", f"C{seed}-{shopper:05}",
                            pd.Timestamp("2025-01-01")+pd.Timedelta(days=int(day)),
                            product, category, amount, reason, int(elapsed), prior,
                            earlier_defects, int(fraud)))
            earlier_defects += int(reason == "Defective")
    return pd.DataFrame(records, columns=["Request", "Shopper", "Requested", "Product",
                        "Category", "Value_INR", "Reason", "Days_after_delivery",
                        "Earlier_requests", "Earlier_defect_claims", "Truth"])


def pipeline(estimator):
    transform = ColumnTransformer([("scale", StandardScaler(), NUM),
                                   ("encode", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return make_pipeline(transform, estimator)


def raw_signal(model, frame):
    prob = model.predict_proba(frame[INPUTS])[:, 1].clip(1e-6, 1-1e-6)
    return np.log(prob/(1-prob)).reshape(-1, 1)


def score(entry, frame):
    return entry["calibrator"].predict_proba(raw_signal(entry["model"], frame))[:, 1]


def measures(truth, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(truth, scores >= threshold, labels=[0, 1]).ravel()
    return dict(requests=len(truth), prevalence=np.mean(truth), AP=average_precision_score(truth, scores),
                ROC_AUC=roc_auc_score(truth, scores), Brier=brier_score_loss(truth, scores),
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                caught=int(tp), false_alarms=int(fp), missed=int(fn), cleared=int(tn))


def fit_experiment():
    train = simulate(101, 4500)
    calibration = simulate(102, 1500)
    validation = simulate(103, 1500)
    candidates = {"Base rate": DummyClassifier(strategy="prior"),
                  "Logistic regression": LogisticRegression(max_iter=1000),
                  "Random forest": RandomForestClassifier(n_estimators=140, min_samples_leaf=16,
                                                         random_state=101, n_jobs=-1)}
    entries = {}
    for name, estimator in candidates.items():
        model = pipeline(estimator).fit(train[INPUTS], train.Truth)
        calibrator = LogisticRegression(C=1e4).fit(raw_signal(model, calibration), calibration.Truth)
        entry = {"model": model, "calibrator": calibrator}
        predictions = score(entry, validation)
        precision, recall, thresholds = precision_recall_curve(validation.Truth, predictions)
        f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-12)
        entry.update(threshold=float(thresholds[f1.argmax()]), validation_ap=average_precision_score(validation.Truth, predictions))
        entries[name] = entry
    winner = max(entries, key=lambda name: entries[name]["validation_ap"])
    rows = []
    samples = []
    for seed, regime in zip((104, 105, 106), REGIMES):
        test = simulate(seed, 2000, regime)
        for name, entry in entries.items():
            probabilities = score(entry, test)
            rows.append(dict(population=regime, model=name, **measures(test.Truth, probabilities, entry["threshold"])))
        samples.append(test.assign(Score=score(entries[winner], test), Population=regime))
    reference = samples[0]
    # Resample shoppers together to retain within-shopper dependence.
    clusters = list(reference.groupby("Shopper", sort=False).indices.values())
    rng = np.random.default_rng(701)
    ap = []
    for _ in range(300):
        indexes = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        ap.append(average_precision_score(reference.Truth.to_numpy()[indexes], reference.Score.to_numpy()[indexes]))
    return dict(entries=entries, winner=winner, metrics=pd.DataFrame(rows), samples=pd.concat(samples),
                ap_interval=np.quantile(ap, [.025, .975]), sizes=[len(train), len(calibration), len(validation)])
