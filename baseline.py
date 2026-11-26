"""Traditional ML baseline: TF-IDF + Logistic Regression.

Trains on the public human-written emails and predicts on the same four test files
that the LLM classifier uses. Run with: python baseline.py
"""
import csv
import json
import re
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

import ingest_data

DATA_DIR = Path(__file__).parent / "dataset" / "data"
RESULTS_DIR = Path(__file__).parent / "results"
TEST_FILES = ["human_phishing", "human_valid", "llm_phishing", "llm_valid"]
SEED = 0
NEAR_DUPLICATE = 0.8  # Jaccard similarity of 5-word shingles


def words(email):
    return re.findall(r"\w+", email["Body"].lower())


def shingles(email):
    w = words(email)
    return {tuple(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


def load_splits(data_dir):
    """Return (train, test): train is a list of emails, test a list of (group, email)."""
    data_dir = Path(data_dir)
    test = [(name.split("_")[0], email)
            for name in TEST_FILES
            for email in ingest_data.open_json_file(data_dir / f"{name}.json")]
    test_shingles = [shingles(email) for _, email in test]

    train, seen = [], set()
    for email in ingest_data.open_json_file(data_dir / "original.json"):
        # "Manual" is the private collection the test set is drawn from
        if email["Source"] == "Manual" or email["Language"] != "en":
            continue
        if email["Type"] not in ("Phishing", "Valid"):
            continue
        body = tuple(words(email))
        if body in seen:
            continue
        mine = shingles(email)
        if any(len(mine & s) / len(mine | s) >= NEAR_DUPLICATE for s in test_shingles if mine | s):
            continue
        seen.add(body)
        train.append(email)
    return train, test


def metrics(truth, predicted):
    pairs = [(bool(t), bool(p)) for t, p in zip(truth, predicted)]
    tp = sum(t and p for t, p in pairs)
    fp = sum(p and not t for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    tn = sum(not t and not p for t, p in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(pairs),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def main():
    train, test = load_splits(DATA_DIR)
    # same input text as the LLM classifier gets
    train_text = ingest_data.generate_list(train)
    train_labels = [e["Type"] == "Phishing" for e in train]
    test_text = ingest_data.generate_list([e for _, e in test])

    model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = metrics(train_labels, cross_val_predict(model, train_text, train_labels, cv=folds))

    model.fit(train_text, train_labels)

    probabilities, latencies = [], []
    for text in test_text:  # one at a time, to compare with the LLM's per-email latency
        start = time.perf_counter()
        probabilities.append(model.predict_proba([text])[0][1])
        latencies.append(time.perf_counter() - start)
    predicted = [p >= 0.5 for p in probabilities]

    report = {
        "train_counts": {"phishing": sum(train_labels), "valid": len(train_labels) - sum(train_labels)},
        "cross_validation_on_training_data": cv,
        "test": {},
        "mean_latency_seconds": sum(latencies) / len(latencies),
    }
    for group in ("human", "llm"):
        rows = [i for i, (g, _) in enumerate(test) if g == group]
        report["test"][group] = metrics([test[i][1]["Type"] == "Phishing" for i in rows],
                                        [predicted[i] for i in rows])

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "baseline_metrics.json").write_text(json.dumps(report, indent=2))
    with open(RESULTS_DIR / "baseline_predictions.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["group", "id", "original_id", "truth", "prediction", "phishing_probability"])
        for (group, email), guess, probability in zip(test, predicted, probabilities):
            out.writerow([group, email["No."], email["Original_ID"], email["Type"],
                          "Phishing" if guess else "Valid", f"{probability:.4f}"])

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
