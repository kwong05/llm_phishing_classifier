import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import baseline


def email(no, body, kind="Valid", source="CEAS", language="en", original=None):
    return {"No.": no, "Original_ID": original or no, "Sender": "a@b.com", "Subject": "s",
            "Body": body, "URL": None, "Type": kind, "Source": source, "Language": language}


class LoadSplits(unittest.TestCase):
    def test_training_data_excludes_test_pool_spam_foreign_and_duplicates(self):
        shared = "please verify your account now by following the secure link we sent to you today"
        original = [
            email(1, "keep this ordinary mailing list message about the compiler release schedule"),
            email(2, "from the private test collection", source="Manual"),
            email(3, "buy cheap watches", kind="Spam"),
            email(4, "bonjour tout le monde", language="fr"),
            email(5, "Dear friend I have a business proposal", kind="Phishing"),
            email(6, "dear friend, I have a business proposal!", kind="Phishing"),
            email(7, shared + " thanks", kind="Phishing"),
        ]
        with tempfile.TemporaryDirectory() as d:
            files = {"original": original, "human_phishing": [], "human_valid": [],
                     "llm_phishing": [email(100, shared, kind="Phishing")], "llm_valid": []}
            for name, rows in files.items():
                (Path(d) / f"{name}.json").write_text(json.dumps(rows))
            train, test = baseline.load_splits(d)

        self.assertEqual([e["No."] for e in train], [1, 5])
        self.assertEqual([(g, e["No."]) for g, e in test], [("llm", 100)])

    def test_real_test_set_matches_the_midterm_report(self):
        _, test = baseline.load_splits(baseline.DATA_DIR)
        counts = {}
        for group, e in test:
            counts[group, e["Type"]] = counts.get((group, e["Type"]), 0) + 1
        self.assertEqual(counts, {("human", "Phishing"): 91, ("human", "Valid"): 87,
                                  ("llm", "Phishing"): 91, ("llm", "Valid"): 87})


class Metrics(unittest.TestCase):
    def test_reproduces_the_midterm_llm_numbers(self):
        truth = [True] * 91 + [False] * 87
        predicted = [True] * 88 + [False] * 3 + [True] * 6 + [False] * 81
        m = baseline.metrics(truth, predicted)

        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (88, 6, 3, 81))
        percents = [round(100 * m[k], 2) for k in ("accuracy", "precision", "recall", "f1", "fpr")]
        self.assertEqual(percents, [94.94, 93.62, 96.70, 95.14, 6.90])

    def test_numpy_predictions_can_be_saved_as_json(self):
        m = baseline.metrics([True, False], np.array([True, True]))
        self.assertEqual(json.loads(json.dumps(m))["fp"], 1)


if __name__ == "__main__":
    unittest.main()
