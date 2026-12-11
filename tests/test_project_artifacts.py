import csv
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSavedArtifactsAndResults(unittest.TestCase):
    def test_required_model_artifacts_exist(self):
        expected_files = [
            REPO_ROOT / "models" / "part_a_knn.joblib",
            REPO_ROOT / "models" / "part_a_linear_regression.joblib",
            REPO_ROOT / "models" / "part_b_kmeans.joblib",
            REPO_ROOT / "models" / "part_b_knn.joblib",
            REPO_ROOT / "models" / "part_b_logreg.joblib",
            REPO_ROOT / "part_a_numerical" / "data" / "part_a_knn.joblib",
            REPO_ROOT / "part_a_numerical" / "data" / "part_a_linear_regression.joblib",
            REPO_ROOT / "part_b_images" / "models" / "part_b_kmeans.joblib",
            REPO_ROOT / "part_b_images" / "models" / "part_b_knn.joblib",
            REPO_ROOT / "part_b_images" / "models" / "part_b_logreg.joblib",
            REPO_ROOT / "part_c_text" / "Dataset" / "artifacts.joblib",
            REPO_ROOT / "part_c_text" / "Dataset" / "numpy_lr_params.npz",
        ]
        for path in expected_files:
            self.assertTrue(path.is_file(), f"Missing artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty artifact: {path}")

    def test_part_b_group_split_has_no_group_leakage(self):
        splits_path = REPO_ROOT / "part_b_images" / "notebooks" / "splits_part_b.csv"
        self.assertTrue(splits_path.is_file())

        group_splits = {}
        labels = set()
        splits = set()
        with splits_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, ["path", "label", "split", "group"])
            for row in reader:
                labels.add(row["label"])
                splits.add(row["split"])
                group_splits.setdefault(row["group"], set()).add(row["split"])

        self.assertEqual(labels, {"5", "10", "20", "50", "100"})
        self.assertEqual(splits, {"train", "val", "test"})
        for group_id, assigned in group_splits.items():
            self.assertEqual(len(assigned), 1, f"Group {group_id} leaks across splits: {assigned}")

    def test_part_b_results_csv_is_valid(self):
        results_path = REPO_ROOT / "part_b_images" / "results" / "test_results_part_b.csv"
        with results_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 3)
        for row in rows:
            acc = float(row["accuracy"])
            f1 = float(row["macro_f1"])
            self.assertTrue(0.0 <= acc <= 1.0)
            self.assertTrue(0.0 <= f1 <= 1.0)

    def test_part_c_results_csv_is_valid(self):
        results_path = REPO_ROOT / "part_c_text" / "Dataset" / "egy_test_results_summary.csv"
        with results_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 6)
        metric_cols = ["Accuracy", "Macro-F1", "P(neg)", "R(neg)", "F1(neg)", "P(pos)", "R(pos)", "F1(pos)"]
        for row in rows:
            for col in metric_cols:
                val = float(row[col])
                self.assertTrue(0.0 <= val <= 1.0, f"{row['Model']} {col}={val} out of bounds")


if __name__ == "__main__":
    unittest.main()
