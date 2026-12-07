import json
import unittest
from pathlib import Path


root = Path(__file__).resolve().parents[1]
class TestPatientSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = root / "manifests" / "patient_splits.json"

        cls.manifest = json.loads(
            path.read_text(encoding="utf-8")
        )

    def test_patient_counts(self):
        self.assertEqual(len(self.manifest["train"]), 6)
        self.assertEqual(len(self.manifest["validation"]), 2)
        test = self.manifest["test"]
        self.assertEqual(len(test["adult"]), 2)
        self.assertEqual(len(test["adolescent"]), 10)
        self.assertEqual(len(test["child"]), 10)

    def test_patient_disjointness(self):
        groups = [
            self.manifest["train"],
            self.manifest["validation"],
            self.manifest["test"]["adult"],
            self.manifest["test"]["adolescent"],
            self.manifest["test"]["child"]
        ]

        all_patients = [
            patient
            for group in groups
            for patient in group
        ]

        self.assertEqual(len(all_patients), 30)
        self.assertEqual(len(set(all_patients)), 30)

    def test_development_patient(self):
        self.assertIn(
            "adult#001",
            self.manifest["train"]
        )

    def test_adult_only_development(self):
        development = (
            self.manifest["train"]
            + self.manifest["validation"]
        )

        self.assertTrue(
            all(p.startswith("adult#") for p in development)
        )

    def test_complete_population(self):
        expected = {
            f"{cohort}#{i:03d}"
            for cohort in ["adult", "adolescent", "child"]
            for i in range(1, 11)
        }

        observed = set(
            self.manifest["train"]
            + self.manifest["validation"]
            + self.manifest["test"]["adult"]
            + self.manifest["test"]["adolescent"]
            + self.manifest["test"]["child"]
        )

        self.assertEqual(observed, expected)

    def test_test_cohort_labels(self):
        for cohort, patients in self.manifest["test"].items():
            self.assertTrue(
                all(p.startswith(f"{cohort}#") for p in patients)
            )


if __name__ == "__main__":
    unittest.main()