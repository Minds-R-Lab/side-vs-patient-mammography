"""Synthetic CPU-only unit tests for four-view label loading in benchmark_mammography."""

import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_mammography import build_fourview_samples, format_missing_label_report


def _write_synthetic_patient(
    root: Path, patient_id: str, label_lines: list[str] | None
) -> None:
    """Create a synthetic four-view patient directory with tiny .npy arrays."""
    patient_dir = root / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)
    dummy_view = np.zeros((2, 2), dtype=np.float32)
    for view_name in ("L_CC", "L_MLO", "R_CC", "R_MLO"):
        np.save(patient_dir / f"{view_name}.npy", dummy_view)
    if label_lines is not None:
        (patient_dir / "label.txt").write_text(
            "\n".join(label_lines) + "\n", encoding="utf-8"
        )


class FourViewLabelLoadingTest(unittest.TestCase):
    """Verify missing/invalid side labels are distinguished from documented negatives."""

    def test_diagnosis_missing_right_label_excluded_and_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_patient(
                root,
                "P_EXPLICIT_NEG",
                ["left_label: Malignant", "right_label: Normal"],
            )
            _write_synthetic_patient(
                root,
                "P_EXPLICIT_BENIGN",
                ["left_label: Benign", "right_label: Normal"],
            )
            _write_synthetic_patient(
                root,
                "P_MISSING_R",
                ["left_label: Malignant"],
            )

            samples, report = build_fourview_samples(
                root, task="diagnosis", return_report=True
            )

            self.assertEqual([s["patient_id"] for s in samples], ["P_EXPLICIT_BENIGN", "P_EXPLICIT_NEG"])
            self.assertEqual(samples[0]["left_label"], 0)
            self.assertEqual(samples[0]["right_label"], 0)
            self.assertEqual(samples[1]["left_label"], 1)
            self.assertEqual(samples[1]["right_label"], 0)

            self.assertEqual(report["total_fourview_patients"], 3)
            self.assertEqual(report["loaded_patients"], 2)
            self.assertEqual(report["excluded_patients"], 1)
            self.assertEqual(report["missing_right_patients"], ["P_MISSING_R"])
            self.assertEqual(report["missing_left_patients"], [])
            self.assertEqual(report["missing_both_patients"], [])
            self.assertEqual(report["invalid_label_patients"], {})
            self.assertEqual(report["affected_patient_ids"], ["P_MISSING_R"])

            summary = format_missing_label_report(report)
            self.assertIn("2/3 four-view patients loaded, 1 excluded", summary)
            self.assertIn("P_MISSING_R", summary)

    def test_diagnosis_blank_and_invalid_labels_not_coerced_to_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_patient(
                root,
                "P_BLANK_R",
                ["left_label: Normal", "right_label:   "],
            )
            _write_synthetic_patient(
                root,
                "P_INVALID_R",
                ["left_label: Normal", "right_label: Unknown"],
            )

            samples, report = build_fourview_samples(
                root, task="diagnosis", return_report=True
            )

            self.assertEqual(samples, [])
            self.assertEqual(report["total_fourview_patients"], 2)
            self.assertEqual(report["loaded_patients"], 0)
            self.assertEqual(report["excluded_patients"], 2)
            self.assertEqual(report["missing_right_patients"], ["P_BLANK_R"])
            self.assertEqual(
                report["invalid_label_patients"],
                {"P_INVALID_R": {"right_label": "Unknown"}},
            )
            self.assertEqual(report["affected_patient_ids"], ["P_BLANK_R", "P_INVALID_R"])

    def test_birads_missing_right_label_not_defaulted_to_birads_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_patient(
                root,
                "P_EXPLICIT_BIRADS_1",
                ["left_birads: 4A", "right_birads: 1"],
            )
            _write_synthetic_patient(
                root,
                "P_MISSING_R_BIRADS",
                ["left_birads: 4"],
            )

            samples, report = build_fourview_samples(
                root, task="birads", return_report=True
            )

            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["patient_id"], "P_EXPLICIT_BIRADS_1")
            self.assertEqual(samples[0]["left_label"], 3)
            self.assertEqual(samples[0]["right_label"], 0)

            self.assertEqual(report["total_fourview_patients"], 2)
            self.assertEqual(report["loaded_patients"], 1)
            self.assertEqual(report["excluded_patients"], 1)
            self.assertEqual(report["missing_right_patients"], ["P_MISSING_R_BIRADS"])
            self.assertEqual(report["affected_patient_ids"], ["P_MISSING_R_BIRADS"])

    def test_mixed_cohort_and_default_return_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_patient(
                root,
                "P_VALID",
                ["left_label: Normal", "right_label: Normal"],
            )
            _write_synthetic_patient(
                root,
                "P_MISS_L",
                ["right_label: Malignant"],
            )
            _write_synthetic_patient(
                root,
                "P_MISS_R",
                ["left_label: Malignant"],
            )
            _write_synthetic_patient(
                root,
                "P_MISS_BOTH",
                ["age: 52"],
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                samples = build_fourview_samples(root, task="diagnosis")

            self.assertEqual([s["patient_id"] for s in samples], ["P_VALID"])
            self.assertEqual(len(caught), 1)
            self.assertTrue(issubclass(caught[0].category, RuntimeWarning))
            msg = str(caught[0].message)
            self.assertIn("1/4 four-view patients loaded, 3 excluded", msg)
            self.assertIn("P_MISS_L", msg)
            self.assertIn("P_MISS_R", msg)
            self.assertIn("P_MISS_BOTH", msg)

    def test_missing_label_file_counted_as_missing_both(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_patient(root, "P_NO_LABEL_FILE", None)

            for task in ("diagnosis", "birads"):
                with self.subTest(task=task):
                    samples, report = build_fourview_samples(
                        root, task=task, return_report=True
                    )

                    self.assertEqual(samples, [])
                    self.assertEqual(report["total_fourview_patients"], 1)
                    self.assertEqual(report["loaded_patients"], 0)
                    self.assertEqual(report["excluded_patients"], 1)
                    self.assertEqual(report["missing_left_patients"], [])
                    self.assertEqual(report["missing_right_patients"], [])
                    self.assertEqual(report["missing_both_patients"], ["P_NO_LABEL_FILE"])
                    self.assertEqual(report["invalid_label_patients"], {})
                    self.assertEqual(report["affected_patient_ids"], ["P_NO_LABEL_FILE"])

                    summary = format_missing_label_report(report)
                    self.assertIn("0/1 four-view patients loaded, 1 excluded", summary)
                    self.assertIn("Missing both: 1", summary)
                    self.assertIn("P_NO_LABEL_FILE", summary)


if __name__ == "__main__":
    unittest.main()
