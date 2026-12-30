"""Unit and integration tests for Session 1 student_processor module."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

import student_processor as sp


SAMPLE_CSV = """student_id,name,department,math,physics,chemistry,computer_science,english
1,Alice,CSE,95,90,92,98,91
2,Bob,ECE,70,72,68,74,66
3,Charlie,ME,35,45,50,42,40
"""

SAMPLE_API_USERS = [
    {
        "id": 1,
        "username": "alice_w",
        "email": "alice@example.com",
        "phone": "111-222-3333",
        "website": "alice.dev",
        "address": {"city": "Metropolis"},
        "company": {"name": "TechCorp"},
    },
    {
        "id": 2,
        "username": "bob_b",
        "email": "bob@example.com",
        "phone": "444-555-6666",
        "website": "bob.dev",
        "address": {"city": "Gotham"},
        "company": {"name": "BuildIt"},
    },
]


class TestStudentProcessor(unittest.TestCase):
    """Verify CSV loading, grading, API fetching, merging, and JSON export."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.csv_path = self.tmp_path / "students.csv"
        self.csv_path.write_text(SAMPLE_CSV, encoding="utf-8")

        self.api_file = self.tmp_path / "sample_api.json"
        self.api_file.write_text(json.dumps(SAMPLE_API_USERS), encoding="utf-8")

        self.output_path = self.tmp_path / "combined.json"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_load_students_csv_parses_marks_as_ints(self) -> None:
        students = sp.load_students_csv(self.csv_path)
        self.assertEqual(len(students), 3)
        self.assertEqual(students[0]["student_id"], 1)
        self.assertEqual(students[0]["name"], "Alice")
        self.assertEqual(students[0]["marks"]["math"], 95)
        self.assertIsInstance(students[0]["marks"]["english"], int)

    def test_load_students_csv_missing_column_raises(self) -> None:
        bad_csv = self.tmp_path / "bad.csv"
        bad_csv.write_text("student_id,name\n1,Test\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            sp.load_students_csv(bad_csv)

    def test_assign_grade_boundaries(self) -> None:
        self.assertEqual(sp.assign_grade(95.0), "A+")
        self.assertEqual(sp.assign_grade(90.0), "A+")
        self.assertEqual(sp.assign_grade(80.0), "A")
        self.assertEqual(sp.assign_grade(70.0), "B+")
        self.assertEqual(sp.assign_grade(60.0), "B")
        self.assertEqual(sp.assign_grade(50.0), "C")
        self.assertEqual(sp.assign_grade(40.0), "D")
        self.assertEqual(sp.assign_grade(39.9), "F")

    def test_compute_student_results_and_summary(self) -> None:
        students = sp.load_students_csv(self.csv_path)
        results = sp.compute_student_results(students)

        # Alice: 95+90+92+98+91 = 466 / 500 = 93.2% (A+, Pass)
        self.assertEqual(results[0]["total"], 466)
        self.assertEqual(results[0]["percentage"], 93.2)
        self.assertEqual(results[0]["grade"], "A+")
        self.assertEqual(results[0]["status"], "Pass")

        # Charlie has math=35 (< 40), so status must be Fail even though overall >= 40%
        self.assertEqual(results[2]["total"], 212)
        self.assertEqual(results[2]["percentage"], 42.4)
        self.assertEqual(results[2]["grade"], "D")
        self.assertEqual(results[2]["status"], "Fail")

        summary = sp.compute_class_summary(results)
        self.assertEqual(summary["total_students"], 3)
        self.assertEqual(summary["passed_count"], 2)
        self.assertEqual(summary["failed_count"], 1)
        self.assertEqual(summary["top_scorer"]["name"], "Alice")
        self.assertEqual(summary["lowest_scorer"]["name"], "Charlie")
        self.assertEqual(summary["grade_distribution"], {"A+": 1, "B+": 1, "D": 1})

    @patch("student_processor.requests.get")
    def test_fetch_supplementary_data_success(self, mock_get: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = SAMPLE_API_USERS
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        data = sp.fetch_supplementary_data("https://example.com/users", timeout=5)
        mock_get.assert_called_once_with("https://example.com/users", timeout=5)
        self.assertEqual(len(data), 2)
        self.assertEqual(data[0]["username"], "alice_w")

    @patch("student_processor.requests.get")
    def test_get_supplementary_records_falls_back_on_request_error(
        self, mock_get: MagicMock
    ) -> None:
        mock_get.side_effect = requests.ConnectionError("Network down")

        records, source = sp.get_supplementary_records(
            api_url="https://example.com/users",
            api_file=None,
            fallback_file=self.api_file,
        )
        self.assertEqual(len(records), 2)
        self.assertTrue(source.startswith("fallback_file:"))

    def test_merge_student_and_api_data(self) -> None:
        students = sp.load_students_csv(self.csv_path)
        results = sp.compute_student_results(students)
        merged = sp.merge_student_and_api_data(results, SAMPLE_API_USERS)

        self.assertEqual(merged[0]["supplementary_info"]["city"], "Metropolis")
        self.assertEqual(merged[0]["supplementary_info"]["company"], "TechCorp")
        self.assertEqual(merged[2]["supplementary_info"], {})

    def test_end_to_end_main_with_local_api_file(self) -> None:
        exit_code = sp.main(
            [
                "--csv",
                str(self.csv_path),
                "--api-file",
                str(self.api_file),
                "--output",
                str(self.output_path),
            ]
        )
        self.assertEqual(exit_code, 0)
        self.assertTrue(self.output_path.exists())

        saved = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertIn("metadata", saved)
        self.assertIn("summary", saved)
        self.assertIn("students", saved)
        self.assertEqual(saved["summary"]["total_students"], 3)
        self.assertEqual(saved["students"][1]["supplementary_info"]["username"], "bob_b")


if __name__ == "__main__":
    unittest.main()
