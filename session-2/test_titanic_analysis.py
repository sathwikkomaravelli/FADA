"""Unit and integration tests for Session 2 titanic_analysis module."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import titanic_analysis as ta

SAMPLE_TITANIC_CSV = """PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked
1,0,3,"Braund, Mr. Owen Harris",male,22,1,0,A/5 21171,7.25,,S
2,1,1,"Cumings, Mrs. John Bradley",female,38,1,0,PC 17599,71.2833,C85,C
3,1,3,"Heikkinen, Miss. Laina",female,26,0,0,STON/O2,7.925,,S
4,0,3,"Moran, Mr. James",male,,0,0,330877,8.4583,,
5,1,1,"Bonnell, Miss. Elizabeth",female,58,0,0,113783,26.55,C103,S
6,1,2,"Child, Master. Test",male,5,1,1,12345,15.0,,Q
6,1,2,"Child, Master. Test",male,5,1,1,12345,15.0,,Q
"""


class TestTitanicAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.csv_path = self.tmp_path / "sample.csv"
        self.csv_path.write_text(SAMPLE_TITANIC_CSV, encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_inspect_and_clean_removes_duplicates_and_missing(self) -> None:
        raw_df = ta.load_dataset(self.csv_path)
        before = ta.inspect_dataframe(raw_df)
        self.assertEqual(before["rows"], 7)
        self.assertEqual(before["duplicate_rows"], 1)
        self.assertEqual(before["missing_counts"]["Age"], 1)
        self.assertEqual(before["missing_counts"]["Embarked"], 1)

        cleaned_df, log = ta.clean_titanic_data(raw_df)
        self.assertEqual(log["exact_duplicates_removed"], 1)
        self.assertEqual(len(cleaned_df), 6)
        self.assertEqual(int(cleaned_df.isna().sum().sum()), 0)
        self.assertEqual(str(cleaned_df["Sex"].dtype), "category")
        self.assertEqual(str(cleaned_df["Embarked"].dtype), "category")
        self.assertEqual(str(cleaned_df["Survived"].dtype), "int8")
        self.assertTrue(bool(cleaned_df["HasCabin"].iloc[1]))
        self.assertFalse(bool(cleaned_df["HasCabin"].iloc[0]))
        self.assertEqual(str(cleaned_df["Deck"].iloc[1]), "C")
        self.assertEqual(str(cleaned_df["Deck"].iloc[0]), "Unknown")

    def test_filter_sort_group_aggregate(self) -> None:
        raw_df = ta.load_dataset(self.csv_path)
        cleaned_df, _ = ta.clean_titanic_data(raw_df)
        result = ta.filter_sort_group_aggregate(cleaned_df)

        self.assertEqual(result["filters"]["first_class_female_survivors_count"], 2)
        self.assertEqual(result["filters"]["children_under_18_count"], 1)
        self.assertEqual(result["top_10_fares"][0]["PassengerId"], 2)
        self.assertTrue(len(result["grouped_by_class_and_sex"]) >= 3)

    def test_numpy_vs_loop_results_match(self) -> None:
        raw_df = ta.load_dataset(self.csv_path)
        cleaned_df, _ = ta.clean_titanic_data(raw_df)
        bench = ta.benchmark_numpy_vs_loop(cleaned_df, repeat_factor=50)

        self.assertTrue(bench["results_match"])
        self.assertLess(bench["dataset_max_abs_diff"], 1e-12)
        self.assertEqual(bench["benchmark_elements"], 300)

    def test_end_to_end_pipeline_writes_outputs(self) -> None:
        cleaned_csv = self.tmp_path / "cleaned.csv"
        summary_json = self.tmp_path / "summary.json"
        summary = ta.run_pipeline(
            self.csv_path, cleaned_csv, summary_json, repeat_factor=20
        )

        self.assertTrue(cleaned_csv.exists())
        self.assertTrue(summary_json.exists())
        loaded_cleaned = pd.read_csv(cleaned_csv)
        self.assertEqual(len(loaded_cleaned), 6)

        saved_json = json.loads(summary_json.read_text(encoding="utf-8"))
        self.assertEqual(saved_json["cleaning_log"]["exact_duplicates_removed"], 1)
        self.assertEqual(saved_json["inspection_after"]["total_missing_cells"], 0)
        self.assertEqual(summary["numpy_vs_loop_benchmark"]["results_match"], True)


if __name__ == "__main__":
    unittest.main()
