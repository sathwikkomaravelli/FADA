"""Session 1 — Python Essentials: Files, APIs & JSON.

Reads student marks from a CSV file, computes per-student totals, percentages,
grades, and class-level statistics using functions, lists, and dictionaries,
fetches supplementary user profile data from a public REST API via ``requests``
(with optional local JSON file fallback), merges both datasets, and writes the
combined output to a new JSON file.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

DEFAULT_CSV_PATH = Path("students.csv")
DEFAULT_OUTPUT_PATH = Path("combined_students.json")
DEFAULT_FALLBACK_PATH = Path("sample_api_data.json")
DEFAULT_API_URL = "https://jsonplaceholder.typicode.com/users"

SUBJECTS: list[str] = [
    "math",
    "physics",
    "chemistry",
    "computer_science",
    "english",
]
MAX_MARKS_PER_SUBJECT = 100
PASS_THRESHOLD = 40.0

GRADE_SCALE: list[tuple[float, str]] = [
    (90.0, "A+"),
    (80.0, "A"),
    (70.0, "B+"),
    (60.0, "B"),
    (50.0, "C"),
    (40.0, "D"),
]


def load_students_csv(csv_path: Path, subjects: list[str] = SUBJECTS) -> list[dict[str, Any]]:
    """Read student records from a CSV file into a list of dictionaries."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    students: list[dict[str, Any]] = []
    with csv_path.open(mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing headers.")

        required_columns = {"student_id", "name", "department", *subjects}
        missing = sorted(required_columns - set(reader.fieldnames))
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            try:
                student_id = int(row["student_id"].strip())
                marks: dict[str, int] = {}
                for subject in subjects:
                    score = int(row[subject].strip())
                    if not (0 <= score <= MAX_MARKS_PER_SUBJECT):
                        raise ValueError(
                            f"{subject} score {score} must be between 0 and {MAX_MARKS_PER_SUBJECT}"
                        )
                    marks[subject] = score
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid data on CSV line {row_number}: {exc}") from exc

            students.append(
                {
                    "student_id": student_id,
                    "name": row["name"].strip(),
                    "department": row["department"].strip(),
                    "marks": marks,
                }
            )

    return students


def assign_grade(percentage: float) -> str:
    """Return a letter grade for the given percentage."""
    for threshold, grade in GRADE_SCALE:
        if percentage >= threshold:
            return grade
    return "F"


def compute_student_results(
    students: list[dict[str, Any]],
    subjects: list[str] = SUBJECTS,
) -> list[dict[str, Any]]:
    """Compute total, max total, percentage, grade, and pass/fail status for each student."""
    max_total = len(subjects) * MAX_MARKS_PER_SUBJECT
    results: list[dict[str, Any]] = []

    for student in students:
        marks: dict[str, int] = student["marks"]
        mark_values: list[int] = [marks[subject] for subject in subjects]
        total = sum(mark_values)
        percentage = round((total / max_total) * 100, 2) if max_total > 0 else 0.0
        grade = assign_grade(percentage)
        passed_all = all(score >= PASS_THRESHOLD for score in mark_values)
        status = "Pass" if passed_all and percentage >= PASS_THRESHOLD else "Fail"

        results.append(
            {
                **student,
                "total": total,
                "max_total": max_total,
                "percentage": percentage,
                "grade": grade,
                "status": status,
            }
        )

    return results


def compute_class_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate class-wide totals, averages, top/bottom performers, and grade counts."""
    if not results:
        return {
            "total_students": 0,
            "passed_count": 0,
            "failed_count": 0,
            "average_total": 0.0,
            "average_percentage": 0.0,
            "top_scorer": None,
            "lowest_scorer": None,
            "grade_distribution": {},
        }

    totals: list[int] = [record["total"] for record in results]
    percentages: list[float] = [record["percentage"] for record in results]

    grade_distribution: dict[str, int] = {}
    for record in results:
        grade = record["grade"]
        grade_distribution[grade] = grade_distribution.get(grade, 0) + 1

    ordered_grades = [grade for _, grade in GRADE_SCALE] + ["F"]
    sorted_distribution: dict[str, int] = {
        grade: grade_distribution[grade]
        for grade in ordered_grades
        if grade in grade_distribution
    }

    top_student = max(results, key=lambda r: r["total"])
    lowest_student = min(results, key=lambda r: r["total"])
    passed_count = sum(1 for r in results if r["status"] == "Pass")

    return {
        "total_students": len(results),
        "passed_count": passed_count,
        "failed_count": len(results) - passed_count,
        "average_total": round(sum(totals) / len(totals), 2),
        "average_percentage": round(sum(percentages) / len(percentages), 2),
        "top_scorer": {
            "student_id": top_student["student_id"],
            "name": top_student["name"],
            "total": top_student["total"],
            "percentage": top_student["percentage"],
            "grade": top_student["grade"],
        },
        "lowest_scorer": {
            "student_id": lowest_student["student_id"],
            "name": lowest_student["name"],
            "total": lowest_student["total"],
            "percentage": lowest_student["percentage"],
            "grade": lowest_student["grade"],
        },
        "grade_distribution": sorted_distribution,
    }


def fetch_supplementary_data(
    api_url: str = DEFAULT_API_URL,
    timeout: int = 10,
) -> list[dict[str, Any]]:
    """Fetch and parse supplementary JSON user records from a public REST API."""
    response = requests.get(api_url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Expected API JSON response to be a list of records.")
    return payload


def load_supplementary_json_file(json_path: Path) -> list[dict[str, Any]]:
    """Load supplementary JSON records from a local fallback file."""
    if not json_path.exists():
        raise FileNotFoundError(f"Supplementary JSON file not found: {json_path}")

    with json_path.open(mode="r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError("Expected JSON file contents to be a list of records.")
    return payload


def get_supplementary_records(
    api_url: str = DEFAULT_API_URL,
    api_file: Path | None = None,
    fallback_file: Path | None = DEFAULT_FALLBACK_PATH,
    timeout: int = 10,
) -> tuple[list[dict[str, Any]], str]:
    """Retrieve supplementary data from a local file or live REST API with fallback."""
    if api_file is not None:
        return load_supplementary_json_file(api_file), f"local_file:{api_file.name}"

    try:
        return fetch_supplementary_data(api_url=api_url, timeout=timeout), f"rest_api:{api_url}"
    except (requests.RequestException, ValueError) as exc:
        if fallback_file is not None and fallback_file.exists():
            print(
                f"[WARN] Live API request failed ({exc}). "
                f"Falling back to local file: {fallback_file}"
            )
            return load_supplementary_json_file(fallback_file), f"fallback_file:{fallback_file.name}"
        raise


def merge_student_and_api_data(
    results: list[dict[str, Any]],
    supplementary_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge computed student records with parsed API profile fields using ID lookup."""
    api_lookup: dict[int, dict[str, Any]] = {}
    for item in supplementary_records:
        raw_id = item.get("id")
        if raw_id is not None:
            api_lookup[int(raw_id)] = item

    combined: list[dict[str, Any]] = []
    for student in results:
        profile = api_lookup.get(student["student_id"])
        if profile is not None:
            address = profile.get("address") or {}
            company = profile.get("company") or {}
            supplementary: dict[str, Any] = {
                "api_profile_id": profile.get("id"),
                "username": profile.get("username"),
                "email": profile.get("email"),
                "phone": profile.get("phone"),
                "website": profile.get("website"),
                "city": address.get("city"),
                "company": company.get("name"),
            }
        else:
            supplementary = {}

        combined.append({**student, "supplementary_info": supplementary})

    return combined


def save_json_output(output_path: Path, data: dict[str, Any]) -> None:
    """Write the combined result dictionary to a formatted JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(mode="w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def print_report(combined_data: dict[str, Any], output_path: Path) -> None:
    """Display a readable console table of student results and summary statistics."""
    meta = combined_data["metadata"]
    summary = combined_data["summary"]
    students = combined_data["students"]

    print("=" * 92)
    print("FADA Session 1 — Student Records Processor (CSV + REST API -> JSON)")
    print("=" * 92)
    print(f"CSV Source        : {meta['csv_source']}")
    print(f"API/Data Source   : {meta['supplementary_source']}")
    print(f"Saved JSON Output : {output_path}")
    print("-" * 92)
    header = (
        f"{'ID':<4} {'Name':<18} {'Dept':<6} {'Total':<9} "
        f"{'Pct':<8} {'Grade':<6} {'Status':<7} {'City (API)':<16} {'Username'}"
    )
    print(header)
    print("-" * 92)
    for student in students:
        supp = student.get("supplementary_info", {})
        total_str = f"{student['total']}/{student['max_total']}"
        pct_str = f"{student['percentage']:.2f}%"
        city = str(supp.get("city") or "N/A")
        username = str(supp.get("username") or "N/A")
        print(
            f"{student['student_id']:<4} {student['name']:<18} {student['department']:<6} "
            f"{total_str:<9} {pct_str:<8} {student['grade']:<6} {student['status']:<7} "
            f"{city:<16} {username}"
        )

    print("-" * 92)
    print(
        f"Total Students: {summary['total_students']} | "
        f"Passed: {summary['passed_count']} | Failed: {summary['failed_count']} | "
        f"Class Average: {summary['average_total']} ({summary['average_percentage']:.2f}%)"
    )
    if summary["top_scorer"]:
        top = summary["top_scorer"]
        print(
            f"Top Scorer    : {top['name']} (ID {top['student_id']}) — "
            f"{top['total']} ({top['percentage']:.2f}%, Grade {top['grade']})"
        )
    if summary["lowest_scorer"]:
        low = summary["lowest_scorer"]
        print(
            f"Lowest Scorer : {low['name']} (ID {low['student_id']}) — "
            f"{low['total']} ({low['percentage']:.2f}%, Grade {low['grade']})"
        )
    print(f"Grade Dist.   : {summary['grade_distribution']}")
    print("=" * 92)


def build_combined_payload(
    csv_path: Path,
    api_url: str = DEFAULT_API_URL,
    api_file: Path | None = None,
    fallback_file: Path | None = DEFAULT_FALLBACK_PATH,
    timeout: int = 10,
) -> dict[str, Any]:
    """Run the full ETL pipeline and return the combined JSON-ready dictionary."""
    students = load_students_csv(csv_path)
    results = compute_student_results(students)
    summary = compute_class_summary(results)
    supplementary_records, source_label = get_supplementary_records(
        api_url=api_url,
        api_file=api_file,
        fallback_file=fallback_file,
        timeout=timeout,
    )
    merged_students = merge_student_and_api_data(results, supplementary_records)

    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "csv_source": csv_path.name,
            "supplementary_source": source_label,
            "subjects": SUBJECTS,
            "max_marks_per_subject": MAX_MARKS_PER_SUBJECT,
            "pass_threshold_percent": PASS_THRESHOLD,
        },
        "summary": summary,
        "students": merged_students,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the student processor."""
    parser = argparse.ArgumentParser(
        description=(
            "Read student records from CSV, compute totals and grades, enrich with "
            "REST API JSON data via requests, and save the combined result to JSON."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Path to the input student records CSV file (default: students.csv).",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=DEFAULT_API_URL,
        help=f"Public REST API endpoint returning JSON list (default: {DEFAULT_API_URL}).",
    )
    parser.add_argument(
        "--api-file",
        type=Path,
        default=None,
        help="Use a local sample JSON file instead of calling the live REST API.",
    )
    parser.add_argument(
        "--fallback",
        type=Path,
        default=DEFAULT_FALLBACK_PATH,
        help="Fallback JSON file if the live API call fails (default: sample_api_data.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save the combined JSON output (default: combined_students.json).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=10,
        help="HTTP request timeout in seconds (default: 10).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    combined_data = build_combined_payload(
        csv_path=args.csv,
        api_url=args.api_url,
        api_file=args.api_file,
        fallback_file=args.fallback,
        timeout=args.timeout,
    )
    save_json_output(args.output, combined_data)
    print_report(combined_data, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
