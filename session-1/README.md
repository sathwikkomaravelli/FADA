# Session 1 — FADA Python Essentials (Files, APIs & JSON)

A modular Python CLI application that reads student records from a CSV file (`students.csv`), computes per-student totals, percentages, grades, pass/fail statuses, and class-level statistics using **functions, lists, and dictionaries**, fetches supplementary profile data from a **public REST API** (`https://jsonplaceholder.typicode.com/users`) via **`requests`** (with automatic local JSON fallback), parses the JSON response, and saves the merged result to `combined_students.json`.

## Features

- **CSV Ingestion & Validation**: Reads student records with `csv.DictReader` and validates required columns, integer scores, and range (`0–100`).
- **Functions, Lists & Dictionaries**: Separates loading, grading, summarization, fetching, merging, and JSON export into pure, reusable functions using lists and dictionaries throughout.
- **Public REST API Integration (`requests`)**: Calls `https://jsonplaceholder.typicode.com/users` with timeout and HTTP status checks (`raise_for_status()`), parses the JSON list via `.json()`, and merges `username`, `email`, `phone`, `website`, `city`, and `company` onto each student record by ID.
- **Offline Fallback Support**: Automatically falls back to `sample_api_data.json` if the live API is unreachable, or explicitly via `--api-file sample_api_data.json`.
- **Structured JSON Export**: Saves `metadata`, `summary` (average, pass/fail counts, top/lowest scorer, grade distribution), and `students` to `combined_students.json`.

## Project Structure

```text
.
├── student_processor.py                                # Main ETL script (CSV + REST API -> JSON)
├── students.csv                                        # Input student marks CSV (10 students, 5 subjects)
├── sample_api_data.json                                # Sample/fallback supplementary JSON file
├── combined_students.json                              # Generated combined JSON output
├── test_student_processor.py                           # Unit and integration test suite (8 tests)
├── requirements.txt                                    # Python dependency (requests)
├── Python_Essentials_Files_APIs_JSON_Documentation.docx # Full lab report documentation
├── screenshots/                                        # Demo output and test screenshots
├── .gitignore
└── README.md
```

## Setup & Running (Command Prompt)

Install dependency:

```bat
pip install -r requirements.txt
```

Run with the live public REST API (`https://jsonplaceholder.typicode.com/users`):

```bat
python student_processor.py
```

Run offline using the provided sample JSON file:

```bat
python student_processor.py --api-file sample_api_data.json
```

Custom input/output paths:

```bat
python student_processor.py --csv students.csv --output combined_students.json --api-url https://jsonplaceholder.typicode.com/users
```

## Demo & Results

### Live API Processing Output

![Student Processor Output](screenshots/output-demo.jpg)

### Unit Test Output

![Unit Test Results](screenshots/tests-demo.jpg)

## Grading Scale

| Percentage | Grade |
| --- | --- |
| 90% – 100% | `A+` |
| 80% – 89.99% | `A` |
| 70% – 79.99% | `B+` |
| 60% – 69.99% | `B` |
| 50% – 59.99% | `C` |
| 40% – 49.99% | `D` |
| Below 40% | `F` |

> A student is marked **Fail** if either any individual subject score is below `40` or overall percentage is below `40%`.

## Running Tests

```bat
python -m unittest -v test_student_processor
```
