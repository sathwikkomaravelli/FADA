# Session 2 — Data Cleaning & Manipulation with NumPy and Pandas

Loads the real-world **Titanic dataset** (`titanic.csv`, 891 passengers) into a Pandas DataFrame, inspects its schema and data quality, handles missing values, duplicates, and incorrect data types, performs filtering, sorting, grouping, and aggregation, and benchmarks a **NumPy vectorised calculation** against an equivalent **pure Python loop**.

## Features

- **Inspection**: Reports row/column shape, data types, missing value counts/percentages, exact duplicates, and memory usage.
- **Data Cleaning**:
  - Removes exact duplicate rows (and detects near-duplicates on `Name`, `Sex`, `Age`, `Ticket`).
  - Imputes `Age` using the median grouped by `(Pclass, Sex)` and `Fare` by `Pclass`.
  - Imputes `Embarked` using the mode (`S`).
  - Fills missing `Cabin` values with `"Unknown"` while extracting `HasCabin` (`bool`) and `Deck` (`category`).
  - Trims text columns and converts `PassengerId`, `Survived`, `Pclass`, `Sex`, `Embarked`, `Deck`, `SibSp`, `Parch`, `Age`, and `Fare` to appropriate Pandas dtypes.
- **Feature Engineering**: Adds `FamilySize`, `IsAlone`, `FarePerPerson`, `AgeGroup`, and `SurvivedLabel`.
- **Filtering, Sorting, Grouping & Aggregation**: Filters first-class female survivors, children (`Age < 18`), and high-fare passengers (`Fare >= 100`); sorts top 10 fares; groups and aggregates by `(Pclass, Sex)`, `Embarked`, `AgeGroup`, and `HasCabin`.
- **NumPy vs Python Loop Benchmark**: Computes `sqrt(Fare^2 + Age^2) / FamilySize` with both a Python `for` loop and NumPy vectorised array ops on a scaled array (445,500 elements), verifying exact numerical match (`allclose`) and reporting speedup.

## Project Structure

```text
.
├── titanic.csv                                               # Raw real-world Titanic dataset (891 rows)
├── titanic_analysis.py                                       # Full cleaning, analysis & benchmark script
├── titanic_cleaned.csv                                       # Cleaned & enriched output dataset (0 nulls)
├── analysis_summary.json                                     # Structured JSON report & benchmark metrics
├── test_titanic_analysis.py                                  # Unit & integration test suite (4 tests)
├── requirements.txt                                          # Dependencies (numpy, pandas)
├── Data_Cleaning_NumPy_Pandas_Documentation.docx             # Full lab report documentation
├── screenshots/                                              # Console output and unit test screenshots
├── .gitignore
└── README.md
```

## Setup & Running (Command Prompt)

```bat
pip install -r requirements.txt
python titanic_analysis.py
```

Custom benchmark repeat factor or paths:

```bat
python titanic_analysis.py --input titanic.csv --cleaned-output titanic_cleaned.csv --summary-output analysis_summary.json --repeat 500
```

## Demo & Results

### Analysis & NumPy Benchmark Output

![Titanic Analysis Output](screenshots/output-demo.jpg)

### Unit Test Output

![Unit Test Results](screenshots/tests-demo.jpg)

## Running Tests

```bat
python -m unittest -v test_titanic_analysis
```
