# Foundations of Data Analytics (FADA)

Coursework, lab documentation, and Python programming labs for FADA, organized by session folders (`session-1`, `session-2`, ...).

## Sessions

| Session | Topic | Folder |
| --- | --- | --- |
| **Session 1** | Python Essentials — Files, APIs & JSON (Student Records Processor) | [session-1/](session-1/) |
| **Session 2** | Data Cleaning & Manipulation with NumPy and Pandas (Titanic Dataset) | [session-2/](session-2/) |

## Quick Run — Session 1 (Files, APIs & JSON)

```bat
cd session-1
pip install -r requirements.txt
python student_processor.py
```

Offline mode (using the provided sample JSON file instead of the live REST API):

```bat
cd session-1
python student_processor.py --api-file sample_api_data.json
```

Run tests:

```bat
cd session-1
python -m unittest -v test_student_processor
```

## Quick Run — Session 2 (NumPy & Pandas — Titanic)

```bat
cd session-2
pip install -r requirements.txt
python titanic_analysis.py
```

Run tests:

```bat
cd session-2
python -m unittest -v test_titanic_analysis
```
