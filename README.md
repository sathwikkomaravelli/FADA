# Foundations of Data Analytics (FADA)

Coursework, lab documentation, and Python programming labs for FADA, organized by session folders (`session-1`, ...).

## Sessions

| Session | Topic | Folder |
| --- | --- | --- |
| **Session 1** | Python Essentials — Files, APIs & JSON (Student Records Processor) | [session-1/](session-1/) |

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
