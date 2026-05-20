# NeuroFL Setup and Run

## Requirements
- Windows
- Python 3.10.x

## Create Virtual Environment (Python 3.10)
Use your Python 3.10 executable to create `.venv` in the project root.

```powershell
"C:/Users/akibs/AppData/Local/Programs/Python/Python310/python.exe" -m venv .venv
```

## Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the GUI

```powershell
.\.venv\Scripts\python.exe neuro_gui.py
```

## Verify Critical Imports (Federated + HE)

```powershell
.\.venv\Scripts\python.exe -c "import model_pipeline, flwr, tenseal; print('imports OK')"
```

## Notes
- CKKS HE requires `tenseal`, which works in this project setup with Python 3.10.
- If VS Code uses the wrong interpreter, select `.venv\Scripts\python.exe` as the workspace interpreter.
