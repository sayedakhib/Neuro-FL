# NeuroFL Setup and Run

## Requirements
- Windows
- Python 3.10+

Verify Python:

```powershell
python --version
```

---

## Create Virtual Environment

Run in the project root:

```powershell
python -m venv .venv
```

---

## Activate Virtual Environment

```powershell
.\.venv\Scripts\activate
```

---

## Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run the GUI

```powershell
python neuro_gui.py
```

---

## Verify Critical Imports (Federated + HE)

```powershell
python -c "import model_pipeline, flwr, tenseal; print('imports OK')"
```

---

## Notes

- CKKS HE requires `tenseal`
- Recommended Python version: 3.10
- In VS Code, select the interpreter from:

```text
.venv\Scripts\python.exe
```
