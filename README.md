# Online Smart Health Prediction System (OSHPS)

An academic **Software Engineering Lab mini-project**: a Flask + SQLite web application that passes basic medical
parameters through scikit-learn models and shows an *estimated risk category* for **diabetes** and **heart disease**.

> **Medical disclaimer.** OSHPS is an educational prototype, not a certified medical device. Outputs are estimates
> from models trained on small public datasets; they are **not diagnoses** and carry **no claim of clinical accuracy**.
> The "model score" is an uncalibrated model output, not a probability. OSHPS does not recommend medicines or
> treatments. Consult a qualified medical professional about your health.

![Home page](docs/screenshots/home.png)

## Features
Home page and module dashboard · diabetes (8 inputs) and heart disease (11 inputs) forms · client- **and** server-side
validation · real model inference (no hard-coded results) · result page with input summary, time and disclaimer ·
SQLite history (view, filter, delete one/all) · dashboard statistics and Chart.js charts (built-in SVG fallback, works
offline) · About page with datasets, citations and measured metrics · REST-style JSON API · example inputs ·
out-of-training-range warnings · responsive layout. Registration/login is **not** implemented (optional in the brief).

## Project structure
```
app.py                 Flask app factory, routes, REST API, error handlers
services/              ValidationService, ModelService, PredictionService, DashboardService, DatabaseService
ml/                    schema.py (single source of truth for fields), preprocessing.py, evaluation.py,
                       train_diabetes.py, train_heart.py
templates/  static/    Jinja templates, CSS, JavaScript (app.js, charts.js)
database/  models/     SQLite file and trained models (created at run time; git-ignored)
data/raw/              datasets you download (git-ignored)
tests/                 automated tests (synthetic fixture), browser checks (ui_checks.py)
docs/screenshots/      screenshots of the running application
```

## Install (Windows PowerShell)
```powershell
cd path\to\OSHPS\Source_Code
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Python 3.10+ is required (developed and tested with 3.12).

## Datasets
Raw data are **not** stored in this repository. Training looks for a local file first, then tries to download.

| Module | File to place in `data\raw\` | Source |
|---|---|---|
| Diabetes | `diabetes.csv` (Kaggle layout with header and `Outcome`, **or** the headerless 9-column file) | Pima Indians Diabetes Database (NIDDK; originally via UCI). The script tries https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv |
| Heart disease | `heart_cleveland.csv` (the UCI file `processed.cleveland.data`, comma separated, `?` = missing) | UCI Heart Disease dataset, Cleveland subset: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data |

The URLs above could **not be verified** from the build environment (no Internet). If a download fails, save the
files manually. Check and record each dataset's licence/terms on its source page before using or sharing it.
Citations: Smith et al. (1988) for Pima; Detrano et al. (1989) for Cleveland (see `ml/preprocessing.py`).

## Train the models (once)
```powershell
python -m ml.train_diabetes
python -m ml.train_heart
```
Each script cleans the data, makes a stratified 80/20 split, compares Logistic Regression and Random Forest with 5-fold
cross-validation **on the training split only**, selects the better mean ROC-AUC, reports accuracy, precision, recall, F1,
ROC-AUC and the confusion matrix on the held-out test split, and writes `models\<module>_model.pkl` plus
`models\<module>_metrics.json`. Preprocessing lives inside the sklearn Pipeline, so there is no test-data leakage.
Until a model is trained, the app shows a clear "model not trained" message instead of inventing a prediction.

## Run
```powershell
python app.py
# open http://127.0.0.1:5000
```
Optional environment variables: `OSHPS_PORT` (5000), `OSHPS_DEBUG=1`, `OSHPS_DATABASE`, `OSHPS_MODEL_DIR`.
For fully offline charts, save Chart.js 4.x as `static\js\vendor\chart.umd.min.js` (see the README there).

## API examples
```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/health
$body = @{Age=29;Pregnancies=1;Glucose=95;BloodPressure=70;SkinThickness=20;Insulin=80;BMI=24.5;DiabetesPedigreeFunction=0.25} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/predict/diabetes -ContentType "application/json" -Body $body
Invoke-RestMethod http://127.0.0.1:5000/api/history
Invoke-RestMethod -Method Delete http://127.0.0.1:5000/api/history/1
```
Endpoints: `POST /api/predict/<diabetes|heart>`, `GET /api/history[?module=]`, `GET|DELETE /api/history/<id>`,
`DELETE /api/history`, `GET /api/stats`, `GET /api/samples/<module>`, `GET /api/health`.

## Tests
```powershell
pip install -r requirements-dev.txt
python -m pytest tests -v                 # 59 test functions
playwright install chromium               # optional, for the browser checks
python tests\ui_checks.py
```
The tests train throw-away models on a **synthetic random dataset** in temporary folders purely to exercise the code
(validation, storage, UI, security). They say nothing about prediction quality and are never copied into `models\`.

## Limitations
Small, old, single-source datasets from specific populations; uncalibrated scores; no clinical validation; no
authentication (history is shared by everyone using the installation); no CSRF protection (single-user local prototype).

## Push to GitHub
```powershell
git remote add origin https://github.com/<your-username>/OSHPS.git
git branch -M main
git push -u origin main
```
