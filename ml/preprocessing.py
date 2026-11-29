"""Dataset loading, cleaning and scikit-learn pipeline construction.

Cleaning here is rule-based only (no statistics are computed on the data), so
it cannot leak information from the test split. All statistical steps
(imputation medians, scaling, one-hot categories) live inside the sklearn
Pipeline and are therefore fitted on training folds only.
"""
from pathlib import Path
import io
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.schema import DIABETES, HEART

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Dataset documentation (written to the model metadata and the About page) ---
DATASET_INFO = {
    "diabetes": {
        "name": "Pima Indians Diabetes Database",
        "origin": "National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK); "
                  "originally distributed through the UCI Machine Learning Repository.",
        "citation": "Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., Johannes, R.S. (1988). "
                    "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. "
                    "Proc. Annual Symposium on Computer Applications in Medical Care, 261-265.",
        "local_file": "data/raw/diabetes.csv",
        "mirror_url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        "population_note": "Female patients aged 21 or older of Pima Indian heritage.",
        "licence_note": "Check the licence shown on the page you download it from (Kaggle / UCI mirror).",
    },
    "heart": {
        "name": "Heart Disease Data Set (Cleveland Clinic Foundation subset)",
        "origin": "UCI Machine Learning Repository, Heart Disease dataset; Cleveland subset "
                  "(processed.cleveland.data).",
        "citation": "Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J., Sandhu, S., "
                    "Guppy, K., Lee, S., Froelicher, V. (1989). International application of a new "
                    "probability algorithm for the diagnosis of coronary artery disease. "
                    "American Journal of Cardiology, 64, 304-310.",
        "local_file": "data/raw/heart_cleveland.csv",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "population_note": "Patients referred for coronary angiography at one US clinic.",
        "licence_note": "Confirm the licence on the UCI dataset page before redistributing the data.",
    },
}

PIMA_COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
                "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
# In the Pima data a value of 0 in these columns is a placeholder for "not recorded".
PIMA_ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

CLEVELAND_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
                     "exang", "oldpeak", "slope", "ca", "thal", "num"]
CLEVELAND_RENAME = {"age": "Age", "sex": "Sex", "cp": "ChestPainType", "trestbps": "RestingBP",
                    "chol": "Cholesterol", "fbs": "FastingBS", "restecg": "RestingECG",
                    "thalach": "MaxHR", "exang": "ExerciseAngina", "oldpeak": "Oldpeak",
                    "slope": "STSlope"}


class DatasetUnavailableError(RuntimeError):
    """Raised when the raw dataset can be neither found locally nor downloaded."""


def _read_text(module: str, url: str | None) -> str:
    """Return raw CSV text from the local file, else try downloading it."""
    info = DATASET_INFO[module]
    local = PROJECT_ROOT / info["local_file"]
    if local.exists():
        return local.read_text(encoding="utf-8")
    if url:
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                text = resp.read().decode("utf-8")
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(text, encoding="utf-8")   # cache for reproducible re-runs
            print(f"Downloaded dataset from {url} -> {local}")
            return text
        except Exception as exc:  # network errors, HTTP errors, decoding errors
            raise DatasetUnavailableError(
                f"Could not download {info['name']} from {url} ({exc}).\n"
                f"Download the data manually and save it as {info['local_file']} "
                f"(see README.md, section 'Datasets')."
            ) from exc
    raise DatasetUnavailableError(f"Place the dataset at {info['local_file']}.")


def load_diabetes() -> pd.DataFrame:
    """Load the Pima dataset. Accepts the Kaggle layout (with header) or the headerless UCI layout."""
    text = _read_text("diabetes", DATASET_INFO["diabetes"]["mirror_url"])
    first = text.lstrip().splitlines()[0]
    has_header = any(c.isalpha() for c in first)
    df = pd.read_csv(io.StringIO(text), header=0 if has_header else None)
    if not has_header:
        df.columns = PIMA_COLUMNS
    missing_cols = set(PIMA_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Diabetes CSV is missing columns: {sorted(missing_cols)}")
    return df[PIMA_COLUMNS].copy()


def clean_diabetes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    for col in PIMA_ZERO_MEANS_MISSING:
        df.loc[df[col] <= 0, col] = np.nan          # 0 is a missing-value placeholder
    df = df.dropna(subset=["Outcome"])
    df["Outcome"] = df["Outcome"].astype(int)
    return df


def load_heart() -> pd.DataFrame:
    """Load the UCI Cleveland processed file (comma separated, '?' = missing, no header)."""
    text = _read_text("heart", DATASET_INFO["heart"]["url"])
    first = text.lstrip().splitlines()[0]
    has_header = any(c.isalpha() for c in first.replace("?", ""))
    df = pd.read_csv(io.StringIO(text), header=0 if has_header else None, na_values="?")
    if not has_header:
        df.columns = CLEVELAND_COLUMNS
    return df


def clean_heart(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=CLEVELAND_RENAME).drop_duplicates().copy()
    df["HeartDisease"] = (df["num"] > 0).astype(int)       # 0 = no disease, 1-4 = disease present
    for col in ("RestingBP", "Cholesterol"):
        df.loc[df[col] <= 0, col] = np.nan                  # physiologically impossible -> missing
    return df[HEART.feature_names + ["HeartDisease"]]


def build_diabetes_pipeline(estimator) -> Pipeline:
    """Median-impute + scale all numeric features, then fit the estimator."""
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), DIABETES.feature_names)])
    return Pipeline([("prep", prep), ("model", estimator)])


def build_heart_pipeline(estimator) -> Pipeline:
    numeric = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    nominal = ["ChestPainType", "RestingECG", "STSlope"]
    binary = ["Sex", "FastingBS", "ExerciseAngina"]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("nom", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), nominal),
        ("bin", SimpleImputer(strategy="most_frequent"), binary)])
    return Pipeline([("prep", prep), ("model", estimator)])
