"""ML pipeline tests. They use the SYNTHETIC fixture from conftest (pipeline mechanics only)."""
import io
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml import preprocessing
from ml.evaluation import RANDOM_STATE, TEST_SIZE, train_and_save
from ml.preprocessing import (DatasetUnavailableError, build_diabetes_pipeline, clean_diabetes,
                              clean_heart, load_diabetes)
from ml.schema import DIABETES
from tests.synthetic import synthetic_diabetes


def test_tc_061_training_is_reproducible(tmp_path):
    a = train_and_save(synthetic_diabetes(), DIABETES, build_diabetes_pipeline, "Outcome", tmp_path / "a", {})
    b = train_and_save(synthetic_diabetes(), DIABETES, build_diabetes_pipeline, "Outcome", tmp_path / "b", {})
    assert a["metrics"] == b["metrics"] and a["model_name"] == b["model_name"]
    assert (tmp_path / "a" / "diabetes_model.pkl").exists() and (tmp_path / "a" / "diabetes_metrics.json").exists()
    meta = json.loads((tmp_path / "a" / "diabetes_metrics.json").read_text())
    assert "pipeline" not in meta and {"accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"} <= set(
        meta["metrics"][meta["model_name"]]["test"])


def test_tc_062_no_test_data_leakage_into_preprocessing(tmp_path):
    df = synthetic_diabetes()
    bundle = train_and_save(df, DIABETES, build_diabetes_pipeline, "Outcome", tmp_path, {})
    X_train, _, _, _ = train_test_split(df[DIABETES.feature_names], df["Outcome"], test_size=TEST_SIZE,
                                        stratify=df["Outcome"], random_state=RANDOM_STATE)
    imputer = bundle["pipeline"].named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    assert np.allclose(imputer.statistics_, X_train.median().values)              # fitted on TRAIN rows only
    assert bundle["split"]["n_train"] + bundle["split"]["n_test"] == len(df)
    assert bundle["selection_rule"].startswith("highest mean 5-fold cross-validated ROC-AUC on the training")


def test_tc_063_pima_cleaning_rules():
    raw = pd.DataFrame({"Pregnancies": [1, 2], "Glucose": [0, 120], "BloodPressure": [70, 0], "SkinThickness": [0, 20],
                        "Insulin": [0, 90], "BMI": [0, 30.5], "DiabetesPedigreeFunction": [0.3, 0.5],
                        "Age": [30, 40], "Outcome": [1, 0]})
    df = clean_diabetes(raw)
    assert df.loc[0, ["Glucose", "SkinThickness", "Insulin", "BMI"]].isna().all() and pd.isna(df.loc[1, "BloodPressure"])
    assert df.loc[0, "Pregnancies"] == 1 and df["Outcome"].tolist() == [1, 0]     # zero pregnancies stay valid


def test_tc_064_cleveland_format_parsing():
    # Hand-made rows in the UCI processed.cleveland.data layout ('?' = missing). NOT real patients.
    text = ("63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
            "41.0,0.0,2.0,130.0,?,0.0,2.0,172.0,0.0,1.4,1.0,0.0,3.0,3\n")
    original = preprocessing._read_text
    preprocessing._read_text = lambda module, url: text
    try:
        raw = preprocessing.load_heart()
    finally:
        preprocessing._read_text = original
    df = clean_heart(raw)
    assert list(df.columns)[-1] == "HeartDisease" and df["HeartDisease"].tolist() == [0, 1]   # num>0 -> 1
    assert pd.isna(df.loc[1, "Cholesterol"]) and df.shape[1] == 12


def test_tc_065_missing_dataset_fails_with_clear_message(tmp_path):
    original_root, original_open = preprocessing.PROJECT_ROOT, preprocessing.urllib.request.urlopen
    def no_network(*a, **k): raise OSError("network disabled for test")
    preprocessing.PROJECT_ROOT = tmp_path
    preprocessing.urllib.request.urlopen = no_network
    try:
        load_diabetes()
        raised = None
    except DatasetUnavailableError as exc:
        raised = str(exc)
    finally:
        preprocessing.PROJECT_ROOT, preprocessing.urllib.request.urlopen = original_root, original_open
    assert raised and "data/raw/diabetes.csv" in raised
