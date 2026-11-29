"""SYNTHETIC random data used only to exercise the pipeline code. Not real, not medical."""
import numpy as np
import pandas as pd


def synthetic_diabetes(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Age": rng.integers(21, 80, n), "Pregnancies": rng.integers(0, 15, n),
        "Glucose": rng.normal(120, 30, n).clip(50, 200), "BloodPressure": rng.normal(70, 12, n).clip(40, 120),
        "SkinThickness": rng.normal(25, 8, n).clip(5, 60), "Insulin": rng.normal(100, 60, n).clip(10, 400),
        "BMI": rng.normal(32, 6, n).clip(18, 55), "DiabetesPedigreeFunction": rng.uniform(0.1, 2, n)})
    df.loc[::17, "Insulin"] = np.nan                   # exercise the imputer
    df["Outcome"] = (df["Glucose"] + rng.normal(0, 20, n) > 130).astype(int)
    return df


def synthetic_heart(n=300, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Age": rng.integers(30, 78, n), "Sex": rng.integers(0, 2, n), "ChestPainType": rng.integers(1, 5, n),
        "RestingBP": rng.normal(130, 15, n).clip(90, 200), "Cholesterol": rng.normal(240, 45, n).clip(120, 500),
        "FastingBS": rng.integers(0, 2, n), "RestingECG": rng.integers(0, 3, n),
        "MaxHR": rng.normal(150, 20, n).clip(80, 200), "ExerciseAngina": rng.integers(0, 2, n),
        "Oldpeak": rng.uniform(0, 4, n), "STSlope": rng.integers(1, 4, n)})
    df.loc[::23, "Cholesterol"] = np.nan
    df["HeartDisease"] = ((df["ChestPainType"] == 4) ^ (rng.random(n) < 0.2)).astype(int)
    return df
