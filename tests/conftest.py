"""Shared pytest fixtures.

IMPORTANT: the models trained here use a SYNTHETIC random dataset generated in memory.
They exist only in pytest temporary folders to exercise the code paths (validation,
inference, storage, UI). They are never copied to Source_Code/models and no accuracy
figure is ever derived from them.
"""
import pytest

from app import create_app
from ml.evaluation import train_and_save
from ml.preprocessing import build_diabetes_pipeline, build_heart_pipeline
from ml.schema import DIABETES, HEART, SAMPLES
from tests.synthetic import synthetic_diabetes, synthetic_heart


@pytest.fixture(scope="session")
def synthetic_model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic_models")
    train_and_save(synthetic_diabetes(), DIABETES, build_diabetes_pipeline, "Outcome", out, {"name": "SYNTHETIC"})
    train_and_save(synthetic_heart(), HEART, build_heart_pipeline, "HeartDisease", out, {"name": "SYNTHETIC"})
    return out


@pytest.fixture()
def app(tmp_path, synthetic_model_dir):
    return create_app({"DATABASE": str(tmp_path / "test.db"), "MODEL_DIR": str(synthetic_model_dir), "TESTING": False})


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def client_no_models(tmp_path):
    return create_app({"DATABASE": str(tmp_path / "t.db"), "MODEL_DIR": str(tmp_path / "none")}).test_client()


@pytest.fixture()
def diabetes_payload():
    return dict(SAMPLES["diabetes"][0]["values"])


@pytest.fixture()
def heart_payload():
    return dict(SAMPLES["heart"][1]["values"])
