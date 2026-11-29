"""Backend, API, validation, database and security tests (automated)."""
import json
import re
import sqlite3
import time

import pytest

from ml.schema import MODULES, SAMPLES

PAGES = ["/", "/dashboard", "/diabetes", "/heart", "/history", "/about"]


def post(client, module, payload):
    return client.post(f"/api/predict/{module}", json=payload)


# ----------------------------------------------------------------- functional
def test_tc_001_home_page(client):
    r = client.get("/"); html = r.get_data(as_text=True)
    assert r.status_code == 200
    for needle in ("/diabetes", "/heart", "/dashboard", "Medical disclaimer", "About the system"):
        assert needle in html


def test_tc_002_dashboard_page(client):
    html = client.get("/dashboard").get_data(as_text=True)
    assert "Diabetes prediction" in html and "Heart disease prediction" in html and "Total assessments" in html


def test_tc_003_diabetes_form_fields(client):
    html = client.get("/diabetes").get_data(as_text=True)
    for f in MODULES["diabetes"].fields:
        assert f'name="{f.name}"' in html
    assert len(MODULES["diabetes"].fields) == 8


def test_tc_004_heart_form_fields(client):
    html = client.get("/heart").get_data(as_text=True)
    for f in MODULES["heart"].fields:
        assert f'name="{f.name}"' in html
    assert len(MODULES["heart"].fields) == 11


def test_tc_005_about_page(client):
    html = client.get("/about").get_data(as_text=True)
    assert "Pima Indians Diabetes Database" in html and "Cleveland" in html and "Medical disclaimer" in html


def test_tc_006_diabetes_prediction(client, diabetes_payload):
    r = post(client, "diabetes", diabetes_payload); d = r.get_json()
    assert r.status_code == 201 and d["ok"] and d["redirect"] == f"/result/{d['id']}"
    assert d["risk_category"] in ("Lower estimated risk", "Higher estimated risk")


def test_tc_007_heart_prediction(client, heart_payload):
    r = post(client, "heart", heart_payload)
    assert r.status_code == 201 and r.get_json()["ok"]


def test_tc_008_result_page_contents(client, diabetes_payload):
    rid = post(client, "diabetes", diabetes_payload).get_json()["id"]
    html = client.get(f"/result/{rid}").get_data(as_text=True)
    for needle in ("Diabetes risk check", "Input summary", "Date and time", "Medical disclaimer",
                   "Perform another diabetes prediction", "not a diagnosis", "Plasma glucose"):
        assert needle in html


def test_tc_009_score_labelled_uncalibrated(client, heart_payload):
    rid = post(client, "heart", heart_payload).get_json()["id"]
    html = client.get(f"/result/{rid}").get_data(as_text=True)
    assert "uncalibrated" in html.lower() and "not the probability" in html.lower()


def test_tc_010_history_newest_first(client, diabetes_payload, heart_payload):
    a = post(client, "diabetes", diabetes_payload).get_json()["id"]
    b = post(client, "heart", heart_payload).get_json()["id"]
    ids = [r["id"] for r in client.get("/api/history").get_json()["records"]]
    assert ids == [b, a]
    html = client.get("/history").get_data(as_text=True)
    assert "Heart disease risk check" in html and "Diabetes risk check" in html


def test_tc_011_history_filter(client, diabetes_payload, heart_payload):
    post(client, "diabetes", diabetes_payload); post(client, "heart", heart_payload)
    recs = client.get("/api/history?module=heart").get_json()["records"]
    assert [r["module"] for r in recs] == ["heart"]


def test_tc_012_view_previous_result(client, diabetes_payload):
    rid = post(client, "diabetes", diabetes_payload).get_json()["id"]
    assert client.get(f"/result/{rid}").status_code == 200
    assert client.get(f"/api/history/{rid}").get_json()["record"]["id"] == rid


def test_tc_013_delete_one(client, diabetes_payload):
    a = post(client, "diabetes", diabetes_payload).get_json()["id"]
    b = post(client, "diabetes", diabetes_payload).get_json()["id"]
    assert client.delete(f"/api/history/{a}").get_json()["deleted"] == a
    assert client.get(f"/result/{a}").status_code == 404 and client.get(f"/result/{b}").status_code == 200
    assert client.delete(f"/api/history/{a}").status_code == 404


def test_tc_014_delete_all(client, diabetes_payload, heart_payload):
    post(client, "diabetes", diabetes_payload); post(client, "heart", heart_payload)
    assert client.delete("/api/history").get_json()["deleted"] == 2
    assert client.get("/api/history").get_json()["records"] == []


def test_tc_015_dashboard_counts(client, diabetes_payload, heart_payload):
    for _ in range(2): post(client, "diabetes", diabetes_payload)
    post(client, "heart", heart_payload)
    s = client.get("/api/stats").get_json()
    assert (s["total"], s["diabetes"], s["heart"]) == (3, 2, 1) and sum(s["risk"].values()) == 3
    html = client.get("/dashboard").get_data(as_text=True)
    assert 'id="stat-total">3<' in html


def test_tc_016_chart_data_present(client, diabetes_payload):
    post(client, "diabetes", diabetes_payload)
    html = client.get("/dashboard").get_data(as_text=True)
    m = re.search(r'<script id="stats-data" type="application/json">(.*?)</script>', html, re.S)
    data = json.loads(m.group(1))
    assert len(data["timeline"]["labels"]) == 14 and sum(data["timeline"]["values"]) == 1
    assert 'id="chart-modules"' in html and 'id="chart-risk"' in html and 'id="chart-timeline"' in html


def test_tc_017_samples_are_valid(client):
    for key in MODULES:
        samples = client.get(f"/api/samples/{key}").get_json()["samples"]
        assert len(samples) >= 2
        for s in samples:
            assert post(client, key, s["values"]).status_code == 201


def test_tc_018_out_of_training_range_warning(client, diabetes_payload):
    diabetes_payload["Age"] = 110        # valid (<=120) but beyond the synthetic training range
    rid = post(client, "diabetes", diabetes_payload).get_json()["id"]
    rec = client.get(f"/api/history/{rid}").get_json()["record"]
    assert any("outside the range" in n for n in rec["notes"])
    assert "Check your values" in client.get(f"/result/{rid}").get_data(as_text=True)


# ----------------------------------------------------------------- validation
@pytest.mark.parametrize("module", ["diabetes", "heart"])
def test_tc_019_empty_field_rejected(client, module):
    base = SAMPLES[module][0]["values"]
    for name in base:
        bad = dict(base); bad[name] = ""
        r = post(client, module, bad)
        assert r.status_code == 422 and name in r.get_json()["fields"], name


@pytest.mark.parametrize("module", ["diabetes", "heart"])
def test_tc_020_missing_parameter_rejected(client, module):
    base = SAMPLES[module][0]["values"]
    for name in base:
        bad = {k: v for k, v in base.items() if k != name}
        r = post(client, module, bad)
        assert r.status_code == 422 and name in r.get_json()["fields"], name
    assert post(client, module, {}).status_code == 422


def test_tc_021_negative_values_rejected(client, diabetes_payload):
    for name in ("Age", "Pregnancies", "Glucose", "BMI"):
        bad = dict(diabetes_payload); bad[name] = -1
        assert name in post(client, "diabetes", bad).get_json()["fields"]


def test_tc_022_non_numeric_rejected(client, diabetes_payload):
    bad = dict(diabetes_payload); bad["Glucose"] = "abc"
    r = post(client, "diabetes", bad)
    assert r.status_code == 422 and "must be a number" in r.get_json()["fields"]["Glucose"]


def test_tc_023_out_of_range_rejected(client, diabetes_payload, heart_payload):
    diabetes_payload["Glucose"] = 5000
    assert "between 40 and 500" in post(client, "diabetes", diabetes_payload).get_json()["fields"]["Glucose"]
    heart_payload["MaxHR"] = 400
    assert "MaxHR" in post(client, "heart", heart_payload).get_json()["fields"]


def test_tc_024_lower_boundaries_accepted(client):
    for key, mod in MODULES.items():
        vals = dict(SAMPLES[key][0]["values"])
        for f in mod.fields:
            if f.kind != "choice": vals[f.name] = int(f.min) if f.kind == "int" else f.min
        assert post(client, key, vals).status_code == 201, key


def test_tc_025_upper_boundaries_accepted(client):
    for key, mod in MODULES.items():
        vals = dict(SAMPLES[key][0]["values"])
        for f in mod.fields:
            if f.kind != "choice": vals[f.name] = int(f.max) if f.kind == "int" else f.max
        assert post(client, key, vals).status_code == 201, key


def test_tc_026_just_outside_boundaries_rejected(client):
    for key, mod in MODULES.items():
        for f in mod.fields:
            if f.kind == "choice": continue
            for bad_value in (f.min - 0.001, f.max + 0.001) if f.kind == "float" else (f.min - 1, f.max + 1):
                vals = dict(SAMPLES[key][0]["values"]); vals[f.name] = bad_value
                r = post(client, key, vals)
                assert r.status_code == 422 and f.name in r.get_json()["fields"], (key, f.name, bad_value)


def test_tc_027_non_integer_for_integer_field(client, diabetes_payload):
    diabetes_payload["Age"] = 30.5
    assert "whole number" in post(client, "diabetes", diabetes_payload).get_json()["fields"]["Age"]


def test_tc_028_invalid_choice_rejected(client, heart_payload):
    heart_payload["Sex"] = 2; heart_payload["ChestPainType"] = 9
    f = post(client, "heart", heart_payload).get_json()["fields"]
    assert "Sex" in f and "ChestPainType" in f


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-inf", "1e999"])
def test_tc_029_nan_and_infinity_rejected(client, diabetes_payload, bad):
    diabetes_payload["BMI"] = bad
    assert post(client, "diabetes", diabetes_payload).status_code == 422


@pytest.mark.parametrize("bad", [True, [1], {"a": 1}])
def test_tc_030_wrong_json_types_rejected(client, diabetes_payload, bad):
    diabetes_payload["Glucose"] = bad
    assert post(client, "diabetes", diabetes_payload).status_code == 422


def test_tc_031_numeric_strings_accepted(client, diabetes_payload):
    """Browsers submit numbers as strings."""
    assert post(client, "diabetes", {k: str(v) for k, v in diabetes_payload.items()}).status_code == 201


# ----------------------------------------------------------------- integration
def test_tc_036_model_output_contract_and_key_order(client, diabetes_payload):
    shuffled = dict(reversed(list(diabetes_payload.items())))
    a = client.get(f"/api/history/{post(client, 'diabetes', diabetes_payload).get_json()['id']}").get_json()["record"]
    b = client.get(f"/api/history/{post(client, 'diabetes', shuffled).get_json()['id']}").get_json()["record"]
    assert a["prediction_label"] in (0, 1) and 0 <= a["model_score"] <= 1 and a["model_name"]
    assert (a["prediction_label"], a["model_score"]) == (b["prediction_label"], b["model_score"])


def test_tc_037_database_round_trip(client, app, heart_payload):
    rid = post(client, "heart", heart_payload).get_json()["id"]
    with sqlite3.connect(app.config["DATABASE"]) as conn:
        row = conn.execute("SELECT module, input_json, created_at FROM assessments WHERE id=?", (rid,)).fetchone()
    assert row[0] == "heart" and json.loads(row[1]) == heart_payload and re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", row[2])


def test_tc_038_retrieval_matches_storage(client, diabetes_payload):
    rid = post(client, "diabetes", diabetes_payload).get_json()["id"]
    rec = client.get(f"/api/history/{rid}").get_json()["record"]
    assert rec["input"] == diabetes_payload
    assert "95 mg/dL" in client.get(f"/result/{rid}").get_data(as_text=True)


def test_tc_039_database_created_automatically(tmp_path, synthetic_model_dir):
    from app import create_app
    db = tmp_path / "sub" / "fresh.db"
    assert not db.exists()
    create_app({"DATABASE": str(db), "MODEL_DIR": str(synthetic_model_dir)})
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='assessments'").fetchone()


def test_tc_040_invalid_json_body(client):
    r = client.post("/api/predict/diabetes", data="not json", content_type="application/json")
    assert r.status_code == 400 and r.get_json()["error"] == "invalid_json"
    r = client.post("/api/predict/diabetes", data="[1,2]", content_type="application/json")
    assert r.status_code == 422


def test_tc_041_unknown_module(client):
    assert client.post("/api/predict/cancer", json={}).status_code == 404
    assert client.get("/api/samples/cancer").status_code == 404


# ----------------------------------------------------------------- system / errors
def test_tc_043_all_pages_reachable(client):
    for p in PAGES + ["/api/health", "/api/stats", "/api/history"]:
        assert client.get(p).status_code == 200, p


def test_tc_045_unknown_page_friendly_404(client):
    r = client.get("/nope"); html = r.get_data(as_text=True)
    assert r.status_code == 404 and "Page not found" in html and "Traceback" not in html


def test_tc_046_wrong_method_json_405(client):
    r = client.get("/api/predict/diabetes")
    assert r.status_code == 405 and r.get_json()["ok"] is False


def test_tc_047_model_missing_returns_503(client_no_models, diabetes_payload):
    r = post(client_no_models, "diabetes", diabetes_payload)
    assert r.status_code == 503 and "ml.train_diabetes" in r.get_json()["message"]
    html = client_no_models.get("/diabetes").get_data(as_text=True)
    assert "has not been trained" in html
    assert client_no_models.get("/about").status_code == 200 and client_no_models.get("/dashboard").status_code == 200


def test_tc_048_corrupt_model_file_handled(tmp_path, diabetes_payload):
    from app import create_app
    (tmp_path / "m").mkdir(); (tmp_path / "m" / "diabetes_model.pkl").write_bytes(b"garbage")
    c = create_app({"DATABASE": str(tmp_path / "d.db"), "MODEL_DIR": str(tmp_path / "m")}).test_client()
    r = post(c, "diabetes", diabetes_payload)
    assert r.status_code == 503 and "could not be loaded" in r.get_json()["message"]


def test_tc_049_missing_result_id(client):
    r = client.get("/result/99999")
    assert r.status_code == 404 and "Assessment not found" in r.get_data(as_text=True)


# ----------------------------------------------------------------- security / reliability
def test_tc_050_sql_injection_in_values(client, app, diabetes_payload):
    post(client, "diabetes", diabetes_payload)
    for payload in ("1; DROP TABLE assessments;--", "' OR '1'='1", "1); DELETE FROM assessments;--"):
        bad = dict(diabetes_payload); bad["Glucose"] = payload
        assert post(client, "diabetes", bad).status_code == 422
    assert len(client.get("/api/history").get_json()["records"]) == 1


def test_tc_051_sql_injection_in_path(client, diabetes_payload):
    post(client, "diabetes", diabetes_payload)
    assert client.delete("/api/history/1%20OR%201=1").status_code == 404
    assert client.get("/api/history/1;DROP TABLE assessments").status_code == 404
    assert len(client.get("/api/history").get_json()["records"]) == 1


def test_tc_052_sql_injection_in_filter(client, diabetes_payload):
    post(client, "diabetes", diabetes_payload)
    r = client.get("/api/history?module=diabetes'%20OR%20'1'='1")
    assert r.status_code == 200 and len(r.get_json()["records"]) == 1      # unknown filter ignored -> all
    assert client.get("/history?module=x';DROP TABLE assessments;--").status_code == 200


def test_tc_053_script_input_not_reflected(client, diabetes_payload):
    diabetes_payload["Glucose"] = "<script>alert(1)</script>"
    r = post(client, "diabetes", diabetes_payload)
    assert r.status_code == 422 and "<script>" not in r.get_data(as_text=True)
    assert "<script>alert" not in client.get("/history?module=<script>alert(1)</script>").get_data(as_text=True)


def test_tc_054_oversized_body_rejected(client):
    r = client.post("/api/predict/diabetes", data="{" + '"a":"' + "x" * 20000 + '"}', content_type="application/json")
    assert r.status_code == 413


def test_tc_055_database_failure_handled(client, app, diabetes_payload):
    with sqlite3.connect(app.config["DATABASE"]) as conn:
        conn.execute("DROP TABLE assessments")
    r = post(client, "diabetes", diabetes_payload)
    assert r.status_code == 500 and r.get_json()["ok"] is False
    assert "Traceback" not in r.get_data(as_text=True) and "sqlite" not in r.get_data(as_text=True).lower()
    html = client.get("/history"); assert html.status_code == 500 and "Database problem" in html.get_data(as_text=True)


@pytest.mark.parametrize("path", ["/database/database.db", "/models/diabetes_model.pkl", "/app.py",
                                  "/services/database.py", "/static/../app.py", "/static/%2e%2e/app.py"])
def test_tc_056_internal_files_not_served(client, path):
    assert client.get(path).status_code in (404, 400)


def test_tc_057_no_traceback_leak_and_debug_off(app, client):
    assert app.debug is False
    for p in ("/nope", "/result/abc", "/api/nothing"):
        assert "Traceback" not in client.get(p).get_data(as_text=True)


def test_tc_058_no_personal_data_columns(app):
    with sqlite3.connect(app.config["DATABASE"]) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(assessments)")}
    assert cols == {"id", "module", "input_json", "prediction_label", "risk_category", "model_score",
                    "model_name", "notes_json", "created_at"}


def test_tc_059_prediction_latency(client, diabetes_payload):
    post(client, "diabetes", diabetes_payload)               # warm the model cache
    t0 = time.perf_counter(); post(client, "diabetes", diabetes_payload)
    assert time.perf_counter() - t0 < 2.0


def test_tc_060_inputs_have_labels(client):
    for page in ("/diabetes", "/heart"):
        html = client.get(page).get_data(as_text=True)
        ids = re.findall(r'<(?:input|select) id="(f-[^"]+)"', html)
        assert ids and all(f'for="{i}"' in html for i in ids)
