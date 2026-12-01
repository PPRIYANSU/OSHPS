"""Online Smart Health Prediction System (OSHPS) - Flask application.

Educational prototype. Not a medical device; outputs are model estimates, not diagnoses.
Run:  python app.py        (then open http://127.0.0.1:5000)
"""
import hmac
import logging
import os
import secrets
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.exceptions import HTTPException

from ml.preprocessing import DATASET_INFO
from ml.schema import MODULES, SAMPLES
from services.auth import AuthService
from services.dashboard import DashboardService
from services.database import DatabaseError, DatabaseService
from services.model_service import ModelNotAvailableError, ModelService
from services.prediction import PredictionService, ValidationFailed
from services.validation import ValidationService

BASE_DIR = Path(__file__).resolve().parent
DISCLAIMER = ("OSHPS is an academic educational prototype, not a certified medical device. "
              "Results are estimates produced by machine-learning models trained on public datasets; "
              "they are not diagnoses. Please consult a qualified medical professional about your health.")


def describe_inputs(module_key, inputs):
    """Turn stored raw values into [(label, display text)] for the result page."""
    rows = []
    for spec in MODULES[module_key].fields:
        value = inputs.get(spec.name)
        if spec.kind == "choice":
            text = dict(spec.choices).get(value, str(value))
        else:
            text = f"{value:g}" + (f" {spec.unit}" if spec.unit else "")
        rows.append((spec.label, text))
    return rows


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        DATABASE=os.environ.get("OSHPS_DATABASE", str(BASE_DIR / "database" / "database.db")),
        MODEL_DIR=os.environ.get("OSHPS_MODEL_DIR", str(BASE_DIR / "models")),
        MAX_CONTENT_LENGTH=16 * 1024,          # reject oversized request bodies
        JSON_SORT_KEYS=False,
    )
    if config:
        app.config.update(config)

    db = DatabaseService(app.config["DATABASE"])
    db.init_schema()                            # tables are created automatically
    models = ModelService(app.config["MODEL_DIR"])
    predictor = PredictionService(ValidationService(), models, db)
    dashboard = DashboardService(db)
    auth = AuthService(db)
    app.extensions["oshps"] = {"db": db, "models": models}
    # Sessions are used only for the optional account feature. Set OSHPS_SECRET_KEY to keep
    # users signed in across restarts; otherwise a random key is generated at start-up.
    app.secret_key = os.environ.get("OSHPS_SECRET_KEY") or secrets.token_hex(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # ------------------------------------------------------------------ helpers
    @app.template_filter("nice_time")
    def nice_time(value):
        try:
            return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M")
        except (TypeError, ValueError):
            return value or "-"

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    def csrf_ok():
        return hmac.compare_digest(request.form.get("csrf_token", ""), session.get("csrf", ""))

    @app.context_processor
    def inject_globals():
        user = db.get_user(session["uid"]) if "uid" in session else None
        if "uid" in session and user is None:
            session.pop("uid")                      # account no longer exists
        return {"MODULES": MODULES, "DISCLAIMER": DISCLAIMER, "current_user": user, "csrf_token": csrf_token,
                "models_ready": {k: models.is_available(k) for k in MODULES}}

    def wants_json():
        return request.path.startswith("/api/")

    def api_error(status, code, message, **extra):
        return jsonify({"ok": False, "error": code, "message": message, **extra}), status

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/dashboard")
    def dashboard_page():
        return render_template("dashboard.html", stats=dashboard.stats())

    @app.get("/diabetes")
    def diabetes_page():
        return render_template("diabetes.html", module=MODULES["diabetes"], samples=SAMPLES["diabetes"])

    @app.get("/heart")
    def heart_page():
        return render_template("heart.html", module=MODULES["heart"], samples=SAMPLES["heart"])

    @app.get("/result/<int:assessment_id>")
    def result_page(assessment_id):
        record = db.get_assessment(assessment_id)
        if record is None:
            return render_template("error.html", code=404, title="Assessment not found",
                                   message="That assessment does not exist. It may have been deleted."), 404
        module = MODULES[record["module"]]
        return render_template("result.html", record=record, module=module,
                               summary=describe_inputs(record["module"], record["input"]))

    @app.get("/history")
    def history_page():
        selected = request.args.get("module")
        if selected not in MODULES:
            selected = None
        return render_template("history.html", records=db.list_assessments(selected), selected=selected)

    @app.get("/about")
    def about_page():
        info = {k: models.info(k) for k in MODULES}
        return render_template("about.html", model_info=info, datasets=DATASET_INFO)

    # ------------------------------------------------------------------ optional accounts
    def auth_page(template, action):
        """Shared handler for /signin and /signup (HTML form posts, CSRF protected)."""
        if "uid" in session:
            return redirect(url_for("index"))
        if request.method == "GET":
            return render_template(template, errors={}, values={})
        values = {"username": request.form.get("username", "").strip()[:30]}
        if not csrf_ok():
            return render_template(template, errors={"_form": "Your session expired. Please try again."}, values=values), 400
        errors, user = action(request.form)
        if errors:
            return render_template(template, errors=errors, values=values), 401 if "_form" in errors else 422
        session.clear()                              # new session on login (prevents fixation)
        session["uid"] = user["id"]
        return redirect(url_for("index"))

    @app.route("/signup", methods=["GET", "POST"])
    def signup_page():
        return auth_page("signup.html", lambda f: auth.register(f.get("username"), f.get("password"), f.get("confirm")))

    @app.route("/signin", methods=["GET", "POST"])
    def signin_page():
        def attempt(f):
            user = auth.authenticate(f.get("username"), f.get("password"))
            return ({}, user) if user else ({"_form": "Invalid username or password."}, None)
        return auth_page("signin.html", attempt)

    @app.post("/signout")
    def signout():
        if csrf_ok():
            session.clear()
        return redirect(url_for("index"))

    # ------------------------------------------------------------------ REST API
    @app.get("/api/health")
    def api_health():
        return jsonify({"ok": True, "status": "running",
                        "models": {k: models.is_available(k) for k in MODULES}})

    @app.get("/api/samples/<module_key>")
    def api_samples(module_key):
        if module_key not in MODULES:
            return api_error(404, "unknown_module", "Unknown prediction module.")
        return jsonify({"ok": True, "samples": SAMPLES[module_key]})

    @app.post("/api/predict/<module_key>")
    def api_predict(module_key):
        if module_key not in MODULES:
            return api_error(404, "unknown_module", "Unknown prediction module.")
        payload = request.get_json(silent=True)
        if payload is None:
            return api_error(400, "invalid_json", "Send the values as a JSON object.")
        try:
            record = predictor.assess(module_key, payload)
        except ValidationFailed as exc:
            return api_error(422, "validation_failed", "Please correct the highlighted fields.",
                             fields=exc.errors)
        except ModelNotAvailableError as exc:
            return api_error(503, "model_unavailable", str(exc))
        return jsonify({"ok": True, "id": record["id"], "risk_category": record["risk_category"],
                        "redirect": f"/result/{record['id']}"}), 201

    @app.get("/api/history")
    def api_history():
        module = request.args.get("module")
        return jsonify({"ok": True, "records": db.list_assessments(module if module in MODULES else None)})

    @app.get("/api/history/<int:assessment_id>")
    def api_history_item(assessment_id):
        record = db.get_assessment(assessment_id)
        if record is None:
            return api_error(404, "not_found", "Assessment not found.")
        return jsonify({"ok": True, "record": record})

    @app.delete("/api/history/<int:assessment_id>")
    def api_delete(assessment_id):
        if not db.delete_assessment(assessment_id):
            return api_error(404, "not_found", "Assessment not found.")
        return jsonify({"ok": True, "deleted": assessment_id})

    @app.delete("/api/history")
    def api_clear():
        return jsonify({"ok": True, "deleted": db.clear_all()})

    @app.get("/api/stats")
    def api_stats():
        return jsonify({"ok": True, **dashboard.stats()})

    # ------------------------------------------------------------------ errors
    def render_error(status, title, message):
        if wants_json():
            return api_error(status, title.lower().replace(" ", "_"), message)
        return render_template("error.html", code=status, title=title, message=message), status

    @app.errorhandler(404)
    def not_found(_):
        return render_error(404, "Page not found", "The page you asked for does not exist.")

    @app.errorhandler(405)
    def not_allowed(_):
        return render_error(405, "Method not allowed", "That action is not supported for this address.")

    @app.errorhandler(413)
    def too_large(_):
        return render_error(413, "Request too large", "The submitted data was too large.")

    @app.errorhandler(DatabaseError)
    def database_failure(exc):
        app.logger.error("Database error: %s", exc)
        return render_error(500, "Database problem",
                            "The assessment history could not be read or written. Please try again.")

    @app.errorhandler(Exception)
    def unexpected(exc):
        if isinstance(exc, HTTPException):          # 400, 415, ... keep their own status
            return render_error(exc.code, exc.name, exc.description)
        app.logger.exception("Unhandled error: %s", exc)
        return render_error(500, "Something went wrong",
                            "An unexpected error occurred. Nothing was saved.")

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("OSHPS_PORT", "5000")),
            debug=os.environ.get("OSHPS_DEBUG") == "1")
