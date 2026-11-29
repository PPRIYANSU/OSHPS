"""Browser (Playwright/Chromium) checks. Optional: needs `pip install playwright && playwright install chromium`.
Run:  python tests/ui_checks.py [results.json] [screenshot_dir]
Uses a throw-away database and the SYNTHETIC pipeline-test models (see conftest.py)."""
import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playwright.sync_api import sync_playwright          # noqa: E402
from werkzeug.serving import make_server                  # noqa: E402

from app import create_app                                 # noqa: E402
from ml.evaluation import train_and_save                   # noqa: E402
from ml.preprocessing import build_diabetes_pipeline, build_heart_pipeline   # noqa: E402
from ml.schema import DIABETES, HEART                      # noqa: E402
from tests.synthetic import synthetic_diabetes, synthetic_heart              # noqa: E402

results, shots = [], (Path(sys.argv[2]) if len(sys.argv) > 2 else None)


def check(tc, name, fn):
    try:
        fn(); results.append({"test": tc, "name": name, "status": "Pass", "message": ""})
    except Exception as exc:
        results.append({"test": tc, "name": name, "status": "Fail", "message": repr(exc)[:300]})
    print(results[-1]["status"], tc, name, results[-1]["message"])


def main():
    tmp = Path(tempfile.mkdtemp())
    train_and_save(synthetic_diabetes(), DIABETES, build_diabetes_pipeline, "Outcome", tmp / "m", {})
    train_and_save(synthetic_heart(), HEART, build_heart_pipeline, "HeartDisease", tmp / "m", {})
    ready = create_app({"DATABASE": str(tmp / "ui.db"), "MODEL_DIR": str(tmp / "m")})
    empty = create_app({"DATABASE": str(tmp / "ui2.db"), "MODEL_DIR": str(tmp / "none")})
    servers = [make_server("127.0.0.1", 0, a, threaded=True) for a in (ready, empty)]
    for s in servers: threading.Thread(target=s.serve_forever, daemon=True).start()
    base, base_empty = (f"http://127.0.0.1:{s.server_port}" for s in servers)

    def snap(page, name):
        if shots: shots.mkdir(parents=True, exist_ok=True); page.screenshot(path=str(shots / f"{name}.png"), full_page=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1280, "height": 900}); page = ctx.new_page()

        def tc032():
            page.goto(base + "/diabetes"); page.fill("#f-Glucose", "9999"); page.fill("#f-Age", "30.5")
            page.click("#submit-btn"); page.wait_for_selector(".field.invalid")
            assert "between 40 and 500" in page.inner_text('[data-field="Glucose"] .error')
            assert "whole number" in page.inner_text('[data-field="Age"] .error')
            assert "required" in page.inner_text('[data-field="BMI"] .error')
            assert page.url.endswith("/diabetes")                              # nothing was submitted
            snap(page, "diabetes_validation_errors")
        check("TC-032", "Client-side validation shows inline errors and blocks submit", tc032)

        def tc033():
            page.click("#reset-btn"); page.wait_for_timeout(100)
            assert page.locator(".field.invalid").count() == 0 and page.input_value("#f-Glucose") == ""
        check("TC-033", "Clear form resets values and error messages", tc033)

        def tc034():
            page.goto(base + "/diabetes"); page.click('[data-sample] >> nth=0')
            page.route("**/api/predict/diabetes", lambda route: (page.wait_for_timeout(700), route.continue_()))
            page.click("#submit-btn")
            page.wait_for_selector("#submit-btn.is-loading", timeout=2000)
            assert page.is_disabled("#submit-btn") and "Estimating" in page.inner_text("#submit-btn")
            snap(page, "diabetes_loading")
            page.wait_for_url("**/result/*"); page.unroute("**/api/predict/diabetes")
        check("TC-034", "Loading indicator shown and button disabled while predicting", tc034)

        def tc035():
            page.goto(base + "/heart"); page.click('[data-sample] >> nth=1'); page.click("#submit-btn")
            page.wait_for_url("**/result/*")
            assert "Your estimated result" in page.inner_text("h1") and page.locator("#risk-category").inner_text()
        check("TC-035", "Browser form submit -> API -> model -> DB -> result page", tc035)

        def tc042():
            page.goto(base + "/"); page.click("text=Open dashboard") if page.locator("text=Open dashboard").count() else None
            page.goto(base + "/dashboard"); assert page.inner_text("#stat-total") == "2"
            page.goto(base + "/history"); assert page.locator("#history-table tbody tr").count() == 2
            page.once("dialog", lambda d: d.accept())
            page.locator("[data-delete]").first.click(); page.wait_for_timeout(500)
            assert page.locator("#history-table tbody tr").count() == 1
            page.goto(base + "/dashboard"); assert page.inner_text("#stat-total") == "1"
            snap(page, "dashboard")
            page.goto(base + "/history"); snap(page, "history")
            page.once("dialog", lambda d: d.accept()); page.click("#clear-history"); page.wait_for_selector("#history-empty:not([hidden])")
        check("TC-042", "Full workflow: predict, dashboard counts, history, delete one, delete all", tc042)

        def tc015b():
            page.goto(base + "/diabetes"); page.click('[data-sample] >> nth=0'); page.click("#submit-btn")
            page.wait_for_url("**/result/*"); snap(page, "SYNTHETIC_MODEL_result_do_not_use_in_report")
            page.goto(base + "/dashboard"); page.wait_for_timeout(1200)
            assert page.locator("#chart-modules").count() + page.locator("svg[role=img]").count() >= 3   # canvas or SVG fallback
        check("TC-066", "Dashboard renders three charts (Chart.js or SVG fallback)", tc015b)

        for name, path in (("home", "/"), ("diabetes", "/diabetes"), ("heart", "/heart"), ("about", "/about")):
            page.goto(base + path); page.wait_for_timeout(2600 if name == "home" else 300); snap(page, name)

        page.goto(base_empty + "/diabetes"); snap(page, "diabetes_model_not_trained")
        def tc047b():
            page.click('[data-sample] >> nth=0'); page.click("#submit-btn")
            page.wait_for_selector("#form-error:not([hidden])")
            assert "has not been trained" in page.inner_text("#form-error-text") or "python -m ml.train_diabetes" in page.inner_text("#form-error-text")
            snap(page, "diabetes_503_message")
        check("TC-067", "Untrained model: browser shows clear message, no crash", tc047b)

        mobile = browser.new_context(viewport={"width": 375, "height": 800}, is_mobile=True); m = mobile.new_page()
        def tc044():
            for path in ("/", "/dashboard", "/diabetes", "/heart", "/history", "/about"):
                m.goto(base + path); m.wait_for_timeout(150)
                overflow = m.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                assert overflow <= 1, f"{path} overflows by {overflow}px"
            m.goto(base + "/"); assert not m.is_visible("#site-nav")
            m.click("#nav-toggle"); assert m.is_visible("#site-nav") and m.get_attribute("#nav-toggle", "aria-expanded") == "true"
            snap(m, "mobile_menu_open")
            m.goto(base + "/heart"); snap(m, "mobile_heart_form")
        check("TC-044", "Responsive 375px layout: no horizontal overflow, menu toggle works", tc044)
        browser.close()
    for s in servers: s.shutdown()
    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        Path(sys.argv[1]).write_text(json.dumps({"results": results}, indent=1))
    sys.exit(1 if any(r["status"] == "Fail" for r in results) else 0)


main()
