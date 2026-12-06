"""Re-create the README screenshots by driving the running app in headless Chrome.

Prerequisites (from the Streamlit_Labs folder):
    1. backend running:   cd backend && uvicorn main:app --port 8000
    2. frontend running:  streamlit run src/Dashboard.py --server.port 8501
    3. pip install -r requirements-dev.txt   (Playwright; uses your installed Google Chrome)

Then:
    python scripts/capture_screenshots.py
    python scripts/capture_screenshots.py --offline-app http://localhost:8502   # optional extra shot
      (a second Streamlit started with BACKEND_URL pointing at a dead port, to show the offline state)

The script fails if any page shows a Python exception, so it doubles as an end-to-end test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "assets" / "results"
WIDTH, HEIGHT = 1440, 900


def wait_idle(page: Page, settle_ms: int = 1500) -> None:
    page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=60_000)
    page.wait_for_timeout(settle_ms)  # give Vega-Lite charts time to draw


def wait_for_text(page: Page, text: str) -> None:
    page.get_by_text(text, exact=False).first.wait_for(timeout=60_000)
    wait_idle(page)


def full_shot(page: Page, name: str) -> None:
    """Grow the viewport to the scrollable main area so the whole page is captured."""
    errors = page.locator('[data-testid="stException"]').count()
    if errors:
        raise RuntimeError(f"{name}: the page shows {errors} Python exception(s)")
    height = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": WIDTH, "height": min(max(height, HEIGHT), 4000)})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / f"{name}.png"))
    page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
    print(f"saved assets/results/{name}.png")


def go_to(page: Page, link_text: str) -> None:
    """Navigate with the sidebar (keeps st.session_state, unlike a URL reload)."""
    page.locator('[data-testid="stSidebarNav"]').get_by_text(link_text, exact=True).click()
    wait_idle(page)


def upload(page: Page, path: Path) -> None:
    page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files(str(path))


def predict_preset(page: Page, preset: str) -> None:
    page.get_by_role("button", name=preset).click()
    wait_idle(page, 500)
    page.get_by_role("button", name="Predict").click()
    wait_for_text(page, "Predicted cultivar")


def main(app: str, api: str, offline_app: str | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, color_scheme="light")

        # 1. Single prediction from presets (two runs so the history table has rows)
        page.goto(f"{app}/")  # the default page lives at the root URL
        wait_idle(page)
        predict_preset(page, "Typical Cultivar 1")
        predict_preset(page, "Typical Cultivar 3")
        full_shot(page, "01_predict_sliders")

        # 2. Data explorer - the last prediction appears as a diamond on the scatter plot
        go_to(page, "Data Explorer")
        full_shot(page, "02_data_explorer_scatter")
        page.get_by_role("tab", name="Correlations").click()
        wait_idle(page)
        full_shot(page, "03_data_explorer_correlations")

        # 3. Original lab flow (JSON upload) with out-of-range values -> warning
        go_to(page, "Predict")
        page.get_by_role("radio", name="Upload JSON").click()  # segmented control = radio group
        wait_idle(page)
        upload(page, LAB / "data" / "test_out_of_range.json")
        wait_for_text(page, "contains all 13 features")
        page.get_by_role("button", name="Predict").click()
        wait_for_text(page, "Out-of-range input")
        full_shot(page, "04_predict_json_out_of_range")

        # 4. Batch prediction on the labelled test split
        go_to(page, "Batch Prediction")
        upload(page, LAB / "data" / "wine_batch_sample.csv")
        wait_for_text(page, "Ground-truth labels")
        page.get_by_role("button", name="Run batch prediction").click()
        wait_for_text(page, "All predictions")
        full_shot(page, "05_batch_prediction")

        # 5. Model card served by GET /model/info
        go_to(page, "Model Insights")
        wait_for_text(page, "Permutation importance")
        full_shot(page, "06_model_insights")

        # 6. FastAPI's auto-generated Swagger UI
        page.goto(f"{api}/docs")
        page.wait_for_selector(".opblock", timeout=30_000)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(OUT / "07_fastapi_docs.png"), full_page=True)
        print("saved assets/results/07_fastapi_docs.png")

        # 7. Optional: what the dashboard shows when the backend is down
        if offline_app:
            page.goto(f"{offline_app}/")
            wait_for_text(page, "Backend offline")
            page.get_by_role("button", name="Predict").click()
            wait_for_text(page, "Is the FastAPI backend running?")
            full_shot(page, "08_backend_offline")

        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app", default="http://localhost:8501")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--offline-app", default=None)
    args = parser.parse_args()
    main(args.app.rstrip("/"), args.api.rstrip("/"), args.offline_app)
