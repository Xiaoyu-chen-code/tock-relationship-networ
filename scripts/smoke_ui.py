"""Exercise the real Streamlit app and optionally capture its local browser UI.

Run from the repository root after downloading the price snapshot:
    python scripts/smoke_ui.py

For screenshots, first start Streamlit in another terminal and install the
optional Playwright dependency and Chromium browser:
    python -m pip install playwright
    python -m playwright install chromium
    python scripts/smoke_ui.py --screenshots --url http://127.0.0.1:8501

Use --start-server to run Streamlit and the browser in one process namespace.

This script never substitutes synthetic prices for the saved snapshot.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def by_label(elements, label: str):
    return next(element for element in elements if element.label == label)


def check_no_exceptions(app, scenario: str) -> None:
    errors = [element.message for element in app.exception]
    if errors:
        raise AssertionError(f"{scenario}: {errors}")


def run_checks() -> dict:
    """Run state changes against app.py using its actual local data files."""
    from streamlit.testing.v1 import AppTest

    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
    if not (ROOT / "data/prices.csv.gz").exists() and not (ROOT / "data/prices.csv").exists():
        raise FileNotFoundError("Download the real price snapshot before running UI checks.")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    check_no_exceptions(app, "Initial load")
    if app.error:
        raise AssertionError(f"Initial load showed an error: {[item.value for item in app.error]}")
    stocks = int(by_label(app.metric, "Stocks").value.replace(",", ""))
    initial_window = tuple(by_label(app.date_input, "Date window").value)
    initial_a = list(by_label(app.multiselect, "Portfolio A").value)
    initial_threshold = by_label(app.slider, "Link threshold").value
    checks = ["default snapshot loads and all four modes render"]

    # A threshold changes connectivity, but it must leave portfolio values alone.
    def portfolio_table():
        return next(table.value for table in app.dataframe if "Mean correlation" in table.value.columns)

    baseline = portfolio_table().copy()
    by_label(app.selectbox, "Neighbors to show").set_value(5).run()
    check_no_exceptions(app, "Change neighbor count")
    assert len(next(t.value for t in app.dataframe if "Shared days" in t.value.columns)) <= 5
    by_label(app.selectbox, "Drawing limit").set_value(20).run()
    check_no_exceptions(app, "Redraw group")
    checks.append("neighbor count and group drawing controls respond")

    by_label(app.slider, "Link threshold").set_value(1.0).run()
    assert portfolio_table().equals(baseline)
    checks.append("changing the graph threshold leaves portfolio results unchanged")
    check_no_exceptions(app, "Threshold 1")
    assert int(by_label(app.metric, "Network links").value.replace(",", "")) == 0
    assert int(by_label(app.metric, "Isolated stocks").value.replace(",", "")) == stocks
    checks.append("threshold 1 yields zero edges and one isolated component per stock")

    by_label(app.multiselect, "Portfolio A").set_value([]).run()
    check_no_exceptions(app, "Empty portfolio")
    assert any("Choose at least one stock" in item.value for item in app.info)
    checks.append("empty portfolio selection displays guidance without an exception")

    by_label(app.multiselect, "Portfolio A").set_value(initial_a[:1]).run()
    check_no_exceptions(app, "Single-stock portfolio")
    checks.append("single-stock portfolio renders with undefined pairwise correlation")

    start, end = initial_window
    subset_start = max(start, end - timedelta(days=365))
    by_label(app.date_input, "Date window").set_value((subset_start, end)).run()
    check_no_exceptions(app, "Date subset")
    assert tuple(by_label(app.date_input, "Date window").value) == (subset_start, end)
    checks.append("a shorter date window recomputes without an exception")

    by_label(app.date_input, "Date window").set_value(initial_window)
    by_label(app.slider, "Link threshold").set_value(initial_threshold)
    by_label(app.multiselect, "Portfolio A").set_value(initial_a)
    by_label(app.selectbox, "Neighbors to show").set_value(10)
    by_label(app.selectbox, "Drawing limit").set_value(40)
    app.run()
    check_no_exceptions(app, "Restore defaults")
    checks.append("original settings restore successfully")
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": "bundled real price snapshot; no synthetic replacement",
        "stocks": stocks,
        "initial_start": start.isoformat(),
        "initial_end": end.isoformat(),
        "status": "passed",
        "checks": checks,
    }


def capture_screenshots(url: str, browser_path: str | None) -> list[str]:
    """Capture a running local app after its data and Plotly charts are ready."""
    from playwright.sync_api import sync_playwright

    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("Screenshot capture is limited to a local Streamlit server.")
    output = ROOT / "docs/images"
    output.mkdir(parents=True, exist_ok=True)
    tabs = [
        ("Explore a stock", "01_stock_explorer.png"),
        ("Connected groups", "02_connected_groups.png"),
        ("Compare portfolios", "03_portfolio_comparison.png"),
        ("Data & methods", "04_data_and_methods.png"),
    ]
    saved = []
    with sync_playwright() as playwright:
        options = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
        if browser_path:
            options["executable_path"] = browser_path
        browser = playwright.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 1500, "height": 1150}, device_scale_factor=1)
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.get_by_role("heading", name="Stock Relationship Network", exact=True).wait_for(timeout=90000)
        page.get_by_role("tab", name="Explore a stock", exact=True).wait_for(timeout=90000)
        for label, filename in tabs:
            page.set_viewport_size({"width": 1500, "height": 1150})
            page.get_by_role("tab", name=label, exact=True).click()
            panel = page.get_by_role("tabpanel").filter(visible=True)
            panel.wait_for(state="visible", timeout=30000)
            if label != "Data & methods":
                panel.locator(".js-plotly-plot").first.wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(1200)
            if page.locator("[data-testid='stException']").count():
                raise AssertionError(f"The browser displayed a Streamlit exception on {label}.")
            main = page.get_by_test_id("stMain")
            main.evaluate("element => element.scrollTop = 0")
            page.set_viewport_size({"width": 1500, "height": min(2700, max(1150, main.evaluate("element => element.scrollHeight") + 80))})
            page.wait_for_timeout(300)
            target = output / filename
            page.screenshot(path=str(target), full_page=True)
            saved.append(str(target.relative_to(ROOT)))
        browser.close()
    return saved


@contextmanager
def local_server(url: str):
    """Start and stop a local server for environments with isolated command sessions."""
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("Only a local HTTP server can be started by this script.")
    port = parsed.port or 8501
    with tempfile.TemporaryDirectory(prefix="stocknet-ui-") as directory:
        log_path = Path(directory) / "streamlit.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                 "--server.headless", "true", "--server.address", parsed.hostname,
                 "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f"Streamlit exited before it was ready: {log_path.read_text()}")
                    try:
                        with urlopen(f"{url.rstrip('/')}/_stcore/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(0.25)
                else:
                    raise TimeoutError(f"Streamlit did not become ready: {log_path.read_text()}")
                yield
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--browser-path", help="Optional Chromium executable path")
    parser.add_argument("--start-server", action="store_true", help="Start a temporary local Streamlit server for screenshots")
    args = parser.parse_args()
    if args.start_server and not args.screenshots:
        parser.error("--start-server requires --screenshots")
    result = run_checks()
    if args.screenshots:
        if args.start_server:
            with local_server(args.url):
                result["screenshots"] = capture_screenshots(args.url, args.browser_path)
        else:
            result["screenshots"] = capture_screenshots(args.url, args.browser_path)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "ui_smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
