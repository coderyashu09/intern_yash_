"""End-to-end Playwright Chromium verification against live FastAPI backend & Next.js frontend."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path("D:/AeroPnn/AeroTwin")
PY = str(ROOT / ".venv/Scripts/python.exe")


def run_e2e() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    backend_proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    frontend_proc = subprocess.Popen(
        ["cmd", "/c", "npm", "run", "start"],
        cwd=str(ROOT / "frontend"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        # Wait for servers
        import httpx

        for _ in range(40):
            try:
                r1 = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=2.0)
                r2 = httpx.get("http://127.0.0.1:3000/", timeout=2.0)
                if r1.status_code == 200 and r2.status_code == 200:
                    break
            except Exception:
                time.sleep(0.75)
        else:
            raise RuntimeError("Backend or frontend did not start in time")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page_errors: list[str] = []
            server_500s: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("response", lambda resp: server_500s.append(f"{resp.status} {resp.url}") if resp.status >= 500 else None)

            # 1. Landing page
            page.goto("http://127.0.0.1:3000/", wait_until="domcontentloaded")
            page.wait_for_selector("text=AeroTwin", timeout=15000)

            # 2. Register & login a test user via UI
            page.goto("http://127.0.0.1:3000/login", wait_until="domcontentloaded")
            page.wait_for_selector("button:has-text('Register')", timeout=10000)
            page.click("button:has-text('Register')")
            uname = f"e2e_user_{int(time.time())}"
            page.fill("input[placeholder='researcher_username']", uname)
            page.fill("input[placeholder='name@domain.com']", f"{uname}@test.local")
            page.fill("input[type='password']", "E2EStrongPass123!")
            page.click("button[type='submit']")
            page.wait_for_selector("text=Account registered", timeout=10000)

            page.fill("input[placeholder='researcher_username']", uname)
            page.fill("input[type='password']", "E2EStrongPass123!")
            page.click("button[type='submit']")
            page.wait_for_url("**/dashboard", timeout=10000)

            # 3. Dashboard renders live telemetry
            page.wait_for_selector("text=Engineering Control Dashboard", timeout=10000)

            # 4. Simulation workspace: run real AirfRANS prediction, toggle 2D Canvas fallback, & save experiment
            page.goto("http://127.0.0.1:3000/simulate", wait_until="domcontentloaded")
            page.wait_for_selector("button:has-text('Run Prediction')", timeout=10000)
            page.click("button:has-text('Run Prediction')")
            page.wait_for_selector("text=Lift Coefficient (Cl)", timeout=30000)
            page.click("button:has-text('2D Canvas')")
            page.wait_for_selector("text=2D CANVAS FALLBACK VIEWPORT", timeout=5000)
            page.click("button:has-text('3D WebGL')")
            page.click("button:has-text('Save Experiment')")
            page.wait_for_selector("text=Saved Experiment #", timeout=10000)

            # 5. Navigate across scientific labs & validation pages
            for route, expected_text in [
                ("/airfoils", "UIUC Airfoil Geometry Engine"),
                ("/labs/burgers", "1D Viscous Burgers Equation"),
                ("/labs/cylinder", "2D Unsteady Cylinder Wake"),
                ("/labs/cavity", "Lid-Driven Cavity Benchmark"),
                ("/validation/nasa", "NASA NACA 0012 Validation Center"),
                ("/datasets", "Dataset Explorer"),
                ("/models", "Model Comparison"),
                ("/experiments", "Experiment History"),
                ("/reports", "Scientific Report Center"),
                ("/docs", "Governing Physical Equations"),
            ]:
                page.goto(f"http://127.0.0.1:3000{route}", wait_until="domcontentloaded")
                page.wait_for_selector(f"text={expected_text}", timeout=15000)

            # 6. Responsive mobile layout check (390x844) -> no horizontal overflow
            page.set_viewport_size({"width": 390, "height": 844})
            page.goto("http://127.0.0.1:3000/dashboard", wait_until="domcontentloaded")
            page.wait_for_selector("text=Engineering Control Dashboard", timeout=15000)
            page.wait_for_timeout(500)
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            assert not overflow, "Mobile dashboard horizontal overflow detected"

            browser.close()

            assert not page_errors, f"Frontend page errors: {page_errors}"
            assert not server_500s, f"HTTP 5xx responses: {server_500s}"
            print("E2E_BROWSER_VERIFICATION_PASSED")
    finally:
        backend_proc.terminate()
        frontend_proc.terminate()
        backend_proc.wait(timeout=10)
        frontend_proc.wait(timeout=10)


if __name__ == "__main__":
    try:
        run_e2e()
    except Exception as exc:
        print(f"E2E_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
