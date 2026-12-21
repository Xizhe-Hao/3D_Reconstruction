"""Browser acceptance test for the populated private site."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

base = os.getenv("FULL_URL", "http://127.0.0.1:8765/full/")
out = Path(os.environ.get("W", "/tmp"))
with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=os.getenv(
            "CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        ),
        args=[
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ],
    )
    page = b.new_page(viewport={"width": 1440, "height": 1020})
    errors = []
    page.on(
        "pageerror",
        lambda e: print("error", str(e), flush=True) or errors.append(str(e)),
    )
    page.on(
        "response",
        lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None,
    )
    page.goto(base)
    page.wait_for_function(
        "document.querySelector('#mae').textContent.includes('mm')", timeout=10000
    )
    page.screenshot(path=out / "full-report.png", full_page=True)
    print("first", page.inner_text("#kpis"), page.inner_text("#mae"), flush=True)
    page.select_option("#scope", "pooled")
    assert "0.844" in page.inner_text("#kpis")
    for k in [
        "flat",
        "pilot04",
        "single8",
        "time4",
        "time8",
        "time12",
        "joint",
        "shared8",
    ]:
        page.select_option("#model", k)
        page.wait_for_selector('#scores .active[data-key="' + k + '"]')
    for n in page.locator("#trial option").all_text_contents():
        page.select_option("#trial", n)
        page.wait_for_function(
            "n=>document.querySelector('#sessions .active')?.dataset.key===n", arg=n
        )
    page.click("#play")
    page.wait_for_timeout(570)
    page.click("#play")
    page.click("#max")
    page.locator("#gt").hover(position={"x": 26, "y": 20})
    print("cross", page.inner_text("#section"))
    assert not page.inner_text("#error")
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(150)
    page.screenshot(path=out / "full-phone.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.goto(base + "replay/")
    page.wait_for_function(
        "document.querySelector('#video').readyState >=2 && document.querySelector('#force').textContent.includes('18.85')"
    )
    page.screenshot(path=out / "full-replay.png", full_page=True)
    page.click("#slice")
    page.wait_for_timeout(350)
    page.locator("#stage").screenshot(path=out / "full-slice.png")
    r = page.inner_text("#frame")
    page.select_option("#calib", "prior")
    page.wait_for_url("**/replay/?fit=prior*")
    page.wait_for_function(
        "document.querySelector('#video').readyState >=2 && document.querySelector('#frame').textContent.includes('N')"
    )
    assert r != page.inner_text("#frame")
    page.click("#phys")
    page.click("#cloud")
    page.click("#photo")
    page.select_option("#sample", "2")
    page.wait_for_function(
        "document.querySelector('#force').textContent.includes('26.69')"
    )
    assert not page.inner_text("#error")
    print("browser errors", errors, flush=True)
    assert not errors
    b.close()
