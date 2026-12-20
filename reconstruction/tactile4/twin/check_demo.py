"""Browser smoke tests against a private, populated campaign viewer."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify():
    base = os.getenv("TWIN_URL", "http://127.0.0.1:8765/twin/")
    with sync_playwright() as pl:
        browser = pl.chromium.launch(
            executable_path=os.getenv(
                "CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            ),
            args=[
                "--enable-unsafe-swiftshader",
                "--use-gl=angle",
                "--use-angle=swiftshader",
            ],
        )
        p = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
        p.goto(base)
        p.wait_for_function(
            "document.querySelector('#force').textContent==='15.38' && document.querySelector('#video').readyState>=2",
            timeout=16000,
        )
        assert p.locator("#run option").count() == 5
        assert "1.94" in p.locator("#mae").inner_text()
        assert p.locator("#pads i").count() == 16
        p.wait_for_timeout(500)
        if os.getenv("CAPTURES"):
            p.screenshot(
                path=str(Path(os.environ["CAPTURES"]) / "twin-desktop.png"),
                full_page=True,
            )
        p.click("#place")
        p.locator("#angle").press("ArrowRight")
        p.locator("#x").press("ArrowRight")
        assert "5°" in p.locator("#position").inner_text()
        p.click("#place")
        p.click("#play")
        p.wait_for_function(
            "!document.querySelector('#stamp').innerText.includes('1573')", timeout=5000
        )
        p.click("#play")
        p.select_option("#run", "B_D3_offset")
        p.wait_for_function(
            "document.querySelector('video').src.includes('D3_offset') && document.querySelector('video').readyState>=2"
        )
        for j in [0, 1, 2, 3, 4, 5, 2]:
            p.locator("#tabs button").nth(j).click()
            assert p.locator("#steps").inner_text()
        p.set_viewport_size({"width": 390, "height": 844})
        p.wait_for_timeout(400)
        assert p.evaluate("document.body.scrollWidth<=innerWidth")
        if os.getenv("CAPTURES"):
            p.screenshot(
                path=str(Path(os.environ["CAPTURES"]) / "twin-mobile.png"),
                full_page=True,
            )
        p.goto(base + "plan.html")
        assert p.locator("article section").count() == 8
        assert "转存" in p.locator("#out").inner_text()
        p.fill("#l", "1.0")
        assert "散文件下载" in p.locator("#out").inner_text()
        for width in (390, 1024, 1440):
            p.set_viewport_size({"width": width, "height": 900})
            assert p.evaluate("document.body.scrollWidth<=innerWidth"), width
        if os.getenv("CAPTURES"):
            p.screenshot(path=str(Path(os.environ["CAPTURES"]) / "twin-plan.png"))
        assert not errors, errors
        print(
            "Verified five sessions, placement, play, model values, six stages and mobile layout"
        )
        browser.close()


if __name__ == "__main__":
    verify()
