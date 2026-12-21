"""Exercise the local three.js dashboard in Chromium."""

import os

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.environ.get(
            "BROWSER_PATH",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ),
        args=[
            "--enable-unsafe-swiftshader",
            "--use-gl=angle",
            "--use-angle=swiftshader",
        ],
    )
    page = browser.new_page(viewport={"width": 1360, "height": 990})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "console",
        lambda m: print(m.text[:180], flush=True) if m.type == "error" else None,
    )
    page.goto(os.environ.get("CONTACT_URL", "http://127.0.0.1:8765/contact/"))
    page.wait_for_timeout(1500)
    print(errors, page.locator("#stats").inner_text(), flush=True)
    page.screenshot(path="/tmp/sponge.png")
    assert not errors and page.locator("#scores tr").count() == 5
    page.click("#zoom")
    page.screenshot(path="/tmp/tip.png")
    for k in [
        "photo",
        "particles",
        "shade",
        "top",
        "home",
        "tool",
        "outline",
        "center",
        "play",
    ]:
        page.click("#" + k)
    page.wait_for_timeout(720)
    page.click("#play")
    page.select_option("#session", "B_D1_offset")
    page.wait_for_function(
        "document.querySelector('#source').textContent.includes('双头')"
    )
    for m in ["blind", "old", "long_ref", "rig0", "rig0_ref", "long"]:
        page.select_option("#model", m)
        page.locator("#seek").press("Home")
        page.locator("#seek").press("End")
    page.locator("#now").click()
    page.select_option("#scope", "test")
    page.set_viewport_size({"width": 390, "height": 840})
    page.wait_for_timeout(450)
    page.screenshot(path="/tmp/smobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(errors, flush=True)
    assert not errors
    browser.close()
