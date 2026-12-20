import os

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        args=[
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ],
    )
    page = b.new_page(viewport={"width": 1380, "height": 970})
    errs = []
    page.on("pageerror", lambda e: print(str(e), flush=True) or errs.append(str(e)))
    page.on("response", lambda r: errs.append(r.url) if r.status >= 400 else None)
    page.goto(os.getenv("FOAM_URL", "http://127.0.0.1:8765/foam/"))
    page.wait_for_function(
        "document.querySelector('#video').readyState>=2 && document.querySelector('#force').textContent.includes('18.85')",
        timeout=13000,
    )
    page.wait_for_timeout(600)
    page.screenshot(path="/tmp/foam-wide.png", full_page=True)
    assert "贴片 88 × 88" in page.locator("#geometry").inner_text()
    assert "侧壁最大外扩" in page.locator("#motion").inner_text()
    page.click("#outer")
    page.click("#closeup")
    page.click("#reset")
    page.click("#play")
    page.wait_for_timeout(750)
    page.click("#play")
    assert page.locator("#seek").input_value() != "30"
    page.select_option("#cam", "2")
    page.wait_for_function("document.querySelector('video').readyState>=2")
    for k in ["phys", "sideview", "net", "dots", "wire", "diff", "top"]:
        page.click("#" + k)
    page.select_option("#sample", "1")
    page.wait_for_function(
        "document.querySelector('#force').textContent.includes('20.08')"
    )
    page.select_option("#sample", "2")
    page.wait_for_function(
        "document.querySelector('#force').textContent.includes('26.69')"
    )
    assert not page.locator("video").is_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(450)
    page.screenshot(path="/tmp/foam-mobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errs, errs
    print("pass")
    b.close()
