import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pl:
    b = pl.chromium.launch(
        executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        args=[
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ],
    )
    page = b.new_page(viewport={"width": 1420, "height": 1010})
    errors = []
    page.on("pageerror", lambda e: print("js", e, flush=True) or errors.append(str(e)))
    page.on(
        "console",
        lambda x: (
            print(x.type, x.text[:240], flush=True) if x.type == "error" else None
        ),
    )
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    page.goto(os.getenv("PLAY_URL", "http://127.0.0.1:8765/foam4/play/"))
    page.wait_for_function(
        "document.querySelector('#normal').textContent.includes('N')", timeout=12000
    )
    page.wait_for_timeout(450)
    page.screenshot(path="/tmp/play-wide.png", full_page=True)
    print(
        "initial",
        page.inner_text("#live"),
        page.inner_text("#peak"),
        page.inner_text("#normal"),
        page.locator("#stage canvas").bounding_box(),
        flush=True,
    )
    # Drag a real grip, then click the foam away from the tip.
    rect = page.locator("#stage canvas").bounding_box()
    x0, y0 = rect["x"], rect["y"]
    before = page.input_value("#tilt"), page.input_value("#azimuth")
    page.mouse.move(x0 + 395, y0 + 113)
    page.mouse.down()
    page.mouse.move(x0 + 456, y0 + 134, steps=6)
    page.mouse.up()
    page.wait_for_timeout(450)
    print(
        "grip",
        before,
        page.input_value("#tilt"),
        page.input_value("#azimuth"),
        flush=True,
    )
    assert (page.input_value("#tilt"), page.input_value("#azimuth")) != before
    page.mouse.click(x0 + 496, y0 + 289)
    page.wait_for_timeout(450)
    print("location", page.inner_text("#loc"), flush=True)
    assert page.input_value("#x") != "-10.75"
    page.click("#press")
    page.wait_for_function(
        "document.querySelector('#normal').textContent.includes('0.00')"
    )
    assert set(page.locator("#matrix span").all_text_contents()) == {"0"}
    page.click("#raw")
    assert min(map(int, page.locator("#matrix span").all_text_contents())) > 2000
    page.click("#delta")
    page.click("#pad")
    page.wait_for_function(
        "document.querySelector('#loc').textContent.includes('X 10.75')"
    )
    assert page.inner_text("#channel").endswith("R2C3")
    page.wait_for_timeout(300)
    rect = page.locator("#stage canvas").bounding_box()
    x0, y0 = rect["x"], rect["y"]
    page.mouse.move(x0 + 464, y0 + 217)
    page.mouse.down()
    page.mouse.move(x0 + 464, y0 + 360, steps=6)
    page.mouse.up()
    print("shaft", page.input_value("#force"))
    assert page.input_value("#force") == "40"
    page.locator("#force").fill("32")
    page.locator("#force").fill("40")
    page.wait_for_function(
        "document.querySelector('#normal').textContent.includes('40.00')"
    )
    assert "外推" in page.inner_text("#warning")
    page.screenshot(path="/tmp/play-40n.png", full_page=True)
    page.locator("#tilt").fill("55")
    page.wait_for_function(
        "document.querySelector('#normal').textContent.includes('22.94')"
    )
    page.click("#slant")
    page.wait_for_timeout(350)
    page.click("#slice")
    page.wait_for_timeout(450)
    page.screenshot(path="/tmp/play-slice.png", full_page=True)
    page.click("#cloud")
    page.wait_for_timeout(450)
    page.click("#heat")
    page.wait_for_timeout(400)
    page.select_option("#sponge", "A")
    page.wait_for_timeout(850)
    for tip in ["B1", "B2", "B3", "B4", "A1", "A2", "C1"]:
        page.select_option("#tip", tip)
        page.wait_for_function(
            "(tip)=>document.querySelector('#live').textContent.endsWith(tip)", arg=tip
        )
    page.click("#p15")
    page.wait_for_function(
        "document.querySelector('#loc').textContent.includes('32.25')"
    )
    page.click("#photo")
    with page.expect_download() as dl:
        page.click("#export")
    doc = Path(dl.value.path()).read_text().splitlines()
    assert (
        len(doc) > 1 and len(doc[0].split(",")) == 46 and len(doc[-1].split(",")) == 46
    )
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(500)
    page.screenshot(path="/tmp/play-mobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print("errors", errors, page.inner_text("#error"))
    assert not errors and not page.inner_text("#error")
    b.close()
