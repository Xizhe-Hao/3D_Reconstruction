"""Exercise the continuous test sequences and the interactive solver."""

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
    page = browser.new_page(viewport={"width": 1320, "height": 1090})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "console",
        lambda m: print(m.text[:180], flush=True) if m.type == "error" else None,
    )
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    page.goto(os.environ.get("BODY_URL", "http://127.0.0.1:8765/blind/"))
    page.wait_for_function(
        "document.querySelector('#film').readyState===4&&!document.querySelector('#film').seeking"
    )
    page.wait_for_timeout(600)
    print(
        errors,
        page.locator("#status").inner_text(),
        page.locator("#frame").inner_text(),
        flush=True,
    )
    page.screenshot(path="/tmp/bodyhome.png", full_page=True)
    assert not errors and page.locator("#errors tr").count() == 4
    assert page.locator("#film").evaluate("(el)=>el.readyState>=2")
    assert page.locator("#session option").count() == 9
    node_info = page.evaluate("""async () => {
      const {createNodeCloud} = await import('./scene.js');
      const nodes = createNodeCloud([[0,10], [0,10,20], [0,10]]);
      const info = [nodes.isInstancedMesh, nodes.count, nodes.geometry.parameters.radius];
      nodes.geometry.dispose(); nodes.material.dispose(); nodes.dispose();
      return info;
    }""")
    assert node_info == [True, 12, 3.4]
    assert page.locator("#compare tr").count() == 4
    for split in ["train", "val", "test"]:
        page.select_option("#split", split)
    last = page.locator("#frame").inner_text()
    for mode in ["known", "posed", "blind"]:
        page.click(f'[data-method="{mode}"]')
        page.wait_for_function("!document.querySelector('#play').disabled")
        assert last == page.locator("#frame").inner_text()
        assert "3D" in page.locator("#values").inner_text()
        assert ("给定中心" in page.locator("#coord").inner_text()) == (mode == "known")
    page.click("#all")
    page.click("#loaded")
    page.click("#play")
    t = page.locator("#scrub").input_value()
    page.wait_for_timeout(1250)
    print("playback", t, page.locator("#scrub").input_value(), flush=True)
    assert float(page.locator("#scrub").input_value()) > float(t)
    page.click("#play")
    page.select_option("#camera", "2")
    page.click("#clip")
    for k in ["zoom", "tip", "photo", "particles"]:
        page.click("#" + k)
    page.wait_for_function(
        "document.querySelector('#source').textContent.includes('独立')"
    )
    page.click("#home")
    page.locator("#stage").screenshot(path="/tmp/body-nodes.png")
    page.click("#zoom")
    page.locator("#stage").screenshot(path="/tmp/body-detail.png")
    page.click("#shade")
    for n in page.locator("#session option").evaluate_all("els=>els.map(e=>e.value)"):
        page.select_option("#session", n)
        page.wait_for_function("!document.querySelector('#play').disabled")
        assert not page.locator("#status").inner_text()
        page.locator("#scrub").press("Home")
        page.locator("#scrub").press("End")
        assert (
            page.locator("#frame").inner_text().split("·")[-1].strip().split(" / ")[0]
            == page.locator("#frame").inner_text().split(" / ")[-1]
        )
    page.click("#home")
    page.set_viewport_size({"width": 390, "height": 840})
    page.wait_for_timeout(350)
    page.screenshot(path="/tmp/bodymobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.set_viewport_size({"width": 1320, "height": 980})
    page.click("nav .primary")
    page.wait_for_function(
        "document.querySelector('#press')&&!document.querySelector('#press').disabled"
    )
    radius = page.evaluate("""async () => {
      const {materialPoints} = await import('../material.js');
      const d = {gridData:new Int16Array(24)};
      const m = {x:[0,10],y:[0,10],z:[-10,0],particles:8,frames:1,net:d,phys:d,
        scan:{size:2,rad:[1],wall:new Float32Array(84),z:new Float32Array(4)}};
      const points = materialPoints(m);
      points.update(0,'net',-100,100);
      const radius=points.inst.instanceMatrix.array[0];
      points.inst.geometry.dispose(); points.inst.material.dispose();points.inst.dispose();
      return radius;
    }""")
    assert abs(radius - 2.4) < 1e-5
    page.click("#cloud")
    page.locator("#stage").screenshot(path="/tmp/body-particles.png")
    page.click("#slice")
    page.locator("#stage").screenshot(path="/tmp/body-slice.png")
    page.click("#photo")
    for mat in ["A", "B"]:
        page.select_option("#sponge", mat)
        page.wait_for_function("!document.querySelector('#press').disabled")
        page.locator("#force").press("End")
        page.wait_for_timeout(800)
        print(
            mat,
            page.locator("#forceV").inner_text(),
            page.locator("#reaction").inner_text(),
            page.locator("#error").inner_text(),
            flush=True,
        )
        assert page.locator("#force").input_value() == "40"
        assert not page.locator("#error").inner_text()
    page.screenshot(path="/tmp/bodyplay.png")
    page.click("#press")
    page.wait_for_timeout(1150)
    assert "空载" in page.locator("#live").inner_text()
    print("Errors", errors, flush=True)
    assert not errors
    browser.close()
