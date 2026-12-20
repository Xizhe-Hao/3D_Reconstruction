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
    page.goto(os.getenv("FOAM_URL", "http://127.0.0.1:8765/foam4/"))
    page.wait_for_function(
        "document.querySelector('#video').readyState>=2 && document.querySelector('#force').textContent.includes('18.85')",
        timeout=13000,
    )
    # One synthetic cell with 20 percent uniaxial compression. All eight
    # integration points must report the same determinant of F.
    count, peak = page.evaluate("""async () => {
      const {materialPoints} = await import('./material.js')
      const d=new Int16Array(24)
      for(let i=4;i<8;i++)d[3*i+2]=-200
      const m={x:[-5,5],y:[-5,5],z:[-10,0],particles:8,frames:1,net:{gridData:d},phys:{gridData:d},
               scan:{size:21,rad:[5],wall:new Float32Array(84),z:new Float32Array(441)}}
      const p=materialPoints(m)
      const r=p.update(0,'net',-100,100)
      return [r.count,r.peak]
    }""")
    assert count == 8 and abs(peak - 0.2) < 1e-5
    page.wait_for_timeout(600)
    page.screenshot(path="/tmp/foam-wide.png", full_page=True)
    assert "贴片 88 × 88" in page.locator("#geometry").inner_text()
    assert "内收" in page.locator("#motion").inner_text()
    for key in ("slice", "cloud", "coverage", "heat"):
        page.click("#" + key)
        page.wait_for_timeout(220)
        page.locator("#stage").screenshot(path="/tmp/foam-" + key + ".png")
        if key == "slice":
            count = page.locator("#mpmLabel").inner_text()
            page.locator("#cut").fill("-38")
            assert page.locator("#mpmLabel").inner_text() != count
        if key == "cloud":
            assert "最大压缩" in page.locator("#mpmLabel").inner_text()
    page.click("#restOutline")
    page.click("#restOutline")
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
        if k == "phys":
            assert page.locator("#phys").get_attribute("class") == "on"
            assert "触觉 + 实测力" in page.locator("#source").inner_text()
    page.select_option("#sample", "1")
    page.wait_for_function(
        "document.querySelector('#force').textContent.includes('20.08')"
    )
    page.click("#photo")
    page.click("#reset")
    page.locator("#stage").screenshot(path="/tmp/foam-b2.png")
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
