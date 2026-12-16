"""Step 7: turn viewer_template.html into the hosted, self-contained version share_page/index.html."""
import os
from d405_lib import HERE, CODE
s = open(os.path.join(CODE, "viewer_template.html"), encoding="utf-8").read()


def rep(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, 1)


def cut(a, b, new):
    global s
    i = s.index(a); j = s.index(b, i); s = s[:i] + new + s[j:]


cut("<!doctype html>", "<style>", '<title>Pilot02 Tactile Replay</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">\n')
rep("</style>\n</head>\n<body>", "</style>")
rep("main{max-width:1500px;margin:0 auto;padding:16px}", "main{max-width:1500px;margin:0 auto;padding-block:16px;padding-left:max(16px, env(safe-area-inset-left, 0px));padding-right:max(16px, env(safe-area-inset-right, 0px))}")
rep('font:14px/1.5 system-ui,"Segoe UI",sans-serif}', 'font:14px/1.5 Inter,system-ui,"Segoe UI",sans-serif}')
rep("h1{font-size:20px;margin:0 0 2px}", 'h1{font:600 24px/1.25 "Space Grotesk",Inter,system-ui,sans-serif;margin:0 0 6px;text-wrap:balance}\n'
    ".verdict{font-size:16px;max-width:75ch;margin:0 0 6px}\ncanvas.view{background:#000;height:auto}")
rep(".sub{color:var(--text2);margin:0 0 14px}", ".sub{color:var(--text2);margin:0 0 14px;max-width:95ch}")
rep("position:sticky;top:0;z-index:5}", "position:sticky;top:env(safe-area-inset-top, 0px);z-index:5}")
cut("<h1>", '<div class="tiles"', '<h1>Can the tactile sensor predict force and deformation?</h1>\n'
    '<p class="verdict"><b>Under the conditions of this experiment, yes.</b> Using only the 16 readings of the 4×4 tactile sensor and no camera image, the mean error is about 1.2 N for force (range 24 N), 1.0 mm for indentation depth, and 0.7 mm for the surface deformation around the indenter.</p>\n'
    '<p class="sub">pilot02, 2026-11-23: a Mark-10 indenter presses one spot on a sponge 12 times over 357 s. The replay below is frame by frame. Blue is ground truth (Mark-10 force gauge and a D405 depth camera), orange is the tactile prediction. Every frame is predicted by a model that never saw that press. Limits are listed at the bottom of the page.</p>\n\n')
cut('    <h2>Camera view <select', '    <div class="note" style="margin-top:6px">For reference only', '    <h2>Camera view <select id="src" style="float:right;padding:2px 8px;font-size:12px">\n'
    '      <option value="d405">D405 depth camera, colour image</option><option value="rgb2">RGB camera 2</option></select></h2>\n    <canvas class="view" id="viewc"></canvas>\n')
cut('<script src="data.js">', '<script>\n', '')
cut("const D = window.DATA", "const mval", '''(async () => {
document.getElementById("clock").textContent = "Loading data…";
const D = await (await fetch("data.json")).json(), N = D.n, H = D.h, W = D.w, LO = D.lo, HI = D.hi;
const loadImg = src => new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = no; im.src = src; });
async function atlas(src) {           // PNG atlas (one tile per frame) -> flat Uint8Array [frame][row][col]
  const im = await loadImg(src), c = document.createElement("canvas"); c.width = im.width; c.height = im.height;
  const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(im, 0, 0); const out = new Uint8Array(N * H * W);
  for (let k = 0; k < N; k++) { const px = g.getImageData((k % D.cols) * W, Math.floor(k / D.cols) * H, W, H).data; for (let i = 0; i < H * W; i++) out[k * H * W + i] = px[i * 4]; }
  return out;
}
const [MT, MP] = await Promise.all([atlas("maps_true.png"), atlas("maps_pred.png")]);
''')
cut("// ---------- camera view ----------", "// ---------- main update ----------", '''// ---------- camera view (JPEG contact sheets, 3 frames per second) ----------
const sheetCache = {};
function drawView() {
  const name = $("src").value, V = D.views, v = V[name], cv = $("viewc"), i = Math.floor(k / V.step), sh = Math.floor(i / V.per), j = i % V.per, key = name + "_" + sh;
  if (cv.width !== V.w || cv.height !== v.h) { cv.width = V.w; cv.height = v.h; }
  const g = cv.getContext("2d"), c = sheetCache[key];
  if (c && c.im) { g.drawImage(c.im, (j % V.cols) * V.w, Math.floor(j / V.cols) * v.h, V.w, v.h, 0, 0, V.w, v.h); return; }
  if (!c) { sheetCache[key] = {}; loadImg(key + ".jpg").then(im => { sheetCache[key].im = im; drawView(); }).catch(() => {}); }
}
$("src").addEventListener("change", drawView);

''')
rep('"Deformation ground truth uses one D405 (...845). The other one (...754) disagrees with it by about 4° of pose; after correction they still differ by about 1 mm, so it is not fused.",',
    '"Deformation ground truth comes from one D405 depth camera; the surface drop it measures agrees with the Mark-10 travel. A second D405 disagrees with it by about 4° of pose and is not used.",')
rep('matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); render(); });',
    'matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); render(); });\n'
    'new MutationObserver(() => { readColors(); render(); }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });')
rep("</script>\n</body>\n</html>", "})().catch(e => { document.getElementById('clock').textContent = 'Could not load the data: ' + e; });\n</script>")
assert "window.DATA" not in s and "../share" not in s and "window.MAP" not in s
open(os.path.join(HERE, "share_page", "index.html"), "w", encoding="utf-8").write(s)
print("ok", len(s))
