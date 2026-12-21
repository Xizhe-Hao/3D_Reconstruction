import { create, tips, outline, shade } from "./scene.js";
import { TextureLoader } from "three";
const $ = (id) => document.getElementById(id),
  json = (url) => fetch(url + ".json").then((r) => r.json());
const [data, scans, val, test] = await Promise.all(
  ["index", "scans", "val", "test"].map(json),
);
const scene = create($("stage"));
let name,
  rec,
  bin,
  view = "shade",
  frame,
  row,
  timer = null,
  token = 0;
const model = () => $("model").value,
  base = () => model().split("_")[0],
  calibrate = () => model().endsWith("_ref");
const fmt = (x) => (Number.isFinite(x) ? x.toFixed(3) : "—");
function field(key) {
  const [start, len] = rec.index[key],
    offset = start + frame * len;
  return Float32Array.from(bin.subarray(offset, offset + len), (x) =>
    x === -32768 ? NaN : x / 100,
  );
}
const titles = {
  A1: "矩形 35 × 10",
  B4: "圆头 Ø45",
  D1: "双头 Ø15",
  B3: "圆头 Ø30",
  D3: "宽距双头 Ø15",
};
for (const [n, a] of Object.entries(data)) {
  const txt =
    (a.part === "val" ? "验证" : "测试") +
    " · " +
    n[0] +
    " / " +
    titles[n.split("_")[1]] +
    "　(" +
    a.xy.join(", ") +
    ")";
  $("session").add(new Option(txt, n));
}
function center() {
  row = Math.round((rec.xy[1] + 44) / 2);
}
async function load() {
  const id = ++token,
    n = $("session").value;
  stop();
  $("source").textContent = "正在加载…";
  const [a, h, w, tex] = await Promise.all(
    [n + ".i16", n + "-height.f32", n + "-wall.f32"]
      .map((x) => fetch(x).then((r) => r.arrayBuffer()))
      .concat(new TextureLoader().loadAsync(n + "-albedo.png")),
  );
  if (id !== token) {
    tex.dispose();
    return;
  }
  name = n;
  rec = data[n];
  bin = new Int16Array(a);
  $("scope").value = rec.part;
  scene.build(n, rec, scans[n], new Float32Array(h), new Float32Array(w), tex);
  center();
  $("seek").max = rec.ids.length - 1;
  $("seek").value = rec.force.indexOf(Math.max(...rec.force));
  update();
  results();
}
function prepare(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight;
  el.width = w * 2;
  el.height = h * 2;
  const g = el.getContext("2d");
  g.scale(2, 2);
  return { g, w, h };
}
function maps(list) {
  for (const [key, a] of Object.entries(list)) {
    const { g, w, h } = prepare(key),
      size = w / 45;
    for (let i = 0; i < a.length; i++) {
      g.fillStyle = isFinite(a[i])
        ? "#" + shade(a[i]).getHexString()
        : "#d9dfdf";
      g.fillRect(
        (i % 45) * size,
        (44 - Math.floor(i / 45)) * size,
        size + 0.6,
        size + 0.6,
      );
    }
    g.strokeStyle = "white";
    g.lineWidth = 1.3;
    g.beginPath();
    g.moveTo(0, (44.5 - row) * size);
    g.lineTo(w, (44.5 - row) * size);
    g.stroke();
    if ($("outline").checked)
      for (const p of tips(name, rec.xy)) {
        g.beginPath();
        for (let j = 0; j <= 96; j++) {
          const [x, y] = outline(p, j / 96);
          g.lineTo(((x + 45) / 90) * w, ((45 - y) / 90) * h);
        }
        g.strokeStyle = "#152e3f";
        g.stroke();
      }
  }
}
function chart(id, values, labels, lo, hi, step) {
  const { g, w, h } = prepare(id),
    side = id === "edgePlot",
    len = values[0].length;
  const X = (i) => 32 + (i * (w - 46)) / (len - 1),
    Y = (v) => 9 + ((h - 31) * (v - lo)) / (hi - lo);
  g.font = "11px system-ui";
  g.textAlign = "right";
  if (!side)
    for (const p of tips(name, rec.xy)) {
      const y = row * 2 - 44 - p.y;
      const dx = p.r
        ? Math.sqrt(Math.max(0, p.r * p.r - y * y))
        : Math.abs(y) <= p.h / 2
          ? p.w / 2
          : 0;
      g.fillStyle = "#f7eace";
      g.fillRect(X((p.x - dx + 44) / 2), 8, X(dx) - X(0), h - 29);
    }
  for (let j = lo; step > 0 ? j <= hi : j >= hi; j += step) {
    g.strokeStyle = j === 0 ? "#c0ceca" : "#e6ebea";
    g.beginPath();
    g.moveTo(30, Y(j));
    g.lineTo(w - 10, Y(j));
    g.stroke();
    g.fillStyle = "#6c807d";
    g.fillText(j, 25, Y(j) + 3);
  }
  g.textAlign = "center";
  for (const [i, label] of labels) g.fillText(label, X(i), h - 5);
  for (let s = values.length - 1; s >= 0; s--) {
    const a = values[s];
    g.fillStyle = g.strokeStyle = ["#008576", "#b35424", "#80919c"][s];
    g.lineWidth = 2;
    g.setLineDash(s === 2 ? [4, 3] : []);
    g.beginPath();
    for (let j = 0; j < a.length; j++) {
      if (!isFinite(a[j])) continue;
      if (s === 1) {
        g.moveTo(X(j) + 2.5, Y(a[j]));
        g.arc(X(j), Y(a[j]), 2.5, 0, Math.PI * 2);
      } else if (!j || (side && j % 7 === 0)) g.moveTo(X(j), Y(a[j]));
      else g.lineTo(X(j), Y(a[j]));
    }
    if (s === 1) g.fill();
    else g.stroke();
  }
}
function mae(p, y) {
  const a = y.map((x, i) => Math.abs(x - p[i])).filter(Number.isFinite);
  return a.reduce((x, y) => x + y, 0) / a.length;
}
function update() {
  if (!rec) return;
  const k = base(),
    known = k === "rig0" || k === "long";
  const slider = $("seek");
  slider.min = calibrate() ? rec.valid.indexOf(true) : 0;
  frame = Math.max(+slider.min, +slider.value);
  slider.value = frame;
  const patch = field(model()),
    old = field("old"),
    cam = field("camera"),
    edge = field(k + "_edge"),
    wall = field("edge");
  $("tool").disabled = !known || view === "particles";
  $("source").textContent =
    titles[name.split("_")[1]] + " mm　·　海绵 " + name[0];
  $("info").textContent =
    (rec.part === "val" ? "验证" : "测试") +
    " / " +
    name.split("_").slice(2).join(" ") +
    "　·　" +
    rec.xy.join(", ") +
    " mm";
  $("hint").textContent = calibrate()
    ? "已用同位置首压深度和行程校正贴片。仅回放标定后样本。"
    : k === "long"
      ? "压入量来自 16 路触觉历史。落点、压头形状及静态几何已知。"
      : known
        ? "行程来自机台编码器，已离线对时。不使用触觉估计行程。"
        : "模型不读取压头形状或位置。白色名义轮廓仅用于对照。";
  $("meta").textContent =
    view === "particles"
      ? "独立 MPM 解 · 未作轮廓校正"
      : "空载纹理覆盖 " + (100 * scans[name].color_fraction).toFixed(1) + "%";
  $("legend").hidden = view === "photo";
  $("legend").style.display = view === "photo" ? "none" : "flex";
  scene.render({
    patch,
    outer: field(k + "_outer"),
    edge,
    mpm: field(k + "_mpm"),
    rec,
    view,
    show: $("outline").checked,
    tool: $("tool").checked,
    known,
  });
  $("pos").textContent =
    frame + 1 + " / " + rec.ids.length + " · " + rec.t[frame].toFixed(1) + " s";
  $("stats").innerHTML = [
    ["实测载荷 · N", rec.force[frame]],
    ["最大下陷 · mm", Math.max(...patch)],
    ["可见 MAE · mm", mae(patch, field("visible"))],
    ["轮廓 MAE · mm", mae(edge, wall)],
  ]
    .map(
      ([t, v]) => "<span>" + t + "<strong>" + v.toFixed(2) + "</strong></span>",
    )
    .join("");
  $("pads").innerHTML = rec.pads[frame]
    .map(
      (v, i) =>
        '<div style="background:rgba(26,152,133,' +
        Math.min(0.55, Math.max(v / 2600, 0)) +
        ')">R' +
        (1 + Math.floor(i / 4)) +
        "C" +
        (1 + (i % 4)) +
        "　" +
        v +
        "</div>",
    )
    .join("");
  maps({ old, now: patch, depth: cam });
  const line = (a) => a.slice(45 * row, 45 * (row + 1));
  chart(
    "plot",
    [patch, cam, old].map(line),
    [
      [0, "−44"],
      [11, "−22"],
      [22, "0"],
      [33, "22"],
      [44, "44"],
    ],
    -5,
    25,
    5,
  );
  const max = Math.max(
    2,
    Math.ceil(
      Math.max(
        ...Array.from(edge)
          .concat(Array.from(wall))
          .filter(isFinite)
          .map(Math.abs),
      ),
    ),
  );
  chart(
    "edgePlot",
    [edge, wall],
    [
      [3, "左"],
      [10, "右"],
      [17, "下"],
      [24, "上"],
    ],
    max,
    -max,
    -max,
  );
  $("caption").textContent =
    "横截面 Y = " +
    (row * 2 - 44) +
    " mm　·　帧 " +
    rec.ids[frame] +
    "　·　四侧各 7 个位置。橙色点为可见观测。";
}
function results() {
  const scope = $("scope").value,
    single = scope === "session",
    report = (single ? rec.part : scope) === "val" ? val : test;
  const rows = single ? report.sessions[name] : report.mean,
    ref = single ? report.adapted[name] : report.reference;
  function table(id, set, labels, cols) {
    $(id).innerHTML =
      "<tr><th>输入与模型</th>" +
      Object.values(cols)
        .map((x) => "<th>" + x + "</th>")
        .join("") +
      "</tr>" +
      Object.entries(labels)
        .map(
          ([k, v]) =>
            '<tr class="' +
            (model() === k ? "sel" : "") +
            '"><td>' +
            v +
            "</td>" +
            Object.keys(cols)
              .map(
                (j) =>
                  '<td class="' +
                  (set[k][j] < 1 ? "ok" : "bad") +
                  '">' +
                  fmt(set[k][j]) +
                  "</td>",
              )
              .join("") +
            "</tr>",
        )
        .join("");
  }
  const cols = {
    visible: "可见",
    loaded: "加载",
    dent: "凹陷",
    active_dent: "加载凹陷",
    near: "近场",
    rim: "2–5 mm",
    lip: "0–2 mm",
  };
  table(
    "scores",
    rows,
    {
      old: "旧共享核 · 纯触觉",
      blind: "时序校正 · 纯触觉",
      long: "触觉 + 压头与落点",
      rig0: "行程 + 压头与落点",
    },
    { ...cols, outer: "外围", edge: "轮廓" },
  );
  table(
    "cal",
    ref,
    {
      long_raw: "触觉 + 几何",
      long_ref: "触觉 + 几何 + 标定",
      rig0_raw: "行程 + 几何",
      rig0_ref: "行程 + 几何 + 标定",
    },
    cols,
  );
  const s = rows[base()];
  $("physical").textContent =
    "当前条件的独立 MPM 解，外围 MAE " +
    fmt(s.mpm_outer) +
    " mm，轮廓 MAE " +
    fmt(s.mpm_edge) +
    " mm，反力 MAE " +
    fmt(s.reaction) +
    " N。";
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶ 逐帧";
}
$("play").onclick = () => {
  if (timer) return stop();
  $("play").textContent = "Ⅱ 暂停";
  timer = setInterval(() => {
    const s = $("seek");
    s.value = +s.value >= +s.max ? +s.min : +s.value + 1;
    update();
  }, 600);
};
for (const id of ["old", "now", "depth"])
  $(id).onclick = (e) => {
    row =
      44 - Math.min(44, Math.floor((e.offsetY / e.target.clientHeight) * 45));
    update();
  };
for (const id of ["home", "top", "zoom"]) $(id).onclick = () => scene.move(id);
for (const id of ["particles", "photo", "shade"])
  $(id).onclick = () => {
    $(view).classList.remove("on");
    $(id).classList.add("on");
    view = id;
    update();
  };
$("seek").oninput = update;
$("center").onclick = () => {
  center();
  update();
};
$("model").onchange = () => {
  update();
  results();
};
$("session").onchange = load;
$("scope").onchange = results;
$("tool").onchange = $("outline").onchange = update;
window.addEventListener("resize", update);
$("session").value = "A_A1_gap-r3r4-left";
await load();
