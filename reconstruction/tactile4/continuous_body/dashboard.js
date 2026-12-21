import { create, sample, tips, outline, shade } from "./scene.js";
import { TextureLoader } from "three";
const $ = (id) => document.getElementById(id);
const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw Error(path + " " + r.status);
  return r;
};
const read = async (path) => (await get(path + ".json")).json();
const [metrics, cases, scans, media] = await Promise.all(
  ["metrics", "cases", "scans", "data"].map(read),
);
const comparison = await read("comparison");
let protocol = "blind",
  filterActive = true,
  poseNow;
const labels = {
  known: "压头与位置已知",
  posed: "已知压头 · 估位置",
  blind: "未知压头 · 估位置",
};
const chosen = metrics.chosen;
const fmt = (v, k = 3) => (v == null || !isFinite(v) ? "—" : v.toFixed(k));
const header = (labels) =>
  "<tr>" + labels.map((t) => "<th>" + t + "</th>").join("") + "</tr>";
function stats(active) {
  filterActive = active;
  const part = $("split").value;
  const cmp = comparison[part];
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const suffix = active ? "_loaded" : "";
  const cell = (v) =>
    '<td class="' + (v < 1 ? "good" : "warn") + '">' + fmt(v) + "</td>";
  $("compare").innerHTML =
    header([
      "条件",
      "压头准确率",
      "中心距离",
      "10 mm 内",
      "贴片 MAE",
      "凹陷 MAE",
      "外围 MAE",
      "轮廓 MAE",
      "3D 距离",
    ]) +
    Object.entries(labels)
      .map(([key, title]) => {
        const m = cmp[key];
        return (
          '<tr class="' +
          (key === protocol ? "focus" : "") +
          '"><td>' +
          title +
          "</td><td>" +
          (key === "blind" ? pct(m.accuracy) : "给定") +
          "</td><td>" +
          (key === "known" ? "给定" : fmt(m.position, 2)) +
          "</td><td>" +
          (key === "known" ? "—" : pct(m.within10)) +
          "</td>" +
          [
            m[active ? "loaded" : "all"],
            m[active ? "active" : "dent"],
            m["outer" + suffix],
            m["edge" + suffix],
            m["chamfer" + suffix],
          ]
            .map(cell)
            .join("") +
          "</tr>"
        );
      })
      .join("");
  const r = cmp.blind;
  $("definition").textContent =
    "中心距离为平面欧氏误差，定位和分类只统计加载帧。中心误差 P90 为 " +
    fmt(r.p90, 2) +
    " mm，5 mm 内占 " +
    pct(r.within5) +
    "。重建统计 " +
    metrics[part][active ? "loaded" : "frames"].toLocaleString("en-US") +
    " 帧，位置等权。";
  $("coverage").textContent =
    "当前集合每帧平均覆盖顶面 " +
    fmt(r["top_points" + suffix], 0) +
    " 点、侧壁 " +
    fmt(r["side_points" + suffix], 0) +
    " 点。P90 为各组分位数按位置等权后的均值。";

  $("loaded").classList.toggle("active", active);
  $("all").classList.toggle("active", !active);
  const parts = [
    ["train", "训练"],
    ["val", "验证"],
    ["test", "测试"],
  ];
  $("counts").textContent = "56 组实验　/　23 个位置　/　128,450 个有效时刻";
  const spec = (k, v) => "<span>" + k + "<b>" + v + "</b></span>";
  const c = metrics.counts;
  $("specs").innerHTML =
    ["A", "B"]
      .map((k) =>
        spec(
          "海绵 " + k,
          metrics.size[k]
            .map((x) => (Math.round(x * 10) / 10).toString())
            .join(" × ") + " mm",
        ),
      )
      .join("") +
    spec("定位与分类", comparison.locator.params.toLocaleString("en-US")) +
    spec(
      "当前集成参数",
      (
        (c.tcn +
          c.top +
          (protocol === "known" ? 0 : comparison.locator.params)) *
        3
      ).toLocaleString("en-US"),
    );
  const suf = active ? "_loaded" : "";
  $("errors").innerHTML =
    header([
      "位置留出",
      "时刻数",
      "贴片表面",
      "凹陷区",
      "全顶面",
      "贴片外",
      "四侧内收",
    ]) +
    parts
      .map(([k, title]) => {
        const r = metrics[k],
          s = r.metrics.surface,
          b = r.metrics[chosen];
        return (
          "<tr><td>" +
          title +
          " · " +
          r.positions +
          " 点</td><td>" +
          r[active ? "loaded" : "frames"].toLocaleString("en-US") +
          "</td>" +
          [
            s[active ? "loaded" : "all"],
            s[active ? "active" : "dent"],
            b["height" + suf],
            b["outer" + suf],
            b["edge" + suf],
          ]
            .map(
              (v) =>
                '<td class="' +
                (v < 1 ? "good" : "warn") +
                '">' +
                fmt(v) +
                "</td>",
            )
            .join("") +
          "</tr>"
        );
      })
      .join("");
  $("explain").textContent =
    "位置等权 MAE · mm　|　触觉 + 已知压头、落点和静态几何。全顶面按可见面积加权，凹陷区为实测下陷超过 1 mm。遮挡与内部无真值。";
  $("fit").innerHTML =
    header([
      "海绵",
      "平衡模量 kPa",
      "松弛模量 0.6 s / 6 s · kPa",
      "等效泊松比",
      "表层系数",
    ]) +
    ["A", "B"]
      .map((k) => {
        const m = metrics.material[k];
        return (
          "<tr><td>" +
          k +
          "</td><td>" +
          fmt(m.E * 1000, 2) +
          "</td><td>" +
          m.moduli
            .slice(1)
            .map((v) => fmt(v * 1000, 2))
            .join(" / ") +
          "</td><td>" +
          m.nu +
          "</td><td>" +
          m.skin +
          "</td></tr>"
        );
      })
      .join("");
  const { old, fit } = metrics.test.metrics;
  $("notes").textContent =
    "测试加载帧，原材质 → 重拟合材质。独立 MPM 的外围高度 MAE " +
    fmt(old.outer_loaded) +
    " → " +
    fmt(fit.outer_loaded) +
    " mm，四侧内收 " +
    fmt(old.edge_loaded) +
    " → " +
    fmt(fit.edge_loaded) +
    " mm，反力 " +
    fmt(old.force) +
    " → " +
    fmt(fit.force) +
    " N。主表的外围、轮廓与 3D 距离均来自独立 MPM。尺寸为训练组空载包围框中位数。泊松比达到搜索下限，仅代表当前等效模型。";
}
$("loaded").onclick = () => stats(true);
$("all").onclick = () => stats(false);
stats(true);
$("split").onchange = () => stats(filterActive);
const scene = create($("stage"));
const types = {
  A1: "矩形 35 × 10",
  B3: "圆头 Ø30",
  D3: "双头 Ø15 · 间距 64.5",
};
for (const [n, r] of Object.entries(cases)) {
  const movie = media.clips.find((a) => a.name === n)?.files.length;
  $("session").add(
    new Option(
      "海绵 " +
        n[0] +
        "　" +
        types[n.split("_")[1]] +
        "　(" +
        r.xy.join(", ") +
        ")" +
        (movie ? "　实拍" : ""),
      n,
    ),
  );
}
const palette = Array.from(
  { length: 201 },
  (_, i) => "#" + shade(i / 10).getHexString(),
);
function context(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight;
  if (el.width !== w * 2 || el.height !== h * 2) {
    el.width = w * 2;
    el.height = h * 2;
  }
  const g = el.getContext("2d");
  g.setTransform(2, 0, 0, 2, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}
function heat(id, v) {
  const { g, w, h } = context(id);
  for (let i = 0; i < 2025; i++) {
    g.fillStyle = Number.isFinite(v[i])
      ? palette[Math.max(0, Math.min(200, Math.round(v[i] * 10)))]
      : "#d7dfde";
    g.fillRect(
      ((i % 45) * w) / 45,
      ((44 - Math.floor(i / 45)) * h) / 45,
      w / 45 + 0.6,
      h / 45 + 0.6,
    );
  }
  g.strokeStyle = "white";
  g.lineWidth = 1.4;
  if ($("boundary").checked)
    for (const p of id === "prediction"
      ? tips(poseNow.name, poseNow.xy)
      : tips(name, rec.xy)) {
      g.beginPath();
      for (let i = 0; i <= 96; i++) {
        const [x, y] = outline(p, i / 96);
        g.lineTo(((x + 45) * w) / 90, ((45 - y) * h) / 90);
      }
      g.stroke();
    }
  if (id === "prediction" && protocol !== "known") {
    const [tx, ty] = rec.xy,
      [px, py] = poseNow.xy;
    const X = (x) => ((x + 45) * w) / 90,
      Y = (y) => ((45 - y) * h) / 90;
    g.beginPath();
    g.moveTo(X(px), Y(py));
    g.lineTo(X(tx), Y(ty));
    g.strokeStyle = "#183d48";
    g.lineWidth = 1;
    g.stroke();
    g.beginPath();
    g.arc(X(px), Y(py), 4, 0, Math.PI * 2);
    g.fillStyle = "#154486";
    g.fill();
    g.strokeStyle = "white";
    g.stroke();
  }
  if (id === "observed" || protocol !== "known") {
    const [tx, ty] = rec.xy,
      x = ((tx + 45) * w) / 90,
      y = ((45 - ty) * h) / 90;
    g.beginPath();
    g.moveTo(x - 5, y);
    g.lineTo(x + 5, y);
    g.moveTo(x, y - 5);
    g.lineTo(x, y + 5);
    g.strokeStyle = "#ffffff";
    g.lineWidth = 4;
    g.stroke();
    g.strokeStyle = "#e56918";
    g.lineWidth = 2;
    g.stroke();
  }
}
function graph(id, lines, low, high, labels, xs, marker) {
  const { g, w, h } = context(id),
    N = lines[0].length;
  const x = (i) =>
    31 + (w - 48) * (xs ? (xs[i] - xs[0]) / (xs.at(-1) - xs[0]) : i / (N - 1));
  const y = (v) => 9 + ((h - 30) * (v - low)) / (high - low);
  g.lineWidth = 1;
  g.font = "10px system-ui";
  g.textAlign = "right";
  g.fillStyle = "#677e76";
  for (const value of [low, (low + high) / 2, high]) {
    g.fillText(String(value), 25, y(value) + 3);
    g.strokeStyle = "#d7e3df";
    g.beginPath();
    g.moveTo(30, y(value));
    g.lineTo(w - 10, y(value));
    g.stroke();
  }
  g.textAlign = "center";
  for (const [i, text] of labels) g.fillText(text, x(i), h - 5);
  lines.forEach((v, j) => {
    g.beginPath();
    g.strokeStyle = g.fillStyle = j ? "#c4612d" : "#007567";
    g.lineWidth = id === "trace" ? 1.45 : 2;
    const dots = j && id !== "trace";
    let start = true;
    for (let i = 0; i < N; i++) {
      if (v[i] === null || !Number.isFinite(v[i])) {
        start = true;
        continue;
      }
      if (dots) {
        g.moveTo(x(i) + 2.4, y(v[i]));
        g.arc(x(i), y(v[i]), 2.4, 0, Math.PI * 2);
      } else if (start || (id === "silhouette" && i % 7 === 0))
        g.moveTo(x(i), y(v[i]));
      else g.lineTo(x(i), y(v[i]));
      start = false;
    }
    if (dots) g.fill();
    else g.stroke();
  });
  if (marker !== undefined) {
    g.fillStyle = "#122f30";
    g.fillRect(x(marker) - 1, 3, 2, h - 22);
  }
}
let extra,
  prediction,
  rec,
  name,
  bin,
  volume,
  clip,
  view = "shade",
  running = false,
  pos = 0,
  prev = -1,
  frame = 0,
  token = 0,
  mpmJob = null;
const video = $("film");
async function unzip(path) {
  const response = await get(path);
  const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
  return new Int16Array(await new Response(stream).arrayBuffer());
}
const time = (t) =>
  Math.floor(t / 60) +
  ":" +
  Math.floor(t % 60)
    .toString()
    .padStart(2, "0");
function fetchFrame(key, i) {
  const [offset, len, scale] = prediction.index[key] ?? rec.index[key];
  const start = offset + i * len;
  const source = prediction.index[key] ? extra : key === "disp" ? volume : bin;
  const a = new Float32Array(len);
  for (let j = 0; j < len; j++) {
    const v = source[start + j];
    a[j] = v === -32768 ? NaN : v / scale;
  }
  return a;
}
function setCamera() {
  if (clip) {
    video.src = clip.files[+$("camera").value].file;
    video.load();
  }
}
function showSide(i, p, y) {
  const k = clip ? clip.ids.indexOf(rec.ids[i]) : -1;
  $("camera").hidden = $("clip").hidden = !clip;
  if (k >= 0) {
    $("section").hidden = true;
    video.hidden = false;
    $("sideTitle").textContent = "同步实拍";
    const t = (k + 0.3) / clip.files[+$("camera").value].fps;
    if (video.readyState >= 1 && Math.abs(video.currentTime - t) > 0.012)
      video.currentTime = t;
    $("msg").textContent = "该时刻有四路 RGB。录像以外显示穿过压头的截面。";
  } else {
    video.hidden = true;
    $("section").hidden = false;
    $("sideTitle").textContent = "中心横截面";
    const row = Math.round((rec.xy[1] + 44) / 2);
    const cut = (a) => a.slice(45 * row, 45 * row + 45);
    graph("section", [cut(p), cut(y)], -4, 26, [
      [0, "−44"],
      [11, "−22"],
      [22, "0"],
      [33, "22"],
      [44, "44"],
    ]);
    $("msg").textContent =
      "绿色为预测，橙点为实测，单位 mm。" +
      (clip ? "可跳转至实拍片段。" : "此记录仅有同步深度。");
  }
}
function nearest(t) {
  let l = 0,
    h = rec.t.length - 1;
  while (l < h) {
    const m = (l + h + 1) >> 1;
    if (rec.t[m] <= t) l = m;
    else h = m - 1;
  }
  return l;
}
let cache = {};
function redraw(force = false) {
  if (!rec) return;
  const i = nearest(pos),
    j = Math.min(i + 1, rec.t.length - 1);
  const dt = rec.t[j] - rec.t[i];
  const alpha = dt > 0 && dt < 0.4 ? (pos - rec.t[i]) / dt : 0;
  const m = alpha < 0.5 ? i : j;
  if (force || i !== frame) {
    frame = i;
    cache = {};
    for (const k of [
      "p",
      "outer",
      "edge",
      ...(view === "particles" && volume ? ["disp"] : []),
    ])
      cache[k] = [fetchFrame(k, i), fetchFrame(k, j)];
  }
  const blend = (k) => {
    const [a, b] = cache[k],
      v = new Float32Array(a.length);
    for (let q = 0; q < v.length; q++) v[q] = a[q] + (b[q] - a[q]) * alpha;
    return v;
  };
  const cloud = view === "particles" && volume;
  const type = comparison.tools[prediction.tool[m]];
  poseNow = { name: "pred_" + type, xy: prediction.xy[m] };
  const est = protocol !== "known";
  const dist = Math.hypot(rec.xy[0] - poseNow.xy[0], rec.xy[1] - poseNow.xy[1]);
  scene.render({
    pose: poseNow,
    patch: blend("p"),
    outer: blend("outer"),
    edge: blend("edge"),
    mpm: cloud ? blend("disp") : null,
    rec,
    view: cloud ? "particles" : view === "particles" ? "shade" : view,
    show: $("boundary").checked,
    tool: $("tip").checked,
    known: true,
  });
  $("scrub").value = pos;
  if (m === prev && !force) return;
  prev = m;
  $("case").textContent =
    "海绵 " +
    name[0] +
    " · " +
    (protocol === "blind" ? "预测压头 " : "给定压头 ") +
    type;
  $("coord").textContent =
    (est ? "预测中心 " : "给定中心 ") +
    poseNow.xy.map((q) => fmt(q, 1)).join(", ") +
    " mm";
  $("estimate").textContent =
    "名义 " +
    name.split("_")[1] +
    " (" +
    rec.xy.join(", ") +
    ") mm　" +
    (est
      ? rec.f[m] > 1
        ? "中心误差 " + fmt(dist, 2) + " mm"
        : "当前帧不计定位"
      : "位置由实验提供");
  const p = fetchFrame("p", m),
    y = fetchFrame("y", m),
    v = fetchFrame("edge", m),
    b = fetchFrame("wall", m);
  heat("prediction", p);
  heat("observed", y);
  $("adc").innerHTML = Array.from(
    fetchFrame("adc", m),
    (x, k) =>
      '<div title="R' +
      (Math.floor(k / 4) + 1) +
      "C" +
      ((k % 4) + 1) +
      '" style="grid-area:' +
      (4 - Math.floor(k / 4)) +
      "/" +
      (1 + (k % 4)) +
      ";background:rgba(0,134,116," +
      Math.max(0.07, Math.min(0.85, x / 1500)) +
      ");color:" +
      (x > 940 ? "white" : "#153933") +
      '">' +
      x +
      "</div>",
  ).join("");
  $("values").innerHTML = [
    ["载荷 · N", rec.f[m]],
    ["最大下陷 · mm", rec.max[m]],
    ["贴片 MAE · mm", rec.error[m]],
    ["外围 MAE · mm", rec.outer[m]],
    ["轮廓 MAE · mm", rec.edge[m]],
    ["3D 距离 · mm", prediction.geom[m]],
  ]
    .map(([k, x]) => "<span>" + k + "<b>" + fmt(x, 2) + "</b></span>")
    .join("");
  showSide(m, p, y);
  const max = Math.max(
    2,
    Math.ceil(
      Math.max(
        ...Array.from(b)
          .concat(Array.from(v))
          .filter(Number.isFinite)
          .map(Math.abs),
      ),
    ),
  );
  graph("silhouette", [v, b], max, -max, [
    [3, "左"],
    [10, "右"],
    [17, "下"],
    [24, "上"],
  ]);
  const labels = [0, 0.25, 0.5, 0.75, 1].map((v) => {
    let j = Math.round(v * (rec.t.length - 1));
    return [j, time(rec.t[j])];
  });
  graph("trace", [rec.f, rec.reaction], 36, -4, labels, rec.t, m);
  $("time").textContent = time(pos) + " / " + time(rec.t.at(-1));
  $("frame").textContent =
    "帧 " + rec.ids[m] + "　·　" + (m + 1) + " / " + rec.ids.length;
  $("source").textContent =
    view === "particles"
      ? cloud
        ? "独立 MPM 解"
        : "载入体网格…"
      : "采样约 6 Hz · 三维帧间插值";
  $("legend").hidden = view === "photo";
}
function pause() {
  running = false;
  $("play").textContent = "▶ 播放";
  cancelAnimationFrame(tick);
}
let tick, last;
function animate(ts) {
  if (!running) return;
  if (last) pos += Math.max(0, (ts - last) / 1000) * Number($("speed").value);
  last = ts;
  if (pos >= rec.t.at(-1)) {
    pos = rec.t.at(-1);
    pause();
  }
  redraw();
  if (running) tick = requestAnimationFrame(animate);
}
function jump(t) {
  if (!rec) return;
  pos = Math.min(rec.t.at(-1), Math.max(rec.t[0], t));
  redraw(true);
}
function toVideo() {
  if (clip) jump(rec.t[rec.ids.indexOf(clip.ids[0])]);
}
function error(e) {
  pause();
  $("status").textContent = String(e);
  console.error(e);
}
async function mode(k) {
  $(view).classList.remove("active");
  view = k;
  $(k).classList.add("active");
  if (!rec) return;
  redraw(true);
  if (k === "particles" && !volume) {
    const id = token;
    const data = await (mpmJob ??= unzip(name + ".mpm"));
    if (id === token) {
      volume = data;
      redraw(true);
    }
  }
}
async function load(keepTime = false) {
  pause();
  const id = ++token,
    n = $("session").value;
  const saved = keepTime && name === n ? pos : null;
  rec = null;
  mpmJob = null;
  volume = null;
  bin = null;
  $("play").disabled = true;
  $("case").textContent = "载入连续帧…";
  $("status").textContent = "";
  const [data, h, w, tex, modelData] = await Promise.all([
    unzip(n + ".seq"),
    get(n + "-height.f32").then((x) => x.arrayBuffer()),
    get(n + "-wall.f32").then((x) => x.arrayBuffer()),
    new TextureLoader().loadAsync(n + "-albedo.png"),
    unzip(n + "." + protocol + ".motion"),
  ]);
  if (id !== token) {
    tex.dispose();
    return;
  }
  name = n;
  prediction = comparison.replay[n][protocol];
  extra = modelData;
  rec = {
    ...cases[n],
    max: prediction.max,
    error: prediction.error,
    outer: prediction.outer,
    edge: prediction.edge,
    reaction: prediction.reaction,
  };
  if (prediction.index.disp) volume = extra;
  bin = data;
  scene.build(n, rec, scans[n], new Float32Array(h), new Float32Array(w), tex);
  $("case").textContent =
    "海绵 " + n[0] + " · " + types[n.split("_")[1]] + " mm";
  $("coord").textContent = "X " + rec.xy[0] + "　Y " + rec.xy[1] + " mm";
  $("range").textContent =
    "本组加载 MAE　贴片 " +
    fmt(comparison.cases[n][protocol].loaded) +
    "　3D " +
    fmt(comparison.cases[n][protocol].chamfer_loaded) +
    " mm";
  const slider = $("scrub");
  slider.min = rec.t[0];
  slider.max = rec.t.at(-1);
  clip = media.clips.find((c) => c.name === n && c.files.length);
  $("camera").innerHTML = clip
    ? clip.files
        .map(
          (a, i) => '<option value="' + i + '">视角 ' + (i + 1) + "</option>",
        )
        .join("")
    : "";
  setCamera();
  let m = rec.f.indexOf(Math.max(...rec.f));
  if (clip) {
    const available = clip.ids
      .map((x) => rec.ids.indexOf(x))
      .filter((i) => i >= 0);
    m = available.reduce((a, b) => (rec.f[a] > rec.f[b] ? a : b));
  }
  pos = saved ?? rec.t[m];
  prev = -1;
  $("play").disabled = false;
  await mode(view);
}
video.onloadedmetadata = () => {
  if (rec) redraw(true);
};
$("play").onclick = () => {
  if (running) return pause();
  if (pos >= rec.t.at(-1)) pos = rec.t[0];
  last = performance.now();
  running = true;
  $("play").textContent = "Ⅱ 暂停";
  tick = requestAnimationFrame(animate);
};
$("scrub").oninput = (e) => jump(+e.target.value);
$("trace").onclick = (e) => {
  if (rec)
    jump(
      rec.t[0] +
        ((e.offsetX - 31) / (e.target.clientWidth - 48)) *
          (rec.t.at(-1) - rec.t[0]),
    );
};
$("camera").onchange = setCamera;
$("clip").onclick = toVideo;
for (const k of ["home", "zoom", "top"]) $(k).onclick = () => scene.move(k);
for (const k of ["shade", "photo", "particles"])
  $(k).onclick = () => mode(k).catch(error);
$("tip").onchange = $("boundary").onchange = () => redraw(true);
$("session").onchange = () => load().catch(error);
window.addEventListener("resize", () => redraw(true));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
for (const button of document.querySelectorAll("[data-method]"))
  button.onclick = () => {
    if (button.dataset.method === protocol) return;
    protocol = button.dataset.method;
    for (const b of document.querySelectorAll("[data-method]"))
      b.classList.toggle("active", b === button);
    stats(filterActive);
    load(true).catch(error);
  };
$("session").value = "B_A1_r2-right";
await load().catch(error);
if (location.hash === "#test") $("test").scrollIntoView();
