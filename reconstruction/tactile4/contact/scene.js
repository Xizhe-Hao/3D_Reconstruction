import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const tau = Math.PI * 2,
  clamp = (a, b = 0, c = 1) => Math.min(c, Math.max(b, a));
const palette = ["9cdfd1", "328da3", "344f86", "f39851", "fff4b6"].map(
  (x) => new T.Color("#" + x),
);
export function shade(z, c = new T.Color()) {
  const t = clamp(z / 5, 0, 3.9999),
    i = Math.floor(t);
  return c.copy(palette[i]).lerp(palette[i + 1], t - i);
}
export function sample(a, n, i, j) {
  i = clamp(i, 0, n - 1.00001);
  j = clamp(j, 0, n - 1.00001);
  const p = Math.floor(i),
    q = Math.floor(j),
    k = p + n * q,
    u = i - p,
    v = j - q;
  return (
    (a[k] * (1 - u) + a[k + 1] * u) * (1 - v) +
    (a[k + n] * (1 - u) + a[k + n + 1] * u) * v
  );
}
export function tips(n, [x, y]) {
  const id = n.split("_")[1];
  if (id === "A1") return [{ x, y, w: 35, h: 10 }];
  if (id === "A2") return [{ x, y, w: 18.7, h: 18.7 }];
  if (id.startsWith("D"))
    return [-1, 1].map((s) => ({
      x: x + s * { D1: 10.75, D2: 21.5, D3: 32.25 }[id],
      y,
      r: 7.5,
    }));
  return [
    {
      x,
      y,
      r:
        {
          B1: 7.5,
          B2: 10.55,
          B3: 15,
          B4: 22.5,
          C1: 10.55,
          A3: 28.4 / Math.sqrt(3),
        }[id] ?? 15,
    },
  ];
}
export function outline(p, i) {
  if (p.r)
    return [p.x + p.r * Math.cos(tau * i), p.y + p.r * Math.sin(tau * i)];
  const j = Math.floor(4 * i) % 4,
    u = (4 * i) % 1,
    x = [-1, 1, 1, -1, -1],
    y = [-1, -1, 1, 1, -1];
  return [
    p.x + ((x[j] * (1 - u) + u * x[j + 1]) * p.w) / 2,
    p.y + ((y[j] * (1 - u) + u * y[j + 1]) * p.h) / 2,
  ];
}
export function createNodeCloud(axes) {
  // The grid is in mm. Use a physical radius so zoom and camera angle
  // remain consistent, independent of display pixel density.
  const countNodes = axes.reduce((count, axis) => count * axis.length, 1);
  const points = new T.InstancedMesh(
    new T.SphereGeometry(3.4, 12, 8),
    new T.MeshStandardMaterial({ roughness: 0.65, metalness: 0.03 }),
    countNodes,
  );
  points.instanceMatrix.setUsage(T.DynamicDrawUsage);
  points.frustumCulled = false;
  points.visible = false;
  return points;
}

export function create(el) {
  const r = new T.WebGLRenderer({ antialias: true, alpha: true });
  el.append(r.domElement);
  const s = new T.Scene(),
    cam = new T.PerspectiveCamera(33, 1, 0.3, 1500);
  cam.up.set(0, 0, 1);
  const controls = new OrbitControls(cam, r.domElement);
  controls.minDistance = 40;
  controls.maxDistance = 820;
  controls.maxPolarAngle = Math.PI * 0.58;
  const draw = () => r.render(s, cam);
  controls.addEventListener("change", draw);
  const sun = new T.DirectionalLight(0xfff9eb, 1.85);
  sun.position.set(-110, -150, 230);
  s.add(sun, new T.HemisphereLight(0xffffff, 0xd3e4f1, 1.65));
  const grid = new T.GridHelper(380, 19, "#66818a", "#5c777d");
  grid.rotation.x = Math.PI / 2;
  grid.material.opacity = 0.21;
  grid.material.transparent = true;
  s.add(grid);
  let xy = [0, 0],
    H = 57,
    layer = new T.Group(),
    mode = "home";
  s.add(layer);
  function move(k) {
    mode = k;
    const full = k === "home",
      top = k === "top",
      scale = Math.max(1, 0.93 / cam.aspect);
    controls.target.set(
      full ? 0 : xy[0],
      full ? 0 : xy[1],
      full ? -H * 0.6 : -5,
    );
    cam.position
      .copy(controls.target)
      .addScaledVector(
        new T.Vector3(
          ...(full
            ? [180, -294, 309]
            : top
              ? [0, -0.001, 191]
              : [38, -112, 127]),
        ),
        scale,
      );
    controls.update();
    draw();
  }
  function size() {
    r.setPixelRatio(Math.min(2, window.devicePixelRatio));
    r.setSize(el.clientWidth, el.clientHeight);
    cam.aspect = el.clientWidth / el.clientHeight;
    cam.updateProjectionMatrix();
    move(mode);
  }
  new ResizeObserver(size).observe(el);
  size();
  let mesh, points, tools, base, tex, foam;
  const nodeMatrix = new T.Matrix4();
  const na = 512,
    nr = 134,
    nz = 20,
    count = (nr + nz + 1) * na;
  function build(n, rec, scan, topo, wall, texture) {
    xy = rec.xy;
    H = rec.H;
    grid.position.z = -H - 0.7;
    layer.traverse((a) => {
      if (a.isInstancedMesh) a.dispose();
      a.geometry?.dispose();
      a.material?.dispose();
    });
    layer.clear();
    tex?.dispose();
    tex = texture;
    tex.colorSpace = T.SRGBColorSpace;
    tex.flipY = false;
    const geo = new T.BufferGeometry(),
      uv = [],
      indices = [];
    base = [];
    foam = new T.Color("rgb(" + scan.foam.map(Math.round).join(",") + ")");
    for (let j = 0; j <= nr + nz; j++)
      for (let i = 0; i < na; i++) {
        const a = (tau * i) / na,
          k = Math.round((i * 720) / na) % 720,
          b = Math.max(j - nr, 0);
        // Clip thin leads outside the unloaded support box. Do not change measured targets.
        const extent = rec.axes.slice(0, 2).map((axis, d) => {
          const v = d ? Math.sin(a) : Math.cos(a);
          return (
            (Math.abs(v > 0 ? axis.at(-1) : axis[0]) + 4) /
            Math.max(Math.abs(v), 1e-6)
          );
        });
        const radius = Math.min(scan.rad[k], ...extent);
        const rad = b
          ? radius + wall[(b * 720 + k) * 4] - scan.rad[k]
          : (radius * j) / nr;
        const x = rad * Math.cos(a),
          y = rad * Math.sin(a);
        const h = sample(topo, 257, x + 128, y + 128),
          z = h * (1 - b / nz) - (H * b) / nz;
        base.push([x, y, z, b]);
        uv.push((x + 128) / 256, (y + 128) / 256);
        if (j) {
          const l = j * na + i,
            m = j * na + ((i + 1) % na);
          indices.push(l - na, l, m, m, m - na, l - na);
        }
      }
    geo.setIndex(indices);
    geo.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
    for (const k of ["position", "color"])
      geo.setAttribute(
        k,
        new T.BufferAttribute(new Float32Array(count * 3), 3),
      );
    mesh = new T.Mesh(
      geo,
      new T.MeshStandardMaterial({
        vertexColors: true,
        side: T.DoubleSide,
        roughness: 0.92,
      }),
    );
    layer.add(mesh);
    setTools(n, xy);
    points = createNodeCloud(rec.axes);
    layer.add(points);
    move(mode);
  }
  let currentType;
  function setTools(n, xy) {
    currentType = n;
    tools = tips(n, xy).map((p) => {
      const shape = p.r
        ? new T.CylinderGeometry(p.r, p.r, 40, 64).rotateX(Math.PI / 2)
        : new T.BoxGeometry(p.w, p.h, 40);
      const rod = new T.Mesh(
        shape,
        new T.MeshPhongMaterial({
          transparent: true,
          color: 0xf5da89,
          opacity: 0.28,
          depthWrite: false,
        }),
      );
      const line = new T.LineLoop(
        new T.BufferGeometry(),
        new T.LineBasicMaterial({
          color: 0xfffae7,
          transparent: true,
          opacity: 0.99,
          depthTest: false,
        }),
      );
      line.renderOrder = 4;
      layer.add(rod, line);
      return { p, rod, line };
    });
  }
  function setPose(pose) {
    xy = pose.xy;
    if (currentType !== pose.name) {
      for (const { rod, line } of tools)
        for (const obj of [rod, line]) {
          layer.remove(obj);
          obj.geometry.dispose();
          obj.material.dispose();
        }
      setTools(pose.name, xy);
    } else {
      tips(pose.name, xy).forEach((p, i) => {
        tools[i].p = p;
      });
    }
  }
  function render({
    patch,
    outer,
    edge,
    mpm,
    rec,
    view,
    show,
    tool,
    known,
    pose,
  }) {
    if (pose) setPose(pose);
    const { axes } = rec,
      cloud = view === "particles",
      photo = view === "photo";
    points.visible = cloud;
    mesh.visible = !cloud;
    const c = new T.Color();
    const at = (x, y) => sample(patch, 45, (x + 44) / 2, (y + 44) / 2);
    for (const { p, rod, line } of tools) {
      rod.visible = known && tool && !cloud && at(p.x, p.y) > 0.5;
      line.visible = show && !cloud;
      rod.position.set(p.x, p.y, 20 - at(p.x, p.y));
      line.geometry.setFromPoints(
        Array.from({ length: 128 }, (_, i) => {
          const [x, y] = outline(p, i / 128);
          return new T.Vector3(x, y, 0.26 - at(x, y));
        }),
      );
    }
    if (cloud) {
      let k = 0,
        index = 0;
      for (const z of axes[2])
        for (const y of axes[1])
          for (const x of axes[0]) {
            const [dx, dy, dz] = [mpm[k++], mpm[k++], mpm[k++]];
            points.setMatrixAt(
              index,
              nodeMatrix.makeTranslation(x + dx, y + dy, z + dz),
            );
            points.setColorAt(index++, shade(-dz, c));
          }
      points.instanceMatrix.needsUpdate = true;
      points.instanceColor.needsUpdate = true;
      draw();
      return;
    }
    const { position, color } = mesh.geometry.attributes;
    const shift = (side, v) => {
      const k = clamp((v + 36) / 12, 0, 5.999),
        i = Math.floor(k) + 7 * side;
      return edge[i] * (1 - (k % 1)) + edge[i + 1] * (k % 1);
    };
    for (let i = 0; i < base.length; i++) {
      const [x, y, z, b] = base[i],
        m = Math.max(Math.abs(x), Math.abs(y));
      const frac = clamp((m - 44) / 7),
        f = 1 - b / nz;
      const dz =
        (1 - frac) * at(x, y) +
        frac * sample(outer, 51, (x + 100) / 4, (y + 100) / 4);
      const dx =
        shift(x < 0 ? 0 : 1, y) * Math.sign(x) * clamp((Math.abs(x) - 44) / 28);
      const dy =
        shift(y < 0 ? 2 : 3, x) * Math.sign(y) * clamp((Math.abs(y) - 44) / 34);
      position.setXYZ(i, x - dx * f, y - dy * f, z - dz * f);
      if (photo) c.setRGB(1, 1, 1);
      else if (b) c.copy(foam).multiplyScalar(0.84);
      else shade(dz, c).lerp(foam, clamp((m - 44) / 2));
      color.setXYZ(i, c.r, c.g, c.b);
    }
    mesh.material.map = photo ? tex : null;
    mesh.material.needsUpdate = true;
    position.needsUpdate = color.needsUpdate = true;
    mesh.geometry.computeVertexNormals();
    mesh.geometry.computeBoundingSphere();
    draw();
  }
  return { build, render, move };
}
