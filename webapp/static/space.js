// "Meaning space": 1,500 test sentences inside MuRIL, layer by layer (three.js r160, bundled offline).
import * as THREE from "./vendor/three.module.min.js";

const $ = (id) => document.getElementById(id);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NICE = { POSITIVE: "Positive", NEGATIVE: "Negative", NEUTRAL: "Neutral" };
const SCRIPT_COLOURS = ["#3B6FB6", "#E69B2C", "#2E9D8F", "#B4508C", "#7A5CC4", "#C9573A",
                        "#5E9E3A", "#2F8FC9", "#A8842A", "#8C6D5A", "#D16D9E", "#4D5A73"];
const MAX_ADDED = 10;

let started = false, data = null;
let renderer, scene, camera, group, geom;
let layerT = 0, layerTarget = 0, lastDrawnT = -1, playTimer = null;
let colourBy = "label";
let rotY = 0.7, rotX = 0.28, dist = 4.1, drag = null, idleUntil = 0;
let scriptColour = {}, centroids = [];
const added = [];
const pending = [];
const sentimentLabels = {};

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const sentimentColour = (l) => new THREE.Color(css(l === "POSITIVE" ? "--pos" : l === "NEGATIVE" ? "--neg" : "--neu"));
const smooth = (x) => x * x * (3 - 2 * x);
const easeOut = (x) => 1 - Math.pow(1 - x, 3);

function lerpXYZ(xyzByLayer, t) {
  const i = Math.min(Math.floor(t), xyzByLayer.length - 1);
  const j = Math.min(i + 1, xyzByLayer.length - 1);
  const f = smooth(t - i);
  const a = xyzByLayer[i], b = xyzByLayer[j];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

function dotTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.62, "rgba(255,255,255,1)");
  grad.addColorStop(0.8, "rgba(255,255,255,0.35)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function fallback(msg) {
  $("space-fallback").textContent = msg;
  $("space-fallback").hidden = false;
}

async function start() {
  started = true;
  try {
    const res = await fetch("/api/space");
    if (!res.ok) throw new Error((await res.json()).detail || `HTTP ${res.status}`);
    data = await res.json();
  } catch (e) {
    fallback(`The meaning space is not available: ${e.message}`);
    return;
  }
  try {
    renderer = new THREE.WebGLRenderer({ canvas: $("space-canvas"), antialias: true, alpha: true });
  } catch (_) {
    fallback("This browser cannot show 3D graphics (WebGL is off). The other tabs still work.");
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(42, 1, 0.01, 50);
  group = new THREE.Group();
  scene.add(group);

  const n = data.points.length;
  geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const mat = new THREE.PointsMaterial({
    size: 0.05, vertexColors: true, map: dotTexture(), transparent: true,
    alphaTest: 0.25, depthWrite: false, sizeAttenuation: true, opacity: 0.92,
  });
  group.add(new THREE.Points(geom, mat));

  // script palette + per-layer sentiment centres
  [...new Set(data.points.map((p) => p.script))]
    .sort((a, b) => data.points.filter((p) => p.script === b).length - data.points.filter((p) => p.script === a).length)
    .forEach((s, i) => { scriptColour[s] = SCRIPT_COLOURS[i % SCRIPT_COLOURS.length]; });
  centroids = data.layers.map((_, li) => {
    const acc = {};
    for (const p of data.points) {
      const c = (acc[p.label] ||= [0, 0, 0, 0]);
      c[0] += p.xyz[li][0]; c[1] += p.xyz[li][1]; c[2] += p.xyz[li][2]; c[3] += 1;
    }
    return Object.fromEntries(Object.entries(acc).map(([k, c]) => [k, [c[0] / c[3], c[1] / c[3], c[2] / c[3]]]));
  });
  for (const l of Object.keys(NICE)) {
    const el = document.createElement("span");
    el.className = "cluster-label";
    el.dataset.l = l;
    el.textContent = NICE[l];
    $("space-labels").append(el);
    sentimentLabels[l] = el;
  }

  bindControls();
  applyTheme();
  // ?layer=12 opens at that layer (bookmarkable)
  const wanted = data.layers.indexOf(Number(new URLSearchParams(location.search).get("layer")));
  if (wanted >= 0) { setLayer(wanted); layerT = wanted; }
  updateReadout();
  resize();
  while (pending.length) addSentence(pending.shift());
  requestAnimationFrame(loop);
}

function applyTheme() {
  if (!geom) return;
  const col = geom.attributes.color.array;
  data.points.forEach((p, i) => {
    const c = colourBy === "label" ? sentimentColour(p.label) : new THREE.Color(scriptColour[p.script]);
    col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
  });
  geom.attributes.color.needsUpdate = true;
  for (const a of added) {
    a.mesh.material.color = sentimentColour(a.sentiment);
    a.halo.material.color = new THREE.Color(css("--accent"));
  }
  renderLegend();
}

function renderLegend() {
  const items = colourBy === "label"
    ? Object.keys(NICE).map((l) => [NICE[l], css(l === "POSITIVE" ? "--pos" : l === "NEGATIVE" ? "--neg" : "--neu"),
        data.points.filter((p) => p.label === l).length])
    : Object.keys(scriptColour).map((s) => [s, scriptColour[s], data.points.filter((p) => p.script === s).length]);
  $("space-legend").replaceChildren(...items.map(([name, colour, count]) => {
    const li = document.createElement("li");
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = colour;
    li.append(dot, `${name} `);
    const b = document.createElement("b");
    b.textContent = count;
    li.append(b);
    return li;
  }));
}

function updateReadout() {
  const li = Math.round(layerT);
  const s = data.stats[li];
  $("layer-num").textContent = data.layers[li];
  $("sep-script").textContent = s.by_script.toFixed(2);
  $("sep-label").textContent = s.by_sentiment.toFixed(2);
  const w = (v) => `${Math.min(100, (Math.log1p(v) / Math.log1p(15)) * 100).toFixed(0)}%`;
  $("bar-script").style.width = w(s.by_script);
  $("bar-label").style.width = w(s.by_sentiment);
}

function setLayer(idx) {
  layerTarget = Math.max(0, Math.min(data.layers.length - 1, idx));
  $("layer-slider").value = String(layerTarget);
  if (reduceMotion) layerT = layerTarget;
}

function stopPlay() {
  clearInterval(playTimer);
  playTimer = null;
  $("layer-play").textContent = "Play layers";
}

function bindControls() {
  $("layer-slider").addEventListener("input", (e) => { stopPlay(); setLayer(Number(e.target.value)); });
  $("layer-play").addEventListener("click", () => {
    if (playTimer) { stopPlay(); return; }
    $("layer-play").textContent = "Pause";
    setLayer(0);
    layerT = 0;
    let step = 0;
    playTimer = setInterval(() => {
      step += 1;
      if (step >= data.layers.length) { stopPlay(); return; }
      setLayer(step);
    }, 1400);
  });
  document.querySelectorAll(".colour-by .mode").forEach((b) => b.addEventListener("click", () => {
    colourBy = b.dataset.colour;
    document.querySelectorAll(".colour-by .mode").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    applyTheme();
  }));

  const canvas = $("space-canvas");
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    rotY += (e.clientX - drag.x) * 0.006;
    rotX = Math.max(-1.2, Math.min(1.2, rotX + (e.clientY - drag.y) * 0.006));
    drag = { x: e.clientX, y: e.clientY };
    idleUntil = performance.now() + 4000;
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    dist = Math.max(1.8, Math.min(7, dist * (1 + e.deltaY * 0.001)));
    idleUntil = performance.now() + 4000;
  }, { passive: false });

  $("space-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("space-input").value.trim();
    if (!text || !window.murilAnalyse) return;
    const btn = e.target.querySelector("button");
    btn.disabled = true;
    try { await window.murilAnalyse(text); $("space-input").value = ""; }
    catch (err) { fallback(err.message); setTimeout(() => { $("space-fallback").hidden = true; }, 4000); }
    finally { btn.disabled = false; }
  });
  window.addEventListener("resize", resize);
}

function addSentence(r) {
  if (!r.space) return;
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.055, 24, 16),
    new THREE.MeshBasicMaterial({ color: sentimentColour(r.sentiment) }));
  const halo = new THREE.Mesh(new THREE.RingGeometry(0.08, 0.1, 40),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(css("--accent")), transparent: true, opacity: 0.0, side: THREE.DoubleSide }));
  group.add(mesh, halo);
  const el = document.createElement("span");
  el.className = "added-label";
  el.dataset.l = r.sentiment;
  el.textContent = `${r.text.length > 34 ? r.text.slice(0, 33) + "…" : r.text}  ${NICE[r.sentiment]}`;
  $("space-labels").append(el);
  added.push({ mesh, halo, el, sentiment: r.sentiment, xyz: r.space, born: performance.now() });
  // keep the scene readable: drop the oldest dots
  while (added.length > MAX_ADDED) {
    const old = added.shift();
    group.remove(old.mesh, old.halo);
    old.el.remove();
  }
  added.forEach((a, i) => { a.isNewest = i === added.length - 1; });
}

function resize() {
  if (!renderer) return;
  const stage = $("space-stage");
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // centre the cloud in the free area: right of the info card, above the input bar
  const card = document.querySelector(".space-card");
  const form = $("space-form");
  const cardRight = card && w > 760 ? card.offsetLeft + card.offsetWidth : 0;
  const formSpace = form ? h - form.offsetTop : 0;
  camera.setViewOffset(w, h, -cardRight / 2, formSpace / 2, w, h);
  camera.updateProjectionMatrix();
}

const tmp = new THREE.Vector3();
const invWorld = new THREE.Matrix4();
function placeLabel(el, x, y, z, w, h) {
  tmp.set(x, y, z).applyMatrix4(group.matrixWorld).project(camera);
  if (tmp.z > 1) { el.style.opacity = "0"; return; }
  el.style.transform = `translate(${((tmp.x + 1) / 2) * w}px, ${((1 - tmp.y) / 2) * h}px)`;
}

function loop(now) {
  requestAnimationFrame(loop);
  if ($("tab-space").hidden) return;  // no GPU work while the tab is not shown

  if (Math.abs(layerTarget - layerT) > 0.001) {
    layerT += (layerTarget - layerT) * 0.06;
    if (Math.abs(layerTarget - layerT) < 0.002) layerT = layerTarget;
  }
  if (layerT !== lastDrawnT) {
    const pos = geom.attributes.position.array;
    data.points.forEach((p, i) => {
      const v = lerpXYZ(p.xyz, layerT);
      pos[i * 3] = v[0]; pos[i * 3 + 1] = v[1]; pos[i * 3 + 2] = v[2];
    });
    geom.attributes.position.needsUpdate = true;
    lastDrawnT = layerT;
    updateReadout();
  }

  if (!drag && !reduceMotion && now > idleUntil) rotY += 0.0016;
  group.rotation.set(rotX, rotY, 0);
  camera.position.set(0, 0, dist);
  camera.lookAt(0, 0, 0);
  group.updateMatrixWorld();

  const w = renderer.domElement.clientWidth, h = renderer.domElement.clientHeight;

  // sentiment labels fade in as the clusters form
  const sep = data.stats[Math.round(layerT)].by_sentiment;
  const ci = Math.round(layerT);
  for (const [l, el] of Object.entries(sentimentLabels)) {
    const c = centroids[ci][l];
    const show = colourBy === "label" ? Math.max(0, Math.min(1, (sep - 1) / 3)) : 0;
    el.style.opacity = String(show);
    placeLabel(el, c[0] * 1.25, c[1] * 1.25 + 0.12, c[2] * 1.25, w, h);
  }

  // sentences the user added: fly in, then follow the layer morph
  const camLocal = camera.position.clone().applyMatrix4(invWorld.copy(group.matrixWorld).invert());
  for (const a of added) {
    const target = lerpXYZ(a.xyz, layerT);
    const t = reduceMotion ? 1 : Math.min(1, (now - a.born) / 1500);
    const e = easeOut(t);
    const start = [target[0] * 0.2, 1.9, target[2] * 0.2];
    const x = start[0] + (target[0] - start[0]) * e;
    const y = start[1] + (target[1] - start[1]) * e;
    const z = start[2] + (target[2] - start[2]) * e;
    a.mesh.position.set(x, y, z);
    a.halo.position.set(x, y, z);
    a.halo.lookAt(camLocal);
    const pulse = t < 1 ? 0 : (Math.sin((now - a.born) / 260) + 1) / 2;
    a.halo.material.opacity = a.isNewest ? 0.25 + 0.5 * pulse : 0;
    a.halo.scale.setScalar(a.isNewest ? 1 + 0.4 * pulse : 1);
    a.el.style.opacity = a.isNewest ? "1" : "0.55";
    placeLabel(a.el, x, y + 0.1, z, w, h);
  }

  renderer.render(scene, camera);
}

// three.js is large, so the tab may already be open before this module has loaded
if (!$("tab-space").hidden) start();

window.addEventListener("muril:tab", (e) => {
  if (e.detail !== "space") return;
  if (!started) start(); else requestAnimationFrame(resize);
});
window.addEventListener("muril:theme", () => applyTheme());
window.addEventListener("muril:result", (e) => {
  if (!e.detail || !e.detail.space) return;
  if (!renderer) { pending.push(e.detail); pending.splice(0, pending.length - MAX_ADDED); return; }
  addSentence(e.detail);
});
