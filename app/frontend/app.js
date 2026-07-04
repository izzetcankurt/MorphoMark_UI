import * as THREE from "three";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const API = "";
let scene, camera, renderer, labelRenderer, controls, pmrem;
let meshObject = null;
let landmarkGroup = null;
let sphereMeshes = [];
let labelObjects = [];
let currentLandmarks = [];
let modelCenter = new THREE.Vector3();
let modelRadius = 1;
let baseSphereRadius = 1;
let labelsVisible = false;     // default OFF — labels only on hover/active (avoids overlap)
let activeIndex = -1;
let hoveredIndex = -1;
let homeCam = { pos: new THREE.Vector3(), target: new THREE.Vector3() };
let camAnim = null;
let hintFaded = false;

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

const els = {
  screens: {
    upload: document.getElementById("screen-upload"),
    loading: document.getElementById("screen-loading"),
    viewer: document.getElementById("screen-viewer"),
    classify: document.getElementById("screen-classify"),
  },
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  browseBtn: document.getElementById("browse-btn"),
  uploadError: document.getElementById("upload-error"),
  canvasWrap: document.getElementById("canvas-wrap"),
  viewerHint: document.getElementById("viewer-hint"),
  lmList: document.getElementById("lm-list"),
  sizeSlider: document.getElementById("size-slider"),
  toggleLabels: document.getElementById("toggle-labels"),
  resetView: document.getElementById("reset-view"),
  newScan: document.getElementById("new-scan"),
  downloadTxt: document.getElementById("download-txt"),
  downloadJson: document.getElementById("download-json"),
  // classification
  goClassify: document.getElementById("go-classify"),
  backViewer: document.getElementById("back-viewer"),
  classifyNewScan: document.getElementById("classify-new-scan"),
  clsLmCount: document.getElementById("cls-lm-count"),
  clsInput: document.getElementById("cls-input"),
  clsResult: document.getElementById("cls-result"),
  clsError: document.getElementById("cls-error"),
  runClassify: document.getElementById("run-classify"),
  clsRerun: document.getElementById("cls-rerun"),
  clsDownload: document.getElementById("cls-download"),
  segOpts: [...document.querySelectorAll(".seg-opt")],
  verdictRoman: document.getElementById("verdict-roman"),
  verdictLabel: document.getElementById("verdict-label"),
  verdictDesc: document.getElementById("verdict-desc"),
  verdictConfNum: document.getElementById("verdict-conf-num"),
  verdictNote: document.getElementById("verdict-note"),
  distList: document.getElementById("dist-list"),
};

function showScreen(name) {
  for (const k in els.screens) els.screens[k].classList.toggle("active", k === name);
  if (name === "viewer") onResize();
  heroActive = name === "upload";   // pause the ambient hero when off the upload screen
}

// ---------------------------------------------------------------------------
// Upload flow
// ---------------------------------------------------------------------------
function setUploadError(msg) { els.uploadError.textContent = msg || ""; }

els.browseBtn.addEventListener("click", (e) => { e.stopPropagation(); els.fileInput.click(); });
els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); }
});
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files.length) handleFile(e.target.files[0]);
});

const dz = els.dropzone;
["dragenter", "dragover"].forEach((ev) =>
  dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((ev) =>
  dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); })
);
dz.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) handleFile(f);
});

async function handleFile(file) {
  setUploadError("");
  if (!file.name.toLowerCase().endsWith(".ply")) {
    setUploadError("Lütfen bir .ply dosyası seçin.");
    return;
  }
  showScreen("loading");

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch(`${API}/api/predict`, { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
    await showResult(data);
  } catch (err) {
    console.error(err);
    setUploadError(err.message || "Beklenmeyen bir hata oluştu.");
    showScreen("upload");
  }
}

// ---------------------------------------------------------------------------
// three.js setup
// ---------------------------------------------------------------------------
function initThree() {
  if (renderer) return;
  const wrap = els.canvasWrap;

  scene = new THREE.Scene();

  camera = new THREE.PerspectiveCamera(42, wrap.clientWidth / wrap.clientHeight, 0.1, 100000);
  camera.position.set(0, 0, 5);

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  wrap.appendChild(renderer.domElement);

  labelRenderer = new CSS2DRenderer();
  labelRenderer.setSize(wrap.clientWidth, wrap.clientHeight);
  labelRenderer.domElement.style.position = "absolute";
  labelRenderer.domElement.style.top = "0";
  labelRenderer.domElement.style.left = "0";
  labelRenderer.domElement.style.pointerEvents = "none";
  wrap.appendChild(labelRenderer.domElement);

  // procedural studio environment for soft PBR reflections
  pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.rotateSpeed = 0.85;
  controls.addEventListener("start", fadeHint);

  // soft directional key + cool rim to carve form against the dark bg
  const key = new THREE.DirectionalLight(0xfff4e6, 1.5);
  key.position.set(0.6, 1, 0.8);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x8fb4ff, 1.1);
  rim.position.set(-0.8, 0.3, -1);
  scene.add(rim);
  scene.add(new THREE.HemisphereLight(0xbcd0ff, 0x14110c, 0.35));

  renderer.domElement.addEventListener("pointermove", onPointerMove);
  renderer.domElement.addEventListener("pointerleave", () => { setHovered(-1); });
  renderer.domElement.addEventListener("click", onCanvasClick);
  window.addEventListener("resize", onResize);
  animate();
}

function fadeHint() {
  if (hintFaded || !els.viewerHint) return;
  hintFaded = true;
  els.viewerHint.style.opacity = "0";
}

function onResize() {
  if (!renderer) return;
  const wrap = els.canvasWrap;
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (w === 0 || h === 0) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
}

function animate() {
  requestAnimationFrame(animate);
  if (camAnim) stepCamAnim();
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}

function stepCamAnim() {
  camAnim.t += 1 / 60 / camAnim.dur;
  const e = Math.min(camAnim.t, 1);
  const k = 1 - Math.pow(1 - e, 3);
  camera.position.lerpVectors(camAnim.fromPos, camAnim.toPos, k);
  controls.target.lerpVectors(camAnim.fromTgt, camAnim.toTgt, k);
  if (e >= 1) camAnim = null;
}

function flyTo(toPos, toTgt, dur = 0.7) {
  camAnim = {
    fromPos: camera.position.clone(), toPos: toPos.clone(),
    fromTgt: controls.target.clone(), toTgt: toTgt.clone(),
    t: 0, dur,
  };
}

// ---------------------------------------------------------------------------
// Hover / pick
// ---------------------------------------------------------------------------
function pickIndex(ev) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(sphereMeshes, false);
  return hits.length ? hits[0].object.userData.index : -1;
}

function onPointerMove(ev) {
  const i = pickIndex(ev);
  setHovered(i);
  renderer.domElement.style.cursor = i >= 0 ? "pointer" : "grab";
}

function onCanvasClick(ev) {
  const i = pickIndex(ev);
  if (i >= 0) focusLandmark(i);
}

function setHovered(i) {
  if (i === hoveredIndex) return;
  hoveredIndex = i;
  updateSpheres();
  updateLabels();
}

// ---------------------------------------------------------------------------
// Result rendering
// ---------------------------------------------------------------------------
async function showResult(data) {
  initThree();
  currentLandmarks = data.landmarks;
  resetClassifyState();
  clearScene();

  const geometry = await loadPLY(`${API}${data.mesh_url}`);
  geometry.computeBoundingBox();
  if (!geometry.attributes.normal) geometry.computeVertexNormals();

  const sphere = new THREE.Sphere();
  geometry.boundingBox.getBoundingSphere(sphere);
  modelCenter.copy(sphere.center);
  modelRadius = sphere.radius || 1;
  baseSphereRadius = modelRadius * 0.011;

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xc7ccd4, roughness: 0.62, metalness: 0.0,
    clearcoat: 0.5, clearcoatRoughness: 0.45,
    side: THREE.DoubleSide,
  });
  meshObject = new THREE.Mesh(geometry, material);
  scene.add(meshObject);

  buildLandmarks();
  buildList();
  frameModel();
  hintFaded = false;
  if (els.viewerHint) els.viewerHint.style.opacity = "0.8";

  showScreen("viewer");
}

function loadPLY(url) {
  return new Promise((resolve, reject) => {
    new PLYLoader().load(url, (geo) => resolve(geo), undefined, () => reject(new Error("Mesh yüklenemedi.")));
  });
}

function clearScene() {
  if (meshObject) { scene.remove(meshObject); meshObject.geometry.dispose(); meshObject.material.dispose(); meshObject = null; }
  if (landmarkGroup) { scene.remove(landmarkGroup); landmarkGroup = null; }
  sphereMeshes = [];
  labelObjects = [];
  activeIndex = -1;
  hoveredIndex = -1;
}

function hueColor(i, n) {
  const c = new THREE.Color();
  c.setHSL((i / n) * 0.82, 0.62, 0.58);
  return c;
}

function buildLandmarks() {
  landmarkGroup = new THREE.Group();
  const geo = new THREE.SphereGeometry(1, 24, 24);
  const n = currentLandmarks.length;

  currentLandmarks.forEach((lm, i) => {
    const color = hueColor(i, n);
    const mat = new THREE.MeshStandardMaterial({
      color, emissive: color, emissiveIntensity: 0.9, roughness: 0.4, metalness: 0.0,
    });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(lm.x, lm.y, lm.z);
    m.scale.setScalar(baseSphereRadius);
    m.userData.index = i;
    m.renderOrder = 2;
    landmarkGroup.add(m);
    sphereMeshes.push(m);

    const div = document.createElement("div");
    div.className = "lm-label";
    div.textContent = lm.name;
    const label = new CSS2DObject(div);
    label.position.set(lm.x, lm.y + baseSphereRadius * 1.9, lm.z);
    landmarkGroup.add(label);
    labelObjects.push(label);
  });

  scene.add(landmarkGroup);
  updateSpheres();
  updateLabels();
}

function buildList() {
  els.lmList.innerHTML = "";
  const n = currentLandmarks.length;
  currentLandmarks.forEach((lm, i) => {
    const li = document.createElement("li");
    li.className = "lm-item";
    li.dataset.index = i;
    li.style.animationDelay = `${i * 22}ms`;
    const color = hueColor(i, n);
    li.innerHTML = `
      <span class="lm-dot" style="background:#${color.getHexString()};color:#${color.getHexString()}"></span>
      <span class="lm-meta">
        <span class="lm-name"><span class="lm-idx">${i}</span>&nbsp;&nbsp;${lm.name}</span>
        <span class="lm-coords">${lm.x.toFixed(1)} &nbsp;${lm.y.toFixed(1)} &nbsp;${lm.z.toFixed(1)}</span>
      </span>`;
    li.addEventListener("click", () => focusLandmark(i));
    li.addEventListener("mouseenter", () => setHovered(i));
    li.addEventListener("mouseleave", () => setHovered(-1));
    els.lmList.appendChild(li);
  });
}

// ---------------------------------------------------------------------------
// Camera framing & focus
// ---------------------------------------------------------------------------
function cameraDistanceFor(radius) {
  const fov = THREE.MathUtils.degToRad(camera.fov);
  return (radius / Math.sin(fov / 2)) * 0.92;
}

function frameModel() {
  const dist = cameraDistanceFor(modelRadius);
  const dir = new THREE.Vector3(0, 0.12, 1).normalize();
  const pos = modelCenter.clone().add(dir.multiplyScalar(dist));
  camera.near = Math.max(dist / 1000, 0.01);
  camera.far = dist * 1000;
  camera.updateProjectionMatrix();
  homeCam.pos.copy(pos);
  homeCam.target.copy(modelCenter);
  camera.position.copy(pos);
  controls.target.copy(modelCenter);
  controls.update();
}

function focusLandmark(i) {
  setActive(i);
  fadeHint();
  const lm = currentLandmarks[i];
  const target = new THREE.Vector3(lm.x, lm.y, lm.z);
  const dist = cameraDistanceFor(modelRadius * 0.34);
  const dir = target.clone().sub(modelCenter).normalize();
  if (dir.lengthSq() < 1e-6) dir.set(0, 0, 1);
  const pos = target.clone().add(dir.multiplyScalar(dist));
  flyTo(pos, target, 0.75);
}

function setActive(i) {
  activeIndex = i;
  updateSpheres();
  updateLabels();
  [...els.lmList.children].forEach((li, idx) => li.classList.toggle("active", idx === i));
  const activeLi = els.lmList.children[i];
  if (activeLi) activeLi.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

// ---------------------------------------------------------------------------
// Visual updates
// ---------------------------------------------------------------------------
function updateSpheres() {
  const mult = parseFloat(els.sizeSlider.value);
  sphereMeshes.forEach((m, i) => {
    const base = baseSphereRadius * mult;
    let s = base;
    if (i === activeIndex) s = base * 1.95;
    else if (i === hoveredIndex) s = base * 1.5;
    m.scale.setScalar(s);
    m.material.emissiveIntensity = (i === activeIndex || i === hoveredIndex) ? 1.6 : 0.85;
    const label = labelObjects[i];
    const lm = currentLandmarks[i];
    if (label && lm) label.position.set(lm.x, lm.y + base * 1.95, lm.z);
  });
}

function updateLabels() {
  labelObjects.forEach((lab, i) => {
    const el = lab.element;
    const show = labelsVisible || i === activeIndex || i === hoveredIndex;
    el.classList.toggle("show", show);
    el.classList.toggle("active", i === activeIndex);
  });
}

els.sizeSlider.addEventListener("input", updateSpheres);
els.toggleLabels.addEventListener("click", () => {
  labelsVisible = !labelsVisible;
  els.toggleLabels.setAttribute("aria-pressed", String(labelsVisible));
  updateLabels();
});
els.resetView.addEventListener("click", () => { setActive(-1); flyTo(homeCam.pos, homeCam.target, 0.7); });
els.newScan.addEventListener("click", () => {
  setUploadError("");
  els.fileInput.value = "";
  showScreen("upload");
});

// ---------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------
function download(filename, text, type = "text/plain") {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

els.downloadTxt.addEventListener("click", () => {
  const lines = currentLandmarks.map((lm) => `${lm.x} ${lm.y} ${lm.z}`).join("\n");
  download("landmarks.txt", lines + "\n");
});
els.downloadJson.addEventListener("click", () => {
  download("landmarks.json", JSON.stringify(currentLandmarks, null, 2), "application/json");
});

// ---------------------------------------------------------------------------
// Skeletal-class classification (Fold 2 Logistic Regression)
// ---------------------------------------------------------------------------
const CLASS_ORDER = ["Class1", "Class2", "Class3"];
const CLASS_META = {
  Class1: {
    roman: "I", label: "Sınıf I", desc: "Dengeli iskeletsel ilişki",
    color: "#4fb89a", soft: "rgba(79,184,154,0.14)", line: "rgba(79,184,154,0.42)", glow: "rgba(79,184,154,0.14)",
    note: "Maksilla ve mandibula uyumlu sagittal konumda. Tipik olarak dengeli (ortognatik) bir yüz profiliyle ilişkilendirilir.",
  },
  Class2: {
    roman: "II", label: "Sınıf II", desc: "Retrognatik eğilim",
    color: "#e9b04e", soft: "rgba(233,176,78,0.14)", line: "rgba(233,176,78,0.42)", glow: "rgba(233,176,78,0.13)",
    note: "Mandibulanın geride ya da maksillanın önde konumlanma eğilimi (Sınıf II ilişki); sıklıkla artmış overjet ile birlikte değerlendirilir.",
  },
  Class3: {
    roman: "III", label: "Sınıf III", desc: "Prognatik eğilim",
    color: "#5b91d6", soft: "rgba(91,145,214,0.16)", line: "rgba(91,145,214,0.45)", glow: "rgba(91,145,214,0.14)",
    note: "Mandibulanın önde konumlanma eğilimi (Sınıf III ilişki); öne çıkan alt çene veya negatif overjet ile ilişkilendirilebilir.",
  },
};

const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let selectedGender = null;
let lastClassification = null;

function setClsError(msg) { els.clsError.textContent = msg || ""; }

function resetClassifyState() {
  selectedGender = null;
  lastClassification = null;
  els.segOpts.forEach((b) => b.setAttribute("aria-checked", "false"));
  els.runClassify.disabled = true;
  els.clsResult.hidden = true;
  els.clsInput.style.display = "";
  setClsError("");
}

function setGender(g) {
  selectedGender = g;
  els.segOpts.forEach((b) => b.setAttribute("aria-checked", String(b.dataset.gender === g)));
  els.runClassify.disabled = !g;
}
els.segOpts.forEach((b) => b.addEventListener("click", () => setGender(b.dataset.gender)));

function openClassify() {
  if (currentLandmarks.length !== 23) {
    setUploadError("Sınıflandırma için 23 landmark gerekir.");
    return;
  }
  els.clsLmCount.textContent = currentLandmarks.length;
  showScreen("classify");
}
els.goClassify.addEventListener("click", openClassify);
els.backViewer.addEventListener("click", () => { showScreen("viewer"); onResize(); });
els.classifyNewScan.addEventListener("click", () => {
  setUploadError(""); els.fileInput.value = ""; showScreen("upload");
});
els.clsRerun.addEventListener("click", () => {
  els.clsResult.hidden = true;
  els.clsInput.style.display = "";
  setClsError("");
});

// eased count-up for a percentage element
function countUp(el, to, dur = 900, delay = 0, integer = false) {
  const startAt = performance.now() + delay;
  function frame(now) {
    if (now < startAt) { requestAnimationFrame(frame); return; }
    const t = Math.min((now - startAt) / dur, 1);
    const k = 1 - Math.pow(1 - t, 3);
    const val = to * k;
    el.textContent = (integer ? Math.round(val) : val.toFixed(1)) + "%";
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function renderClassification(data) {
  const meta = CLASS_META[data.predicted_class] || CLASS_META.Class1;
  const conf = data.probabilities[data.predicted_class] ?? 0;
  const genderLabel = selectedGender === "M" ? "Erkek" : "Kadın";

  const v = document.querySelector(".verdict");
  v.style.setProperty("--verdict-color", meta.color);
  v.style.setProperty("--verdict-soft", meta.soft);
  v.style.setProperty("--verdict-line", meta.line);
  v.style.setProperty("--verdict-glow", meta.glow);
  els.verdictRoman.textContent = meta.roman;
  els.verdictLabel.textContent = meta.label;
  els.verdictDesc.textContent = meta.desc;
  els.verdictNote.textContent =
    `${meta.note} · Cinsiyet: ${genderLabel}. Bu çıktı klinik tanının yerine geçmez.`;

  els.distList.innerHTML = "";
  CLASS_ORDER.forEach((cls, i) => {
    const m = CLASS_META[cls];
    const p = data.probabilities[cls] ?? 0;
    const win = cls === data.predicted_class;
    const li = document.createElement("li");
    li.className = "dist-row" + (win ? " win" : "");
    li.style.setProperty("--row-color", m.color);
    li.innerHTML = `
      <span class="dist-name"><span class="dist-swatch"></span>${m.label}${win ? '<span class="dist-chip">tahmin</span>' : ""}</span>
      <span class="dist-track"><span class="dist-fill"></span></span>
      <span class="dist-pct">0%</span>`;
    els.distList.appendChild(li);

    const fill = li.querySelector(".dist-fill");
    const pctEl = li.querySelector(".dist-pct");
    const targetPct = p * 100;
    if (prefersReduced) {
      fill.style.width = targetPct + "%";
      pctEl.textContent = targetPct.toFixed(1) + "%";
    } else {
      requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = targetPct + "%"; }));
      countUp(pctEl, targetPct, 900, i * 80);
    }
  });

  if (prefersReduced) {
    els.verdictConfNum.textContent = Math.round(conf * 100) + "%";
  } else {
    countUp(els.verdictConfNum, conf * 100, 900, 0, true);
  }

  els.clsInput.style.display = "none";
  els.clsResult.hidden = false;
  els.clsResult.classList.remove("cls-reveal");
  void els.clsResult.offsetWidth;  // restart the reveal animation
  els.clsResult.classList.add("cls-reveal");
}

async function runClassify() {
  if (!selectedGender || currentLandmarks.length !== 23) return;
  setClsError("");
  els.runClassify.classList.add("loading");
  els.runClassify.disabled = true;
  try {
    const res = await fetch(`${API}/api/classify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        landmarks: currentLandmarks.map((lm) => ({ name: lm.name, x: lm.x, y: lm.y, z: lm.z })),
        gender: selectedGender,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
    lastClassification = data;
    renderClassification(data);
  } catch (err) {
    console.error(err);
    setClsError(err.message || "Sınıflandırma başarısız oldu.");
  } finally {
    els.runClassify.classList.remove("loading");
    els.runClassify.disabled = !selectedGender;
  }
}
els.runClassify.addEventListener("click", runClassify);

els.clsDownload.addEventListener("click", () => {
  if (!lastClassification) return;
  const report = {
    model: { fold: lastClassification.fold, classifier: lastClassification.classifier },
    gender: selectedGender,
    gender_label: selectedGender === "M" ? "Erkek" : "Kadın",
    predicted_class: lastClassification.predicted_class,
    probabilities: lastClassification.probabilities,
    landmarks: currentLandmarks,
  };
  download("skeletal_class.json", JSON.stringify(report, null, 2), "application/json");
});

// ---------------------------------------------------------------------------
// HERO — ambient floating face constellation on the upload screen.
// No user controls; it drifts gently and the white landmark points pulse.
// ---------------------------------------------------------------------------
let heroRenderer, heroScene, heroCamera, heroGroup, heroRAF = null, heroActive = false;
let heroHalos = [], heroCores = [], heroLineMat = null;
let heroBaseY = 0, heroBob = 0, heroClock = 0;

// constellation edges (indices follow pipeline order: 0 Tr … 22 Li)
const HERO_EDGES = [
  // Crown → glabella → nasion (kısa merkez çizgisi)
  [0, 1], [1, 12],

  // Kaş kavsi: glabella'dan dış göz köşelerine
  [1, 5], [1, 8],

  // Göz çizgileri: dış → iç köşe (her göz)
  [5, 6], [7, 8],

  // Göz arası köprü (iç köşeler arası)
  [6, 7],

  // Burun: köprü → uç, uç → kanatlar, kanat tabanı yayı
  [12, 16], [16, 9], [16, 10], [9, 18], [18, 10],

  // Nasolabial kıvrımlar: burun kanadı → ağız köşesi
  [9, 11], [10, 13],

  // Üst ve alt dudak yayları
  [11, 20], [20, 13],
  [11, 22], [22, 13],

  // Dudak orta çizgisi
  [20, 21], [21, 22],

  // Çene
  [22, 2], [2, 4],

  // Alt çene yayı
  [14, 4], [4, 15],

  // Yüz yanları: dış göz köşesinden çene köşesine
  [5, 14], [8, 15],
];

function makeGlowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.25, "rgba(255,255,255,0.5)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

async function initHero() {
  const wrap = document.getElementById("hero-canvas");
  if (!wrap || wrap.clientWidth === 0 || wrap.clientHeight === 0) return; // hidden (mobile)

  heroScene = new THREE.Scene();
  heroCamera = new THREE.PerspectiveCamera(38, wrap.clientWidth / wrap.clientHeight, 0.1, 100000);

  heroRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  heroRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  heroRenderer.setSize(wrap.clientWidth, wrap.clientHeight);
  heroRenderer.outputColorSpace = THREE.SRGBColorSpace;
  heroRenderer.toneMapping = THREE.ACESFilmicToneMapping;
  heroRenderer.toneMappingExposure = 1.1;
  wrap.appendChild(heroRenderer.domElement);

  // procedural studio environment so the metallic face has something to reflect
  const heroPmrem = new THREE.PMREMGenerator(heroRenderer);
  heroScene.environment = heroPmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const rim = new THREE.DirectionalLight(0xa6c6ff, 1.4); rim.position.set(-1, 0.4, -0.7); heroScene.add(rim);
  const key = new THREE.DirectionalLight(0xfff2dc, 0.6); key.position.set(0.9, 0.7, 1); heroScene.add(key);
  heroScene.add(new THREE.HemisphereLight(0x46587c, 0x05060a, 0.4));

  heroGroup = new THREE.Group();
  heroScene.add(heroGroup);

  let geo, lms;
  try {
    [geo, lms] = await Promise.all([
      new Promise((res, rej) => new PLYLoader().load("assets/face.ply", res, undefined, () => rej(new Error("ply")))),
      fetch("assets/face_landmarks.json").then((r) => r.json()),
    ]);
  } catch { return; }
  if (!geo.attributes.normal) geo.computeVertexNormals();

  geo.computeBoundingBox();
  const sph = new THREE.Sphere();
  geo.boundingBox.getBoundingSphere(sph);
  const center = sph.center.clone();
  const r = sph.radius || 1;

  // faded dark-grey metallic — present but subtle; the constellation is the hero
  const faceMat = new THREE.MeshStandardMaterial({
    color: 0xb9bfc7, roughness: 0.4, metalness: 0.82,
    envMapIntensity: 0.85,
    transparent: true, opacity: 0.28, side: THREE.FrontSide,
  });
  const faceMesh = new THREE.Mesh(geo, faceMat);
  faceMesh.renderOrder = 0;
  heroGroup.add(faceMesh);

  // white glowing landmark points: bright core + additive halo
  const glow = makeGlowTexture();
  const coreGeo = new THREE.SphereGeometry(r * 0.011, 16, 16);
  const pos = {};
  lms.forEach((lm, i) => {
    const p = new THREE.Vector3(lm.x, lm.y, lm.z);
    pos[lm.index] = p;
    const core = new THREE.Mesh(coreGeo, new THREE.MeshBasicMaterial({
      color: 0xffffff, depthTest: false, depthWrite: false,
    }));
    core.position.copy(p);
    core.renderOrder = 12;            // always drawn on top of the mesh
    core.userData.phase = i * 0.55;
    heroGroup.add(core); heroCores.push(core);

    const halo = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glow, color: 0xeaf2ff, transparent: true,
      blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false,
    }));
    halo.position.copy(p);
    halo.renderOrder = 11;
    halo.userData.base = r * 0.048;
    halo.userData.phase = i * 0.55;
    halo.scale.setScalar(halo.userData.base);
    heroGroup.add(halo); heroHalos.push(halo);
  });

  // constellation lines
  const lp = [];
  HERO_EDGES.forEach(([a, b]) => {
    const pa = pos[a], pb = pos[b];
    if (pa && pb) lp.push(pa.x, pa.y, pa.z, pb.x, pb.y, pb.z);
  });
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(lp, 3));
  heroLineMat = new THREE.LineBasicMaterial({
    color: 0xdfeaff, transparent: true, opacity: 0.55,
    blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false,
  });
  const heroLines = new THREE.LineSegments(lineGeo, heroLineMat);
  heroLines.renderOrder = 10;        // lines drawn over the mesh, never hidden behind it
  heroGroup.add(heroLines);

  // recenter so the face pivots around its own center
  heroGroup.position.sub(center);
  heroBaseY = heroGroup.position.y;
  heroBob = r * 0.022;

  const dist = (r / Math.sin(THREE.MathUtils.degToRad(heroCamera.fov) / 2)) * 1.04;
  heroCamera.position.set(0, r * 0.04, dist);
  heroCamera.lookAt(0, 0, 0);
  heroCamera.near = dist / 100;
  heroCamera.far = dist * 10;
  heroCamera.updateProjectionMatrix();

  window.addEventListener("resize", onHeroResize);
  heroActive = true;
  heroLoop();
}

function onHeroResize() {
  if (!heroRenderer) return;
  const wrap = document.getElementById("hero-canvas");
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (!w || !h) return;
  heroCamera.aspect = w / h;
  heroCamera.updateProjectionMatrix();
  heroRenderer.setSize(w, h);
}

function heroLoop() {
  heroRAF = requestAnimationFrame(heroLoop);
  if (!heroActive || !heroRenderer) return;
  heroClock += 0.016;
  const t = heroClock;

  // very gentle, slow drift — no manual control
  heroGroup.rotation.y = Math.sin(t * 0.085) * 0.17;
  heroGroup.rotation.x = Math.sin(t * 0.065) * 0.04;
  heroGroup.position.y = heroBaseY + Math.sin(t * 0.22) * heroBob;

  // soft, slow pulse (organic, per-point phase) — subtle, not flashy
  for (let i = 0; i < heroHalos.length; i++) {
    const k = 0.5 + 0.5 * Math.sin(t * 0.65 + heroHalos[i].userData.phase);
    heroHalos[i].scale.setScalar(heroHalos[i].userData.base * (0.82 + 0.26 * k));
    heroHalos[i].material.opacity = 0.18 + 0.3 * k;
    heroCores[i].material.color.setScalar(0.74 + 0.16 * k);
  }
  if (heroLineMat) heroLineMat.opacity = 0.32 + 0.1 * (0.5 + 0.5 * Math.sin(t * 0.5));

  heroRenderer.render(heroScene, heroCamera);
}

initHero();

