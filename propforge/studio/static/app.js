/**
 * app.js — PropForge Studio Main Application Controller (Vendored Three.js + HRBS Binary Decoder + Desktop Bridge).
 *
 * Runs 100% offline on `127.0.0.1` inside either:
 *   - Standalone Windows Desktop (`pywebview` EdgeChromium WebView2 + `window.pywebview.api` bridge), or
 *   - Local headless server (`propforge serve` on `http://127.0.0.1:8050`).
 */

import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { SHADER_LABELS, createShaderSuite, verifyAll5ShadersOnGPU } from "./shaders.js";
import {
  renderFoilStackSVG,
  renderOpenWaterAndEnvelopeSVGs,
  renderParetoScatterSVG,
  renderSplineEditorSVG,
} from "./plots.js";

// ============================================================================
// 1. Zero-Copy `HRBS` v1 Binary 3D Mesh Bundle Decoder
// ============================================================================
function decodeHRBSBundle(arrayBuffer) {
  if (arrayBuffer.byteLength < 12) {
    throw new Error("HRBS payload truncated (< 12 bytes)");
  }
  const dv = new DataView(arrayBuffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "HRBS") {
    throw new Error(`Invalid HRBS magic: ${magic}`);
  }
  const version = dv.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported HRBS version: ${version}`);
  }
  const headerLen = dv.getUint32(8, true);
  const headerBytes = new Uint8Array(arrayBuffer, 12, headerLen);
  const headerObj = JSON.parse(new TextDecoder("utf-8").decode(headerBytes));

  const dataStart = 12 + headerLen;
  const buffers = {};
  const dir = headerObj.buffers || {};
  for (const [name, info] of Object.entries(dir)) {
    const byteOffset = dataStart + info.relByteOffset;
    const count = info.length;
    if (info.dtype === "uint32") {
      buffers[name] = { data: new Uint32Array(arrayBuffer, byteOffset, count), shape: info.shape };
    } else {
      buffers[name] = { data: new Float32Array(arrayBuffer, byteOffset, count), shape: info.shape };
    }
  }
  return { meta: headerObj.meta || {}, buffers };
}

// ============================================================================
// 2. Application State & Three.js WebGL2 Viewport Setup
// ============================================================================
const paramsUrl = new URLSearchParams(window.location.search);
const IS_SMOKE_TEST = paramsUrl.get("smoke") === "1";

const appState = {
  data: null,
  hrbsMeta: null,
  sensMatrix: null, // Float32Array (N_verts * N_dvs)
  numDvs: 0,
  numVerts: 0,
  activeLaw: "pitch_over_D",
  activeCpIdx: 0,
  activeDvIdx: 0,
  activeShader: "metallic",
  wireframe: false,
  clipEnabled: false,
  clipMode: "x",
  patchVisible: [1, 1, 1, 1, 1, 1, 1, 1, 1],
  selectedParetoEvalId: null,
  optPollTimer: null,
  isOrtho: false,
};

const canvas = document.getElementById("cad-canvas");
const glContext = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
const renderer = new THREE.WebGLRenderer({
  canvas,
  context: glContext || undefined,
  antialias: true,
  preserveDrawingBuffer: true,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x090e17, 1.0);

const scene = new THREE.Scene();
// Marine CAD orientation: +X aft, +Y starboard, +Z vertically up
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const perspCam = new THREE.PerspectiveCamera(38, 1.5, 0.01, 500.0);
perspCam.up.set(0, 0, 1);
perspCam.position.set(5.2, 5.6, 3.6);

const orthoCam = new THREE.OrthographicCamera(-4, 4, 3, -3, -200, 200);
orthoCam.up.set(0, 0, 1);
orthoCam.position.copy(perspCam.position);

let activeCamera = perspCam;
let controls = new OrbitControls(activeCamera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Technical Reference Polar Grid & Shaft Axis Triad
const refGroup = new THREE.Group();
const axesHelper = new THREE.AxesHelper(1.2);
refGroup.add(axesHelper);
const gridHelper = new THREE.PolarGridHelper(3.5, 12, 6, 64, 0x1e293b, 0x152033);
gridHelper.rotation.z = Math.PI * 0.5;
gridHelper.rotation.y = Math.PI * 0.5; // align disk in YZ plane normal to +X shaft
refGroup.add(gridHelper);
scene.add(refGroup);

const shaderSuite = createShaderSuite();
let rotorMesh = null;
let wireMesh = null;
let currentRadiusScale = 3.1;

function resizeViewport() {
  const pane = document.getElementById("viewport-pane");
  const w = Math.max(pane.clientWidth, 64);
  const h = Math.max(pane.clientHeight, 64);
  renderer.setSize(w, h, false);
  const aspect = w / h;
  perspCam.aspect = aspect;
  perspCam.updateProjectionMatrix();

  const frustum = currentRadiusScale * 1.45;
  orthoCam.left = -frustum * aspect;
  orthoCam.right = frustum * aspect;
  orthoCam.top = frustum;
  orthoCam.bottom = -frustum;
  orthoCam.updateProjectionMatrix();
}

window.addEventListener("resize", resizeViewport);

function animateLoop() {
  requestAnimationFrame(animateLoop);
  controls.update();
  renderer.render(scene, activeCamera);
}

// ============================================================================
// 3. Toast & Fetch Utilities
// ============================================================================
let toastTimer = null;
function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.display = "block";
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    t.style.display = "none";
  }, 3200);
}

async function apiJSON(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${txt}`);
  }
  return await resp.json();
}

// ============================================================================
// 4. Mesh Upload & Active Sensitivity Channel Switching
// ============================================================================
function updateActiveSensitivityAttribute(dvIndex) {
  if (!rotorMesh || !appState.sensMatrix || appState.numDvs <= 0) return;
  const idx = Math.max(0, Math.min(appState.numDvs - 1, dvIndex));
  appState.activeDvIdx = idx;

  const nV = appState.numVerts;
  const nP = appState.numDvs;
  const col = new Float32Array(nV);
  let maxAbs = 1e-6;
  for (let i = 0; i < nV; i++) {
    const v = appState.sensMatrix[i * nP + idx];
    col[i] = v;
    const av = Math.abs(v);
    if (av > maxAbs) maxAbs = av;
  }
  rotorMesh.geometry.setAttribute("aSensitivity", new THREE.BufferAttribute(col, 1));
  rotorMesh.geometry.attributes.aSensitivity.needsUpdate = true;
  shaderSuite.materials.sensitivity.uniforms.uSensScale.value = maxAbs * 0.82;

  const dvs = (appState.data && appState.data.design_variables) || [];
  const dvObj = dvs[idx];
  if (dvObj) {
    document.getElementById("hud-sens-var").textContent = `dS/dp: ${dvObj.key}`;
  }
  refreshColorbarOverlay();
}

async function fetchAndUploadHRBSMesh(fitCamera = false) {
  const resp = await fetch("/api/propforge/mesh.hrbs");
  const ab = await resp.arrayBuffer();
  const { meta, buffers } = decodeHRBSBundle(ab);
  appState.hrbsMeta = meta;

  const geom = new THREE.BufferGeometry();
  const pos = buffers.positions.data;
  const nrm = buffers.normals.data;
  const idx = buffers.indices.data;
  const pid = buffers.patch_id.data;
  const nVerts = pos.length / 3;

  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
  geom.setAttribute("aPatchId", new THREE.BufferAttribute(pid, 1));
  geom.setIndex(new THREE.BufferAttribute(idx, 1));

  const meanH = buffers.mean_H ? buffers.mean_H.data : new Float32Array(nVerts);
  const gaussK = buffers.gaussian_K ? buffers.gaussian_K.data : new Float32Array(nVerts);
  const sensAct = buffers.sensitivity_active ? buffers.sensitivity_active.data : new Float32Array(nVerts);

  geom.setAttribute("aMeanH", new THREE.BufferAttribute(meanH, 1));
  geom.setAttribute("aGaussK", new THREE.BufferAttribute(gaussK, 1));
  geom.setAttribute("aSensitivity", new THREE.BufferAttribute(sensAct, 1));
  geom.computeBoundingSphere();

  appState.numVerts = nVerts;
  if (buffers.sensitivity_matrix && buffers.sensitivity_matrix.shape.length === 2) {
    appState.sensMatrix = buffers.sensitivity_matrix.data;
    appState.numDvs = buffers.sensitivity_matrix.shape[1];
  } else {
    appState.sensMatrix = null;
    appState.numDvs = 0;
  }

  // Auto-scale curvature uniforms to 92nd percentile
  let maxH = 0.5, maxK = 0.5;
  for (let i = 0; i < nVerts; i += 4) {
    maxH = Math.max(maxH, Math.abs(meanH[i]));
    maxK = Math.max(maxK, Math.abs(gaussK[i]));
  }
  appState.maxCurvH = maxH * 0.65;
  appState.maxCurvK = maxK * 0.55;
  const useK = document.getElementById("curv-mode").value === "K";
  shaderSuite.materials.curvature.uniforms.uCurvScale.value = useK ? appState.maxCurvK : appState.maxCurvH;

  // Material CFRP check
  const matName = (appState.data && appState.data.spec.operating_point.material.name) || "Cu3_NAB";
  shaderSuite.materials.metallic.uniforms.uIsCFRP.value = matName.toLowerCase().includes("cfrp") ? 1.0 : 0.0;

  if (rotorMesh) {
    rotorMesh.geometry.dispose();
    scene.remove(rotorMesh);
  }
  if (wireMesh) {
    wireMesh.geometry.dispose();
    scene.remove(wireMesh);
  }

  rotorMesh = new THREE.Mesh(geom, shaderSuite.materials[appState.activeShader]);
  scene.add(rotorMesh);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    wireframe: true,
    transparent: true,
    opacity: 0.28,
    depthTest: true,
  });
  wireMesh = new THREE.Mesh(geom, wireMat);
  wireMesh.visible = appState.wireframe;
  scene.add(wireMesh);

  updateActiveSensitivityAttribute(appState.activeDvIdx);

  const R = meta.R_m || 3.1;
  currentRadiusScale = R * (meta.ducted ? 1.25 : 1.08);
  gridHelper.scale.setScalar(R / 3.5);
  axesHelper.scale.setScalar(R * 0.45);
  updateClipUniformFromSlider();

  if (fitCamera) {
    snapCamera("iso");
  }
  resizeViewport();
  renderCFDLegend();
  refreshColorbarOverlay();
}

// ============================================================================
// 5. UI Binding: DAG Tree, KPIs, Inspector, Overlays & 2D Engineering Plots
// ============================================================================
function renderDAGTree(dagTree, totalMs) {
  document.getElementById("dag-total-badge").textContent = `${totalMs.toFixed(1)} ms`;
  const list = document.getElementById("dag-tree-list");
  list.innerHTML = "";
  dagTree.forEach((node, idx) => {
    const clsKey = node.status === "Rule Violation" ? "Violation" : node.status;
    const card = document.createElement("div");
    card.className = `dag-node status-${clsKey}`;
    const summaryPairs = Object.entries(node.summary || {})
      .slice(0, 2)
      .map(([k, v]) => `${k}:${v}`)
      .join(" · ");
    card.innerHTML = `
      <div class="dag-row-top">
        <span class="dag-title">${idx + 1}. ${node.label}</span>
        <span class="dag-badge badge-${clsKey}">${node.status}</span>
      </div>
      <div class="dag-row-meta">
        <span>${summaryPairs || node.content_hash}</span>
        <span>${node.elapsed_ms.toFixed(2)} ms</span>
      </div>
    `;
    list.appendChild(card);
  });
}

function renderKPIsAndHeader(state) {
  const k = state.kpis;
  const sp = state.spec;

  document.getElementById("vp-title").textContent = sp.name;
  document.getElementById("vp-subtitle").textContent =
    `Z = ${sp.Z} • D = ${sp.D_m.toFixed(2)} m • ${sp.operating_point.material.name} • ${sp.foil_family.family.toUpperCase()} • 100% Offline WebGL2`;
  document.getElementById("hud-tris").textContent = `${k.n_triangles.toLocaleString()} tris`;
  document.getElementById("hud-shader").textContent = SHADER_LABELS[appState.activeShader];

  document.getElementById("preset-select").value = PRESET_IDS.has(sp.preset_id) ? sp.preset_id : "high_skew_5blade_merchant";
  document.getElementById("btn-mrf").classList.toggle("active", Boolean(sp.include_mrf_domain));

  const banner = document.getElementById("manifold-banner");
  if (k.watertight_2manifold && k.open_boundary_edges === 0) {
    banner.className = "manifold-banner pass";
    document.getElementById("manifold-icon").textContent = "✓";
    document.getElementById("manifold-text").textContent =
      `2-Manifold Watertight (χ=${k.euler_characteristic} • ${k.open_boundary_edges} Open Edges)`;
  } else {
    banner.className = "manifold-banner fail";
    document.getElementById("manifold-icon").textContent = "✕";
    document.getElementById("manifold-text").textContent =
      `Topology Alert (${k.open_boundary_edges} Open Edges)`;
  }

  document.getElementById("kpi-kt").textContent = k.K_T.toFixed(4);
  document.getElementById("kpi-10kq").textContent = k.ten_K_Q.toFixed(4);
  document.getElementById("kpi-eta").textContent = k.eta_0.toFixed(4);
  document.getElementById("kpi-thrust").textContent = `${k.thrust_kN.toFixed(1)}`;
  document.getElementById("kpi-torque").textContent = `${k.torque_kNm.toFixed(1)}`;

  const cavEl = document.getElementById("kpi-cav");
  cavEl.textContent = `${k.cavitation_margin_pct.toFixed(1)}%`;
  cavEl.className = `kpi-val ${k.cavitation_margin_pct < 0 ? "warn" : ""}`;

  const dnvEl = document.getElementById("kpi-dnv");
  dnvEl.textContent = `${k.dnv_abs_root_margin_pct >= 0 ? "+" : ""}${k.dnv_abs_root_margin_pct.toFixed(1)}%`;
  dnvEl.className = `kpi-val ${k.dnv_abs_passed ? "" : "warn"}`;

  document.getElementById("kpi-mass").textContent = `${k.blade_mass_kg.toFixed(1)} kg`;
  document.getElementById("kpi-ixx").textContent = `${k.polar_inertia_Ixx_kgm2.toFixed(1)} kg·m²`;

  // Operating point fields
  document.getElementById("inp-vs").value = sp.operating_point.V_s_ms;
  document.getElementById("inp-rpm").value = sp.operating_point.shaft_rpm;
  document.getElementById("inp-thrust").value = (sp.operating_point.thrust_req_N / 1000.0).toFixed(2);
  document.getElementById("inp-material").value = sp.operating_point.material.name.includes("CFRP") ? "CFRP" : "Cu3_NAB";
}

function renderControlPointInspector(state) {
  const lawName = appState.activeLaw;
  document.getElementById("active-law-tag").textContent = lawName;
  const law = state.radial_laws_plot.laws[lawName];
  if (!law) return;

  document.getElementById("law-fairness-readout").textContent = `C2 Fairness: ${law.fairness.toFixed(4)}`;

  const wrap = document.getElementById("cp-table-wrap");
  const rowsHtml = law.cp_values
    .map((val, idx) => {
      const locked = law.cp_locked[idx];
      const activeCls = idx === appState.activeCpIdx ? "cp-row-active" : "";
      return `
        <tr class="${activeCls}" data-cp-row="${idx}">
          <td>CP${idx} (ξ=${law.cp_xi[idx].toFixed(2)})</td>
          <td><input type="number" step="0.01" class="cp-input" data-cp-val="${idx}" value="${val.toFixed(4)}" ${locked ? "disabled" : ""} /></td>
          <td>[${law.cp_min[idx].toFixed(2)}, ${law.cp_max[idx].toFixed(2)}]</td>
          <td><button class="lock-btn ${locked ? "locked" : ""}" data-cp-lock="${idx}">${locked ? "Locked" : "Free"}</button></td>
        </tr>
      `;
    })
    .join("");

  wrap.innerHTML = `
    <table class="cp-table">
      <thead><tr><th>Point</th><th>Value</th><th>Bounds</th><th>Opt</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  wrap.querySelectorAll("tr[data-cp-row]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const idx = Number(tr.getAttribute("data-cp-row"));
      focusLawControlPoint(lawName, idx);
    });
  });

  wrap.querySelectorAll("input[data-cp-val]").forEach((inp) => {
    inp.addEventListener("change", async (ev) => {
      const idx = Number(ev.target.getAttribute("data-cp-val"));
      const val = Number(ev.target.value);
      if (Number.isFinite(val)) {
        await commitControlPointUpdate(lawName, idx, val);
      }
    });
  });

  wrap.querySelectorAll("button[data-cp-lock]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const idx = Number(btn.getAttribute("data-cp-lock"));
      const nextLocked = !law.cp_locked[idx];
      const newState = await apiJSON("/api/propforge/control_point", "POST", {
        law_name: lawName,
        cp_index: idx,
        locked: nextLocked,
      });
      await applyFullState(newState, false);
    });
  });
}

function renderCFDLegend() {
  const leg = document.getElementById("cfd-legend");
  if (appState.activeShader !== "cfd_zones" || !appState.hrbsMeta) {
    leg.style.display = "none";
    return;
  }
  leg.style.display = "flex";
  const patches = appState.hrbsMeta.semantic_patches || [];
  const colors = appState.hrbsMeta.patch_colors_rgb || {};
  const counts = appState.hrbsMeta.patch_triangle_counts || {};

  leg.innerHTML = `<div class="legend-hdr">Semantic CFD Zones (Click to Toggle)</div>`;
  patches.forEach((pname, idx) => {
    const cnt = counts[pname] || 0;
    if (cnt === 0) return;
    const rgb = colors[pname] || [0.5, 0.5, 0.5];
    const cssCol = `rgb(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)})`;
    const vis = appState.patchVisible[idx] > 0.5;
    const item = document.createElement("div");
    item.className = `legend-item ${vis ? "" : "hidden-zone"}`;
    item.setAttribute("data-patch-idx", String(idx));
    item.innerHTML = `
      <span class="legend-left"><span class="swatch" style="background:${cssCol};"></span>${pname}</span>
      <span>${cnt}</span>
    `;
    item.addEventListener("click", () => {
      appState.patchVisible[idx] = appState.patchVisible[idx] > 0.5 ? 0.0 : 1.0;
      shaderSuite.materials.cfd_zones.uniforms[`uVis${idx}`].value = appState.patchVisible[idx];
      renderCFDLegend();
    });
    leg.appendChild(item);
  });
}

function refreshColorbarOverlay() {
  const cb = document.getElementById("scalar-colorbar");
  if (appState.activeShader === "curvature") {
    cb.style.display = "block";
    const useK = document.getElementById("curv-mode").value === "K";
    const sc = shaderSuite.materials.curvature.uniforms.uCurvScale.value;
    document.getElementById("colorbar-title").textContent = useK ? "Gaussian Curvature K [1/m²]" : "Mean Curvature H [1/m]";
    document.getElementById("cb-min").textContent = `-${sc.toFixed(2)}`;
    document.getElementById("cb-max").textContent = `+${sc.toFixed(2)}`;
  } else if (appState.activeShader === "sensitivity") {
    cb.style.display = "block";
    const sc = shaderSuite.materials.sensitivity.uniforms.uSensScale.value;
    const dvs = (appState.data && appState.data.design_variables) || [];
    const key = dvs[appState.activeDvIdx] ? dvs[appState.activeDvIdx].key : "p_0";
    document.getElementById("colorbar-title").textContent = `JAX Sensitivity n · dS/d(${key})`;
    document.getElementById("cb-min").textContent = `-${sc.toFixed(3)}`;
    document.getElementById("cb-max").textContent = `+${sc.toFixed(3)}`;
  } else {
    cb.style.display = "none";
  }
}

function renderAll2DPlots() {
  if (!appState.data) return;
  renderSplineEditorSVG(
    document.getElementById("spline-svg"),
    appState.data.radial_laws_plot,
    appState.activeLaw,
    appState.activeCpIdx,
    {
      onSelectCP: (law, idx) => focusLawControlPoint(law, idx),
      onCommitCP: (law, idx, val) => commitControlPointUpdate(law, idx, val),
    }
  );
  renderFoilStackSVG(document.getElementById("foils-svg"), appState.data.foil_stack_plot);
  renderOpenWaterAndEnvelopeSVGs(
    document.getElementById("ow-svg"),
    document.getElementById("cav-svg"),
    document.getElementById("dnv-svg"),
    appState.data.hydro_plot,
    appState.data.class_rules
  );
}

function focusLawControlPoint(lawName, cpIdx) {
  appState.activeLaw = lawName;
  appState.activeCpIdx = cpIdx;
  if (appState.data) {
    const match = appState.data.design_variables.find((d) => d.law_name === lawName && d.cp_index === cpIdx);
    if (match) {
      updateActiveSensitivityAttribute(match.index);
    }
    renderControlPointInspector(appState.data);
    renderSplineEditorSVG(
      document.getElementById("spline-svg"),
      appState.data.radial_laws_plot,
      appState.activeLaw,
      appState.activeCpIdx,
      {
        onSelectCP: (l, i) => focusLawControlPoint(l, i),
        onCommitCP: (l, i, v) => commitControlPointUpdate(l, i, v),
      }
    );
  }
}

async function commitControlPointUpdate(lawName, cpIdx, value) {
  const newState = await apiJSON("/api/propforge/control_point", "POST", {
    law_name: lawName,
    cp_index: cpIdx,
    value: Number(value),
  });
  await applyFullState(newState, false);
}

async function applyFullState(state, fitCamera = false) {
  appState.data = state;
  if (typeof state.active_dv_index === "number") {
    appState.activeDvIdx = state.active_dv_index;
  }
  renderDAGTree(state.dag_tree, state.dag_total_ms);
  renderKPIsAndHeader(state);
  renderControlPointInspector(state);
  renderAll2DPlots();
  await fetchAndUploadHRBSMesh(fitCamera);
}

// ============================================================================
// 6. Camera Snaps, Shader Controls, Clipping Plane, Exports & Pareto Runner
// ============================================================================
const PRESET_IDS = new Set([
  "high_skew_5blade_merchant",
  "low_noise_auv_propulsor",
  "kort_nozzle_ducted_thruster",
  "rotor_stator_pumpjet",
]);

function snapCamera(mode) {
  const dist = currentRadiusScale * 2.55;
  controls.target.set(0, 0, 0);
  if (mode === "aft") activeCamera.position.set(dist, 0.001, 0.001);
  else if (mode === "fwd") activeCamera.position.set(-dist, 0.001, 0.001);
  else if (mode === "stbd") activeCamera.position.set(0.0, dist, 0.001);
  else if (mode === "top") activeCamera.position.set(0.001, 0.0, dist);
  else activeCamera.position.set(dist * 0.72, dist * 0.80, dist * 0.52);
  activeCamera.lookAt(0, 0, 0);
  controls.update();
}

function setShaderMode(mode) {
  if (!shaderSuite.materials[mode]) return;
  appState.activeShader = mode;
  document.getElementById("shader-select").value = mode;
  document.getElementById("zebra-controls").style.display = mode === "zebra" ? "flex" : "none";
  document.getElementById("curv-controls").style.display = mode === "curvature" ? "flex" : "none";
  document.getElementById("hud-shader").textContent = SHADER_LABELS[mode];
  if (rotorMesh) {
    rotorMesh.material = shaderSuite.materials[mode];
  }
  renderCFDLegend();
  refreshColorbarOverlay();
}

function updateClipUniformFromSlider() {
  const raw = Number(document.getElementById("clip-slider").value) / 100.0; // [-1, 1]
  shaderSuite.sharedClip.uClipEnabled.value = appState.clipEnabled ? 1.0 : 0.0;
  if (appState.clipMode === "x") {
    shaderSuite.sharedClip.uClipMode.value = 0.0;
    shaderSuite.sharedClip.uClipValue.value = raw * currentRadiusScale * 0.85;
  } else {
    shaderSuite.sharedClip.uClipMode.value = 1.0;
    shaderSuite.sharedClip.uClipValue.value = ((raw + 1.0) * 0.5) * currentRadiusScale * 1.05;
  }
}

function bindEvents() {
  // Preset selector & New/Open/Save
  document.getElementById("preset-select").addEventListener("change", async (ev) => {
    const st = await apiJSON(`/api/propforge/preset/${ev.target.value}`, "POST");
    await applyFullState(st, true);
    showToast(`Loaded preset: ${st.spec.name}`);
  });

  document.getElementById("btn-new").addEventListener("click", async () => {
    const pid = document.getElementById("preset-select").value;
    const st = await apiJSON(`/api/propforge/preset/${pid}`, "POST");
    await applyFullState(st, true);
    showToast("Reset design to preset baseline");
  });

  document.getElementById("btn-open").addEventListener("click", async () => {
    if (window.pywebview && window.pywebview.api) {
      const res = await window.pywebview.api.open_project_dialog();
      if (!res.cancelled && res.state) {
        await applyFullState(res.state, true);
        showToast(`Opened ${res.path}`);
      }
    } else {
      document.getElementById("file-open-input").click();
    }
  });

  document.getElementById("file-open-input").addEventListener("change", async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const text = await file.text();
    const parsed = JSON.parse(text);
    const st = await apiJSON("/api/propforge/spec", "POST", parsed);
    await applyFullState(st, true);
    showToast(`Loaded ${file.name}`);
  });

  document.getElementById("btn-save").addEventListener("click", async () => {
    if (window.pywebview && window.pywebview.api) {
      const res = await window.pywebview.api.save_project_dialog();
      if (!res.cancelled) showToast(`Saved ${res.path}`);
    } else {
      window.open("/api/propforge/export/spec.json", "_blank");
      showToast("Downloaded *.propforge.json specification");
    }
  });

  // Camera buttons
  ["aft", "fwd", "stbd", "top", "iso"].forEach((v) => {
    document.getElementById(`cam-${v}`).addEventListener("click", () => snapCamera(v));
  });

  document.getElementById("cam-proj").addEventListener("click", (ev) => {
    appState.isOrtho = !appState.isOrtho;
    const nextCam = appState.isOrtho ? orthoCam : perspCam;
    nextCam.position.copy(activeCamera.position);
    nextCam.quaternion.copy(activeCamera.quaternion);
    activeCamera = nextCam;
    controls.object = activeCamera;
    ev.target.textContent = appState.isOrtho ? "Ortho" : "Persp";
    resizeViewport();
    controls.update();
  });

  // Shaders, Zebra, Curvature, Wireframe, MRF, Clipping
  document.getElementById("shader-select").addEventListener("change", (ev) => setShaderMode(ev.target.value));

  document.getElementById("zebra-freq").addEventListener("input", (ev) => {
    shaderSuite.materials.zebra.uniforms.uZebraFreq.value = Number(ev.target.value);
  });
  document.getElementById("zebra-angle").addEventListener("input", (ev) => {
    shaderSuite.materials.zebra.uniforms.uZebraAngleRad.value = (Number(ev.target.value) * Math.PI) / 180.0;
  });
  document.getElementById("curv-mode").addEventListener("change", (ev) => {
    const useK = ev.target.value === "K";
    shaderSuite.materials.curvature.uniforms.uCurvUseGaussian.value = useK ? 1.0 : 0.0;
    shaderSuite.materials.curvature.uniforms.uCurvScale.value = useK ? (appState.maxCurvK || 2.0) : (appState.maxCurvH || 2.0);
    refreshColorbarOverlay();
  });

  document.getElementById("btn-wireframe").addEventListener("click", (ev) => {
    appState.wireframe = !appState.wireframe;
    ev.target.classList.toggle("active", appState.wireframe);
    if (wireMesh) wireMesh.visible = appState.wireframe;
  });

  document.getElementById("btn-mrf").addEventListener("click", async () => {
    const nextMrf = !(appState.data && appState.data.spec.include_mrf_domain);
    const st = await apiJSON("/api/propforge/params", "POST", { include_mrf_domain: nextMrf });
    await applyFullState(st, false);
    if (nextMrf) setShaderMode("cfd_zones");
    showToast(nextMrf ? "Enabled boolean MRF CFD fluid volume" : "Disabled MRF fluid domain");
  });

  document.getElementById("btn-clip").addEventListener("click", (ev) => {
    appState.clipEnabled = !appState.clipEnabled;
    ev.target.classList.toggle("active", appState.clipEnabled);
    updateClipUniformFromSlider();
  });
  document.getElementById("clip-mode").addEventListener("change", (ev) => {
    appState.clipMode = ev.target.value;
    updateClipUniformFromSlider();
  });
  document.getElementById("clip-slider").addEventListener("input", updateClipUniformFromSlider);

  // CAD & CFD Exports (.3dm & Named .stl)
  document.getElementById("btn-export-3dm").addEventListener("click", async () => {
    if (window.pywebview && window.pywebview.api) {
      const res = await window.pywebview.api.export_3dm_dialog();
      if (!res.cancelled) showToast(`Exported clocked NURBS .3dm: ${res.path}`);
    } else {
      const resp = await fetch("/api/propforge/export/3dm");
      const blob = await resp.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(appState.data && appState.data.spec.preset_id) || "propforge"}_clocked_nurbs.3dm`;
      a.click();
      showToast(`Exported clocked-seam NURBS .3dm (${(blob.size / 1024).toFixed(1)} KB)`);
    }
  });

  document.getElementById("btn-export-stl").addEventListener("click", async () => {
    if (window.pywebview && window.pywebview.api) {
      const res = await window.pywebview.api.export_stl_dialog();
      if (!res.cancelled) showToast(`Exported named multi-solid CFD .stl: ${res.path}`);
    } else {
      const resp = await fetch("/api/propforge/export/stl");
      const blob = await resp.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(appState.data && appState.data.spec.preset_id) || "propforge"}_named_cfd.stl`;
      a.click();
      showToast(`Exported named multi-solid CFD .stl (${(blob.size / 1024).toFixed(1)} KB)`);
    }
  });

  // Bottom Dock 3-Tab Switcher & 7 Radial Law Selector
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.getAttribute("data-tab");
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-panel-${tab}`));
      renderAll2DPlots();
    });
  });

  document.querySelectorAll(".law-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const law = pill.getAttribute("data-law");
      document.querySelectorAll(".law-pill").forEach((p) => p.classList.toggle("active", p === pill));
      focusLawControlPoint(law, 0);
    });
  });

  // Operating Point Inspector Inputs
  const commitOpParams = async () => {
    const vs = Number(document.getElementById("inp-vs").value);
    const rpm = Number(document.getElementById("inp-rpm").value);
    const tkN = Number(document.getElementById("inp-thrust").value);
    const mat = document.getElementById("inp-material").value;
    const st = await apiJSON("/api/propforge/params", "POST", {
      operating_point: {
        V_s_ms: vs,
        shaft_rpm: rpm,
        thrust_req_N: tkN * 1000.0,
      },
      material_preset: mat,
    });
    await applyFullState(st, false);
  };
  ["inp-vs", "inp-rpm", "inp-thrust", "inp-material"].forEach((id) => {
    document.getElementById(id).addEventListener("change", commitOpParams);
  });

  // Right Dock Background Multi-Objective Pareto Runner
  document.getElementById("btn-run-opt").addEventListener("click", async () => {
    const algo = document.getElementById("opt-algo").value;
    const evals = Number(document.getElementById("opt-evals").value) || 12;
    const pill = document.getElementById("opt-status-pill");
    pill.textContent = "Running...";
    pill.className = "pill pill-amber";

    await apiJSON("/api/propforge/optimize/start", "POST", {
      algorithm: algo,
      n_evaluations: evals,
      pop_size: Math.min(6, evals),
    });

    if (appState.optPollTimer) clearInterval(appState.optPollTimer);
    appState.optPollTimer = setInterval(pollOptimizationProgress, 450);
  });

  // Resizable Dock Splitters
  setupSplitters();
}

async function pollOptimizationProgress() {
  const st = await apiJSON("/api/propforge/optimize/status");
  const pct = st.total_evals > 0 ? Math.min(100, (100 * st.completed_evals) / st.total_evals) : 0;
  document.getElementById("opt-progress-bar").style.width = `${pct.toFixed(1)}%`;

  const pill = document.getElementById("opt-status-pill");
  if (st.running) {
    pill.textContent = `${st.completed_evals}/${st.total_evals} Evals`;
    pill.className = "pill pill-amber";
  } else {
    if (appState.optPollTimer) {
      clearInterval(appState.optPollTimer);
      appState.optPollTimer = null;
    }
    pill.textContent = st.error ? "Error" : `Done (${st.n_pareto} Pareto)`;
    pill.className = st.error ? "pill pill-crimson" : "pill pill-emerald";
  }

  const handleSelectParetoDot = async (evalId) => {
    appState.selectedParetoEvalId = evalId;
    const newState = await apiJSON(`/api/propforge/optimize/load/${evalId}`, "POST");
    await applyFullState(newState, false);
    renderParetoScatterSVG(document.getElementById("pareto-svg"), st, evalId, handleSelectParetoDot);
    showToast(`Loaded Pareto design #${evalId} (η_0 = ${newState.kpis.eta_0.toFixed(4)})`);
  };

  renderParetoScatterSVG(
    document.getElementById("pareto-svg"),
    st,
    appState.selectedParetoEvalId,
    handleSelectParetoDot
  );
}

function setupSplitters() {
  const leftSplit = document.getElementById("split-left");
  const rightSplit = document.getElementById("split-right");
  const bottomSplit = document.getElementById("split-bottom");
  const leftDock = document.getElementById("left-dock");
  const rightDock = document.getElementById("right-dock");
  const bottomDock = document.getElementById("bottom-dock");

  const dragSplitter = (splitter, onMove) => {
    splitter.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      const moveFn = (mev) => {
        onMove(mev);
        resizeViewport();
      };
      const upFn = () => {
        window.removeEventListener("mousemove", moveFn);
        window.removeEventListener("mouseup", upFn);
      };
      window.addEventListener("mousemove", moveFn);
      window.addEventListener("mouseup", upFn);
    });
  };

  dragSplitter(leftSplit, (ev) => {
    leftDock.style.width = `${Math.max(200, Math.min(420, ev.clientX))}px`;
  });
  dragSplitter(rightSplit, (ev) => {
    rightDock.style.width = `${Math.max(270, Math.min(480, window.innerWidth - ev.clientX))}px`;
  });
  dragSplitter(bottomSplit, (ev) => {
    const h = window.innerHeight - ev.clientY;
    bottomDock.style.height = `${Math.max(190, Math.min(460, h))}px`;
  });
}

// ============================================================================
// 7. Automated `--smoke-test` Bridge + WebGL2 + 5-Shader Verification
// ============================================================================
async function runDesktopSmokeTestVerification() {
  const errors = [];
  let bridgeOk = false;

  // Wait for pywebview JS bridge injection if not immediately ready
  for (let attempt = 0; attempt < 25; attempt++) {
    if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.ping === "function") {
      break;
    }
    await new Promise((r) => setTimeout(r, 30));
  }

  try {
    if (window.pywebview && window.pywebview.api) {
      const pong = await window.pywebview.api.ping();
      bridgeOk = Boolean(pong && pong.ok === true);
    } else {
      errors.push("window.pywebview.api bridge missing");
    }
  } catch (err) {
    errors.push(`Bridge error: ${String(err)}`);
  }

  const gl = renderer.getContext();
  const webgl2Ok = Boolean(gl && typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext);
  const glRenderer = gl ? String(gl.getParameter(gl.RENDERER) || "") : "";

  const shaderAudit = rotorMesh
    ? verifyAll5ShadersOnGPU(renderer, scene, rotorMesh, activeCamera, shaderSuite)
    : { all_5_shaders_compiled: false, compiled_shaders: [], errors: ["rotorMesh missing"] };

  const payload = {
    bridge_ok: bridgeOk,
    webgl2_ok: webgl2Ok,
    all_5_shaders_compiled: shaderAudit.all_5_shaders_compiled,
    compiled_shaders: shaderAudit.compiled_shaders,
    gl_renderer: glRenderer,
    mesh_triangles: (appState.data && appState.data.kpis.n_triangles) || 0,
    errors: [...errors, ...shaderAudit.errors],
  };

  if (window.pywebview && window.pywebview.api && window.pywebview.api.report_smoke_health) {
    await window.pywebview.api.report_smoke_health(payload);
  }
}

// ============================================================================
// 8. Bootstrap
// ============================================================================
async function initStudio() {
  resizeViewport();
  bindEvents();
  renderParetoScatterSVG(document.getElementById("pareto-svg"), null, null, () => {});
  animateLoop();

  const initialState = await apiJSON("/api/propforge/state");
  await applyFullState(initialState, true);

  if (IS_SMOKE_TEST) {
    await runDesktopSmokeTestVerification();
  }
}

initStudio().catch((err) => {
  console.error("PropForge Studio bootstrap error:", err);
  showToast(`Studio error: ${err.message}`);
});
