/**
 * shaders.js — 5 Custom Engineering GLSL Shaders + 3D Section Clipping Plane for PropForge Studio.
 *
 * Shaders:
 *   1. metallic    — CAD Metallic (Anisotropic Ni-Al-Bronze Cu3 / Satin CFRP + Cut-Section Hatch)
 *   2. zebra       — Class-A Zebra Stripes (Screen-space antialiased reflection stripes for G1/G2 audit)
 *   3. curvature   — Surface Curvature Heatmap (Analytical JAX Mean H & Gaussian K scientific colormap)
 *   4. cfd_zones   — Semantic CFD Boundary Zones (Per-OriginalID coloring + live per-zone visibility)
 *   5. sensitivity — JAX Adjoint Sensitivity Heatmap (Exact surface-normal n . dS/dp_k live map)
 */

import * as THREE from "./vendor/three.module.min.js";

export const SHADER_LABELS = {
  metallic: "CAD Metallic (Cu3 / CFRP)",
  zebra: "Class-A Zebra Stripes",
  curvature: "Surface Curvature Heatmap",
  cfd_zones: "Semantic CFD Boundary Zones",
  sensitivity: "JAX Adjoint Sensitivity (n · dS/dp)",
};

const COMMON_VERT = /* glsl */ `
  attribute float aPatchId;
  attribute float aMeanH;
  attribute float aGaussK;
  attribute float aSensitivity;

  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  varying vec3 vViewNormal;
  varying float vPatchId;
  varying float vMeanH;
  varying float vGaussK;
  varying float vSensitivity;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    vViewNormal = normalize(normalMatrix * normal);
    vPatchId = aPatchId;
    vMeanH = aMeanH;
    vGaussK = aGaussK;
    vSensitivity = aSensitivity;
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const CLIP_PREAMBLE_FRAG = /* glsl */ `
  uniform float uClipEnabled;
  uniform float uClipMode;
  uniform float uClipValue;

  void applySectionClip(vec3 wPos) {
    if (uClipEnabled > 0.5) {
      if (uClipMode < 0.5) {
        if (wPos.x > uClipValue) discard;
      } else {
        float rCyl = length(wPos.yz);
        if (rCyl > uClipValue) discard;
      }
    }
  }
`;

// 1. CAD Metallic (Ni-Al-Bronze Cu3 / CFRP)
const METALLIC_FRAG = /* glsl */ `
  uniform float uIsCFRP;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  ${CLIP_PREAMBLE_FRAG}

  void main() {
    applySectionClip(vWorldPos);
    vec3 N = normalize(vWorldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(cameraPosition - vWorldPos);

    if (!gl_FrontFacing && uClipEnabled > 0.5) {
      float hatch = 0.85 + 0.15 * sin((vWorldPos.y + vWorldPos.z) * 120.0);
      vec3 cutBase = (uIsCFRP > 0.5) ? vec3(0.18, 0.22, 0.28) : vec3(0.72, 0.52, 0.24);
      gl_FragColor = vec4(cutBase * hatch, 1.0);
      return;
    }

    vec3 baseCol = (uIsCFRP > 0.5) ? vec3(0.19, 0.23, 0.28) : vec3(0.84, 0.65, 0.34);
    vec3 L1 = normalize(vec3(-0.62, 0.55, 0.72));
    vec3 L2 = normalize(vec3(0.70, -0.45, 0.35));
    vec3 L3 = normalize(vec3(0.0, 0.15, -1.0));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4);

    vec3 H1 = normalize(L1 + V);
    vec3 H2 = normalize(L2 + V);
    float shininess = (uIsCFRP > 0.5) ? 42.0 : 76.0;
    float spec = pow(max(dot(N, H1), 0.0), shininess) * 0.62 + pow(max(dot(N, H2), 0.0), shininess * 0.6) * 0.24;

    vec3 specTint = (uIsCFRP > 0.5) ? vec3(0.55, 0.68, 0.82) : vec3(1.0, 0.90, 0.68);
    vec3 color = baseCol * (0.22 + 0.68 * diff1 + 0.30 * diff2 + 0.12 * max(dot(N, L3), 0.0))
               + specTint * spec
               + vec3(0.14, 0.32, 0.44) * rim * 0.35;

    gl_FragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
  }
`;

// 2. Class-A Zebra Stripes (G1/G2 Continuity Reflection Audit)
const ZEBRA_FRAG = /* glsl */ `
  uniform float uZebraFreq;
  uniform float uZebraAngleRad;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  ${CLIP_PREAMBLE_FRAG}

  void main() {
    applySectionClip(vWorldPos);
    vec3 N = normalize(vWorldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 R = reflect(-V, N);

    vec3 dir = normalize(vec3(cos(uZebraAngleRad), sin(uZebraAngleRad) * 0.75, sin(uZebraAngleRad) * 0.66));
    float coord = dot(R, dir) * uZebraFreq;
    float wave = sin(coord * 3.14159265);
    float fw = max(fwidth(wave), 0.025);
    float stripe = smoothstep(-fw, fw, wave);

    float fresnel = 0.85 + 0.15 * max(dot(N, V), 0.0);
    vec3 darkBand = vec3(0.07, 0.11, 0.17);
    vec3 lightBand = vec3(0.92, 0.96, 1.0) * fresnel;
    vec3 col = mix(darkBand, lightBand, stripe);
    if (!gl_FrontFacing && uClipEnabled > 0.5) {
      col = mix(col, vec3(0.14, 0.65, 0.85), 0.45);
    }
    gl_FragColor = vec4(col, 1.0);
  }
`;

// 3. Surface Curvature Heatmap (Analytical Mean H / Gaussian K)
const CURVATURE_FRAG = /* glsl */ `
  uniform float uCurvUseGaussian;
  uniform float uCurvScale;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  varying float vMeanH;
  varying float vGaussK;
  ${CLIP_PREAMBLE_FRAG}

  vec3 scientificColormap(float t) {
    // t in [-1, 1]: Deep Blue (-1) -> Cyan (-0.4) -> Dark Emerald/Slate (0) -> Gold (+0.5) -> Flame Orange (+1)
    float x = clamp(t, -1.0, 1.0);
    if (x < 0.0) {
      float a = clamp(-x, 0.0, 1.0);
      return mix(vec3(0.13, 0.22, 0.30), mix(vec3(0.08, 0.68, 0.88), vec3(0.14, 0.30, 0.92), a), pow(a, 0.75));
    } else {
      float a = clamp(x, 0.0, 1.0);
      return mix(vec3(0.13, 0.22, 0.30), mix(vec3(0.96, 0.78, 0.18), vec3(0.95, 0.26, 0.14), a), pow(a, 0.75));
    }
  }

  void main() {
    applySectionClip(vWorldPos);
    vec3 N = normalize(vWorldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 L = normalize(cameraPosition - vWorldPos);
    float shade = 0.58 + 0.42 * abs(dot(N, L));

    float val = (uCurvUseGaussian > 0.5) ? vGaussK : vMeanH;
    float normVal = val / max(uCurvScale, 1.0e-5);
    vec3 heat = scientificColormap(normVal) * shade;
    gl_FragColor = vec4(heat, 1.0);
  }
`;

// 4. Semantic CFD Boundary Zones (`manifold3d` OriginalID patches 0..8)
const CFD_ZONES_FRAG = /* glsl */ `
  uniform float uVis0;
  uniform float uVis1;
  uniform float uVis2;
  uniform float uVis3;
  uniform float uVis4;
  uniform float uVis5;
  uniform float uVis6;
  uniform float uVis7;
  uniform float uVis8;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  varying float vPatchId;
  ${CLIP_PREAMBLE_FRAG}

  void resolvePatch(int pid, out vec3 col, out float vis) {
    if (pid == 0)      { col = vec3(0.14, 0.68, 0.92); vis = uVis0; } // blade_suction
    else if (pid == 1) { col = vec3(0.96, 0.56, 0.18); vis = uVis1; } // blade_pressure
    else if (pid == 2) { col = vec3(0.95, 0.22, 0.36); vis = uVis2; } // blade_le
    else if (pid == 3) { col = vec3(0.94, 0.84, 0.20); vis = uVis3; } // blade_te
    else if (pid == 4) { col = vec3(0.68, 0.36, 0.96); vis = uVis4; } // blade_tip
    else if (pid == 5) { col = vec3(0.16, 0.84, 0.48); vis = uVis5; } // root_fillet
    else if (pid == 6) { col = vec3(0.54, 0.62, 0.72); vis = uVis6; } // hub
    else if (pid == 7) { col = vec3(0.24, 0.48, 0.88); vis = uVis7; } // duct
    else               { col = vec3(0.36, 0.82, 0.80); vis = uVis8; } // mrf_fluid
  }

  void main() {
    applySectionClip(vWorldPos);
    int pid = int(floor(vPatchId + 0.5));
    vec3 zoneCol;
    float vis;
    resolvePatch(pid, zoneCol, vis);
    if (vis < 0.5) discard;

    vec3 N = normalize(vWorldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(vec3(-0.5, 0.6, 0.75));
    float lit = 0.42 + 0.42 * max(dot(N, L), 0.0) + 0.22 * abs(dot(N, V));
    float alpha = (pid == 8) ? 0.38 : 1.0;
    gl_FragColor = vec4(zoneCol * lit, alpha);
  }
`;

// 5. JAX Adjoint Surface-Normal Sensitivity Heatmap (n . dS/dp_k)
const SENSITIVITY_FRAG = /* glsl */ `
  uniform float uSensScale;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  varying float vSensitivity;
  ${CLIP_PREAMBLE_FRAG}

  void main() {
    applySectionClip(vWorldPos);
    vec3 N = normalize(vWorldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(cameraPosition - vWorldPos);
    float shade = 0.56 + 0.44 * abs(dot(N, V));

    float t = clamp(vSensitivity / max(uSensScale, 1.0e-6), -1.0, 1.0);
    vec3 neutral = vec3(0.15, 0.20, 0.28);
    vec3 negCol = vec3(0.15, 0.45, 0.98); // Inward normal displacement (-)
    vec3 posCol = vec3(0.98, 0.38, 0.12); // Outward normal displacement (+)

    vec3 col;
    if (t < 0.0) {
      col = mix(neutral, negCol, pow(-t, 0.72));
    } else {
      col = mix(neutral, posCol, pow(t, 0.72));
    }
    // Subtle isoline contours on strong sensitivity gradients
    float iso = abs(fract(t * 6.0) - 0.5);
    float contour = smoothstep(0.03, 0.09, iso);
    col = mix(col * 1.25, col, contour);

    gl_FragColor = vec4(col * shade, 1.0);
  }
`;

export function createShaderSuite() {
  const sharedClip = {
    uClipEnabled: { value: 0.0 },
    uClipMode: { value: 0.0 },
    uClipValue: { value: 0.1 },
  };

  const makeMat = (fragmentShader, extraUniforms = {}, transparent = false) =>
    new THREE.ShaderMaterial({
      vertexShader: COMMON_VERT,
      fragmentShader,
      uniforms: {
        uClipEnabled: sharedClip.uClipEnabled,
        uClipMode: sharedClip.uClipMode,
        uClipValue: sharedClip.uClipValue,
        ...extraUniforms,
      },
      side: THREE.DoubleSide,
      transparent,
      extensions: { derivatives: true },
    });

  return {
    sharedClip,
    materials: {
      metallic: makeMat(METALLIC_FRAG, { uIsCFRP: { value: 0.0 } }),
      zebra: makeMat(ZEBRA_FRAG, {
        uZebraFreq: { value: 18.0 },
        uZebraAngleRad: { value: (35.0 * Math.PI) / 180.0 },
      }),
      curvature: makeMat(CURVATURE_FRAG, {
        uCurvUseGaussian: { value: 0.0 },
        uCurvScale: { value: 4.0 },
      }),
      cfd_zones: makeMat(
        CFD_ZONES_FRAG,
        {
          uVis0: { value: 1.0 },
          uVis1: { value: 1.0 },
          uVis2: { value: 1.0 },
          uVis3: { value: 1.0 },
          uVis4: { value: 1.0 },
          uVis5: { value: 1.0 },
          uVis6: { value: 1.0 },
          uVis7: { value: 1.0 },
          uVis8: { value: 1.0 },
        },
        true
      ),
      sensitivity: makeMat(SENSITIVITY_FRAG, { uSensScale: { value: 0.05 } }),
    },
  };
}

export function verifyAll5ShadersOnGPU(renderer, scene, mesh, camera, shaderSuite) {
  const errors = [];
  const compiled = [];
  const prevOnError = renderer.debug.onShaderError;
  renderer.debug.checkShaderErrors = true;
  renderer.debug.onShaderError = (gl, program, glVertexShader, glFragmentShader) => {
    const vLog = gl.getShaderInfoLog(glVertexShader) || "";
    const fLog = gl.getShaderInfoLog(glFragmentShader) || "";
    const pLog = gl.getProgramInfoLog(program) || "";
    errors.push(`Vert:${vLog} Frag:${fLog} Prog:${pLog}`.trim());
  };

  const origMat = mesh.material;
  for (const key of ["metallic", "zebra", "curvature", "cfd_zones", "sensitivity"]) {
    const errCountBefore = errors.length;
    mesh.material = shaderSuite.materials[key];
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const glErr = gl.getError();
    if (glErr !== gl.NO_ERROR) {
      errors.push(`${key}: glError=${glErr}`);
    }
    if (errors.length === errCountBefore) {
      compiled.push(key);
    }
  }
  mesh.material = origMat;
  renderer.debug.onShaderError = prevOnError;
  return {
    all_5_shaders_compiled: compiled.length === 5 && errors.length === 0,
    compiled_shaders: compiled,
    errors,
  };
}
