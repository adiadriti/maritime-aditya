import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { GizmoHelper, GizmoViewport, Grid, OrbitControls, TransformControls } from "@react-three/drei";
import * as THREE from "three";
import { ArrowRight, Camera, ChevronDown, Columns2, Compass, Crosshair, Eye, Focus, Grid3X3, Info, Layers, Loader2, Maximize2, MousePointerClick, Move, Pause, Play, RotateCcw, Ruler, Scissors, SlidersHorizontal, Waves, X } from "lucide-react";
import { DecodedHRBS } from "../api/hrbs";
import { InspectorSubjectId, PropulsorShaftInstance, PropulsorShaftLayout, SeaTrialReplayPayload } from "../types";
import { HelpIconButton, syncHelpEvent, syncHelpPanel } from "./ui/Primitives";

// Scientific Turbo-inspired RGB colormap for 3D Surface Cp, von Mises, Deflection & Kelvin Elevation
function scalarToRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.25) {
    const u = x / 0.25;
    return [0.08 * (1 - u) + 0.02 * u, 0.22 * (1 - u) + 0.68 * u, 0.55 * (1 - u) + 0.88 * u];
  } else if (x < 0.5) {
    const u = (x - 0.25) / 0.25;
    return [0.02 * (1 - u) + 0.12 * u, 0.68 * (1 - u) + 0.78 * u, 0.88 * (1 - u) + 0.42 * u];
  } else if (x < 0.75) {
    const u = (x - 0.5) / 0.25;
    return [0.12 * (1 - u) + 0.94 * u, 0.78 * (1 - u) + 0.62 * u, 0.42 * (1 - u) + 0.08 * u];
  } else {
    const u = (x - 0.75) / 0.25;
    return [0.94 * (1 - u) + 0.86 * u, 0.62 * (1 - u) + 0.15 * u, 0.08 * (1 - u) + 0.15 * u];
  }
}

// Zero-centered RdBu_r diverging colormap for Axial Vorticity ω_x, Swirl u_t, Radial u_r & Cp
function divergingToRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.5) {
    const u = x / 0.5;
    return [0.11 * (1 - u) + 0.95 * u, 0.31 * (1 - u) + 0.96 * u, 0.85 * (1 - u) + 0.98 * u];
  }
  const u = (x - 0.5) / 0.5;
  return [0.95 * (1 - u) + 0.86 * u, 0.96 * (1 - u) + 0.15 * u, 0.98 * (1 - u) + 0.15 * u];
}

function buildBufferGeometry(
  positions?: Float32Array,
  normals?: Float32Array,
  indices?: Uint32Array,
  colors?: Float32Array
): THREE.BufferGeometry | null {
  if (!positions || positions.length < 9 || !indices || indices.length < 3) {
    return null;
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  if (normals && normals.length === positions.length) {
    geom.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  } else {
    geom.computeVertexNormals();
  }
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  if (colors && colors.length === positions.length) {
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  geom.computeBoundingSphere();
  return geom;
}

function buildLineSegmentsGeometry(edgePositions?: Float32Array): THREE.BufferGeometry | null {
  if (!edgePositions || edgePositions.length < 6) return null;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(edgePositions, 3));
  geom.computeBoundingSphere();
  return geom;
}

function useDisposeGeometries(geoms: Array<THREE.BufferGeometry | null | undefined>): void {
  useEffect(() => {
    return () => {
      for (const g of geoms) {
        g?.dispose();
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, geoms);
}

function mirrorBufferGeometryAcrossY(
  src: THREE.BufferGeometry | null | undefined,
  ySym: number = 0
): THREE.BufferGeometry | null {
  if (!src) return null;
  const posAttr = src.getAttribute("position") as THREE.BufferAttribute | undefined;
  const idxAttr = src.getIndex();
  if (!posAttr || !idxAttr) return null;

  const posSrc = posAttr.array as Float32Array;
  const posMir = new Float32Array(posSrc.length);
  const twoYSym = 2.0 * ySym;
  for (let i = 0; i < posSrc.length; i += 3) {
    posMir[i] = posSrc[i];
    posMir[i + 1] = twoYSym - posSrc[i + 1];
    posMir[i + 2] = posSrc[i + 2];
  }

  const nrmAttr = src.getAttribute("normal") as THREE.BufferAttribute | undefined;
  let nrmMir: Float32Array | undefined;
  if (nrmAttr && nrmAttr.array.length === posSrc.length) {
    const nrmSrc = nrmAttr.array as Float32Array;
    nrmMir = new Float32Array(nrmSrc.length);
    for (let i = 0; i < nrmSrc.length; i += 3) {
      nrmMir[i] = nrmSrc[i];
      nrmMir[i + 1] = -nrmSrc[i + 1];
      nrmMir[i + 2] = nrmSrc[i + 2];
    }
  }

  const idxSrc = idxAttr.array;
  const idxMir = new Uint32Array(idxSrc.length);
  for (let i = 0; i + 2 < idxSrc.length; i += 3) {
    idxMir[i] = idxSrc[i];
    idxMir[i + 1] = idxSrc[i + 2];
    idxMir[i + 2] = idxSrc[i + 1];
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(posMir, 3));
  if (nrmMir) {
    out.setAttribute("normal", new THREE.BufferAttribute(nrmMir, 3));
  } else {
    out.computeVertexNormals();
  }
  out.setIndex(new THREE.BufferAttribute(idxMir, 1));
  const colAttr = src.getAttribute("color");
  if (colAttr) {
    out.setAttribute("color", colAttr);
  }
  const scAttr = src.getAttribute("aScalar");
  if (scAttr) {
    out.setAttribute("aScalar", scAttr);
  }
  const pidAttr = src.getAttribute("aPatchId");
  if (pidAttr) {
    out.setAttribute("aPatchId", pidAttr);
  }
  out.computeBoundingSphere();
  return out;
}

function computeAdaptiveGridSpec(span: number): {
  sizeW: number;
  sizeH: number;
  cellSize: number;
  sectionSize: number;
  fadeDistance: number;
} {
  const L = Math.max(Number.isFinite(span) ? span : 1.0, 0.002);
  const rawCell = L / 24.0;
  const mag = Math.pow(10, Math.floor(Math.log10(rawCell)));
  const norm = rawCell / Math.max(mag, 1e-12);
  const niceMult = norm < 1.6 ? 1 : norm < 3.6 ? 2 : norm < 7.5 ? 5 : 10;
  const cellSize = niceMult * mag;
  const sectionSize = cellSize * 5;
  return {
    sizeW: Math.max(L * 3.2, cellSize * 20),
    sizeH: Math.max(L * 2.2, cellSize * 16),
    cellSize,
    sectionSize,
    fadeDistance: Math.max(L * 4.5, sectionSize * 6),
  };
}

const EMPTY_HRBS_BUFFERS: Record<string, Float32Array | Uint32Array> = {};

const DEFAULT_SCENE_LAYERS: Record<string, boolean> = {
  hull: true,
  flow_arrow: false,
  waterline: true,
  domain: false,
  bois: false,
  disks: true,
  mesh_cuts: true,
  rotor: true,
  cavity: true,
  vortices: false,
  nozzle: true,
  rudder: true,
  appendages: true,
  cfd_hull: true,
  cfd_fs: true,
  cfd_planes: true,
  cfd_wake_disk: true,
  cfd_streamlines: true,
  cfd_vortex: true,
  cfd_suction: true,
};

function buildKelvinWedgeGeometry(b: Record<string, any>): THREE.BufferGeometry | null {
  const apex = b.apex_model as [number, number] | undefined;
  const zr = b.z_range_model as [number, number] | undefined;
  const len = Number(b.length ?? 2.0);
  const halfAng = (Number(b.half_angle_deg ?? 19.5) * Math.PI) / 180.0;
  if (!apex || !zr) return null;
  const x0 = apex[0],
    y0 = apex[1];
  const x1 = x0 + len;
  const dy = len * Math.tan(halfAng);
  const z0 = zr[0],
    z1 = zr[1];
  const pts = new Float32Array([
    x0, y0, z0,
    x1, y0 - dy, z0,
    x1, y0 + dy, z0,
    x0, y0, z1,
    x1, y0 - dy, z1,
    x1, y0 + dy, z1,
  ]);
  const idx = new Uint32Array([
    0, 1, 2, 3, 5, 4,
    0, 3, 4, 0, 4, 1,
    1, 4, 5, 1, 5, 2,
    2, 5, 3, 2, 3, 0,
  ]);
  return buildBufferGeometry(pts, undefined, idx);
}

function makeFlowBadgeTexture(line1: string, line2?: string, borderHex: string = "#38bdf8"): THREE.CanvasTexture | null {
  if (typeof document === "undefined") return null;
  const cvs = document.createElement("canvas");
  cvs.width = 512;
  cvs.height = line2 ? 124 : 84;
  const ctx = cvs.getContext("2d");
  if (!ctx) return null;

  // Auto-size canvas width to the measured text so long engineering callouts never clip left/right
  ctx.font = "800 28px Inter, Segoe UI, system-ui, sans-serif";
  const w1 = ctx.measureText(line1).width;
  ctx.font = "700 22px Consolas, ui-monospace, monospace";
  const w2 = line2 ? ctx.measureText(line2).width : 0;
  cvs.width = Math.max(512, Math.ceil(Math.max(w1, w2) + 56));

  ctx.clearRect(0, 0, cvs.width, cvs.height);
  const pad = 6;
  const w = cvs.width - pad * 2;
  const h = cvs.height - pad * 2;
  const r = 18;

  ctx.beginPath();
  ctx.moveTo(pad + r, pad);
  ctx.lineTo(pad + w - r, pad);
  ctx.quadraticCurveTo(pad + w, pad, pad + w, pad + r);
  ctx.lineTo(pad + w, pad + h - r);
  ctx.quadraticCurveTo(pad + w, pad + h, pad + w - r, pad + h);
  ctx.lineTo(pad + r, pad + h);
  ctx.quadraticCurveTo(pad, pad + h, pad, pad + h - r);
  ctx.lineTo(pad, pad + r);
  ctx.quadraticCurveTo(pad, pad, pad + r, pad);
  ctx.closePath();

  ctx.fillStyle = "rgba(11, 25, 46, 0.90)";
  ctx.fill();
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = borderHex;
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#ffffff";
  ctx.font = "800 28px Inter, Segoe UI, system-ui, sans-serif";
  ctx.fillText(line1, cvs.width / 2, line2 ? 43 : cvs.height / 2);

  if (line2) {
    ctx.fillStyle = borderHex === "#f59e0b" ? "#fde68a" : "#7dd3fc";
    ctx.font = "700 22px Consolas, ui-monospace, monospace";
    ctx.fillText(line2, cvs.width / 2, 86);
  }

  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.userData = { widthScale: cvs.width / 512, heightScale: cvs.height / 512 };
  tex.needsUpdate = true;
  return tex;
}

const SingleFlowArrow3D: React.FC<{
  tipPos: [number, number, number];
  length: number;
  yawRad?: number;
  color?: string;
  emissive?: string;
  opacity?: number;
  pulse?: boolean;
  badgeTex?: THREE.CanvasTexture | null;
  badgeHeightFrac?: number;
}> = ({
  tipPos,
  length,
  yawRad = 0,
  color = "#0284c7",
  emissive = "#0ea5e9",
  opacity = 0.95,
  pulse = true,
  badgeTex = null,
  badgeHeightFrac = 0.24,
}) => {
  const pulse1Ref = useRef<THREE.Mesh>(null);
  const pulse2Ref = useRef<THREE.Mesh>(null);
  const L = Math.max(length, 0.015);
  const coneLen = 0.28 * L;
  const shaftLen = 0.72 * L;
  const rShaft = 0.032 * L;
  const rCone = 0.092 * L;
  const isTrans = opacity < 0.98;

  useFrame(({ clock }) => {
    if (!pulse) return;
    const t = (clock.getElapsedTime() * 0.65) % 1.0;
    const t2 = (t + 0.5) % 1.0;
    if (pulse1Ref.current) {
      pulse1Ref.current.position.x = -L + t * shaftLen;
    }
    if (pulse2Ref.current) {
      pulse2Ref.current.position.x = -L + t2 * shaftLen;
    }
  });

  const bw = 0.58 * L * Number(badgeTex?.userData?.widthScale ?? 1);
  const bh = 0.58 * L * badgeHeightFrac;

  return (
    <group position={tipPos} rotation={[0, 0, yawRad]}>
      {/* Cylindrical Arrow Shaft along local +X from -L to -coneLen */}
      <mesh position={[-coneLen - 0.5 * shaftLen, 0, 0]} rotation={[0, 0, -Math.PI / 2]} renderOrder={6}>
        <cylinderGeometry args={[rShaft, rShaft, shaftLen, 20]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={0.28}
          metalness={0.32}
          roughness={0.26}
          transparent={isTrans}
          opacity={opacity}
          depthWrite={!isTrans}
        />
      </mesh>

      {/* Sharp Conical Arrowhead pointing strictly to local (0,0,0) = tipPos */}
      <mesh position={[-0.5 * coneLen, 0, 0]} rotation={[0, 0, -Math.PI / 2]} renderOrder={6}>
        <coneGeometry args={[rCone, coneLen, 24]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={0.36}
          metalness={0.35}
          roughness={0.22}
          transparent={isTrans}
          opacity={opacity}
          depthWrite={!isTrans}
        />
      </mesh>

      {/* Tail Collar Ring */}
      <mesh position={[-L, 0, 0]} rotation={[0, Math.PI / 2, 0]} renderOrder={6}>
        <torusGeometry args={[rShaft * 1.45, rShaft * 0.34, 12, 24]} />
        <meshBasicMaterial color="#e0f2fe" transparent opacity={Math.min(1, opacity * 0.92)} />
      </mesh>

      {/* Animated Flow Pulse Rings gliding from tail toward tip */}
      {pulse && (
        <>
          <mesh ref={pulse1Ref} position={[-0.8 * L, 0, 0]} rotation={[0, Math.PI / 2, 0]} renderOrder={7}>
            <torusGeometry args={[rShaft * 1.38, rShaft * 0.3, 10, 20]} />
            <meshBasicMaterial color="#ffffff" transparent opacity={Math.min(0.95, opacity * 0.88)} />
          </mesh>
          <mesh ref={pulse2Ref} position={[-0.45 * L, 0, 0]} rotation={[0, Math.PI / 2, 0]} renderOrder={7}>
            <torusGeometry args={[rShaft * 1.38, rShaft * 0.3, 10, 20]} />
            <meshBasicMaterial color="#bae6fd" transparent opacity={Math.min(0.9, opacity * 0.78)} />
          </mesh>
        </>
      )}

      {/* Billboard Engineering Flow Speed & Direction Label */}
      {badgeTex && (
        <sprite position={[-0.52 * L, 0, rCone * 2.45 + 0.5 * bh]} scale={[bw, bh, 1]} renderOrder={8}>
          <spriteMaterial map={badgeTex} transparent opacity={Math.min(1, opacity * 0.98)} depthTest={true} depthWrite={false} />
        </sprite>
      )}
    </group>
  );
};

const FlowDirectionActors: React.FC<{
  visible: boolean;
  bounds: [[number, number, number], [number, number, number]] | null;
  zWl: number;
  clipHalfDomain: boolean;
  ySymModel: number;
  hasRotor: boolean;
  rotorOrigin: [number, number, number] | null;
  rotorDiam: number;
  isTwinRotor: boolean;
  wavesPreview?: Record<string, any>;
  flowInfo?: {
    speedMs: number;
    speedKn: number;
    froude: number;
    isFullScale: boolean;
    wakeEff: number;
  };
  activeStudio: string;
  opacity?: number;
  badgeMode?: "full" | "compact" | "hidden";
}> = ({
  visible,
  bounds,
  zWl,
  clipHalfDomain,
  ySymModel,
  hasRotor,
  rotorOrigin,
  rotorDiam,
  isTwinRotor,
  wavesPreview,
  flowInfo,
  activeStudio,
  opacity = 0.95,
  badgeMode = "full",
}) => {
  const speedSubtitle = useMemo(() => {
    if (!flowInfo || (flowInfo.speedMs <= 0 && flowInfo.speedKn <= 0)) return "Inlet (-X) → Stern (+X)";
    if (badgeMode === "compact") {
      return flowInfo.isFullScale && flowInfo.speedKn > 0
        ? `${flowInfo.speedKn.toFixed(1)} kn`
        : `${flowInfo.speedMs.toFixed(2)} m/s`;
    }
    const fnTxt = flowInfo.froude > 0 ? ` · Fn ${flowInfo.froude.toFixed(3)}` : "";
    if (flowInfo.isFullScale && flowInfo.speedKn > 0) {
      return `${flowInfo.speedKn.toFixed(1)} kn (${flowInfo.speedMs.toFixed(2)} m/s)${fnTxt}`;
    }
    return `${flowInfo.speedMs.toFixed(3)} m/s (${flowInfo.speedKn.toFixed(1)} kn)${fnTxt}`;
  }, [flowInfo?.speedMs, flowInfo?.speedKn, flowInfo?.froude, flowInfo?.isFullScale, badgeMode]);

  const inflowSubtitle = useMemo(() => {
    if (!flowInfo || flowInfo.speedMs <= 0) return "Axial Wake Inflow →";
    const va = flowInfo.speedMs * Math.max(0.1, 1.0 - (flowInfo.wakeEff ?? 0.2));
    return `V_A ≈ ${va.toFixed(2)} m/s`;
  }, [flowInfo?.speedMs, flowInfo?.wakeEff]);

  const waveHeadingDeg = Number(wavesPreview?.heading_deg ?? 180);
  const showWaveArrow = Boolean((activeStudio === "cfd" || activeStudio === "selfprop") && wavesPreview?.enabled);

  const mainBadgeTex = useMemo(
    () =>
      badgeMode === "hidden"
        ? null
        : makeFlowBadgeTexture(
            badgeMode === "compact" ? "U∞" : "INFLOW U∞",
            speedSubtitle,
            "#38bdf8"
          ),
    [speedSubtitle, badgeMode]
  );
  const propBadgeTex = useMemo(
    () =>
      badgeMode === "hidden"
        ? null
        : makeFlowBadgeTexture(badgeMode === "compact" ? "V_A" : "INFLOW V_A", inflowSubtitle, "#38bdf8"),
    [inflowSubtitle, badgeMode]
  );
  const waveBadgeTex = useMemo(
    () =>
      showWaveArrow && badgeMode !== "hidden"
        ? makeFlowBadgeTexture(`WAVES  β=${waveHeadingDeg.toFixed(0)}°`, `H=${wavesPreview?.wave_height_m ?? ""}m`, "#f59e0b")
        : null,
    [showWaveArrow, waveHeadingDeg, wavesPreview?.wave_height_m, badgeMode]
  );

  useEffect(() => {
    return () => {
      mainBadgeTex?.dispose();
    };
  }, [mainBadgeTex]);

  useEffect(() => {
    return () => {
      propBadgeTex?.dispose();
    };
  }, [propBadgeTex]);

  useEffect(() => {
    return () => {
      waveBadgeTex?.dispose();
    };
  }, [waveBadgeTex]);

  if (!visible || opacity <= 0.02) return null;

  const rD = Math.max(rotorDiam, 0.05);
  const propArrowLen = 0.75 * rD;

  return (
    <group>
      {/* 1. Primary Bow-Shoulder & Upstream Centerline Free-Stream Flow Vectors (U_inf along +X: Bow -X -> Stern +X) */}
      {bounds && (() => {
        const [bMin, bMax] = bounds;
        const L = Math.max(bMax[0] - bMin[0], 0.5);
        const B = Math.max(bMax[1] - bMin[1], 0.08 * L);
        const mainLen = 0.26 * L;
        const zPos = zWl + 0.045 * L;
        const yOffset = Math.max(1.55 * B, 0.28 * L);
        const yStbd = ySymModel + yOffset;
        const yPort = ySymModel - yOffset;
        const xShoulderTip = bMin[0] + 0.28 * L;
        const xStemTip = bMin[0] - 0.03 * L;

        const headRad = (waveHeadingDeg * Math.PI) / 180.0;
        const waveYaw = Math.atan2(Math.sin(headRad), -Math.cos(headRad));
        const bFrac = badgeMode === "compact" ? 0.14 : 0.19;

        return (
          <>
            {/* Foreground Starboard Bow-Shoulder Primary Flow Vector (always dead-center in Iso / Side / Top / Bow views!) */}
            <SingleFlowArrow3D
              tipPos={[xShoulderTip, yStbd, zPos]}
              length={mainLen}
              opacity={opacity}
              badgeTex={mainBadgeTex}
              badgeHeightFrac={bFrac}
            />
            {/* Upstream Bow-Stem Centerline Inflow Vector */}
            <SingleFlowArrow3D
              tipPos={[xStemTip, clipHalfDomain ? ySymModel + Math.max(0.18 * B, 0.035 * L) : ySymModel, zPos - 0.01 * L]}
              length={mainLen * 0.68}
              opacity={opacity * 0.88}
              pulse={true}
            />
            {/* Symmetric Port Bow-Shoulder Flow Vector (Full Domain) */}
            {!clipHalfDomain && (
              <SingleFlowArrow3D
                tipPos={[xShoulderTip, yPort, zPos]}
                length={mainLen * 0.74}
                opacity={opacity * 0.82}
                pulse={false}
              />
            )}
            {/* Incident Wave Propagation Direction Vector when Waves are Enabled in Studio 2 (spaced aft of FLOW U_inf so badges never overlap!) */}
            {showWaveArrow && (
              <SingleFlowArrow3D
                tipPos={[
                  xShoulderTip + 0.42 * L,
                  yStbd + Math.max(0.45 * B, 0.09 * L),
                  zPos + 0.055 * L,
                ]}
                length={mainLen * 0.85}
                yawRad={waveYaw}
                color="#d97706"
                emissive="#f59e0b"
                opacity={opacity}
                badgeTex={waveBadgeTex}
                badgeHeightFrac={bFrac}
              />
            )}
          </>
        );
      })()}

      {/* 2. Stern Aperture Propeller Inflow Vector (visible in Studio 3 Stern / Suction close-up views!) */}
      {hasRotor && rotorOrigin && activeStudio === "propulsor" && (
        <SingleFlowArrow3D
          tipPos={[
            rotorOrigin[0] - 0.22 * rD,
            rotorOrigin[1] + (isTwinRotor ? 0.0 : 0.88 * rD),
            rotorOrigin[2] + 0.16 * rD,
          ]}
          length={propArrowLen}
          opacity={opacity}
          badgeTex={propBadgeTex}
          badgeHeightFrac={badgeMode === "compact" ? 0.14 : 0.19}
        />
      )}
    </group>
  );
};

const DomainBoxEdges: React.FC<{
  dom: Record<string, number>;
  opacity?: number;
  darkMode: boolean;
}> = ({ dom, opacity = 0.62, darkMode }) => {
  const dx = Math.max(dom.x_max - dom.x_min, 1e-4);
  const dy = Math.max(dom.y_max - dom.y_min, 1e-4);
  const dz = Math.max(dom.z_max - dom.z_min, 1e-4);
  const edgesGeom = useMemo(() => {
    const box = new THREE.BoxGeometry(dx, dy, dz);
    const eg = new THREE.EdgesGeometry(box, 25);
    box.dispose();
    return eg;
  }, [dx, dy, dz]);
  useDisposeGeometries([edgesGeom]);

  return (
    <lineSegments
      geometry={edgesGeom}
      position={[0.5 * (dom.x_min + dom.x_max), 0.5 * (dom.y_min + dom.y_max), 0.5 * (dom.z_min + dom.z_max)]}
    >
      <lineBasicMaterial color={darkMode ? "#38bdf8" : "#1e3a8a"} transparent opacity={opacity} />
    </lineSegments>
  );
};

const BoiVolumeActor: React.FC<{
  boi: Record<string, any>;
  isSelected: boolean;
  meshEnabled?: boolean;
  baseOpacity?: number;
  symPlane: THREE.Plane[];
  darkMode: boolean;
  dragOffset: [number, number, number] | null;
  canClickSelect: boolean;
  onSelectBoi?: (name: string) => void;
}> = ({
  boi,
  isSelected,
  meshEnabled = true,
  baseOpacity = 0.24,
  symPlane,
  darkMode,
  dragOffset,
  canClickSelect,
  onSelectBoi,
}) => {
  const shape = String(boi.shape || "box");
  const baseColor = !meshEnabled
    ? isSelected
      ? "#fbbf24"
      : darkMode
      ? "#94a3b8"
      : "#64748b"
    : isSelected
    ? "#f59e0b"
    : shape === "cylinder"
    ? "#8b5cf6"
    : shape === "wedge"
    ? "#0ea5e9"
    : "#38bdf8";
  const scaleDark = darkMode ? 1.08 : 0.95;
  const fillOpacity = !meshEnabled
    ? isSelected
      ? 0.09
      : 0.035
    : isSelected
    ? Math.min(0.45, Math.max(0.14, baseOpacity * scaleDark))
    : Math.min(0.26, Math.max(0.05, baseOpacity * 0.36 * scaleDark));
  const edgeOpacity = !meshEnabled
    ? isSelected
      ? 0.92
      : 0.52
    : isSelected
    ? Math.min(1.0, Math.max(0.65, 0.55 + baseOpacity * 1.8))
    : Math.min(0.72, Math.max(0.24, 0.22 + baseOpacity * 1.2));

  const { solidGeom, edgesGeom, dashScale, pos, rot } = useMemo(() => {
    let g: THREE.BufferGeometry | null = null;
    let p: [number, number, number] = [0, 0, 0];
    let r: [number, number, number] = [0, 0, 0];

    if (shape === "box" && boi.center_model && boi.size) {
      const sx = Math.max(0.005, Number(boi.size[0] || 0.5));
      const sy = Math.max(0.005, Number(boi.size[1] || 0.5));
      const sz = Math.max(0.005, Number(boi.size[2] || 0.2));
      g = new THREE.BoxGeometry(sx, sy, sz);
      p = [Number(boi.center_model[0]), Number(boi.center_model[1]), Number(boi.center_model[2])];
      r = [0, 0, (Number(boi.yaw_deg || 0) * Math.PI) / 180.0];
    } else if (shape === "cylinder" && boi.center_model) {
      const rad = Math.max(0.008, Number(boi.radius || 0.2));
      const h = Math.max(0.008, Number(boi.height || 0.5));
      const ax = String(boi.axis || "x");
      g = new THREE.CylinderGeometry(rad, rad, h, 32, 1);
      p = [Number(boi.center_model[0]), Number(boi.center_model[1]), Number(boi.center_model[2])];
      r = ax === "x" ? [0, 0, Math.PI / 2] : ax === "z" ? [Math.PI / 2, 0, 0] : [0, 0, 0];
    } else if (shape === "wedge") {
      g = buildKelvinWedgeGeometry(boi);
      p = [0, 0, 0];
      r = [0, 0, 0];
    }

    const eg = g ? new THREE.EdgesGeometry(g, 22) : null;
    if (eg) eg.computeBoundingSphere();
    const radius = Math.max(eg?.boundingSphere?.radius ?? 1.0, 0.05);
    return { solidGeom: g, edgesGeom: eg, dashScale: radius * 0.05, pos: p, rot: r };
  }, [
    shape,
    boi.center_model?.[0],
    boi.center_model?.[1],
    boi.center_model?.[2],
    boi.size?.[0],
    boi.size?.[1],
    boi.size?.[2],
    boi.yaw_deg,
    boi.radius,
    boi.height,
    boi.axis,
    boi.apex_model?.[0],
    boi.apex_model?.[1],
    boi.z_range_model?.[0],
    boi.z_range_model?.[1],
    boi.length,
    boi.half_angle_deg,
  ]);
  const lineSegmentsRef = useRef<THREE.LineSegments | null>(null);
  useEffect(() => {
    if (!meshEnabled && lineSegmentsRef.current) {
      lineSegmentsRef.current.computeLineDistances();
    }
  }, [meshEnabled, edgesGeom]);
  useDisposeGeometries([solidGeom, edgesGeom]);

  if (!solidGeom || !edgesGeom) return null;
  const effPos: [number, number, number] = dragOffset
    ? [pos[0] + dragOffset[0], pos[1] + dragOffset[1], pos[2] + dragOffset[2]]
    : pos;

  return (
    <group position={effPos} rotation={rot}>
      <mesh
        geometry={solidGeom}
        renderOrder={isSelected ? 5 : 2}
        onClick={
          canClickSelect && onSelectBoi
            ? (e) => {
                e.stopPropagation();
                onSelectBoi(String(boi.name));
              }
            : undefined
        }
      >
        <meshPhysicalMaterial
          color={baseColor}
          transparent
          opacity={fillOpacity}
          roughness={0.22}
          metalness={0.06}
          side={THREE.DoubleSide}
          depthWrite={false}
          clippingPlanes={symPlane}
          polygonOffset
          polygonOffsetFactor={isSelected ? -1 : 1}
          polygonOffsetUnits={isSelected ? -1 : 1}
        />
      </mesh>
      <lineSegments ref={lineSegmentsRef} geometry={edgesGeom} renderOrder={isSelected ? 7 : 3}>
        {!meshEnabled ? (
          <lineDashedMaterial
            color={baseColor}
            dashSize={dashScale}
            gapSize={dashScale * 0.75}
            transparent
            opacity={edgeOpacity}
            clippingPlanes={symPlane}
          />
        ) : (
          <lineBasicMaterial
            color={baseColor}
            transparent
            opacity={edgeOpacity}
            clippingPlanes={symPlane}
          />
        )}
      </lineSegments>
    </group>
  );
};

const IncidentWavePreviewActors: React.FC<{
  visible: boolean;
  wavesPreview?: Record<string, any>;
  dom: Record<string, number> | null | undefined;
  bounds: [[number, number, number], [number, number, number]] | null;
  zWl: number;
  clipHalfDomain: boolean;
  ySymModel: number;
  opacity?: number;
  darkMode: boolean;
}> = ({ visible, wavesPreview, dom, bounds, zWl, clipHalfDomain, ySymModel, opacity = 0.48, darkMode }) => {
  const symPlane = useMemo(
    () => (clipHalfDomain ? [new THREE.Plane(new THREE.Vector3(0, 1, 0), -(ySymModel - 1e-4))] : []),
    [clipHalfDomain, ySymModel]
  );

  const waveGeom = useMemo(() => {
    if (!visible || !wavesPreview?.enabled || !bounds) return null;
    const [bMin, bMax] = bounds;
    const lx = Math.max(bMax[0] - bMin[0], 0.5);
    const ly = Math.max(bMax[1] - bMin[1], 0.25 * lx);
    const x0 = dom ? dom.x_min : bMin[0] - 0.9 * lx;
    const x1 = dom ? dom.x_max : bMax[0] + 1.4 * lx;
    const y0 = dom ? dom.y_min : clipHalfDomain ? ySymModel : -1.2 * lx;
    const y1 = dom ? dom.y_max : Math.max(1.2 * lx, ly * 2.5);

    const lam = Math.max(Number(wavesPreview.wavelength_m || 0.8 * lx), 0.08 * lx);
    const H = Math.min(Math.max(Number(wavesPreview.wave_height_m || 0.03 * lam), 0.002 * lx), 0.14 * lam);
    const amp = 0.5 * H;
    const headRad = (Number(wavesPreview.heading_deg ?? 180.0) * Math.PI) / 180.0;
    // 180 deg head seas propagate in +x (from bow -x toward stern +x)
    const dirX = -Math.cos(headRad);
    const dirY = Math.sin(headRad);
    const kWave = (2.0 * Math.PI) / lam;
    const cx = 0.5 * (bMin[0] + bMax[0]);

    const nx = 72;
    const ny = 40;
    const nVerts = (nx + 1) * (ny + 1);
    const pos = new Float32Array(nVerts * 3);
    const col = new Float32Array(nVerts * 3);
    const idx = new Uint32Array(nx * ny * 6);

    let v = 0;
    for (let j = 0; j <= ny; j++) {
      const y = y0 + (y1 - y0) * (j / ny);
      for (let i = 0; i <= nx; i++) {
        const x = x0 + (x1 - x0) * (i / nx);
        const phase = kWave * ((x - cx) * dirX + y * dirY);
        // Fenton 2nd-order Stokes sharpening for realistic crests/troughs
        const eta = amp * (Math.cos(phase) + 0.16 * Math.cos(2.0 * phase));
        pos[v * 3] = x;
        pos[v * 3 + 1] = y;
        pos[v * 3 + 2] = zWl + eta;
        const tNorm = 0.5 + 0.5 * (eta / Math.max(amp * 1.16, 1e-6));
        // Deep ocean blue trough -> bright aqua/foam crest
        col[v * 3] = (darkMode ? 0.04 : 0.06) * (1 - tNorm) + (darkMode ? 0.38 : 0.22) * tNorm;
        col[v * 3 + 1] = (darkMode ? 0.34 : 0.48) * (1 - tNorm) + (darkMode ? 0.86 : 0.82) * tNorm;
        col[v * 3 + 2] = (darkMode ? 0.68 : 0.78) * (1 - tNorm) + 0.98 * tNorm;
        v++;
      }
    }

    let p = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * (nx + 1) + i;
        const b = a + 1;
        const c = a + (nx + 1);
        const d = c + 1;
        idx[p++] = a;
        idx[p++] = b;
        idx[p++] = d;
        idx[p++] = a;
        idx[p++] = d;
        idx[p++] = c;
      }
    }
    return buildBufferGeometry(pos, undefined, idx, col);
  }, [
    visible,
    wavesPreview?.enabled,
    wavesPreview?.wavelength_m,
    wavesPreview?.wave_height_m,
    wavesPreview?.heading_deg,
    dom?.x_min,
    dom?.x_max,
    dom?.y_min,
    dom?.y_max,
    bounds,
    zWl,
    clipHalfDomain,
    ySymModel,
    darkMode,
  ]);
  useDisposeGeometries([waveGeom]);

  if (!visible || !waveGeom) return null;

  return (
    <mesh geometry={waveGeom} renderOrder={2}>
      <meshPhysicalMaterial
        color="#ffffff"
        vertexColors
        transparent
        opacity={Math.min(0.98, Math.max(0.04, opacity))}
        roughness={0.16}
        metalness={0.08}
        side={THREE.DoubleSide}
        clippingPlanes={symPlane}
        depthWrite={opacity >= 0.94}
      />
    </mesh>
  );
};

export type CameraOrientationId =
  | "iso"
  | "side"
  | "aft"
  | "plan"
  | "front"
  | "stern"
  | "section"
  | "suction"
  | "wake";

export type CameraFocusTargetId = "hull" | "stern" | "propeller" | "domain" | "subject";

const SectionClipPlaneVisual: React.FC<{
  axis: "x" | "y" | "z";
  value: number;
  bounds: [[number, number, number], [number, number, number]];
  darkMode: boolean;
}> = ({ axis, value, bounds, darkMode }) => {
  const [bMin, bMax] = bounds;
  const lx = Math.max(bMax[0] - bMin[0], 0.05);
  const ly = Math.max(bMax[1] - bMin[1], 0.05);
  const lz = Math.max(bMax[2] - bMin[2], 0.05);
  const cx = 0.5 * (bMin[0] + bMax[0]);
  const cy = 0.5 * (bMin[1] + bMax[1]);
  const cz = 0.5 * (bMin[2] + bMax[2]);

  const badgeTex = useMemo(
    () =>
      makeFlowBadgeTexture(
        `SECTION CLIP PLANE (${axis.toUpperCase()})`,
        `${axis.toUpperCase()} = ${value >= 0 ? "+" : ""}${value.toFixed(3)} m · Visual check`,
        "#f59e0b"
      ),
    [axis, value]
  );
  useEffect(() => () => badgeTex?.dispose(), [badgeTex]);

  const w = axis === "x" ? ly * 1.45 : lx * 1.18;
  const h = axis === "z" ? ly * 1.45 : lz * 1.45;
  const pos: [number, number, number] =
    axis === "x" ? [value, cy, cz] : axis === "y" ? [cx, value, cz] : [cx, cy, value];
  const rot: [number, number, number] =
    axis === "x" ? [0, Math.PI / 2, 0] : axis === "y" ? [Math.PI / 2, 0, 0] : [0, 0, 0];

  const frameGeom = useMemo(() => {
    const p = new THREE.PlaneGeometry(w, h, 1, 1);
    const eg = new THREE.EdgesGeometry(p);
    p.dispose();
    return eg;
  }, [w, h]);
  useDisposeGeometries([frameGeom]);

  const refSpan = Math.max(lx, ly, lz, 0.05);
  const bw = 0.34 * refSpan * Number(badgeTex?.userData?.widthScale ?? 1);
  const bh = 0.34 * refSpan * Number(badgeTex?.userData?.heightScale ?? 0.22);
  const badgePos: [number, number, number] =
    axis === "x"
      ? [value, bMax[1] + 0.18 * ly, bMax[2] + 0.22 * lz]
      : axis === "y"
      ? [cx, value, bMax[2] + 0.28 * lz]
      : [bMin[0], bMax[1] + 0.18 * ly, value];

  return (
    <group>
      <group position={pos} rotation={rot}>
        <mesh renderOrder={9}>
          <planeGeometry args={[w, h, 1, 1]} />
          <meshBasicMaterial
            color={darkMode ? "#f59e0b" : "#d97706"}
            transparent
            opacity={0.14}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
        <lineSegments geometry={frameGeom} renderOrder={10}>
          <lineBasicMaterial color="#f59e0b" transparent opacity={0.9} />
        </lineSegments>
      </group>
      {badgeTex && (
        <sprite position={badgePos} scale={[bw, bh, 1]} renderOrder={12}>
          <spriteMaterial map={badgeTex} transparent opacity={0.96} depthTest={false} depthWrite={false} />
        </sprite>
      )}
    </group>
  );
};

function computeBoiModelBox(
  bm: Record<string, any>,
  fallbackZ: number,
  hullSpan: number
): [[number, number, number], [number, number, number]] | null {
  if (bm.center_model && bm.size) {
    const cx = Number(bm.center_model[0] ?? 0);
    const cy = Number(bm.center_model[1] ?? 0);
    const cz = Number(bm.center_model[2] ?? fallbackZ);
    const hx = 0.5 * Math.max(Number(bm.size[0] || 0.2), 0.02);
    const hy = 0.5 * Math.max(Number(bm.size[1] || 0.2), 0.02);
    const hz = 0.5 * Math.max(Number(bm.size[2] || 0.2), 0.02);
    const yawRad = (Number(bm.yaw_deg ?? 0) * Math.PI) / 180;
    const c = Math.abs(Math.cos(yawRad));
    const s = Math.abs(Math.sin(yawRad));
    const ex = c * hx + s * hy;
    const ey = s * hx + c * hy;
    return [
      [cx - ex, cy - ey, cz - hz],
      [cx + ex, cy + ey, cz + hz],
    ];
  }
  if (bm.center_model && bm.radius !== undefined) {
    const cx = Number(bm.center_model[0] ?? 0);
    const cy = Number(bm.center_model[1] ?? 0);
    const cz = Number(bm.center_model[2] ?? fallbackZ);
    const r = Math.max(Number(bm.radius || 0.15), 0.02);
    const h = 0.5 * Math.max(Number(bm.height || 0.3), 0.02);
    const ax = String(bm.axis || "x").toLowerCase();
    const ex = ax === "x" ? h : r;
    const ey = ax === "y" ? h : r;
    const ez = ax === "z" ? h : r;
    return [
      [cx - ex, cy - ey, cz - ez],
      [cx + ex, cy + ey, cz + ez],
    ];
  }
  if (bm.apex_model) {
    const ax = Number(bm.apex_model[0] ?? 0);
    const ay = Number(bm.apex_model[1] ?? 0);
    const wLen = Math.max(Number(bm.length || hullSpan * 0.6), 0.05);
    const alphaRad = (Math.min(82, Math.max(4, Number(bm.half_angle_deg ?? 19.5))) * Math.PI) / 180;
    const halfW = wLen * Math.tan(alphaRad);
    const z0 = bm.z_range_model ? Number(bm.z_range_model[0]) : fallbackZ - 0.1 * hullSpan;
    const z1 = bm.z_range_model ? Number(bm.z_range_model[1]) : fallbackZ + 0.1 * hullSpan;
    return [
      [Math.min(ax, ax + wLen), ay - halfW, Math.min(z0, z1)],
      [Math.max(ax, ax + wLen), ay + halfW, Math.max(z0, z1)],
    ];
  }
  return null;
}

function computePerspectiveBoxFitDistance(
  boxMin: [number, number, number],
  boxMax: [number, number, number],
  tPos: [number, number, number],
  camDirOffset: [number, number, number],
  tanHalfH: number,
  tanHalfV: number,
  marginH: number = 0.82,
  marginV: number = 0.74
): { dist: number; camUp: [number, number, number] } {
  const uLen = Math.hypot(camDirOffset[0], camDirOffset[1], camDirOffset[2]) || 1;
  const ux = camDirOffset[0] / uLen;
  const uy = camDirOffset[1] / uLen;
  const uz = camDirOffset[2] / uLen;

  // World up = +Z unless viewing almost straight down Z (plan view)
  const wUp: [number, number, number] = Math.abs(uz) > 0.96 ? [0, 1, 0] : [0, 0, 1];
  // Camera right = normalize(wUp x u)
  let rx = wUp[1] * uz - wUp[2] * uy;
  let ry = wUp[2] * ux - wUp[0] * uz;
  let rz = wUp[0] * uy - wUp[1] * ux;
  const rLen = Math.hypot(rx, ry, rz) || 1;
  rx /= rLen;
  ry /= rLen;
  rz /= rLen;

  // Camera up = u x r
  const vx = uy * rz - uz * ry;
  const vy = uz * rx - ux * rz;
  const vz = ux * ry - uy * rx;

  const effTanH = Math.max(tanHalfH * marginH, 0.08);
  const effTanV = Math.max(tanHalfV * marginV, 0.08);
  let reqDist = 0.01;

  for (let ix = 0; ix < 2; ix++) {
    const px = (ix === 0 ? boxMin[0] : boxMax[0]) - tPos[0];
    for (let iy = 0; iy < 2; iy++) {
      const py = (iy === 0 ? boxMin[1] : boxMax[1]) - tPos[1];
      for (let iz = 0; iz < 2; iz++) {
        const pz = (iz === 0 ? boxMin[2] : boxMax[2]) - tPos[2];
        const zDepth = px * ux + py * uy + pz * uz;
        const hProj = Math.abs(px * rx + py * ry + pz * rz);
        const vProj = Math.abs(px * vx + py * vy + pz * vz);
        const dCorner = zDepth + Math.max(hProj / effTanH, vProj / effTanV);
        if (dCorner > reqDist) reqDist = dCorner;
      }
    }
  }
  return { dist: reqDist, camUp: [vx, vy, vz] };
}

const CameraRig: React.FC<{
  presetTick: { orientation: CameraOrientationId; target: CameraFocusTargetId; seq: number };
  hullKey: string;
  bounds: [[number, number, number], [number, number, number]] | null;
  domBounds?: Record<string, number> | null;
  activeBoiMeta?: Record<string, any> | null;
  allBoisMeta?: Array<Record<string, any>>;
  boiFocusSingle?: boolean;
  activeSubject?: InspectorSubjectId | null;
  rotorOrigin: [number, number, number] | null;
  diskOrigin?: [number, number, number] | null;
  rotorDiam: number;
  wakeOrigin?: [number, number, number] | null;
  wakeDiam?: number;
  isTwin: boolean;
  ySymModel: number;
  resetBoxSigSeq?: number;
  controlsRef: React.MutableRefObject<any>;
}> = ({
  presetTick,
  hullKey,
  bounds,
  domBounds = null,
  activeBoiMeta = null,
  allBoisMeta = [],
  boiFocusSingle = false,
  activeSubject = null,
  rotorOrigin,
  diskOrigin = null,
  rotorDiam,
  wakeOrigin = null,
  wakeDiam = 0.2,
  isTwin,
  ySymModel,
  resetBoxSigSeq = 0,
  controlsRef,
}) => {
  const { camera, size } = useThree();
  const latestGeomRef = useRef({
    bounds,
    domBounds,
    activeBoiMeta,
    allBoisMeta,
    boiFocusSingle,
    activeSubject,
    rotorOrigin,
    diskOrigin,
    rotorDiam,
    wakeOrigin,
    wakeDiam,
    isTwin,
    ySymModel,
  });
  latestGeomRef.current = {
    bounds,
    domBounds,
    activeBoiMeta,
    allBoisMeta,
    boiFocusSingle,
    activeSubject,
    rotorOrigin,
    diskOrigin,
    rotorDiam,
    wakeOrigin,
    wakeDiam,
    isTwin,
    ySymModel,
  };
  const fittedHullKeyRef = useRef<string>("");
  const lastSeqRef = useRef<number>(0);
  const lastAspectBucketRef = useRef<number>(0);
  const lastTargetBoxSigRef = useRef<string>("");
  const lastFittedBoundsRef = useRef<{ span: number; cx: number; cy: number; cz: number } | null>(null);

  useEffect(() => {
    camera.up.set(0, 0, 1);
  }, [camera]);

  useEffect(() => {
    lastTargetBoxSigRef.current = "";
  }, [resetBoxSigSeq]);

  const boundsSignature = bounds
    ? `${bounds[0][0].toFixed(4)},${bounds[0][1].toFixed(4)},${bounds[0][2].toFixed(4)}:${bounds[1][0].toFixed(4)},${bounds[1][1].toFixed(4)},${bounds[1][2].toFixed(4)}`
    : "";
  const domSignature = domBounds
    ? `${Number(domBounds.x_min ?? 0).toFixed(2)},${Number(domBounds.x_max ?? 0).toFixed(2)},${Number(domBounds.y_min ?? 0).toFixed(2)},${Number(domBounds.y_max ?? 0).toFixed(2)},${Number(domBounds.z_min ?? 0).toFixed(2)},${Number(domBounds.z_max ?? 0).toFixed(2)}`
    : "";
  const aspectBucket = Math.round((size.width / Math.max(size.height, 1)) * 20) / 20;

  useEffect(() => {
    const cur = latestGeomRef.current;
    if (!cur.bounds) return;

    const [bMin, bMax] = cur.bounds;
    const cx = 0.5 * (bMin[0] + bMax[0]);
    const cy = 0.5 * (bMin[1] + bMax[1]);
    const cz = 0.5 * (bMin[2] + bMax[2]);
    const hullSpan = Math.max(bMax[0] - bMin[0], bMax[1] - bMin[1], bMax[2] - bMin[2], 0.002);

    const prevFit = lastFittedBoundsRef.current;
    const spanRatio = prevFit ? hullSpan / Math.max(prevFit.span, 1e-6) : 1;
    const centerShift = prevFit ? Math.hypot(cx - prevFit.cx, cy - prevFit.cy, cz - prevFit.cz) : 0;
    const boundsShiftedDrastically =
      !prevFit || spanRatio > 1.35 || spanRatio < 0.74 || centerShift > 0.45 * Math.max(hullSpan, prevFit.span);

    const targetBoxSig =
      presetTick.target === "domain" || (presetTick.target === "subject" && cur.activeSubject === "flow_domain")
        ? `dom:${domSignature}`
        : "";
    const targetBoxChanged = Boolean(targetBoxSig) && targetBoxSig !== lastTargetBoxSigRef.current;
    const aspectChanged = aspectBucket !== lastAspectBucketRef.current && lastAspectBucketRef.current > 0;
    const seqChanged = presetTick.seq !== lastSeqRef.current;
    const hullChanged = Boolean(hullKey) && hullKey !== fittedHullKeyRef.current;
    if (!seqChanged && !hullChanged && !boundsShiftedDrastically && !targetBoxChanged && !aspectChanged) {
      return;
    }
    lastSeqRef.current = presetTick.seq;
    lastAspectBucketRef.current = aspectBucket;
    lastTargetBoxSigRef.current = targetBoxSig;
    if (hullKey) fittedHullKeyRef.current = hullKey;
    lastFittedBoundsRef.current = { span: hullSpan, cx, cy, cz };

    const rOrig = cur.rotorOrigin || cur.diskOrigin;
    const rDiam = Math.max(cur.rotorDiam || hullSpan * 0.06, 0.002);
    const twin = cur.isTwin;
    const ySym = cur.ySymModel;
    const lx = Math.max(bMax[0] - bMin[0], 0.002);
    const lz = Math.max(bMax[2] - bMin[2], 0.002);

    const persp = camera as THREE.PerspectiveCamera;
    const liveAspect = size.width > 0 && size.height > 0 ? size.width / size.height : persp.aspect || 1.2;
    const aspect = Math.max(liveAspect, 0.42);
    const tanHalfV = Math.tan(((persp.fov || 38) * Math.PI) / 360);
    const tanHalfH = tanHalfV * aspect;

    let effTargetMode: CameraFocusTargetId = presetTick.target;
    if (effTargetMode === "subject") {
      if (cur.activeSubject === "flow_domain" && cur.domBounds) {
        effTargetMode = "domain";
      } else if (
        cur.activeSubject === "propeller" ||
        cur.activeSubject === "propulsor" ||
        cur.activeSubject === "blade_sections" ||
        cur.activeSubject === "parametric_curves" ||
        cur.activeSubject === "propulsor_verification"
      ) {
        effTargetMode = rOrig ? "propeller" : "stern";
      } else if (cur.activeSubject === "appendages") {
        effTargetMode = "stern";
      }
    }

    let tPos: [number, number, number] = [cx - hullSpan * 0.02, cy, cz];
    let effSpan = hullSpan;
    let tighterFit = false;
    let fitBox3D: [[number, number, number], [number, number, number]] | null = [bMin, bMax];

    if (effTargetMode === "propeller" && rOrig) {
      fitBox3D = null;
      const isHullPropSub = cur.activeSubject === "propeller";
      const tY = twin ? ySym : rOrig[1];
      const halfExtent = twin ? Math.abs(rOrig[1] - ySym) + 0.78 * rDiam : 1.02 * rDiam;
      const minPropContext = isHullPropSub ? Math.max(rDiam * 3.6, hullSpan * 0.14) : rDiam * 2.15;
      effSpan = Math.max(
        (halfExtent / Math.min(tanHalfH, tanHalfV)) * (isHullPropSub ? 1.15 : 0.85),
        minPropContext,
        hullSpan * 0.03
      );
      tPos = isHullPropSub
        ? [rOrig[0] - 0.25 * rDiam, tY, rOrig[2] + 0.12 * rDiam]
        : [rOrig[0], tY, rOrig[2]];
      tighterFit = true;
    } else if (effTargetMode === "stern") {
      fitBox3D = null;
      const sternX = rOrig ? rOrig[0] - 0.08 * lx : bMax[0] - 0.14 * lx;
      const sternY = rOrig ? (twin ? ySym : rOrig[1]) : ySym;
      const sternZ = rOrig ? rOrig[2] + 0.1 * lz : cz;
      tPos = [sternX, sternY, sternZ];
      effSpan = Math.max(lx * 0.34, rDiam * 3.1, hullSpan * 0.22);
      tighterFit = true;
    } else if (effTargetMode === "domain" && cur.domBounds) {
      const d = cur.domBounds;
      const dMin: [number, number, number] = [Number(d.x_min), Number(d.y_min), Number(d.z_min)];
      const dMax: [number, number, number] = [Number(d.x_max), Number(d.y_max), Number(d.z_max)];
      tPos = [0.5 * (dMin[0] + dMax[0]), 0.5 * (dMin[1] + dMax[1]), 0.5 * (dMin[2] + dMax[2])];
      effSpan = Math.max(dMax[0] - dMin[0], dMax[1] - dMin[1], dMax[2] - dMin[2], hullSpan * 1.1);
      fitBox3D = [dMin, dMax];
    } else if (effTargetMode === "subject" && (cur.activeBoiMeta || (cur.activeSubject === "refinements" && cur.allBoisMeta && cur.allBoisMeta.length > 0))) {
      const listToFit =
        cur.boiFocusSingle && cur.activeBoiMeta
          ? [cur.activeBoiMeta]
          : cur.allBoisMeta && cur.allBoisMeta.length > 0
          ? cur.allBoisMeta
          : cur.activeBoiMeta
          ? [cur.activeBoiMeta]
          : [];
      let uMin: [number, number, number] | null = cur.boiFocusSingle ? null : [...bMin];
      let uMax: [number, number, number] | null = cur.boiFocusSingle ? null : [...bMax];
      for (const bm of listToFit) {
        const bb = computeBoiModelBox(bm, cz, hullSpan);
        if (!bb) continue;
        if (!uMin || !uMax) {
          uMin = [...bb[0]];
          uMax = [...bb[1]];
        } else {
          uMin = [Math.min(uMin[0], bb[0][0]), Math.min(uMin[1], bb[0][1]), Math.min(uMin[2], bb[0][2])];
          uMax = [Math.max(uMax[0], bb[1][0]), Math.max(uMax[1], bb[1][1]), Math.max(uMax[2], bb[1][2])];
        }
      }
      if (uMin && uMax) {
        tPos = [0.5 * (uMin[0] + uMax[0]), 0.5 * (uMin[1] + uMax[1]), 0.5 * (uMin[2] + uMax[2])];
        effSpan = Math.max(uMax[0] - uMin[0], uMax[1] - uMin[1], uMax[2] - uMin[2], hullSpan * 0.25);
        fitBox3D = [uMin, uMax];
      }
    } else if (presetTick.orientation === "wake") {
      fitBox3D = null;
      const wOrig = cur.wakeOrigin || rOrig || [bMax[0], cy, cz];
      const wD = Math.max(cur.wakeDiam || rDiam || hullSpan * 0.05, hullSpan * 0.035);
      effSpan = Math.max(wD * 3.1, hullSpan * 0.14);
      tPos = [wOrig[0] + 0.12 * wD, wOrig[1], wOrig[2]];
      tighterFit = true;
    }

    const ori = presetTick.orientation;
    let dirVec: [number, number, number] = [-0.58, 0.94, 0.38];
    if (ori === "side") {
      dirVec = [0, 1.38, 0.10];
    } else if (ori === "front") {
      dirVec = [-1.32, 0.16, 0.14];
    } else if (ori === "aft") {
      dirVec = [1.32, 0.06, 0.10];
    } else if (ori === "plan") {
      dirVec = [0, -0.005, 1.65];
    } else if (ori === "stern") {
      dirVec = [0.92, twin ? 0.72 : 0.64, 0.34];
    } else if (ori === "suction") {
      dirVec = [-0.78, 1.05, 0.20];
    } else if (ori === "wake") {
      dirVec = [1.25, 0.70, 0.25];
    } else if (ori === "section") {
      dirVec = [0.52, 1.10, 0.34];
    }
    const dirNorm = Math.hypot(dirVec[0], dirVec[1], dirVec[2]) || 1;
    const unitDir: [number, number, number] = [dirVec[0] / dirNorm, dirVec[1] / dirNorm, dirVec[2] / dirNorm];

    let camDist: number;
    let finalTarget: [number, number, number] = [...tPos];
    if (fitBox3D) {
      // Exact 8-corner perspective fit with extra clearance for top toolbar & bottom HUD pills
      const isBoxOverlay = effTargetMode === "domain" || effTargetMode === "subject";
      const { dist, camUp } = computePerspectiveBoxFitDistance(
        fitBox3D[0],
        fitBox3D[1],
        tPos,
        unitDir,
        tanHalfH,
        tanHalfV,
        isBoxOverlay ? 0.72 : 0.84,
        isBoxOverlay ? 0.56 : 0.76
      );
      camDist = dist;
      // Bias target slightly along +camUp so the top toolbar never clips top edges and bottom corners stay clear
      const topBias = dist * tanHalfV * (isBoxOverlay ? 0.025 : 0.03);
      finalTarget = [
        tPos[0] + camUp[0] * topBias,
        tPos[1] + camUp[1] * topBias,
        tPos[2] + camUp[2] * topBias,
      ];
    } else {
      const fitScale = tighterFit
        ? Math.min(1.65, Math.max(0.82, 1.15 / Math.max(aspect, 0.44)))
        : Math.min(2.15, Math.max(0.92, 1.46 / Math.max(aspect, 0.42)));
      camDist = effSpan * fitScale * dirNorm;
    }

    camera.position.set(
      finalTarget[0] + unitDir[0] * camDist,
      finalTarget[1] + unitDir[1] * camDist,
      finalTarget[2] + unitDir[2] * camDist
    );

    camera.near = Math.max(Math.min(effSpan, hullSpan) * 0.0008, 0.0001);
    camera.far = Math.max(Math.max(effSpan, hullSpan, camDist) * 45.0, 500.0);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.set(finalTarget[0], finalTarget[1], finalTarget[2]);
      controlsRef.current.update();
    }
  }, [presetTick.seq, hullKey, boundsSignature, domSignature, aspectBucket, camera, controlsRef]);

  return null;
};

const WaterplaneActor: React.FC<{
  wpX: number;
  wpY: number;
  wpW: number;
  wpH: number;
  zWl: number;
  wlOp: number;
  symPlane: THREE.Plane[];
  darkMode: boolean;
}> = ({ wpX, wpY, wpW, wpH, zWl, wlOp, symPlane, darkMode }) => {
  const { edgesGeom, gridGeom } = useMemo(() => {
    const plane = new THREE.PlaneGeometry(wpW, wpH, 1, 1);
    const eg = new THREE.EdgesGeometry(plane);
    plane.dispose();

    const nx = 10;
    const ny = 6;
    const pts: number[] = [];
    for (let i = 1; i < nx; i++) {
      const x = -0.5 * wpW + (wpW * i) / nx;
      pts.push(x, -0.5 * wpH, 0, x, 0.5 * wpH, 0);
    }
    for (let j = 1; j < ny; j++) {
      const y = -0.5 * wpH + (wpH * j) / ny;
      pts.push(-0.5 * wpW, y, 0, 0.5 * wpW, y, 0);
    }
    const gg = new THREE.BufferGeometry();
    gg.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return { edgesGeom: eg, gridGeom: gg };
  }, [wpW, wpH]);
  useDisposeGeometries([edgesGeom, gridGeom]);

  return (
    <group position={[wpX, wpY, zWl]}>
      <mesh renderOrder={1}>
        <planeGeometry args={[wpW, wpH, 1, 1]} />
        <meshPhysicalMaterial
          color={darkMode ? "#0369a1" : "#0284c7"}
          transparent
          opacity={Math.min(0.85, Math.max(0.04, wlOp))}
          roughness={0.18}
          metalness={0.08}
          side={THREE.DoubleSide}
          clippingPlanes={symPlane}
          depthWrite={wlOp >= 0.94}
          polygonOffset
          polygonOffsetFactor={2}
          polygonOffsetUnits={2}
        />
      </mesh>
      <lineSegments geometry={edgesGeom} position={[0, 0, 0.0005]} renderOrder={3}>
        <lineBasicMaterial
          color={darkMode ? "#38bdf8" : "#0369a1"}
          transparent
          opacity={Math.min(0.95, Math.max(0.35, wlOp * 2.2))}
          clippingPlanes={symPlane}
        />
      </lineSegments>
      <lineSegments geometry={gridGeom} position={[0, 0, 0.0004]} renderOrder={2}>
        <lineBasicMaterial
          color={darkMode ? "#7dd3fc" : "#075985"}
          transparent
          opacity={Math.min(0.7, Math.max(0.22, wlOp * 1.45))}
          clippingPlanes={symPlane}
        />
      </lineSegments>
    </group>
  );
};

const HullSceneActors: React.FC<{
  hullScene: DecodedHRBS | null;
  sceneOverlays?: Record<string, any>;
  has3DRotor: boolean;
  clipHalfDomain: boolean;
  ySymModel: number;
  hideSolidHull: boolean;
  dimForMeshOverlay: boolean;
  zWl: number;
  sectionClip?: { enabled: boolean; axis: "x" | "y" | "z"; value: number } | null;
  pickFacesMode: boolean;
  measureMode: boolean;
  selectedFaceIdx: number | null;
  onPickFace: (idx: number) => void;
  onMeasurePoint: (pt: [number, number, number]) => void;
  onSelectBoi?: (name: string) => void;
  liveDragDelta?: { kind: "boi" | "disk"; name: string; delta: [number, number, number] } | null;
  canSelectBoisIn3D?: boolean;
  hideSymmetryFill?: boolean;
  hiddenBois?: Record<string, boolean>;
  layers: Record<string, boolean>;
  opacities: Record<string, number>;
  darkMode: boolean;
}> = ({
  hullScene,
  sceneOverlays,
  has3DRotor,
  clipHalfDomain,
  ySymModel,
  hideSolidHull,
  dimForMeshOverlay,
  zWl,
  sectionClip = null,
  pickFacesMode,
  measureMode,
  selectedFaceIdx,
  onPickFace,
  onMeasurePoint,
  onSelectBoi,
  liveDragDelta,
  canSelectBoisIn3D = false,
  hideSymmetryFill = false,
  hiddenBois = {},
  layers,
  opacities,
  darkMode,
}) => {
  const meta = hullScene?.meta;
  const bufs = hullScene?.buffers || EMPTY_HRBS_BUFFERS;

  // Crease-split (28°) BufferGeometry built ONCE per loaded hull mesh (zero CPU rebuilds when scrubbing zWl!)
  const fullGeom = useMemo(() => {
    const pos = bufs["full_positions"] as Float32Array | undefined;
    const nrm = bufs["full_normals"] as Float32Array | undefined;
    const idx = bufs["full_indices"] as Uint32Array | undefined;
    if (!pos || !idx) return null;
    return buildBufferGeometry(pos, nrm, idx);
  }, [bufs]);

  const hullDepth = useMemo(() => {
    if (!meta?.bounds) return 0.25;
    const [bMin, bMax] = meta.bounds as [[number, number, number], [number, number, number]];
    return Math.max(bMax[2] - bMin[2], 0.05);
  }, [meta]);

  const bootHalf = Math.max(0.0045 * hullDepth, 0.0004);
  const symPlane = useMemo(
    () => (clipHalfDomain ? [new THREE.Plane(new THREE.Vector3(0, 1, 0), -(ySymModel - 1e-4))] : []),
    [clipHalfDomain, ySymModel]
  );

  const extraSectionPlanes = useMemo(() => {
    if (!sectionClip?.enabled) return [];
    const v = Number(sectionClip.value);
    if (!Number.isFinite(v)) return [];
    if (sectionClip.axis === "x") return [new THREE.Plane(new THREE.Vector3(-1, 0, 0), v)];
    if (sectionClip.axis === "y") return [new THREE.Plane(new THREE.Vector3(0, -1, 0), v)];
    return [new THREE.Plane(new THREE.Vector3(0, 0, -1), v)];
  }, [sectionClip?.enabled, sectionClip?.axis, sectionClip?.value]);

  const wetPlanes = useMemo(
    () => [new THREE.Plane(new THREE.Vector3(0, 0, -1), zWl - bootHalf), ...symPlane, ...extraSectionPlanes],
    [zWl, bootHalf, symPlane, extraSectionPlanes]
  );
  const dryPlanes = useMemo(
    () => [new THREE.Plane(new THREE.Vector3(0, 0, 1), -(zWl + bootHalf)), ...symPlane, ...extraSectionPlanes],
    [zWl, bootHalf, symPlane, extraSectionPlanes]
  );
  const bootPlanes = useMemo(
    () => [
      new THREE.Plane(new THREE.Vector3(0, 0, -1), zWl + bootHalf),
      new THREE.Plane(new THREE.Vector3(0, 0, 1), -(zWl - bootHalf)),
      ...symPlane,
      ...extraSectionPlanes,
    ],
    [zWl, bootHalf, symPlane, extraSectionPlanes]
  );

  const cadGeom = useMemo(() => {
    if (!pickFacesMode) return null;
    const pos = bufs["cad_positions"] as Float32Array | undefined;
    const nrm = bufs["cad_normals"] as Float32Array | undefined;
    const idx = bufs["cad_indices"] as Uint32Array | undefined;
    const triFaceIds = bufs["cad_tri_face_ids"] as Uint32Array | undefined;
    if (!pos || !idx || !triFaceIds) return null;

    const expPos = new Float32Array(idx.length * 3);
    const expNrm = new Float32Array(idx.length * 3);
    const expCol = new Float32Array(idx.length * 3);
    const facesMeta: Array<Record<string, any>> = meta?.faces || [];
    const roleByIdx = new Map<number, string>();
    for (const fm of facesMeta) {
      roleByIdx.set(fm.index, fm.group !== "ship" ? fm.group : fm.role);
    }

    for (let t = 0; t < idx.length / 3; t++) {
      const fId = triFaceIds[t];
      const role = roleByIdx.get(fId) || "ship";
      let r = 0.22,
        g = 0.42,
        b = 0.68;
      if (fId === selectedFaceIdx) {
        r = 0.96;
        g = 0.62;
        b = 0.05;
      } else if (role === "transom") {
        r = 0.88;
        g = 0.28;
        b = 0.24;
      } else if (role === "deck") {
        r = 0.16;
        g = 0.64;
        b = 0.45;
      } else if (role === "centre plane") {
        r = 0.55;
        g = 0.62;
        b = 0.72;
      }
      for (let k = 0; k < 3; k++) {
        const vi = idx[t * 3 + k];
        const dst = (t * 3 + k) * 3;
        expPos[dst] = pos[vi * 3];
        expPos[dst + 1] = pos[vi * 3 + 1];
        expPos[dst + 2] = pos[vi * 3 + 2];
        if (nrm) {
          expNrm[dst] = nrm[vi * 3];
          expNrm[dst + 1] = nrm[vi * 3 + 1];
          expNrm[dst + 2] = nrm[vi * 3 + 2];
        }
        expCol[dst] = r;
        expCol[dst + 1] = g;
        expCol[dst + 2] = b;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(expPos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(expNrm, 3));
    g.setAttribute("color", new THREE.BufferAttribute(expCol, 3));
    return g;
  }, [pickFacesMode, bufs, meta, selectedFaceIdx]);
  useDisposeGeometries([fullGeom, cadGeom]);

  if (!meta?.loaded) return null;

  const [bMin, bMax] = meta.bounds as [[number, number, number], [number, number, number]];
  const lx = Math.max(bMax[0] - bMin[0], 1.0);
  const ly = Math.max(bMax[1] - bMin[1], 0.4 * lx);
  const cx = 0.5 * (bMin[0] + bMax[0]);
  const dom = sceneOverlays?.domain_model || meta.domain_model;
  const boisList: Array<Record<string, any>> = sceneOverlays?.bois || meta.bois || [];
  const boiSelected = sceneOverlays?.boi_selected ?? meta.boi_selected;
  const disksList: Array<Record<string, any>> = sceneOverlays?.propeller_disks || meta.propeller_disks || [];

  const handleSurfaceClick = (e: ThreeEvent<MouseEvent>) => {
    if (measureMode) {
      e.stopPropagation();
      onMeasurePoint([e.point.x, e.point.y, e.point.z]);
      return;
    }
    if (!pickFacesMode) return;
    e.stopPropagation();
    const triIdx = e.faceIndex;
    const triFaceIds = bufs["cad_tri_face_ids"] as Uint32Array | undefined;
    if (triIdx !== undefined && triIdx !== null && triFaceIds && triIdx < triFaceIds.length) {
      onPickFace(triFaceIds[triIdx]);
    }
  };

  const hullOp = dimForMeshOverlay ? Math.min(opacities.hull ?? 1.0, 0.52) : (opacities.hull ?? 1.0);
  const hullTrans = hullOp < 0.99;
  const hullDepthW = hullOp >= 0.92;
  const wlOp = opacities.waterline ?? 0.32;
  const domOp = opacities.domain ?? 0.62;
  const boiOp = opacities.bois ?? 0.24;
  const diskOp = opacities.disks ?? 0.5;

  return (
    <group>
      {sectionClip?.enabled && (
        <SectionClipPlaneVisual
          axis={sectionClip.axis}
          value={sectionClip.value}
          bounds={[bMin, bMax]}
          darkMode={darkMode}
        />
      )}
      {/* Razor-Sharp Hardware-Clipped Hull Solid: Antifouling Red Wetted + White Boot-Top + Navy/Silver Dry Topsides */}
      {layers.hull && !hideSolidHull && !pickFacesMode && fullGeom && (
        <>
          <mesh geometry={fullGeom} castShadow={!hullTrans} receiveShadow onClick={measureMode ? handleSurfaceClick : undefined}>
            <meshStandardMaterial
              key={`hull-wet-${hullTrans ? "tr" : "op"}`}
              color={dimForMeshOverlay ? "#94a3b8" : "#37749a"}
              metalness={0.18}
              roughness={0.44}
              transparent={hullTrans}
              opacity={hullOp}
              depthWrite={hullDepthW}
              side={THREE.DoubleSide}
              clippingPlanes={wetPlanes}
              polygonOffset={dimForMeshOverlay}
              polygonOffsetFactor={dimForMeshOverlay ? 2 : 0}
              polygonOffsetUnits={dimForMeshOverlay ? 2 : 0}
            />
          </mesh>

          <mesh geometry={fullGeom} castShadow={!hullTrans} receiveShadow onClick={measureMode ? handleSurfaceClick : undefined}>
            <meshStandardMaterial
              key={`hull-dry-${hullTrans ? "tr" : "op"}`}
              color={dimForMeshOverlay ? (darkMode ? "#475569" : "#cbd5e1") : darkMode ? "#cbd5e1" : "#667e92"}
              metalness={0.28}
              roughness={0.46}
              transparent={hullTrans}
              opacity={hullOp}
              depthWrite={hullDepthW}
              side={THREE.DoubleSide}
              clippingPlanes={dryPlanes}
              polygonOffset={dimForMeshOverlay}
              polygonOffsetFactor={dimForMeshOverlay ? 2 : 0}
              polygonOffsetUnits={dimForMeshOverlay ? 2 : 0}
            />
          </mesh>

          {!dimForMeshOverlay && hullOp > 0.12 && (
            <mesh geometry={fullGeom}>
              <meshBasicMaterial
                key={`hull-boot-${hullTrans ? "tr" : "op"}`}
                color="#ffffff"
                transparent={hullTrans}
                opacity={hullOp}
                depthWrite={hullDepthW}
                side={THREE.DoubleSide}
                clippingPlanes={bootPlanes}
                polygonOffset
                polygonOffsetFactor={-2}
                polygonOffsetUnits={-2}
              />
            </mesh>
          )}
        </>
      )}

      {/* Pickable B-Rep CAD Faces */}
      {layers.hull && pickFacesMode && cadGeom && (
        <mesh geometry={cadGeom} onClick={handleSurfaceClick}>
          <meshStandardMaterial
            key={`cad-faces-${hullTrans ? "tr" : "op"}`}
            vertexColors
            metalness={0.2}
            roughness={0.48}
            transparent={hullTrans}
            opacity={hullOp}
            depthWrite={hullDepthW}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}

      {/* Translucent Higher-Contrast Still-Water Plane at z = zWl (Sized strictly to Half-Domain y>=ySym or Full-Domain!) */}
      {layers.waterline && (() => {
        const wpX = dom ? 0.5 * (dom.x_min + dom.x_max) : cx;
        const wpW = dom ? Math.max(dom.x_max - dom.x_min, lx * 1.5) : lx * 2.8;
        const wpY = dom
          ? 0.5 * (dom.y_min + dom.y_max)
          : clipHalfDomain
          ? ySymModel + 0.5 * Math.max(ly * 2.25, lx * 0.7)
          : ySymModel;
        const wpH = dom
          ? Math.max(dom.y_max - dom.y_min, ly * 0.6)
          : clipHalfDomain
          ? Math.max(ly * 2.25, lx * 0.7)
          : Math.max(ly * 4.5, lx * 1.4);
        return (
          <WaterplaneActor
            wpX={wpX}
            wpY={wpY}
            wpW={wpW}
            wpH={wpH}
            zWl={zWl}
            wlOp={wlOp}
            symPlane={symPlane}
            darkMode={darkMode}
          />
        );
      })()}

      {/* Domain Bounding Box (Clean CAD Perimeter Edges) + Half-Domain Symmetry Midplane (y = y_min) Highlight */}
      {layers.domain && dom && (
        <>
          <DomainBoxEdges dom={dom} opacity={domOp} darkMode={darkMode} />
          {clipHalfDomain && (
            <group
              position={[
                0.5 * (dom.x_min + dom.x_max),
                dom.y_min,
                0.5 * (dom.z_min + dom.z_max),
              ]}
              rotation={[Math.PI / 2, 0, 0]}
            >
              {!hideSymmetryFill && (
                <mesh renderOrder={2}>
                  <planeGeometry args={[dom.x_max - dom.x_min, dom.z_max - dom.z_min, 1, 1]} />
                  <meshBasicMaterial
                    color="#10b981"
                    transparent
                    opacity={Math.min(0.65, domOp * (darkMode ? 0.2 : 0.16))}
                    side={THREE.DoubleSide}
                    depthWrite={false}
                  />
                </mesh>
              )}
              <mesh renderOrder={3}>
                <planeGeometry args={[dom.x_max - dom.x_min, dom.z_max - dom.z_min, 6, 3]} />
                <meshBasicMaterial color="#10b981" wireframe transparent opacity={Math.min(0.9, domOp * 0.56)} />
              </mesh>
            </group>
          )}
        </>
      )}

      {/* Volumetric Translucent Glass-Shaded Bodies of Influence (BOI: Box, Cylinder, and Kelvin Wedge) with Crisp Perimeter Edges */}
      {layers.bois &&
        boisList.map((b: any) => {
          if (hiddenBois[String(b.name)]) return null;
          const isSel = b.name === boiSelected;
          const dragOff =
            liveDragDelta && liveDragDelta.kind === "boi" && liveDragDelta.name === b.name
              ? liveDragDelta.delta
              : null;
          return (
            <BoiVolumeActor
              key={b.name}
              boi={b}
              isSelected={isSel}
              meshEnabled={b.enabled !== false}
              baseOpacity={boiOp}
              symPlane={symPlane}
              darkMode={darkMode}
              dragOffset={dragOff}
              canClickSelect={Boolean(canSelectBoisIn3D && !pickFacesMode && !measureMode)}
              onSelectBoi={onSelectBoi}
            />
          );
        })}

      {/* 3D CFD Actuator / Wake-Sampling Disk + Hub + Slipstream Thrust Arrow */}
      {layers.disks &&
        (!has3DRotor || !layers.rotor) &&
        disksList.map((d: any, idx: number) => {
          const basePos = d.model as [number, number, number];
          const diskOff =
            liveDragDelta && liveDragDelta.kind === "disk" && idx === 0
              ? liveDragDelta.delta
              : ([0, 0, 0] as [number, number, number]);
          const effPos: [number, number, number] = [
            basePos[0] + diskOff[0],
            basePos[1] + diskOff[1],
            basePos[2] + diskOff[2],
          ];
          const rOuter = Math.max(0.5 * Number(d.diameter || 0.2), 0.008);
          const rHub = Math.max(0.5 * Number(d.hub_diameter || 0.036), 0.002);
          const hubOp = Math.min(1.0, diskOp * 1.45);
          return (
            <group key={`${d.name}-${idx}`} position={effPos} onClick={measureMode ? handleSurfaceClick : undefined}>
              <mesh rotation={[0, Math.PI / 2, 0]} renderOrder={5}>
                <ringGeometry args={[rHub, rOuter, 48]} />
                <meshPhysicalMaterial
                  color="#f59e0b"
                  transparent
                  opacity={diskOp}
                  roughness={0.25}
                  metalness={0.18}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
              <mesh rotation={[0, 0, Math.PI / 2]} renderOrder={6}>
                <cylinderGeometry args={[rHub, rHub, 0.36 * rOuter, 24]} />
                <meshStandardMaterial color="#b45309" metalness={0.62} roughness={0.32} transparent={hubOp < 0.99} opacity={hubOp} />
              </mesh>
              {/* Axial Slipstream / Thrust Vector Arrow (+x aft jet) */}
              <mesh position={[0.38 * rOuter, 0, 0]} rotation={[0, 0, -Math.PI / 2]} renderOrder={6}>
                <coneGeometry args={[0.14 * rOuter, 0.32 * rOuter, 18]} />
                <meshStandardMaterial color="#10b981" emissive="#059669" emissiveIntensity={0.25} transparent={hubOp < 0.99} opacity={hubOp} />
              </mesh>
            </group>
          );
        })}
    </group>
  );
};

const PROPFORGE_GLSL_VERT = /* glsl */ `
attribute float aScalar;
attribute float aPatchId;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vScalar;
varying float vPatchId;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vScalar = aScalar;
  vPatchId = aPatchId;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const PROPFORGE_GLSL_FRAG = /* glsl */ `
uniform int uShaderMode;
uniform float uScalarMin;
uniform float uScalarMax;
uniform float uZebraFreq;
uniform float uOpacity;
uniform int uClipEnabled;
uniform int uClipAxis;
uniform float uClipValue;
uniform vec3 uSpinOrigin;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vScalar;
varying float vPatchId;

vec3 curvatureRamp(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.08, 0.22, 0.55);
  vec3 c1 = vec3(0.02, 0.68, 0.87);
  vec3 c2 = vec3(0.12, 0.78, 0.42);
  vec3 c3 = vec3(0.94, 0.62, 0.08);
  vec3 c4 = vec3(0.86, 0.15, 0.15);
  if (x < 0.25) return mix(c0, c1, x / 0.25);
  if (x < 0.50) return mix(c1, c2, (x - 0.25) / 0.25);
  if (x < 0.75) return mix(c2, c3, (x - 0.50) / 0.25);
  return mix(c3, c4, (x - 0.75) / 0.25);
}

vec3 semanticPatchColor(int pid) {
  if (pid == 0) return vec3(0.22, 0.74, 0.97); // blade_suction
  if (pid == 1) return vec3(0.96, 0.62, 0.04); // blade_pressure
  if (pid == 2) return vec3(0.94, 0.27, 0.27); // blade_le
  if (pid == 3) return vec3(0.66, 0.33, 0.97); // blade_te
  if (pid == 4) return vec3(0.06, 0.73, 0.51); // blade_tip
  if (pid == 5) return vec3(0.93, 0.28, 0.60); // root_fillet
  if (pid == 6) return vec3(0.42, 0.49, 0.58); // hub
  return vec3(0.08, 0.72, 0.65);               // duct / other
}

void main() {
  if (uClipEnabled == 1) {
    if (uClipAxis == 0) {
      if (vWorldPos.x > uClipValue) discard;
    } else {
      float rCyl = length(vWorldPos.yz - uSpinOrigin.yz);
      if (rCyl > uClipValue) discard;
    }
  }

  vec3 N = normalize(vWorldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 L1 = normalize(vec3(0.55, 0.48, 0.68));
  vec3 L2 = normalize(vec3(-0.62, -0.35, 0.50));
  float diff = 0.28 + 0.54 * max(dot(N, L1), 0.0) + 0.22 * max(dot(N, L2), 0.0);
  vec3 H1 = normalize(L1 + V);
  float spec = pow(max(dot(N, H1), 0.0), 48.0);
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  vec3 baseCol = vec3(0.78, 0.59, 0.24);

  if (uShaderMode == 0) {
    // 1A. CAD Metallic Cu3 Ni-Al-Bronze
    baseCol = vec3(0.80, 0.59, 0.25) * diff + vec3(1.0, 0.91, 0.72) * (0.48 * spec + 0.16 * fresnel);
  } else if (uShaderMode == 1) {
    // 1B. CAD Metallic Woven CFRP Carbon-Composite
    float weave = 0.5 + 0.5 * sin(vWorldPos.x * 160.0) * sin((vWorldPos.y + vWorldPos.z) * 160.0);
    vec3 cfrp = mix(vec3(0.11, 0.13, 0.16), vec3(0.22, 0.25, 0.30), weave);
    baseCol = cfrp * diff + vec3(0.75, 0.85, 0.98) * (0.42 * spec + 0.24 * fresnel);
  } else if (uShaderMode == 2) {
    // 2. Class-A Zebra Reflection Stripes (G1/G2 continuity inspection)
    vec3 R = reflect(-V, N);
    float s = sin(uZebraFreq * (0.80 * R.y + 0.60 * R.z));
    float stripe = smoothstep(-0.07, 0.07, s);
    vec3 darkBand = vec3(0.07, 0.09, 0.13);
    vec3 brightBand = vec3(0.95, 0.97, 1.00);
    baseCol = mix(darkBand, brightBand, stripe) * (0.72 + 0.28 * diff) + vec3(0.25) * spec;
  } else if (uShaderMode == 3) {
    // 3. Analytical JAX Mean (H) / Gaussian (K) Surface Curvature Heatmap
    float t = (vScalar - uScalarMin) / max(uScalarMax - uScalarMin, 1.0e-6);
    baseCol = curvatureRamp(t) * (0.32 + 0.68 * diff) + vec3(0.18) * spec;
  } else if (uShaderMode == 4) {
    // 4. Semantic CFD Boundary Zones
    int pid = int(floor(vPatchId + 0.5));
    baseCol = semanticPatchColor(pid) * (0.34 + 0.66 * diff) + vec3(0.16) * spec;
  } else if (uShaderMode == 5) {
    // 5. JAX Adjoint Surface-Normal Sensitivity (n . dS/dp_k)
    float lim = max(max(abs(uScalarMin), abs(uScalarMax)), 1.0e-6);
    float sNorm = clamp(vScalar / lim, -1.0, 1.0);
    vec3 negCol = vec3(0.10, 0.36, 0.90);
    vec3 zeroCol = vec3(0.96, 0.97, 0.99);
    vec3 posCol = vec3(0.88, 0.14, 0.22);
    vec3 heat = (sNorm < 0.0) ? mix(zeroCol, negCol, -sNorm) : mix(zeroCol, posCol, sNorm);
    float iso = abs(fract(sNorm * 6.0) - 0.5);
    float contourLine = 1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.06, iso));
    baseCol = heat * contourLine * (0.34 + 0.66 * diff) + vec3(0.14) * spec;
  }

  if (uClipEnabled == 1 && !gl_FrontFacing) {
    baseCol = mix(baseCol, vec3(0.96, 0.48, 0.12), 0.35);
  }

  gl_FragColor = vec4(baseCol, uOpacity);
}
`;

const GLSL_SHADER_MODES: Record<string, { modeInt: number; scalarKey?: string }> = {
  glsl_metallic_bronze: { modeInt: 0 },
  glsl_metallic_cfrp: { modeInt: 1 },
  glsl_zebra: { modeInt: 2 },
  glsl_curvature_H: { modeInt: 3, scalarKey: "mean_H" },
  glsl_curvature_K: { modeInt: 3, scalarKey: "gaussian_K" },
  glsl_cfd_zones: { modeInt: 4, scalarKey: "patch_id" },
  glsl_jax_sens: { modeInt: 5, scalarKey: "jax_sensitivity" },
};

const CLIP_SOLID_BRONZE_CFG = { modeInt: 0 } as const;

const PropforgeGlslMaterial: React.FC<{
  shaderMode: number;
  scMin: number;
  scMax: number;
  zebraFreq: number;
  opacity: number;
  clipEnabled: boolean;
  clipAxis: "x" | "r";
  clipValue: number;
  spinOrigin: [number, number, number];
  transparent: boolean;
  depthWrite: boolean;
}> = ({
  shaderMode,
  scMin,
  scMax,
  zebraFreq,
  opacity,
  clipEnabled,
  clipAxis,
  clipValue,
  spinOrigin,
  transparent,
  depthWrite,
}) => {
  const matRef = useRef<THREE.ShaderMaterial | null>(null);
  const invalidate = useThree((s) => s.invalidate);
  const safeMax = Math.abs(scMax - scMin) < 1e-7 ? scMin + 1.0 : scMax;
  const uniforms = useMemo(
    () => ({
      uShaderMode: { value: shaderMode },
      uScalarMin: { value: scMin },
      uScalarMax: { value: safeMax },
      uZebraFreq: { value: zebraFreq },
      uOpacity: { value: opacity },
      uClipEnabled: { value: clipEnabled ? 1 : 0 },
      uClipAxis: { value: clipAxis === "x" ? 0 : 1 },
      uClipValue: { value: clipValue },
      uSpinOrigin: { value: new THREE.Vector3(spinOrigin[0], spinOrigin[1], spinOrigin[2]) },
    }),
    // Stable uniform container across the mounted lifetime of this ShaderMaterial
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  useEffect(() => {
    const mat = matRef.current;
    if (!mat) return;
    mat.uniforms.uShaderMode.value = shaderMode;
    mat.uniforms.uScalarMin.value = scMin;
    mat.uniforms.uScalarMax.value = safeMax;
    mat.uniforms.uZebraFreq.value = zebraFreq;
    mat.uniforms.uOpacity.value = opacity;
    mat.uniforms.uClipEnabled.value = clipEnabled ? 1 : 0;
    mat.uniforms.uClipAxis.value = clipAxis === "x" ? 0 : 1;
    mat.uniforms.uClipValue.value = clipValue;
    (mat.uniforms.uSpinOrigin.value as THREE.Vector3).set(spinOrigin[0], spinOrigin[1], spinOrigin[2]);
    invalidate();
  }, [
    shaderMode,
    scMin,
    safeMax,
    zebraFreq,
    opacity,
    clipEnabled,
    clipAxis,
    clipValue,
    spinOrigin[0],
    spinOrigin[1],
    spinOrigin[2],
    invalidate,
  ]);

  return (
    <shaderMaterial
      ref={matRef}
      vertexShader={PROPFORGE_GLSL_VERT}
      fragmentShader={PROPFORGE_GLSL_FRAG}
      uniforms={uniforms}
      transparent={transparent}
      depthWrite={depthWrite}
      side={THREE.DoubleSide}
    />
  );
};

const RotorSceneActors: React.FC<{
  rotorScene: DecodedHRBS | null;
  shaftLayout?: PropulsorShaftLayout | null;
  ySymModel: number;
  scalarMode: string;
  zebraFreq?: number;
  rotorWireframe?: boolean;
  clipEnabled?: boolean;
  clipAxis?: "x" | "r";
  clipFrac?: number;
  spinActive: boolean;
  shroudCutaway: boolean;
  dimmedForPending?: boolean;
  measureMode: boolean;
  onMeasurePoint: (pt: [number, number, number]) => void;
  layers: Record<string, boolean>;
  opacities: Record<string, number>;
}> = ({
  rotorScene,
  shaftLayout = null,
  ySymModel,
  scalarMode,
  zebraFreq = 18.0,
  rotorWireframe = false,
  clipEnabled = false,
  clipAxis = "r",
  clipFrac = 0.65,
  spinActive,
  shroudCutaway,
  dimmedForPending = false,
  measureMode,
  onMeasurePoint,
  layers,
  opacities,
}) => {
  const spinGroupRefs = useRef<Array<THREE.Group | null>>([]);
  const spinHandMirrorFlags = useRef<boolean[]>([]);
  const meta = rotorScene?.meta;
  const bufs = rotorScene?.buffers || EMPTY_HRBS_BUFFERS;

  const glslCfg = GLSL_SHADER_MODES[scalarMode] || (clipEnabled && scalarMode === "solid_bronze" ? CLIP_SOLID_BRONZE_CFG : null);

  const bladeGeom = useMemo(() => {
    const pos = bufs["blades_positions"] as Float32Array | undefined;
    const nrm = bufs["blades_normals"] as Float32Array | undefined;
    const idx = bufs["blades_indices"] as Uint32Array | undefined;
    if (!pos || !idx) return null;
    const nVerts = Math.floor(pos.length / 3);

    let colors: Float32Array | undefined;
    if (!glslCfg && scalarMode !== "solid_bronze") {
      const scArr = bufs[`blades_${scalarMode}`] as Float32Array | undefined;
      const scInfo = meta?.parts?.blades?.scalars?.[scalarMode];
      if (scArr && scInfo && scArr.length === nVerts) {
        colors = new Float32Array(pos.length);
        const lo = scInfo.display_min ?? scInfo.min;
        const hi = scInfo.display_max ?? scInfo.max;
        const span = Math.max(hi - lo, 1e-6);
        for (let i = 0; i < scArr.length; i++) {
          const [r, g, b] = scalarToRgb((scArr[i] - lo) / span);
          colors[i * 3] = r;
          colors[i * 3 + 1] = g;
          colors[i * 3 + 2] = b;
        }
      }
    }
    const g = buildBufferGeometry(pos, nrm, idx, colors);
    if (g) {
      const scKey = glslCfg?.scalarKey || "mean_H";
      const rawSc = bufs[`blades_${scKey}`] as Float32Array | undefined;
      const aScalarArr = rawSc && rawSc.length === nVerts ? rawSc : new Float32Array(nVerts);
      const rawPid = bufs["blades_patch_id"] as Float32Array | undefined;
      const aPidArr = rawPid && rawPid.length === nVerts ? rawPid : new Float32Array(nVerts);
      g.setAttribute("aScalar", new THREE.BufferAttribute(aScalarArr, 1));
      g.setAttribute("aPatchId", new THREE.BufferAttribute(aPidArr, 1));
    }
    return g;
  }, [bufs, meta, scalarMode, glslCfg]);

  const hubGeom = useMemo(() => {
    const pos = bufs["hub_positions"] as Float32Array | undefined;
    const nrm = bufs["hub_normals"] as Float32Array | undefined;
    const idx = bufs["hub_indices"] as Uint32Array | undefined;
    if (!pos || !idx) return null;
    const nVerts = Math.floor(pos.length / 3);
    let colors: Float32Array | undefined;
    if (!glslCfg && scalarMode !== "solid_bronze") {
      const scArr = bufs[`hub_${scalarMode}`] as Float32Array | undefined;
      const scInfo = meta?.parts?.blades?.scalars?.[scalarMode] || meta?.parts?.hub?.scalars?.[scalarMode];
      if (scArr && scInfo && scArr.length === nVerts) {
        colors = new Float32Array(pos.length);
        const lo = scInfo.display_min ?? scInfo.min;
        const hi = scInfo.display_max ?? scInfo.max;
        const span = Math.max(hi - lo, 1e-6);
        for (let i = 0; i < scArr.length; i++) {
          const [r, g, b] = scalarToRgb((scArr[i] - lo) / span);
          colors[i * 3] = r;
          colors[i * 3 + 1] = g;
          colors[i * 3 + 2] = b;
        }
      }
    }
    const g = buildBufferGeometry(pos, nrm, idx, colors);
    if (g) {
      const rawPid = bufs["hub_patch_id"] as Float32Array | undefined;
      const aPidArr = rawPid && rawPid.length === nVerts ? rawPid : new Float32Array(nVerts).fill(6.0);
      g.setAttribute("aScalar", new THREE.BufferAttribute(new Float32Array(nVerts), 1));
      g.setAttribute("aPatchId", new THREE.BufferAttribute(aPidArr, 1));
    }
    return g;
  }, [bufs, meta, scalarMode, glslCfg]);

  const cavityGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["cavity_positions"] as Float32Array,
        bufs["cavity_normals"] as Float32Array,
        bufs["cavity_indices"] as Uint32Array
      ),
    [bufs]
  );

  const tipVortexGeom = useMemo(
    () =>
      buildBufferGeometry(
        (bufs["tip_vortices_positions"] || bufs["tip_vortex_positions"]) as Float32Array,
        (bufs["tip_vortices_normals"] || bufs["tip_vortex_normals"]) as Float32Array,
        (bufs["tip_vortices_indices"] || bufs["tip_vortex_indices"]) as Uint32Array
      ),
    [bufs]
  );

  const hubVortexGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["hub_vortex_positions"] as Float32Array,
        bufs["hub_vortex_normals"] as Float32Array,
        bufs["hub_vortex_indices"] as Uint32Array
      ),
    [bufs]
  );

  const nozzleFullGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["nozzle_positions"] as Float32Array,
        bufs["nozzle_normals"] as Float32Array,
        bufs["nozzle_indices"] as Uint32Array
      ),
    [bufs]
  );

  const nozzleCutawayGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["nozzle_cutaway_positions"] as Float32Array,
        bufs["nozzle_cutaway_normals"] as Float32Array,
        bufs["nozzle_cutaway_indices"] as Uint32Array
      ),
    [bufs]
  );

  const throatFullGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["nozzle_throat_positions"] as Float32Array,
        bufs["nozzle_throat_normals"] as Float32Array,
        bufs["nozzle_throat_indices"] as Uint32Array
      ),
    [bufs]
  );

  const throatCutawayGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["nozzle_throat_cutaway_positions"] as Float32Array,
        bufs["nozzle_throat_cutaway_normals"] as Float32Array,
        bufs["nozzle_throat_cutaway_indices"] as Uint32Array
      ),
    [bufs]
  );

  const nozzleStrutsGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["nozzle_struts_positions"] as Float32Array,
        bufs["nozzle_struts_normals"] as Float32Array,
        bufs["nozzle_struts_indices"] as Uint32Array
      ),
    [bufs]
  );

  const pbcfGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["pbcf_positions"] as Float32Array,
        bufs["pbcf_normals"] as Float32Array,
        bufs["pbcf_indices"] as Uint32Array
      ),
    [bufs]
  );

  const pssGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["pss_positions"] as Float32Array,
        bufs["pss_normals"] as Float32Array,
        bufs["pss_indices"] as Uint32Array
      ),
    [bufs]
  );

  const rudderGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["rudder_positions"] as Float32Array,
        bufs["rudder_normals"] as Float32Array,
        bufs["rudder_indices"] as Uint32Array
      ),
    [bufs]
  );

  const rudderStockGeom = useMemo(
    () =>
      buildBufferGeometry(
        bufs["rudder_stock_positions"] as Float32Array,
        bufs["rudder_stock_normals"] as Float32Array,
        bufs["rudder_stock_indices"] as Uint32Array
      ),
    [bufs]
  );

  const effYSym = Number(
    (meta?.shaft_layout as PropulsorShaftLayout | undefined)?.y_sym_model ??
      meta?.y_sym_model ??
      shaftLayout?.y_sym_model ??
      ySymModel ??
      0
  );

  const effShafts = useMemo<PropulsorShaftInstance[]>(() => {
    const primaryOrig = ((meta?.spin_origin as [number, number, number]) || [0, 0, 0]) as [number, number, number];
    if (meta?.multi_shaft_baked || Number(meta?.baked_shaft_count || 1) > 1) {
      return [{ index: 0, id: "baked", label: "All Shafts", model_m: primaryOrig, mirror_y_from_primary: false }];
    }
    const layout = (meta?.shaft_layout as PropulsorShaftLayout | undefined) || shaftLayout;
    if (layout?.shafts && layout.shafts.length > 0) {
      return layout.shafts;
    }
    if (meta?.twin_mirror_port) {
      return [
        { index: 0, id: "stbd", label: "Starboard", model_m: primaryOrig, mirror_y_from_primary: false },
        {
          index: 1,
          id: "port",
          label: "Port",
          model_m: [primaryOrig[0], 2 * effYSym - primaryOrig[1], primaryOrig[2]],
          mirror_y_from_primary: true,
        },
      ];
    }
    return [{ index: 0, id: "primary", label: "Primary", model_m: primaryOrig, mirror_y_from_primary: false }];
  }, [meta, shaftLayout, effYSym]);

  const needsMirroredGeoms = useMemo(
    () => effShafts.some((s) => s.index > 0 && Boolean(s.mirror_y_from_primary)),
    [effShafts]
  );

  const bladeMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(bladeGeom, effYSym) : null),
    [needsMirroredGeoms, bladeGeom, effYSym]
  );
  const hubMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(hubGeom, effYSym) : null),
    [needsMirroredGeoms, hubGeom, effYSym]
  );
  const pbcfMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(pbcfGeom, effYSym) : null),
    [needsMirroredGeoms, pbcfGeom, effYSym]
  );
  const cavityMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(cavityGeom, effYSym) : null),
    [needsMirroredGeoms, cavityGeom, effYSym]
  );
  const tipVortexMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(tipVortexGeom, effYSym) : null),
    [needsMirroredGeoms, tipVortexGeom, effYSym]
  );
  const hubVortexMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(hubVortexGeom, effYSym) : null),
    [needsMirroredGeoms, hubVortexGeom, effYSym]
  );
  const nozzleFullMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(nozzleFullGeom, effYSym) : null),
    [needsMirroredGeoms, nozzleFullGeom, effYSym]
  );
  const nozzleCutawayMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(nozzleCutawayGeom, effYSym) : null),
    [needsMirroredGeoms, nozzleCutawayGeom, effYSym]
  );
  const throatFullMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(throatFullGeom, effYSym) : null),
    [needsMirroredGeoms, throatFullGeom, effYSym]
  );
  const throatCutawayMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(throatCutawayGeom, effYSym) : null),
    [needsMirroredGeoms, throatCutawayGeom, effYSym]
  );
  const nozzleStrutsMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(nozzleStrutsGeom, effYSym) : null),
    [needsMirroredGeoms, nozzleStrutsGeom, effYSym]
  );
  const pssMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(pssGeom, effYSym) : null),
    [needsMirroredGeoms, pssGeom, effYSym]
  );
  const rudderMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(rudderGeom, effYSym) : null),
    [needsMirroredGeoms, rudderGeom, effYSym]
  );
  const rudderStockMirGeom = useMemo(
    () => (needsMirroredGeoms ? mirrorBufferGeometryAcrossY(rudderStockGeom, effYSym) : null),
    [needsMirroredGeoms, rudderStockGeom, effYSym]
  );

  useDisposeGeometries([
    bladeGeom,
    hubGeom,
    cavityGeom,
    tipVortexGeom,
    hubVortexGeom,
    nozzleFullGeom,
    nozzleCutawayGeom,
    throatFullGeom,
    throatCutawayGeom,
    nozzleStrutsGeom,
    pbcfGeom,
    pssGeom,
    rudderGeom,
    rudderStockGeom,
    bladeMirGeom,
    hubMirGeom,
    pbcfMirGeom,
    cavityMirGeom,
    tipVortexMirGeom,
    hubVortexMirGeom,
    nozzleFullMirGeom,
    nozzleCutawayMirGeom,
    throatFullMirGeom,
    throatCutawayMirGeom,
    nozzleStrutsMirGeom,
    pssMirGeom,
    rudderMirGeom,
    rudderStockMirGeom,
  ]);

  useFrame((_, delta) => {
    if (!spinActive || !meta?.loaded) return;
    const baseSign = meta.hand === "left" ? 1 : -1;
    const dTheta = baseSign * delta * 2.2;
    for (let i = 0; i < spinGroupRefs.current.length; i++) {
      const grp = spinGroupRefs.current[i];
      if (grp) {
        grp.rotation.x += spinHandMirrorFlags.current[i] ? -dTheta : dTheta;
      }
    }
  });

  useEffect(() => {
    if (!spinActive) {
      for (const grp of spinGroupRefs.current) {
        if (grp) grp.rotation.x = 0;
      }
    }
  }, [spinActive, rotorScene, effShafts.length]);

  if (!meta?.loaded || !layers.rotor) return null;

  const spinOrigin = (meta.spin_origin as [number, number, number]) || [0, 0, 0];
  const hasVertexScalar = scalarMode !== "solid_bronze" && Boolean(bladeGeom?.getAttribute("color"));
  const hasHubScalar = scalarMode !== "solid_bronze" && Boolean(hubGeom?.getAttribute("color"));
  const activeNozzleGeom = shroudCutaway && nozzleCutawayGeom ? nozzleCutawayGeom : nozzleFullGeom;
  const activeThroatGeom = shroudCutaway && throatCutawayGeom ? throatCutawayGeom : throatFullGeom;
  const activeNozzleMirGeom = shroudCutaway && nozzleCutawayMirGeom ? nozzleCutawayMirGeom : nozzleFullMirGeom;
  const activeThroatMirGeom = shroudCutaway && throatCutawayMirGeom ? throatCutawayMirGeom : throatFullMirGeom;
  const hasNozzle = Boolean(activeNozzleGeom);

  const rotorOp = dimmedForPending ? Math.min(opacities.rotor ?? 1.0, 0.38) : (opacities.rotor ?? 1.0);
  const rotorTrans = rotorOp < 0.99;
  const rotorDepthW = rotorOp >= 0.92;
  const nozOp = opacities.nozzle ?? 1.0;
  const nozTrans = nozOp < 0.99;
  const nozDepthW = nozOp >= 0.92;
  const rudOp = opacities.rudder ?? 1.0;
  const rudTrans = rudOp < 0.99;
  const rudDepthW = rudOp >= 0.92;
  const cavOp = opacities.cavity ?? 0.76;
  const vortOp = opacities.vortices ?? 0.56;

  const handleClickPt = measureMode
    ? (e: ThreeEvent<MouseEvent>) => {
        e.stopPropagation();
        onMeasurePoint([e.point.x, e.point.y, e.point.z]);
      }
    : undefined;

  const renderSpinningAssembly = (mirrored: boolean, localPivot: [number, number, number]) => {
    const bG = mirrored ? bladeMirGeom : bladeGeom;
    const hG = mirrored ? hubMirGeom : hubGeom;
    const pbG = mirrored ? pbcfMirGeom : pbcfGeom;
    const cavG = mirrored ? cavityMirGeom : cavityGeom;
    const tvG = mirrored ? tipVortexMirGeom : tipVortexGeom;
    const hvG = mirrored ? hubVortexMirGeom : hubVortexGeom;

    const bBounds = meta?.parts?.blades?.bounds as [[number, number, number], [number, number, number]] | undefined;
    const dView = Math.max(Number(meta?.D_view_m || 1.0), 1e-4);
    const xLo = bBounds ? bBounds[0][0] : localPivot[0] - 0.25 * dView;
    const xHi = bBounds ? bBounds[1][0] : localPivot[0] + 0.25 * dView;
    const clipWorldVal =
      clipAxis === "x"
        ? xLo + clipFrac * Math.max(xHi - xLo, 1e-4)
        : (0.08 + 0.92 * clipFrac) * (0.52 * dView);

    const scKey = glslCfg?.scalarKey;
    const scInfo = scKey ? meta?.parts?.blades?.scalars?.[scKey] : null;
    const scMin = Number(scInfo?.display_min ?? scInfo?.min ?? -1.0);
    const scMax = Number(scInfo?.display_max ?? scInfo?.max ?? 1.0);
    const bladeShaderMode = glslCfg?.modeInt ?? 0;
    const hubShaderMode = glslCfg && (glslCfg.modeInt === 3 || glslCfg.modeInt === 5) ? 0 : (glslCfg?.modeInt ?? 0);

    return (
      <group position={[-localPivot[0], -localPivot[1], -localPivot[2]]}>
        {bG && (
          <mesh geometry={bG} castShadow={!rotorTrans} receiveShadow onClick={handleClickPt}>
            {glslCfg ? (
              <PropforgeGlslMaterial
                key={`blade-glsl-${scalarMode}-${rotorTrans ? "tr" : "op"}`}
                shaderMode={bladeShaderMode}
                scMin={scMin}
                scMax={scMax}
                zebraFreq={zebraFreq}
                opacity={rotorOp}
                clipEnabled={clipEnabled}
                clipAxis={clipAxis}
                clipValue={clipWorldVal}
                spinOrigin={localPivot}
                transparent={rotorTrans}
                depthWrite={rotorDepthW}
              />
            ) : hasVertexScalar ? (
              <meshStandardMaterial
                key={`blade-scalar-${scalarMode}-${rotorTrans ? "tr" : "op"}`}
                color="#ffffff"
                vertexColors
                metalness={0.18}
                roughness={0.34}
                transparent={rotorTrans}
                opacity={rotorOp}
                depthWrite={rotorDepthW}
                side={THREE.DoubleSide}
              />
            ) : (
              <meshStandardMaterial
                key={`blade-bronze-${rotorTrans ? "tr" : "op"}`}
                color="#c8963e"
                metalness={0.78}
                roughness={0.24}
                transparent={rotorTrans}
                opacity={rotorOp}
                depthWrite={rotorDepthW}
                side={THREE.DoubleSide}
              />
            )}
          </mesh>
        )}
        {bG && rotorWireframe && (
          <mesh geometry={bG}>
            <meshBasicMaterial color="#0f172a" wireframe transparent opacity={0.36} depthTest />
          </mesh>
        )}
        {hG && (
          <mesh geometry={hG} castShadow={!rotorTrans} receiveShadow onClick={handleClickPt}>
            {glslCfg ? (
              <PropforgeGlslMaterial
                key={`hub-glsl-${scalarMode}-${rotorTrans ? "tr" : "op"}`}
                shaderMode={hubShaderMode}
                scMin={scMin}
                scMax={scMax}
                zebraFreq={zebraFreq}
                opacity={rotorOp}
                clipEnabled={clipEnabled}
                clipAxis={clipAxis}
                clipValue={clipWorldVal}
                spinOrigin={localPivot}
                transparent={rotorTrans}
                depthWrite={rotorDepthW}
              />
            ) : hasHubScalar ? (
              <meshStandardMaterial
                key={`hub-scalar-${scalarMode}-${rotorTrans ? "tr" : "op"}`}
                color="#ffffff"
                vertexColors
                metalness={0.2}
                roughness={0.36}
                transparent={rotorTrans}
                opacity={rotorOp}
                depthWrite={rotorDepthW}
                side={THREE.DoubleSide}
              />
            ) : (
              <meshStandardMaterial
                key={`hub-bronze-${rotorTrans ? "tr" : "op"}`}
                color={hasVertexScalar ? "#475569" : "#b07f2e"}
                metalness={hasVertexScalar ? 0.45 : 0.76}
                roughness={0.3}
                transparent={rotorTrans}
                opacity={rotorOp}
                depthWrite={rotorDepthW}
                side={THREE.DoubleSide}
              />
            )}
          </mesh>
        )}
        {layers.nozzle && pbG && (
          <mesh geometry={pbG} castShadow={!nozTrans} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`pbcf-${nozTrans ? "tr" : "op"}`}
              color="#64748b"
              metalness={0.68}
              roughness={0.3}
              transparent={nozTrans}
              opacity={nozOp}
              depthWrite={nozDepthW}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {layers.cavity && cavG && (
          <mesh geometry={cavG}>
            <meshPhysicalMaterial
              color="#bae6fd"
              emissive="#38bdf8"
              emissiveIntensity={0.28}
              transparent
              opacity={cavOp}
              depthWrite={cavOp >= 0.94}
              roughness={0.12}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {layers.vortices && tvG && (
          <mesh geometry={tvG}>
            <meshStandardMaterial
              color="#38bdf8"
              emissive="#0284c7"
              emissiveIntensity={hasNozzle ? 0.12 : 0.22}
              transparent
              opacity={hasNozzle ? vortOp * 0.55 : vortOp}
              depthWrite={false}
              roughness={0.25}
            />
          </mesh>
        )}
        {layers.vortices && hvG && (
          <mesh geometry={hvG}>
            <meshStandardMaterial
              color="#0ea5e9"
              transparent
              opacity={hasNozzle ? vortOp * 0.65 : vortOp * 0.92}
              depthWrite={false}
              roughness={0.3}
            />
          </mesh>
        )}
      </group>
    );
  };

  const renderStationaryNozzle = (mirrored: boolean) => {
    const nozG = mirrored ? activeNozzleMirGeom : activeNozzleGeom;
    const thrG = mirrored ? activeThroatMirGeom : activeThroatGeom;
    const strG = mirrored ? nozzleStrutsMirGeom : nozzleStrutsGeom;
    const psG = mirrored ? pssMirGeom : pssGeom;
    const rudG = mirrored ? rudderMirGeom : rudderGeom;
    const stkG = mirrored ? rudderStockMirGeom : rudderStockGeom;
    return (
      <>
        {layers.nozzle && nozG && (
          <mesh geometry={nozG} castShadow={!nozTrans} receiveShadow renderOrder={nozTrans ? 8 : 0} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`noz-main-${nozTrans ? "tr" : "op"}`}
              color="#273449"
              metalness={0.46}
              roughness={0.34}
              transparent={nozTrans}
              opacity={nozOp}
              depthWrite={nozDepthW}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {layers.nozzle && thrG && (
          <mesh geometry={thrG} renderOrder={nozTrans ? 8 : 0} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`noz-throat-${nozTrans ? "tr" : "op"}`}
              color="#e2e8f0"
              metalness={0.86}
              roughness={0.18}
              transparent={nozTrans}
              opacity={nozTrans ? nozOp * 0.45 : nozOp}
              depthWrite={nozDepthW}
              side={THREE.DoubleSide}
              polygonOffset
              polygonOffsetFactor={-1}
              polygonOffsetUnits={-1}
            />
          </mesh>
        )}
        {layers.nozzle && strG && (
          <mesh geometry={strG} castShadow={!nozTrans} receiveShadow renderOrder={nozTrans ? 8 : 0} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`noz-struts-${nozTrans ? "tr" : "op"}`}
              color="#334155"
              metalness={0.52}
              roughness={0.36}
              transparent={nozTrans}
              opacity={nozOp}
              depthWrite={nozDepthW}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {layers.nozzle && psG && (
          <mesh geometry={psG} renderOrder={nozTrans ? 8 : 0} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`noz-pss-${nozTrans ? "tr" : "op"}`}
              color="#1e3a8a"
              metalness={0.6}
              roughness={0.32}
              transparent={nozTrans}
              opacity={nozOp}
              depthWrite={nozDepthW}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {layers.rudder !== false && rudG && (
          <mesh geometry={rudG} castShadow={!rudTrans} receiveShadow renderOrder={rudTrans ? 8 : 0} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`rudder-blade-${rudTrans ? "tr" : "op"}`}
              color="#b91c1c"
              metalness={0.34}
              roughness={0.35}
              transparent={rudTrans}
              opacity={rudOp}
              depthWrite={rudDepthW}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {layers.rudder !== false && stkG && (
          <mesh geometry={stkG} castShadow={!rudTrans} receiveShadow renderOrder={rudTrans ? 8 : 0} onClick={handleClickPt}>
            <meshStandardMaterial
              key={`rudder-stock-${rudTrans ? "tr" : "op"}`}
              color="#cbd5e1"
              metalness={0.86}
              roughness={0.22}
              transparent={rudTrans}
              opacity={rudOp}
              depthWrite={rudDepthW}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
      </>
    );
  };

  spinHandMirrorFlags.current = effShafts.map((sh) => Boolean(sh.index > 0 && sh.mirror_y_from_primary));

  return (
    <group>
      {effShafts.map((sh, idx) => {
        const isMirrored = Boolean(sh.index > 0 && sh.mirror_y_from_primary);
        const basePivot: [number, number, number] = isMirrored
          ? [spinOrigin[0], 2 * effYSym - spinOrigin[1], spinOrigin[2]]
          : spinOrigin;
        let residualOffset: [number, number, number] = [0, 0, 0];
        if (sh.index > 0) {
          if (sh.model_m && sh.model_m.length >= 3) {
            residualOffset = [
              Number(sh.model_m[0]) - basePivot[0],
              Number(sh.model_m[1]) - basePivot[1],
              Number(sh.model_m[2]) - basePivot[2],
            ];
          } else if (!isMirrored && sh.delta_from_primary_model_m && sh.delta_from_primary_model_m.length >= 3) {
            residualOffset = [
              Number(sh.delta_from_primary_model_m[0]),
              Number(sh.delta_from_primary_model_m[1]),
              Number(sh.delta_from_primary_model_m[2]),
            ];
          }
        }
        return (
          <group key={sh.id || `shaft-${idx}`} position={residualOffset}>
            <group position={basePivot}>
              <group
                ref={(el) => {
                  spinGroupRefs.current[idx] = el;
                }}
              >
                {renderSpinningAssembly(isMirrored, basePivot)}
              </group>
            </group>
            {renderStationaryNozzle(isMirrored)}
          </group>
        );
      })}
    </group>
  );
};

const FluentMeshPreviewActors: React.FC<{
  fluentMeshScene: DecodedHRBS | null;
  visible: boolean;
  opacity?: number;
  darkMode: boolean;
}> = ({ fluentMeshScene, visible, opacity = 0.85, darkMode }) => {
  const meta = fluentMeshScene?.meta;
  const bufs = fluentMeshScene?.buffers || EMPTY_HRBS_BUFFERS;

  const hullSurf = useMemo(
    () =>
      buildBufferGeometry(
        bufs["hull_positions"] as Float32Array,
        bufs["hull_normals"] as Float32Array,
        bufs["hull_indices"] as Uint32Array
      ),
    [bufs]
  );
  const hullEdges = useMemo(() => buildLineSegmentsGeometry(bufs["hull_edges"] as Float32Array), [bufs]);

  const centreSurf = useMemo(
    () =>
      buildBufferGeometry(
        bufs["centre_positions"] as Float32Array,
        bufs["centre_normals"] as Float32Array,
        bufs["centre_indices"] as Uint32Array
      ),
    [bufs]
  );
  const centreEdges = useMemo(() => buildLineSegmentsGeometry(bufs["centre_edges"] as Float32Array), [bufs]);

  const waterSurf = useMemo(
    () =>
      buildBufferGeometry(
        bufs["water_positions"] as Float32Array,
        bufs["water_normals"] as Float32Array,
        bufs["water_indices"] as Uint32Array
      ),
    [bufs]
  );
  const waterEdges = useMemo(() => buildLineSegmentsGeometry(bufs["water_edges"] as Float32Array), [bufs]);

  const stationXSurf = useMemo(
    () =>
      buildBufferGeometry(
        bufs["station_x_positions"] as Float32Array,
        bufs["station_x_normals"] as Float32Array,
        bufs["station_x_indices"] as Uint32Array
      ),
    [bufs]
  );
  const stationXEdges = useMemo(() => buildLineSegmentsGeometry(bufs["station_x_edges"] as Float32Array), [bufs]);
  const stationsRakeEdges = useMemo(() => buildLineSegmentsGeometry(bufs["stations_rake_edges"] as Float32Array), [bufs]);
  const boiZonesEdges = useMemo(() => buildLineSegmentsGeometry(bufs["boi_zones_edges"] as Float32Array), [bufs]);
  const propDiskEdges = useMemo(() => buildLineSegmentsGeometry(bufs["prop_disk_edges"] as Float32Array), [bufs]);
  const outerEdges = useMemo(() => buildLineSegmentsGeometry(bufs["outer_edges"] as Float32Array), [bufs]);
  useDisposeGeometries([
    hullSurf,
    hullEdges,
    centreSurf,
    centreEdges,
    waterSurf,
    waterEdges,
    stationXSurf,
    stationXEdges,
    stationsRakeEdges,
    boiZonesEdges,
    propDiskEdges,
    outerEdges,
  ]);

  if (!visible || !meta?.available) return null;
  const scale = Math.min(1.15, Math.max(0.08, opacity / 0.85));
  const hullSurfTrans = opacity < 0.95;

  return (
    <group>
      {hullSurf && (
        <mesh geometry={hullSurf} renderOrder={4}>
          <meshStandardMaterial
            key={`meshprev-hull-${hullSurfTrans ? "tr" : "op"}`}
            color={darkMode ? "#1e293b" : "#f1f5f9"}
            metalness={0.12}
            roughness={0.55}
            transparent={hullSurfTrans}
            opacity={Math.min(1.0, opacity)}
            depthWrite={opacity >= 0.88}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={1}
            polygonOffsetUnits={1}
          />
        </mesh>
      )}
      {hullEdges && (
        <lineSegments geometry={hullEdges} renderOrder={6}>
          <lineBasicMaterial color={darkMode ? "#38bdf8" : "#0f172a"} transparent opacity={Math.min(1.0, 0.9 * scale)} />
        </lineSegments>
      )}
      {centreSurf && (
        <mesh geometry={centreSurf} renderOrder={2}>
          <meshBasicMaterial color={darkMode ? "#0ea5e9" : "#38bdf8"} transparent opacity={Math.min(0.4, 0.075 * scale)} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      )}
      {centreEdges && (
        <lineSegments geometry={centreEdges} renderOrder={5}>
          <lineBasicMaterial color={darkMode ? "#38bdf8" : "#1e3a8a"} transparent opacity={Math.min(0.95, 0.62 * scale)} />
        </lineSegments>
      )}
      {waterSurf && (
        <mesh geometry={waterSurf} renderOrder={2}>
          <meshBasicMaterial color="#06b6d4" transparent opacity={Math.min(0.4, 0.07 * scale)} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      )}
      {waterEdges && (
        <lineSegments geometry={waterEdges} renderOrder={5}>
          <lineBasicMaterial color={darkMode ? "#22d3ee" : "#0369a1"} transparent opacity={Math.min(0.95, 0.65 * scale)} />
        </lineSegments>
      )}
      {stationXSurf && (
        <mesh geometry={stationXSurf} renderOrder={3}>
          <meshBasicMaterial color="#f59e0b" transparent opacity={Math.min(0.35, 0.065 * scale)} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      )}
      {stationXEdges && (
        <lineSegments geometry={stationXEdges} renderOrder={7}>
          <lineBasicMaterial color={darkMode ? "#fbbf24" : "#b45309"} transparent opacity={Math.min(1.0, 0.88 * scale)} />
        </lineSegments>
      )}
      {stationsRakeEdges && (
        <lineSegments geometry={stationsRakeEdges} renderOrder={7}>
          <lineBasicMaterial color={darkMode ? "#c084fc" : "#6d28d9"} transparent opacity={Math.min(1.0, 0.82 * scale)} />
        </lineSegments>
      )}
      {boiZonesEdges && (
        <lineSegments geometry={boiZonesEdges} renderOrder={7}>
          <lineBasicMaterial color={darkMode ? "#34d399" : "#047857"} transparent opacity={Math.min(1.0, 0.82 * scale)} />
        </lineSegments>
      )}
      {propDiskEdges && (
        <lineSegments geometry={propDiskEdges} renderOrder={8}>
          <lineBasicMaterial color={darkMode ? "#fb923c" : "#c2410c"} transparent opacity={Math.min(1.0, 0.92 * scale)} />
        </lineSegments>
      )}
      {outerEdges && (
        <lineSegments geometry={outerEdges} renderOrder={4}>
          <lineBasicMaterial color={darkMode ? "#64748b" : "#475569"} transparent opacity={Math.min(0.9, 0.42 * scale)} />
        </lineSegments>
      )}
    </group>
  );
};

const Ruler3DActors: React.FC<{
  points: Array<[number, number, number]>;
  refScale: number;
}> = ({ points, refScale }) => {
  const lineGeom = useMemo(() => {
    if (points.length < 2) return null;
    const arr = new Float32Array([...points[0], ...points[1]]);
    return buildLineSegmentsGeometry(arr);
  }, [points]);
  useDisposeGeometries([lineGeom]);

  if (points.length === 0) return null;
  const rSphere = Math.max(0.008 * refScale, 0.003);

  return (
    <group>
      {points.map((pt, idx) => (
        <mesh key={idx} position={pt} renderOrder={20}>
          <sphereGeometry args={[rSphere, 18, 18]} />
          <meshBasicMaterial color={idx === 0 ? "#10b981" : "#f59e0b"} depthTest={false} />
        </mesh>
      ))}
      {lineGeom && (
        <lineSegments geometry={lineGeom} renderOrder={19}>
          <lineBasicMaterial color="#f59e0b" depthTest={false} />
        </lineSegments>
      )}
    </group>
  );
};

const InteractiveDomainGizmo: React.FC<{
  enabled: boolean;
  hullMeta: Record<string, any> | undefined;
  sceneOverlays?: Record<string, any>;
  zWl: number;
  controlsRef: React.MutableRefObject<any>;
  onLiveDragChange?: (drag: { kind: "boi" | "disk"; name: string; delta: [number, number, number] } | null) => void;
  onUpdateDomain?: (patch: Record<string, any>) => void;
}> = ({ enabled, hullMeta, sceneOverlays, zWl, controlsRef, onLiveDragChange, onUpdateDomain }) => {
  const [targetObj, setTargetObj] = useState<THREE.Mesh | null>(null);
  const off: [number, number, number] = (hullMeta?.offset as [number, number, number]) || [0, 0, 0];
  const bois: Array<Record<string, any>> = sceneOverlays?.bois || hullMeta?.bois || [];
  const selName = sceneOverlays?.boi_selected ?? hullMeta?.boi_selected;
  const selBoi = bois.find((b) => b.name === selName && b.enabled !== false);
  const disk0 = (sceneOverlays?.propeller_disks || hullMeta?.propeller_disks || [])[0];

  const activeTarget = useMemo(() => {
    if (selBoi) {
      if ((selBoi.shape === "box" || selBoi.shape === "cylinder") && selBoi.center_model) {
        return {
          kind: "boi" as const,
          subKind: "center" as const,
          name: String(selBoi.name),
          pos: [
            Number(selBoi.center_model[0]),
            Number(selBoi.center_model[1]),
            Number(selBoi.center_model[2]),
          ] as [number, number, number],
          zRangeModel: undefined as [number, number] | undefined,
        };
      }
      if (selBoi.shape === "wedge" && selBoi.apex_model) {
        const zr = selBoi.z_range_model as [number, number] | undefined;
        const zMid = zr ? 0.5 * (Number(zr[0]) + Number(zr[1])) : zWl;
        return {
          kind: "boi" as const,
          subKind: "wedge" as const,
          name: String(selBoi.name),
          pos: [Number(selBoi.apex_model[0]), Number(selBoi.apex_model[1]), zMid] as [number, number, number],
          zRangeModel: zr,
        };
      }
    }
    if (disk0 && disk0.model) {
      return {
        kind: "disk" as const,
        subKind: "disk" as const,
        name: "Propeller Disk",
        pos: disk0.model as [number, number, number],
        zRangeModel: undefined as [number, number] | undefined,
      };
    }
    return null;
  }, [selBoi, disk0, zWl]);

  useEffect(() => {
    onLiveDragChange?.(null);
    if (targetObj && activeTarget) {
      targetObj.position.set(activeTarget.pos[0], activeTarget.pos[1], activeTarget.pos[2]);
    }
  }, [targetObj, activeTarget?.name, activeTarget?.pos[0], activeTarget?.pos[1], activeTarget?.pos[2]]);

  if (!enabled || !activeTarget || !onUpdateDomain) return null;

  return (
    <>
      <mesh ref={setTargetObj} position={activeTarget.pos}>
        <sphereGeometry args={[0.001, 6, 6]} />
        <meshBasicMaterial transparent opacity={0} />
      </mesh>
      {targetObj && (
        <TransformControls
          object={targetObj}
          mode="translate"
          size={0.68}
          onObjectChange={() => {
            const p = targetObj.position;
            onLiveDragChange?.({
              kind: activeTarget.kind,
              name: activeTarget.name,
              delta: [p.x - activeTarget.pos[0], p.y - activeTarget.pos[1], p.z - activeTarget.pos[2]],
            });
          }}
          onMouseDown={() => {
            if (controlsRef.current) controlsRef.current.enabled = false;
          }}
          onMouseUp={() => {
            if (controlsRef.current) controlsRef.current.enabled = true;
            const p = targetObj.position;
            const dz = p.z - activeTarget.pos[2];
            onLiveDragChange?.(null);
            if (activeTarget.kind === "boi" && activeTarget.subKind === "center") {
              onUpdateDomain({
                boi_action: "update",
                boi: {
                  name: activeTarget.name,
                  center_model: [Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))],
                },
              });
            } else if (activeTarget.kind === "boi" && activeTarget.subKind === "wedge") {
              const zr = activeTarget.zRangeModel;
              onUpdateDomain({
                boi_action: "update",
                boi: {
                  name: activeTarget.name,
                  apex_model: [Number(p.x.toFixed(4)), Number(p.y.toFixed(4))],
                  ...(zr && Math.abs(dz) > 1e-4
                    ? { z_range_model: [Number((zr[0] + dz).toFixed(4)), Number((zr[1] + dz).toFixed(4))] }
                    : {}),
                },
              });
            } else {
              const cfdX = Number((p.x - off[0]).toFixed(4));
              const cfdY = Number((p.y - off[1]).toFixed(4));
              const cfdZ = Number((p.z - off[2]).toFixed(4));
              onUpdateDomain({ propeller: { x: cfdX, y: cfdY, z: cfdZ } });
            }
          }}
        />
      )}
    </>
  );
};

function mirrorBufferGeometryY(src: THREE.BufferGeometry | null, ySym: number = 0): THREE.BufferGeometry | null {
  if (!src) return null;
  const posAttr = src.getAttribute("position") as THREE.BufferAttribute | undefined;
  if (!posAttr) return null;
  const posSrc = posAttr.array as Float32Array;
  const posOut = new Float32Array(posSrc.length);
  for (let i = 0; i < posSrc.length; i += 3) {
    posOut[i] = posSrc[i];
    posOut[i + 1] = 2 * ySym - posSrc[i + 1];
    posOut[i + 2] = posSrc[i + 2];
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(posOut, 3));

  const nrmAttr = src.getAttribute("normal") as THREE.BufferAttribute | undefined;
  if (nrmAttr) {
    const nrmSrc = nrmAttr.array as Float32Array;
    const nrmOut = new Float32Array(nrmSrc.length);
    for (let i = 0; i < nrmSrc.length; i += 3) {
      nrmOut[i] = nrmSrc[i];
      nrmOut[i + 1] = -nrmSrc[i + 1];
      nrmOut[i + 2] = nrmSrc[i + 2];
    }
    g.setAttribute("normal", new THREE.BufferAttribute(nrmOut, 3));
  }

  const colAttr = src.getAttribute("color") as THREE.BufferAttribute | undefined;
  if (colAttr) {
    g.setAttribute("color", colAttr);
  }

  const idxAttr = src.getIndex();
  if (idxAttr) {
    const idxSrc = idxAttr.array as Uint32Array;
    const idxOut = new Uint32Array(idxSrc.length);
    for (let i = 0; i < idxSrc.length; i += 3) {
      idxOut[i] = idxSrc[i];
      idxOut[i + 1] = idxSrc[i + 2];
      idxOut[i + 2] = idxSrc[i + 1];
    }
    g.setIndex(new THREE.BufferAttribute(idxOut, 1));
  }
  return g;
}

function mirrorLineGeometryY(src: THREE.BufferGeometry | null, ySym: number = 0): THREE.BufferGeometry | null {
  if (!src) return null;
  const posAttr = src.getAttribute("position") as THREE.BufferAttribute | undefined;
  if (!posAttr) return null;
  const posSrc = posAttr.array as Float32Array;
  const posOut = new Float32Array(posSrc.length);
  for (let i = 0; i < posSrc.length; i += 3) {
    posOut[i] = posSrc[i];
    posOut[i + 1] = 2 * ySym - posSrc[i + 1];
    posOut[i + 2] = posSrc[i + 2];
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(posOut, 3));
  return g;
}

const CfdPostActors: React.FC<{
  cfdScene: DecodedHRBS | null;
  showFreeSurface: boolean;
  cfdHullField: string;
  showCfdMeshEdges: boolean;
  mirrorFullShip: boolean;
  hullOpacity?: number;
  fsOpacity?: number;
  darkMode: boolean;
}> = ({
  cfdScene,
  showFreeSurface,
  cfdHullField,
  showCfdMeshEdges,
  mirrorFullShip,
  hullOpacity = 1.0,
  fsOpacity = 0.86,
  darkMode,
}) => {
  const meta = cfdScene?.meta;
  const bufs = cfdScene?.buffers || EMPTY_HRBS_BUFFERS;
  const ySym = Number(meta?.y_sym_model || 0);
  const doMirror = Boolean(meta?.is_half_domain_cfd && mirrorFullShip);

  const fsGeom = useMemo(() => {
    const pos = bufs["fs_positions"] as Float32Array | undefined;
    const nrm = bufs["fs_normals"] as Float32Array | undefined;
    const idx = bufs["fs_indices"] as Uint32Array | undefined;
    const elev = bufs["fs_elevation_m"] as Float32Array | undefined;
    const fsInfo = meta?.layers?.free_surface;
    if (!pos || !idx) return null;
    let colors: Float32Array | undefined;
    if (elev && fsInfo && elev.length * 3 === pos.length) {
      colors = new Float32Array(pos.length);
      const lo = fsInfo.display_min ?? fsInfo.min;
      const hi = fsInfo.display_max ?? fsInfo.max;
      const span = Math.max(hi - lo, 1e-6);
      for (let i = 0; i < elev.length; i++) {
        const [r, g, b] = scalarToRgb((elev[i] - lo) / span);
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
    }
    return buildBufferGeometry(pos, nrm, idx, colors);
  }, [bufs, meta]);

  const fsGeomPort = useMemo(
    () => (doMirror ? mirrorBufferGeometryY(fsGeom, ySym) : null),
    [doMirror, fsGeom, ySym]
  );

  const cfdHullGeom = useMemo(() => {
    if (cfdHullField === "cad_solid") return null;
    const pos = bufs["cfd_hull_positions"] as Float32Array | undefined;
    const nrm = bufs["cfd_hull_normals"] as Float32Array | undefined;
    const idx = bufs["cfd_hull_indices"] as Uint32Array | undefined;
    const scArr = bufs[`cfd_${cfdHullField}`] as Float32Array | undefined;
    const vofArr = bufs["cfd_hull_vof"] as Float32Array | undefined;
    const scInfo = meta?.layers?.cfd_hull?.scalars?.[cfdHullField];
    if (!pos || !idx || !scArr || !scInfo || scArr.length * 3 !== pos.length) return null;
    const colors = new Float32Array(pos.length);
    let lo = scInfo.display_min ?? scInfo.min;
    let hi = scInfo.display_max ?? scInfo.max;
    // For Wall y+ and Wall Shear, compute wet-surface range where VOF >= 0.2 so dry air cells don't compress water range
    if ((cfdHullField === "hull_yplus" || cfdHullField === "hull_wall_shear") && vofArr && vofArr.length === scArr.length) {
      let wMin = Infinity,
        wMax = -Infinity;
      for (let i = 0; i < scArr.length; i++) {
        if (vofArr[i] >= 0.2 && Number.isFinite(scArr[i])) {
          if (scArr[i] < wMin) wMin = scArr[i];
          if (scArr[i] > wMax) wMax = scArr[i];
        }
      }
      if (wMax > wMin) {
        lo = wMin;
        hi = Math.min(wMax, hi);
      }
    }
    const span = Math.max(hi - lo, 1e-6);
    for (let i = 0; i < scArr.length; i++) {
      if ((cfdHullField === "hull_yplus" || cfdHullField === "hull_wall_shear") && vofArr && vofArr[i] < 0.15) {
        colors[i * 3] = darkMode ? 0.36 : 0.22;
        colors[i * 3 + 1] = darkMode ? 0.44 : 0.33;
        colors[i * 3 + 2] = darkMode ? 0.56 : 0.48;
      } else {
        const [r, g, b] = scalarToRgb((scArr[i] - lo) / span);
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
    }
    return buildBufferGeometry(pos, nrm, idx, colors);
  }, [bufs, meta, cfdHullField, darkMode]);

  const cfdHullGeomPort = useMemo(
    () => (doMirror ? mirrorBufferGeometryY(cfdHullGeom, ySym) : null),
    [doMirror, cfdHullGeom, ySym]
  );

  const cfdHullEdges = useMemo(() => buildLineSegmentsGeometry(bufs["cfd_hull_edges"] as Float32Array), [bufs]);
  const cfdHullEdgesPort = useMemo(
    () => (doMirror ? mirrorLineGeometryY(cfdHullEdges, ySym) : null),
    [doMirror, cfdHullEdges, ySym]
  );
  useDisposeGeometries([fsGeom, fsGeomPort, cfdHullGeom, cfdHullGeomPort, cfdHullEdges, cfdHullEdgesPort]);

  if (!meta?.available) return null;
  const showHullMesh = hullOpacity > 0.01;
  const cfdHullTrans = hullOpacity < 0.99;
  const cfdHullDepthW = hullOpacity >= 0.92;

  return (
    <group>
      {showHullMesh && cfdHullGeom && (
        <mesh geometry={cfdHullGeom} renderOrder={4}>
          <meshStandardMaterial
            key={`cfdhull-stbd-${cfdHullField}-${cfdHullTrans ? "tr" : "op"}`}
            color="#ffffff"
            vertexColors
            metalness={0.14}
            roughness={0.4}
            transparent={cfdHullTrans}
            opacity={hullOpacity}
            depthWrite={cfdHullDepthW}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={1}
            polygonOffsetUnits={1}
          />
        </mesh>
      )}
      {showHullMesh && cfdHullGeomPort && (
        <mesh geometry={cfdHullGeomPort} renderOrder={4}>
          <meshStandardMaterial
            key={`cfdhull-port-${cfdHullField}-${cfdHullTrans ? "tr" : "op"}`}
            color="#ffffff"
            vertexColors
            metalness={0.14}
            roughness={0.4}
            transparent={cfdHullTrans}
            opacity={hullOpacity}
            depthWrite={cfdHullDepthW}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={1}
            polygonOffsetUnits={1}
          />
        </mesh>
      )}
      {showHullMesh && showCfdMeshEdges && cfdHullEdges && (
        <lineSegments geometry={cfdHullEdges} renderOrder={6}>
          <lineBasicMaterial color={darkMode ? "#e2e8f0" : "#0f172a"} transparent opacity={0.18 * hullOpacity} />
        </lineSegments>
      )}
      {showHullMesh && showCfdMeshEdges && cfdHullEdgesPort && (
        <lineSegments geometry={cfdHullEdgesPort} renderOrder={6}>
          <lineBasicMaterial color={darkMode ? "#e2e8f0" : "#0f172a"} transparent opacity={0.18 * hullOpacity} />
        </lineSegments>
      )}
      {showFreeSurface && fsGeom && (
        <mesh geometry={fsGeom} renderOrder={3}>
          <meshStandardMaterial
            key="cfdfs-stbd"
            color="#ffffff"
            vertexColors
            transparent
            opacity={fsOpacity}
            depthWrite={fsOpacity >= 0.95}
            metalness={0.14}
            roughness={0.18}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}
      {showFreeSurface && fsGeomPort && (
        <mesh geometry={fsGeomPort} renderOrder={3}>
          <meshStandardMaterial
            key="cfdfs-port"
            color="#ffffff"
            vertexColors
            transparent
            opacity={fsOpacity}
            depthWrite={fsOpacity >= 0.95}
            metalness={0.14}
            roughness={0.18}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}
    </group>
  );
};

const CfdFlowFieldActors: React.FC<{
  flowScene: DecodedHRBS | null;
  showSectionPlane: boolean;
  sectionField: string;
  showSectionQuiver: boolean;
  showCentrePlane: boolean;
  centreField: string;
  showDepthPlane: boolean;
  depthField: string;
  showWakeDisk: boolean;
  wakeDiskField: string;
  showWakeQuiver: boolean;
  showStreamlines: boolean;
  animateFlow: boolean;
  showVortexIso: boolean;
  vortexColorField: string;
  showSuctionIso: boolean;
  suctionColorField: string;
  planesOpacity: number;
  wakeDiskOpacity: number;
  streamlinesOpacity: number;
  vortexOpacity: number;
  suctionOpacity: number;
  darkMode: boolean;
}> = ({
  flowScene,
  showSectionPlane,
  sectionField,
  showSectionQuiver,
  showCentrePlane,
  centreField,
  showDepthPlane,
  depthField,
  showWakeDisk,
  wakeDiskField,
  showWakeQuiver,
  showStreamlines,
  animateFlow,
  showVortexIso,
  vortexColorField,
  showSuctionIso,
  suctionColorField,
  planesOpacity,
  wakeDiskOpacity,
  streamlinesOpacity,
  vortexOpacity,
  suctionOpacity,
  darkMode,
}) => {
  const meta = flowScene?.meta;
  const bufs = flowScene?.buffers || EMPTY_HRBS_BUFFERS;

  const buildColoredPlane = (
    posKey: string,
    nrmKey: string,
    idxKey: string,
    scKey: string,
    scMeta?: Record<string, any>
  ): THREE.BufferGeometry | null => {
    const pos = bufs[posKey] as Float32Array | undefined;
    const nrm = bufs[nrmKey] as Float32Array | undefined;
    const idx = bufs[idxKey] as Uint32Array | undefined;
    const sc = bufs[scKey] as Float32Array | undefined;
    if (!pos || !idx || !sc || !scMeta || sc.length * 3 !== pos.length) return null;
    const colors = new Float32Array(pos.length);
    const lo = scMeta.display_min ?? scMeta.min ?? 0;
    const hi = scMeta.display_max ?? scMeta.max ?? 1;
    const span = Math.max(hi - lo, 1e-6);
    const isDiv = Boolean(scMeta.diverging);
    for (let i = 0; i < sc.length; i++) {
      const t = (sc[i] - lo) / span;
      const [r, g, b] = isDiv ? divergingToRgb(t) : scalarToRgb(t);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    return buildBufferGeometry(pos, nrm, idx, colors);
  };

  const secGeom = useMemo(
    () =>
      showSectionPlane
        ? buildColoredPlane(
            "sec_positions",
            "sec_normals",
            "sec_indices",
            sectionField,
            meta?.layers?.section_plane?.scalars?.[sectionField]
          )
        : null,
    [showSectionPlane, bufs, meta, sectionField]
  );
  const secEdges = useMemo(
    () => (showSectionPlane ? buildLineSegmentsGeometry(bufs["sec_edges"] as Float32Array) : null),
    [showSectionPlane, bufs]
  );
  const secQuiver = useMemo(
    () => (showSectionPlane && showSectionQuiver ? buildLineSegmentsGeometry(bufs["sec_quiver"] as Float32Array) : null),
    [showSectionPlane, showSectionQuiver, bufs]
  );

  const cenGeom = useMemo(
    () =>
      showCentrePlane
        ? buildColoredPlane(
            "cen_positions",
            "cen_normals",
            "cen_indices",
            centreField,
            meta?.layers?.centre_plane?.scalars?.[centreField]
          )
        : null,
    [showCentrePlane, bufs, meta, centreField]
  );
  const cenEdges = useMemo(
    () => (showCentrePlane ? buildLineSegmentsGeometry(bufs["cen_edges"] as Float32Array) : null),
    [showCentrePlane, bufs]
  );

  const depGeom = useMemo(
    () =>
      showDepthPlane
        ? buildColoredPlane(
            "dep_positions",
            "dep_normals",
            "dep_indices",
            depthField,
            meta?.layers?.depth_plane?.scalars?.[depthField]
          )
        : null,
    [showDepthPlane, bufs, meta, depthField]
  );
  const depEdges = useMemo(
    () => (showDepthPlane ? buildLineSegmentsGeometry(bufs["dep_edges"] as Float32Array) : null),
    [showDepthPlane, bufs]
  );

  const diskGeom = useMemo(
    () =>
      showWakeDisk
        ? buildColoredPlane(
            "disk_positions",
            "disk_normals",
            "disk_indices",
            wakeDiskField,
            meta?.layers?.wake_disk?.scalars?.[wakeDiskField]
          )
        : null,
    [showWakeDisk, bufs, meta, wakeDiskField]
  );
  const diskRings = useMemo(
    () => (showWakeDisk ? buildLineSegmentsGeometry(bufs["disk_rings"] as Float32Array) : null),
    [showWakeDisk, bufs]
  );
  const diskQuiver = useMemo(
    () => (showWakeDisk && showWakeQuiver ? buildLineSegmentsGeometry(bufs["disk_quiver"] as Float32Array) : null),
    [showWakeDisk, showWakeQuiver, bufs]
  );

  const slData = useMemo(() => {
    if (!showStreamlines) return null;
    const pos = bufs["sl_positions"] as Float32Array | undefined;
    const nrm = bufs["sl_normals"] as Float32Array | undefined;
    const idx = bufs["sl_indices"] as Uint32Array | undefined;
    const uArr = bufs["sl_u"] as Float32Array | undefined;
    const phArr = bufs["sl_phase"] as Float32Array | undefined;
    const scInfo = meta?.layers?.streamlines?.scalars?.sl_u;
    if (!pos || !idx || !uArr || uArr.length * 3 !== pos.length) return null;
    const lo = scInfo?.display_min ?? scInfo?.min ?? 0.3;
    const hi = scInfo?.display_max ?? scInfo?.max ?? 1.25;
    const span = Math.max(hi - lo, 1e-6);
    const baseColors = new Float32Array(pos.length);
    for (let i = 0; i < uArr.length; i++) {
      const [r, g, b] = scalarToRgb((uArr[i] - lo) / span);
      baseColors[i * 3] = r;
      baseColors[i * 3 + 1] = g;
      baseColors[i * 3 + 2] = b;
    }
    const liveColors = new Float32Array(baseColors);
    const geom = buildBufferGeometry(pos, nrm, idx, liveColors);
    return geom ? { geom, baseColors, liveColors, uArr, phArr } : null;
  }, [showStreamlines, bufs, meta]);

  const vortGeom = useMemo(
    () =>
      showVortexIso
        ? buildColoredPlane(
            "vort_positions",
            "vort_normals",
            "vort_indices",
            vortexColorField,
            meta?.layers?.vortex_isosurface?.scalars?.[vortexColorField]
          )
        : null,
    [showVortexIso, bufs, meta, vortexColorField]
  );

  const suctGeom = useMemo(() => {
    if (!showSuctionIso) return null;
    if (suctionColorField === "suct_glass") {
      const pos = bufs["suct_positions"] as Float32Array | undefined;
      const nrm = bufs["suct_normals"] as Float32Array | undefined;
      const idx = bufs["suct_indices"] as Uint32Array | undefined;
      if (!pos || !idx || pos.length < 9) return null;
      return buildBufferGeometry(pos, nrm, idx);
    }
    return buildColoredPlane(
      "suct_positions",
      "suct_normals",
      "suct_indices",
      suctionColorField,
      meta?.layers?.suction_isosurface?.scalars?.[suctionColorField]
    );
  }, [showSuctionIso, bufs, meta, suctionColorField]);

  useDisposeGeometries([
    secGeom,
    secEdges,
    secQuiver,
    cenGeom,
    cenEdges,
    depGeom,
    depEdges,
    diskGeom,
    diskRings,
    diskQuiver,
    slData?.geom,
    vortGeom,
    suctGeom,
  ]);

  const animClockRef = useRef(0);
  useFrame((_, delta) => {
    if (!slData || !slData.phArr) return;
    const colAttr = slData.geom.getAttribute("color") as THREE.BufferAttribute | undefined;
    if (!colAttr) return;
    if (!animateFlow) {
      if (animClockRef.current !== 0) {
        slData.liveColors.set(slData.baseColors);
        colAttr.needsUpdate = true;
        animClockRef.current = 0;
      }
      return;
    }
    animClockRef.current += Math.min(delta, 0.05) * 1.65;
    const tNow = animClockRef.current;
    const { baseColors, liveColors, uArr, phArr } = slData;
    const n = uArr.length;
    for (let i = 0; i < n; i++) {
      const speedFac = Math.max(0.35, Math.min(1.8, uArr[i]));
      const c = 0.5 + 0.5 * Math.cos(6.2831853 * (phArr[i] - tNow * speedFac));
      const pulse = c * c * c * c * c * c; // sharp glowing Lagrangian tracer packet
      const i3 = i * 3;
      liveColors[i3] = baseColors[i3] + (0.96 - baseColors[i3]) * pulse * 0.85;
      liveColors[i3 + 1] = baseColors[i3 + 1] + (1.0 - baseColors[i3 + 1]) * pulse * 0.85;
      liveColors[i3 + 2] = baseColors[i3 + 2] + (1.0 - baseColors[i3 + 2]) * pulse * 0.85;
    }
    colAttr.needsUpdate = true;
  });

  if (!meta?.available) return null;

  const pOp = Math.max(0.05, Math.min(1.0, planesOpacity));
  const pTrans = pOp < 0.98;
  const dOp = Math.max(0.05, Math.min(1.0, wakeDiskOpacity));
  const dTrans = dOp < 0.98;
  const sOp = Math.max(0.05, Math.min(1.0, streamlinesOpacity));
  const sTrans = sOp < 0.98;

  return (
    <group>
      {/* 1. Transverse X-Section Slice + Secondary-Flow Quiver Vectors */}
      {showSectionPlane && secGeom && (
        <mesh geometry={secGeom} renderOrder={7}>
          <meshBasicMaterial
            key={`sec-${sectionField}-${pTrans ? "tr" : "op"}`}
            vertexColors
            transparent={pTrans}
            opacity={pOp}
            depthWrite={!pTrans}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={-1}
            polygonOffsetUnits={-1}
          />
        </mesh>
      )}
      {showSectionPlane && secEdges && (
        <lineSegments geometry={secEdges} renderOrder={8}>
          <lineBasicMaterial color={darkMode ? "#38bdf8" : "#0f172a"} transparent opacity={Math.min(1.0, pOp + 0.12)} />
        </lineSegments>
      )}
      {showSectionPlane && showSectionQuiver && secQuiver && (
        <lineSegments geometry={secQuiver} renderOrder={9}>
          <lineBasicMaterial
            color={sectionField === "sec_vort_x" ? (darkMode ? "#f8fafc" : "#0f172a") : "#f8fafc"}
            transparent
            opacity={Math.min(0.96, pOp + 0.08)}
          />
        </lineSegments>
      )}

      {/* 2. Longitudinal Centre-Plane (y = 0) */}
      {showCentrePlane && cenGeom && (
        <mesh geometry={cenGeom} renderOrder={6}>
          <meshBasicMaterial
            key={`cen-${centreField}-${pTrans ? "tr" : "op"}`}
            vertexColors
            transparent={pTrans}
            opacity={pOp}
            depthWrite={!pTrans}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={1}
            polygonOffsetUnits={1}
          />
        </mesh>
      )}
      {showCentrePlane && cenEdges && (
        <lineSegments geometry={cenEdges} renderOrder={7}>
          <lineBasicMaterial color={darkMode ? "#38bdf8" : "#1e3a8a"} transparent opacity={0.75 * pOp} />
        </lineSegments>
      )}

      {/* 3. Horizontal Depth Plane (0.25T .. 0.95T) */}
      {showDepthPlane && depGeom && (
        <mesh geometry={depGeom} renderOrder={5}>
          <meshBasicMaterial
            key={`dep-${depthField}-${pTrans ? "tr" : "op"}`}
            vertexColors
            transparent={pTrans}
            opacity={pOp}
            depthWrite={!pTrans}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={2}
            polygonOffsetUnits={2}
          />
        </mesh>
      )}
      {showDepthPlane && depEdges && (
        <lineSegments geometry={depEdges} renderOrder={6}>
          <lineBasicMaterial color={darkMode ? "#38bdf8" : "#0f172a"} transparent opacity={0.8 * pOp} />
        </lineSegments>
      )}

      {/* 4. 3D Stern Nominal / Effective Polar Wake Disk + Swirl Arrows */}
      {showWakeDisk && diskGeom && (
        <mesh geometry={diskGeom} renderOrder={10}>
          <meshBasicMaterial
            key={`disk-${wakeDiskField}-${dTrans ? "tr" : "op"}`}
            vertexColors
            transparent={dTrans}
            opacity={dOp}
            depthWrite={!dTrans}
            side={THREE.DoubleSide}
            polygonOffset
            polygonOffsetFactor={-2}
            polygonOffsetUnits={-2}
          />
        </mesh>
      )}
      {showWakeDisk && diskRings && (
        <lineSegments geometry={diskRings} renderOrder={11}>
          <lineBasicMaterial color="#f59e0b" transparent opacity={Math.min(1.0, dOp + 0.1)} />
        </lineSegments>
      )}
      {showWakeDisk && showWakeQuiver && diskQuiver && (
        <lineSegments geometry={diskQuiver} renderOrder={12}>
          <lineBasicMaterial color={darkMode ? "#f8fafc" : "#0f172a"} transparent opacity={Math.min(0.95, dOp)} />
        </lineSegments>
      )}

      {/* 5. Volumetric 3D Streamline Tubes + Animated Lagrangian Tracers */}
      {showStreamlines && slData && (
        <mesh geometry={slData.geom} renderOrder={8}>
          <meshStandardMaterial
            key={`sl-${sTrans ? "tr" : "op"}`}
            color="#ffffff"
            vertexColors
            metalness={0.22}
            roughness={0.32}
            transparent={sTrans}
            opacity={sOp}
            depthWrite={sOp >= 0.88}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}

      {/* 6. 3D Coherent Vortex-Core Iso-Surfaces (Q-Criterion Q* / Jeong–Hussain −λ₂*) */}
      {showVortexIso && vortGeom && (() => {
        const vOp = Math.max(0.05, Math.min(1.0, vortexOpacity));
        const vTrans = vOp < 0.96;
        return (
          <mesh geometry={vortGeom} renderOrder={8}>
            <meshStandardMaterial
              key={`vort-${vortexColorField}-${vTrans ? "tr" : "op"}`}
              color="#ffffff"
              vertexColors
              metalness={0.24}
              roughness={0.28}
              transparent={vTrans}
              opacity={vOp}
              depthWrite={!vTrans}
              side={THREE.DoubleSide}
            />
          </mesh>
        );
      })()}

      {/* 7. 3D Hydrodynamic Low-Pressure Suction Pockets (−Cp > threshold) */}
      {showSuctionIso && suctGeom && (() => {
        const scOp = Math.max(0.05, Math.min(1.0, suctionOpacity));
        const scTrans = scOp < 0.96;
        const isGlass = suctionColorField === "suct_glass";
        return (
          <mesh geometry={suctGeom} renderOrder={9}>
            <meshStandardMaterial
              key={`suct-${suctionColorField}-${scTrans ? "tr" : "op"}`}
              color={isGlass ? "#06b6d4" : "#ffffff"}
              emissive={isGlass ? "#0369a1" : "#000000"}
              emissiveIntensity={isGlass ? 0.18 : 0.0}
              vertexColors={!isGlass}
              metalness={0.14}
              roughness={0.22}
              transparent={scTrans}
              opacity={scOp}
              depthWrite={!scTrans}
              side={THREE.DoubleSide}
            />
          </mesh>
        );
      })()}
    </group>
  );
};

const DEFAULT_LAYER_OPACITY: Record<string, number> = {
  hull: 1.0,
  flow_arrow: 0.95,
  waterline: 0.32,
  domain: 0.62,
  bois: 0.24,
  disks: 0.5,
  mesh_cuts: 0.85,
  rotor: 1.0,
  nozzle: 1.0,
  rudder: 1.0,
  cavity: 0.76,
  vortices: 0.56,
  cfd_hull: 1.0,
  cfd_fs: 0.86,
  cfd_planes: 0.88,
  cfd_wake_disk: 0.96,
  cfd_streamlines: 0.94,
  cfd_vortex: 0.94,
  cfd_suction: 0.48,
};

interface ReplayHudReadout {
  idx: number;
  t_s: number;
  u_kn: number;
  rpm: number;
  pitch_norm: number;
  cpp_pitch_deg: number | null;
  phi07_cur_deg?: number | null;
  delta_deg: number;
  psi_deg: number;
  phi_deg: number;
  theta_deg: number;
  z_heave_m: number;
  bow_acc_g: number | null;
  x_L: number;
  y_L: number;
}

function buildReplayHydrofoilBladeAndPalmGeoms(
  propR: number,
  epsHand: number,
  isCpp: boolean,
  zBlades: number,
  designPhi07Deg: number = 24.4
): { bladeGeom: THREE.BufferGeometry; palmGeom: THREE.BufferGeometry | null; boltsGeom: THREE.BufferGeometry | null } {
  const rHub = (isCpp ? 0.29 : 0.21) * propR;
  const nSpan = 16;
  const nChord = 15; // closed foil loop: 2 * nChord - 1 vertices per ring
  const nRing = 2 * nChord - 1;
  const pos = new Float32Array(nSpan * nRing * 3);
  const idx: number[] = [];

  const phi07 = (Math.max(12.0, Math.min(42.0, designPhi07Deg)) * Math.PI) / 180.0;
  const tan07 = Math.tan(phi07);

  for (let ir = 0; ir < nSpan; ir++) {
    const uSpan = ir / (nSpan - 1);
    const sinSpan = Math.sin(0.5 * Math.PI * uSpan);
    const r = rHub * 0.94 + (propR - rHub * 0.94) * sinSpan;
    const xr = r / Math.max(propR, 1e-6);

    // Elliptical skewed marine hydrofoil planform with reversible CPP root-chord clearance
    const tipEllip = Math.sqrt(Math.max(1.0 - Math.pow(Math.max(0, (xr - 0.32) / 0.685), 2.1), 0.03));
    const rootShape = 0.72 + 0.36 * Math.sin(Math.PI * Math.min(1, (xr - 0.22) / 0.72));
    let chord = 0.44 * propR * rootShape * tipEllip;
    if (isCpp) {
      const revCap = 0.90 * ((2.0 * Math.PI * Math.max(r, rHub)) / Math.max(zBlades, 3));
      chord = Math.min(chord, revCap);
    }
    const thick = (0.048 - 0.034 * uSpan) * propR * Math.max(tipEllip, 0.22);
    const phiLoc = Math.atan((0.7 / Math.max(xr, 0.26)) * tan07);
    const skewRad = (isCpp ? 18.0 : 22.0) * (Math.PI / 180.0) * (Math.pow(uSpan, 1.85) - 0.18 * uSpan);
    const cPhi = Math.cos(phiLoc);
    const sPhi = Math.sin(phiLoc);

    for (let jr = 0; jr < nRing; jr++) {
      // jr: 0..nChord-1 lower TE->LE, nChord-1..2*nChord-2 upper LE->TE
      const isUpper = jr >= nChord - 1;
      const xi = isUpper ? (jr - (nChord - 1)) / (nChord - 1) : (nChord - 1 - jr) / (nChord - 1);
      // xi = 0 is Leading Edge (+epsHand * Y, -X), xi = 1 is Trailing Edge (-epsHand * Y, +X)
      const sMid = (0.5 - xi) * chord; // +chord/2 at LE, -chord/2 at TE
      const yt = 2.5 * thick * (0.2969 * Math.sqrt(Math.max(xi, 0)) - 0.126 * xi - 0.3516 * xi * xi + 0.2843 * xi * xi * xi - 0.095 * xi * xi * xi * xi);
      const yc = 0.024 * chord * 4.0 * xi * (1.0 - xi);
      const yFoil = yc + (isUpper ? yt : -yt);

      // Map foil section onto coaxial cylinder around shaft X with radial spindle along +Z!
      const xCfd = -sMid * sPhi - yFoil * cPhi;
      const arcTang = epsHand * (sMid * cPhi - yFoil * sPhi) - epsHand * r * skewRad;
      const thCyl = arcTang / Math.max(r, 1e-6);
      const yCfd = r * Math.sin(thCyl);
      const zCfd = r * Math.cos(thCyl);

      const vOff = (ir * nRing + jr) * 3;
      pos[vOff + 0] = xCfd;
      pos[vOff + 1] = yCfd;
      pos[vOff + 2] = zCfd;
    }
  }

  for (let ir = 0; ir < nSpan - 1; ir++) {
    for (let jr = 0; jr < nRing - 1; jr++) {
      const a = ir * nRing + jr;
      const b = a + 1;
      const c = a + nRing;
      const d = c + 1;
      idx.push(a, b, d, a, d, c);
    }
    // Seal trailing edge between jr = nRing - 1 and jr = 0
    const aTe = ir * nRing + (nRing - 1);
    const bTe = ir * nRing;
    const cTe = aTe + nRing;
    const dTe = bTe + nRing;
    idx.push(aTe, bTe, dTe, aTe, dTe, cTe);
  }

  const bladeGeom = new THREE.BufferGeometry();
  bladeGeom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  bladeGeom.setIndex(idx);
  bladeGeom.computeVertexNormals();

  if (!isCpp) {
    return { bladeGeom, palmGeom: null, boltsGeom: null };
  }

  // Conformal circular CPP blade-palm flange seated at z = rHub around the radial spindle +Z axis
  const rPalm = Math.min(0.46 * rHub, 0.80 * rHub * Math.sin(Math.PI / Math.max(zBlades, 3)));
  const hPalm = 0.085 * rHub;
  const palmCyl = new THREE.CylinderGeometry(rPalm * 0.94, rPalm, hPalm, 24, 1);
  palmCyl.rotateX(Math.PI / 2); // Cylinder axis -> +Z (radial spindle axis!)
  palmCyl.translate(0, 0, rHub * 0.985);
  palmCyl.computeVertexNormals();

  // 6 raised ISO 898-1 palm bolt heads arranged on bolt circle rBcd = 0.72 * rPalm around +Z spindle axis
  const nBolts = 6;
  const rBcd = 0.70 * rPalm;
  const rBolt = 0.105 * rPalm;
  const hBolt = 0.055 * rHub;
  const singleBolt = new THREE.CylinderGeometry(rBolt * 0.92, rBolt, hBolt, 6, 1);
  singleBolt.rotateX(Math.PI / 2);
  const bPosSrc = (singleBolt.getAttribute("position") as THREE.BufferAttribute).array as Float32Array;
  const bNrmSrc = (singleBolt.getAttribute("normal") as THREE.BufferAttribute).array as Float32Array;
  const bIdxSrc = singleBolt.getIndex()!.array;
  const nvB = bPosSrc.length / 3;
  const niB = bIdxSrc.length;
  const allBoltPos = new Float32Array(nBolts * bPosSrc.length);
  const allBoltNrm = new Float32Array(nBolts * bNrmSrc.length);
  const allBoltIdx = new Uint32Array(nBolts * niB);

  for (let kb = 0; kb < nBolts; kb++) {
    const angB = ((kb + 0.5) * 2.0 * Math.PI) / nBolts;
    const bx = rBcd * Math.cos(angB);
    const by = rBcd * Math.sin(angB);
    const bz = rHub * 0.985 + 0.5 * hPalm + 0.35 * hBolt;
    for (let v = 0; v < nvB; v++) {
      allBoltPos[(kb * nvB + v) * 3 + 0] = bPosSrc[v * 3 + 0] + bx;
      allBoltPos[(kb * nvB + v) * 3 + 1] = bPosSrc[v * 3 + 1] + by;
      allBoltPos[(kb * nvB + v) * 3 + 2] = bPosSrc[v * 3 + 2] + bz;
      allBoltNrm[(kb * nvB + v) * 3 + 0] = bNrmSrc[v * 3 + 0];
      allBoltNrm[(kb * nvB + v) * 3 + 1] = bNrmSrc[v * 3 + 1];
      allBoltNrm[(kb * nvB + v) * 3 + 2] = bNrmSrc[v * 3 + 2];
    }
    for (let ii = 0; ii < niB; ii++) {
      allBoltIdx[kb * niB + ii] = bIdxSrc[ii] + kb * nvB;
    }
  }
  singleBolt.dispose();
  const boltsGeom = new THREE.BufferGeometry();
  boltsGeom.setAttribute("position", new THREE.BufferAttribute(allBoltPos, 3));
  boltsGeom.setAttribute("normal", new THREE.BufferAttribute(allBoltNrm, 3));
  boltsGeom.setIndex(new THREE.BufferAttribute(allBoltIdx, 1));

  return { bladeGeom, palmGeom: palmCyl, boltsGeom };
}

const ReplayBillboardBadge3D: React.FC<{
  position: [number, number, number];
  line1: string;
  line2?: string;
  borderHex?: string;
  width: number;
}> = ({ position, line1, line2, borderHex = "#38bdf8", width }) => {
  const tex = useMemo(() => makeFlowBadgeTexture(line1, line2, borderHex), [line1, line2, borderHex]);
  useEffect(() => {
    return () => {
      tex?.dispose();
    };
  }, [tex]);
  if (!tex) return null;
  const h = width * Number(tex.userData?.heightScale ?? (line2 ? 0.242 : 0.165));
  const wEff = width * Number(tex.userData?.widthScale ?? 1);
  return (
    <sprite position={position} scale={[wEff, h, 1]} renderOrder={12}>
      <spriteMaterial map={tex} transparent opacity={0.96} depthTest={false} depthWrite={false} />
    </sprite>
  );
};

const SeaTrialReplayArena3D: React.FC<{
  replay: SeaTrialReplayPayload;
  hullScene: DecodedHRBS | null;
  rotorScene?: DecodedHRBS | null;
  shaftLayout?: PropulsorShaftLayout | null;
  propulsorKind?: string;
  bounds: [[number, number, number], [number, number, number]] | null;
  zWl: number;
  darkMode: boolean;
  playing: boolean;
  speedMult: number;
  camMode: "chase" | "birdseye" | "stern";
  fitRouteSeq?: number;
  scrubTimeReq: { t: number; seq: number };
  controlsRef: React.MutableRefObject<any>;
  onHudTick: (hud: ReplayHudReadout) => void;
}> = ({
  replay,
  hullScene,
  rotorScene = null,
  shaftLayout = null,
  propulsorKind = "fpp",
  bounds,
  zWl,
  darkMode,
  playing,
  speedMult,
  camMode,
  fitRouteSeq = 0,
  scrubTimeReq,
  controlsRef,
  onHudTick,
}) => {
  const { camera, size } = useThree();
  const shipGroupRef = useRef<THREE.Group>(null);
  const rudderGroupRefs = useRef<Array<THREE.Group | null>>([]);
  const propSpinRefs = useRef<Array<THREE.Group | null>>([]);
  const spindleJointRefs = useRef<Array<Array<THREE.Group | null>>>([[], []]);
  const asternWashRefs = useRef<Array<THREE.Mesh | null>>([]);
  const aheadWashRefs = useRef<Array<THREE.Mesh | null>>([]);
  const seaWaveMeshRef = useRef<THREE.Mesh>(null);
  const timeRef = useRef<number>(0);
  const lastScrubSeqRef = useRef<number>(0);
  const lastHudEmitRef = useRef<number>(0);

  const bMin = bounds ? bounds[0] : [-1.5, -0.15, -0.2];
  const bMax = bounds ? bounds[1] : [1.5, 0.15, 0.15];
  const lx = Math.max(bMax[0] - bMin[0], 0.5);
  const ly = Math.max(bMax[1] - bMin[1], 0.12 * lx);
  const cxHull = 0.5 * (bMin[0] + bMax[0]);
  const cyHull = Number(hullScene?.meta?.y_sym_model ?? 0.5 * (bMin[1] + bMax[1]));
  const draftScene = Math.max(zWl - bMin[2], 0.045 * lx);
  const sScale = lx / Math.max(replay.L_m || 1.0, 1e-6);

  const isSeakeeping = replay.kind === "seakeeping";
  const nPropEff = Math.max(
    1,
    Math.min(
      2,
      Number(
        replay.n_propellers ||
          shaftLayout?.n_propellers ||
          (rotorScene?.meta?.twin_mirror_port ? 2 : 1)
      )
    )
  );
  const effPropKind = String(propulsorKind || replay.propulsor_kind || rotorScene?.meta?.kind || "fpp").toLowerCase();
  const isCppEff = effPropKind === "cpp";
  const zBladesEff = Math.max(
    3,
    Math.min(7, Number(replay.Z_blades || rotorScene?.meta?.Z || (isCppEff ? 5 : 4)))
  );
  const phi07DesDeg = Number(replay.phi_07_design_deg || 24.4);
  const propR = useMemo(() => {
    if (replay.D_prop_m && replay.D_prop_m > 0) {
      return Math.max(0.5 * replay.D_prop_m * sScale, 0.016 * lx);
    }
    if (rotorScene?.meta?.D_view_m && Number(rotorScene.meta.D_view_m) > 0) {
      return Math.max(0.5 * Number(rotorScene.meta.D_view_m), 0.016 * lx);
    }
    return Math.max(0.31 * draftScene, 0.019 * lx);
  }, [replay.D_prop_m, rotorScene?.meta?.D_view_m, sScale, draftScene, lx]);

  const stbdRotorGeoms = useMemo(
    () => buildReplayHydrofoilBladeAndPalmGeoms(propR, +1, isCppEff, zBladesEff, phi07DesDeg),
    [propR, isCppEff, zBladesEff, phi07DesDeg]
  );
  const portRotorGeoms = useMemo(
    () => (nPropEff >= 2 ? buildReplayHydrofoilBladeAndPalmGeoms(propR, -1, isCppEff, zBladesEff, phi07DesDeg) : null),
    [nPropEff, propR, isCppEff, zBladesEff, phi07DesDeg]
  );
  useDisposeGeometries([
    stbdRotorGeoms.bladeGeom,
    stbdRotorGeoms.palmGeom,
    stbdRotorGeoms.boltsGeom,
    portRotorGeoms?.bladeGeom,
    portRotorGeoms?.palmGeom,
    portRotorGeoms?.boltsGeom,
  ]);

  // Full-ship mesh with body-fixed red antifouling + white boot-top + navy/silver topsides so paint rolls with 6-DOF hull!
  const replayHullGeom = useMemo(() => {
    const bufs = hullScene?.buffers || EMPTY_HRBS_BUFFERS;
    const pos = bufs["full_positions"] as Float32Array | undefined;
    const nrm = bufs["full_normals"] as Float32Array | undefined;
    const idx = bufs["full_indices"] as Uint32Array | undefined;
    if (!pos || !idx) return null;
    const nVerts = pos.length / 3;
    const cols = new Float32Array(pos.length);
    const bootH = Math.max(0.035 * draftScene, 0.002 * lx);
    const topR = darkMode ? 0.80 : 0.12;
    const topG = darkMode ? 0.85 : 0.23;
    const topB = darkMode ? 0.91 : 0.37;
    for (let i = 0; i < nVerts; i++) {
      const z = pos[i * 3 + 2];
      if (z < zWl - bootH) {
        cols[i * 3] = 0.76;
        cols[i * 3 + 1] = 0.22;
        cols[i * 3 + 2] = 0.17;
      } else if (z <= zWl + bootH) {
        cols[i * 3] = 0.97;
        cols[i * 3 + 1] = 0.98;
        cols[i * 3 + 2] = 0.99;
      } else {
        cols[i * 3] = topR;
        cols[i * 3 + 1] = topG;
        cols[i * 3 + 2] = topB;
      }
    }
    return buildBufferGeometry(pos, nrm, idx, cols);
  }, [hullScene, zWl, draftScene, lx, darkMode]);

  // Precompute trajectory bounds, full planned track line, wake ribbon geometry, and waypoint buoys
  const arenaData = useMemo(() => {
    const n = replay.t_s.length;
    const pts: THREE.Vector3[] = [];
    let minX = -lx;
    let maxX = lx;
    let minY = -lx;
    let maxY = lx;

    const wakePos = new Float32Array(Math.max(n, 2) * 2 * 3);
    const wakeCol = new Float32Array(Math.max(n, 2) * 2 * 3);
    const wakeIdx = new Uint32Array(Math.max(n - 1, 1) * 6);
    const halfWakeW = Math.max(0.58 * ly, 0.065 * lx);

    for (let i = 0; i < n; i++) {
      const wx = -replay.x_m[i] * sScale;
      const wy = replay.y_m[i] * sScale;
      const wz = 0.003 * lx;
      pts.push(new THREE.Vector3(wx, wy, wz));
      if (wx < minX) minX = wx;
      if (wx > maxX) maxX = wx;
      if (wy < minY) minY = wy;
      if (wy > maxY) maxY = wy;

      const psiRad = ((replay.psi_deg[i] || 0) * Math.PI) / 180.0;
      const uRat = Math.min(1.2, Math.max(0.0, Math.abs(replay.u_ms[i] || 0) / Math.max(replay.U0_ms, 0.05)));
      // Decelerating wake width during crash-stop + full Kelvin width at service speed
      const wLoc = halfWakeW * (replay.kind === "crash_stop" ? 0.34 + 0.72 * uRat : 0.85 + 0.2 * uRat);
      // Local starboard unit vector in scene coords for bow along [-cos(psi), +sin(psi)]: [+sin(psi), +cos(psi)]
      const sx = Math.sin(psiRad) * wLoc;
      const sy = Math.cos(psiRad) * wLoc;
      wakePos[i * 6 + 0] = wx - sx;
      wakePos[i * 6 + 1] = wy - sy;
      wakePos[i * 6 + 2] = wz;
      wakePos[i * 6 + 3] = wx + sx;
      wakePos[i * 6 + 4] = wy + sy;
      wakePos[i * 6 + 5] = wz;

      const isAstern = (replay.n_rps[i] || 0) < -0.01 || (replay.pitch_norm[i] ?? 1) < -0.05;
      const rC = isAstern ? 0.96 : darkMode ? 0.22 + 0.68 * uRat : 0.04 + 0.18 * uRat;
      const gC = isAstern ? 0.56 : darkMode ? 0.74 + 0.22 * uRat : 0.52 + 0.34 * uRat;
      const bC = isAstern ? 0.12 : darkMode ? 0.98 : 0.92;
      wakeCol[i * 6 + 0] = rC;
      wakeCol[i * 6 + 1] = gC;
      wakeCol[i * 6 + 2] = bC;
      wakeCol[i * 6 + 3] = rC;
      wakeCol[i * 6 + 4] = gC;
      wakeCol[i * 6 + 5] = bC;

      if (i < n - 1) {
        const b = i * 2;
        const o = i * 6;
        wakeIdx[o + 0] = b;
        wakeIdx[o + 1] = b + 1;
        wakeIdx[o + 2] = b + 2;
        wakeIdx[o + 3] = b + 1;
        wakeIdx[o + 4] = b + 3;
        wakeIdx[o + 5] = b + 2;
      }
    }

    const wpsScene: Array<[number, number]> = (replay.waypoints_m || []).map(([xm, ym]) => [
      -xm * sScale,
      ym * sScale,
    ]);
    for (const [wx, wy] of wpsScene) {
      if (wx < minX) minX = wx;
      if (wx > maxX) maxX = wx;
      if (wy < minY) minY = wy;
      if (wy > maxY) maxY = wy;
    }

    // Include maneuver markers & IMO regulatory fences in route bounding box so route markers never leave view
    const m = replay.markers || {};
    if (replay.kind === "turning_circle") {
      const advSceneX = -Number(m.advance_m ?? 3.1 * replay.L_m) * sScale;
      const tdSceneY = Number(m.tactical_diameter_m ?? 3.7 * replay.L_m) * sScale;
      const imoAdvX = -Number(m.imo_advance_limit_L ?? 4.5) * lx;
      const imoTdY = Number(m.imo_tactical_limit_L ?? 5.0) * lx;
      minX = Math.min(minX, advSceneX - 0.35 * lx, imoAdvX - 0.45 * lx);
      maxX = Math.max(maxX, 0.7 * lx);
      minY = Math.min(minY, -0.85 * lx);
      maxY = Math.max(maxY, tdSceneY + 0.55 * lx, imoTdY + 0.45 * lx);
    } else if (replay.kind === "zigzag") {
      const p1 = m.peak_1_pt_m as number[] | undefined;
      const p2 = m.peak_2_pt_m as number[] | undefined;
      if (p1 && p1.length >= 2) {
        minX = Math.min(minX, -p1[0] * sScale - 0.4 * lx);
        maxY = Math.max(maxY, p1[1] * sScale + 0.5 * lx);
        minY = Math.min(minY, p1[1] * sScale - 0.5 * lx);
      }
      if (p2 && p2.length >= 2) {
        minX = Math.min(minX, -p2[0] * sScale - 0.4 * lx);
        maxY = Math.max(maxY, p2[1] * sScale + 0.5 * lx);
        minY = Math.min(minY, p2[1] * sScale - 0.5 * lx);
      }
    } else if (replay.kind === "crash_stop") {
      const hrL = Math.max(Number(m.head_reach_over_L ?? 4.0), 1.5);
      const maxRungL = Math.min(20, Math.max(Math.ceil(hrL) + 1, 5));
      const halfCorridorY = Math.max(0.85 * lx, Math.abs(Number(m.lateral_deviation_over_L ?? 0)) * lx + 0.55 * lx);
      minX = Math.min(minX, -(maxRungL + 0.8) * lx);
      maxX = Math.max(maxX, 0.7 * lx);
      minY = Math.min(minY, -halfCorridorY * 1.35);
      maxY = Math.max(maxY, halfCorridorY * 0.9);
    }

    const wakeGeom = new THREE.BufferGeometry();
    wakeGeom.setAttribute("position", new THREE.BufferAttribute(wakePos, 3));
    wakeGeom.setAttribute("color", new THREE.BufferAttribute(wakeCol, 3));
    wakeGeom.setIndex(new THREE.BufferAttribute(wakeIdx, 1));
    wakeGeom.computeVertexNormals();

    const trackGeom = new THREE.BufferGeometry().setFromPoints(pts);
    const trackLineObj = new THREE.Line(
      trackGeom,
      new THREE.LineBasicMaterial({ color: darkMode ? "#94a3b8" : "#475569", transparent: true, opacity: 0.45 })
    );
    const wpLineObj =
      wpsScene.length >= 2
        ? new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(wpsScene.map(([x, y]) => new THREE.Vector3(x, y, 0.008 * lx))),
            new THREE.LineBasicMaterial({ color: "#10b981", transparent: true, opacity: 0.9 })
          )
        : null;

    const cxA = isSeakeeping ? 0 : 0.5 * (minX + maxX);
    const cyA = isSeakeeping ? 0 : 0.5 * (minY + maxY);
    const spanA = isSeakeeping ? 3.2 * lx : Math.max(maxX - minX, maxY - minY, 4.5 * lx);
    const startPt: [number, number] = [-(replay.x_m[0] || 0) * sScale, (replay.y_m[0] || 0) * sScale];
    const endPt: [number, number] = [-(replay.x_m[n - 1] || 0) * sScale, (replay.y_m[n - 1] || 0) * sScale];
    return { wakeGeom, trackLineObj, wpLineObj, wpsScene, cxA, cyA, spanA, n, startPt, endPt, minX, maxX, minY, maxY };
  }, [replay, sScale, lx, ly, darkMode, isSeakeeping]);

  // Precompute 3D Rough-Sea Irregular Wave Mesh when replay.kind === "seakeeping"
  const seakeepingWaveGrid = useMemo(() => {
    if (!isSeakeeping) return null;
    const nx = 84;
    const ny = 60;
    const xSpan = 5.4 * lx;
    const ySpan = 4.0 * lx;
    const nVerts = (nx + 1) * (ny + 1);
    const pos = new Float32Array(nVerts * 3);
    const col = new Float32Array(nVerts * 3);
    const baseXY = new Float32Array(nVerts * 2);
    const idx = new Uint32Array(nx * ny * 6);
    let v = 0;
    for (let j = 0; j <= ny; j++) {
      const y = -0.5 * ySpan + (ySpan * j) / ny;
      for (let i = 0; i <= nx; i++) {
        const x = -0.5 * xSpan + (xSpan * i) / nx;
        baseXY[v * 2] = x;
        baseXY[v * 2 + 1] = y;
        pos[v * 3] = x;
        pos[v * 3 + 1] = y;
        pos[v * 3 + 2] = 0;
        col[v * 3] = 0.08;
        col[v * 3 + 1] = 0.52;
        col[v * 3 + 2] = 0.84;
        v++;
      }
    }
    let p = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * (nx + 1) + i;
        const b = a + 1;
        const c = a + (nx + 1);
        const d = c + 1;
        idx[p++] = a;
        idx[p++] = b;
        idx[p++] = d;
        idx[p++] = a;
        idx[p++] = d;
        idx[p++] = c;
      }
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geom.setIndex(new THREE.BufferAttribute(idx, 1));
    geom.computeVertexNormals();
    return { geom, baseXY, nVerts };
  }, [isSeakeeping, lx]);

  useEffect(() => {
    return () => {
      seakeepingWaveGrid?.geom.dispose();
    };
  }, [seakeepingWaveGrid]);

  // Precompute maneuver-specific 3D reference lines (Turning Circle Advance/TD, Zig-Zag datum, Crash-Stop L-rungs)
  const maneuverGuideLines = useMemo(() => {
    const objs: THREE.Line[] = [];
    const mkLine = (ptsArr: Array<[number, number, number]>, hex: string, op: number = 0.78) => {
      const g = new THREE.BufferGeometry().setFromPoints(ptsArr.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
      return new THREE.Line(g, new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: op }));
    };
    const m = replay.markers || {};
    const zRef = 0.009 * lx;

    if (replay.kind === "turning_circle") {
      const advSceneX = -Number(m.advance_m ?? 3.1 * replay.L_m) * sScale;
      const trSceneY = Number(m.transfer_m ?? 1.5 * replay.L_m) * sScale;
      const tdSceneY = Number(m.tactical_diameter_m ?? 3.7 * replay.L_m) * sScale;
      const x180Scene = -Number(m.x_at_180_m ?? 1.4 * replay.L_m) * sScale;
      const imoAdvX = -Number(m.imo_advance_limit_L ?? 4.5) * lx;
      const imoTdY = Number(m.imo_tactical_limit_L ?? 5.0) * lx;

      // Initial approach heading line & Advance crosshair at psi = 90 deg
      objs.push(mkLine([[0.5 * lx, 0, zRef], [imoAdvX - 0.3 * lx, 0, zRef]], darkMode ? "#94a3b8" : "#475569", 0.5));
      objs.push(mkLine([[advSceneX, -0.35 * lx, zRef], [advSceneX, trSceneY + 0.45 * lx, zRef]], "#f59e0b", 0.9));
      // Tactical diameter span across circle at psi = 180 deg
      objs.push(mkLine([[x180Scene, 0, zRef], [x180Scene, tdSceneY, zRef]], "#0ea5e9", 0.92));
      // IMO regulatory limit fences (Advance <= 4.5 L & Tactical Diameter <= 5.0 L)
      objs.push(mkLine([[imoAdvX, -0.5 * lx, zRef], [imoAdvX, imoTdY, zRef]], "#ef4444", 0.55));
      objs.push(mkLine([[0.5 * lx, imoTdY, zRef], [imoAdvX, imoTdY, zRef]], "#ef4444", 0.55));
    } else if (replay.kind === "zigzag") {
      // Base course psi = 0 deg datum line
      objs.push(mkLine([[0.6 * lx, 0, zRef], [arenaData.minX - 0.8 * lx, 0, zRef]], darkMode ? "#38bdf8" : "#0284c7", 0.55));
      const p1 = m.peak_1_pt_m as number[] | undefined;
      const p2 = m.peak_2_pt_m as number[] | undefined;
      if (p1 && p1.length >= 2) {
        objs.push(mkLine([[-p1[0] * sScale, 0, zRef], [-p1[0] * sScale, p1[1] * sScale, zRef]], "#f59e0b", 0.85));
      }
      if (p2 && p2.length >= 2) {
        objs.push(mkLine([[-p2[0] * sScale, 0, zRef], [-p2[0] * sScale, p2[1] * sScale, zRef]], "#ec4899", 0.85));
      }
    } else if (replay.kind === "crash_stop") {
      const hrL = Math.max(Number(m.head_reach_over_L ?? 4.0), 1.5);
      const maxRungL = Math.min(20, Math.max(Math.ceil(hrL) + 1, 5));
      const halfCorridorY = Math.max(0.85 * lx, Math.abs(Number(m.lateral_deviation_over_L ?? 0)) * lx + 0.55 * lx);
      objs.push(mkLine([[0.5 * lx, 0, zRef], [-(maxRungL + 0.6) * lx, 0, zRef]], darkMode ? "#94a3b8" : "#475569", 0.45));
      for (let kL = 0; kL <= maxRungL; kL++) {
        const xk = -kL * lx;
        objs.push(
          mkLine(
            [[xk, -halfCorridorY, zRef], [xk, halfCorridorY, zRef]],
            kL === 0 ? "#10b981" : darkMode ? "#38bdf8" : "#0284c7",
            kL === 0 ? 0.85 : 0.42
          )
        );
      }
      const imoLimL = Number(m.imo_track_reach_limit_L ?? 15.0);
      if (imoLimL <= maxRungL + 3) {
        objs.push(mkLine([[-imoLimL * lx, -halfCorridorY * 1.2, zRef], [-imoLimL * lx, halfCorridorY * 1.2, zRef]], "#ef4444", 0.82));
      }
    }
    return objs;
  }, [replay, sScale, lx, darkMode, arenaData.minX]);

  useEffect(() => {
    return () => {
      for (const ln of maneuverGuideLines) {
        ln.geometry.dispose();
        (ln.material as THREE.Material).dispose();
      }
    };
  }, [maneuverGuideLines]);

  useDisposeGeometries([replayHullGeom]);
  useEffect(() => {
    return () => {
      arenaData.wakeGeom.dispose();
      arenaData.trackLineObj.geometry.dispose();
      (arenaData.trackLineObj.material as THREE.Material).dispose();
      arenaData.wpLineObj?.geometry.dispose();
      (arenaData.wpLineObj?.material as THREE.Material | undefined)?.dispose();
    };
  }, [arenaData]);

  // Reset playback clock when a new maneuver/mission is loaded
  useEffect(() => {
    timeRef.current = 0;
  }, [replay]);

  // Apply manual timeline scrub immediately (snap cameras & emit HUD on the very next frame)
  const justScrubbedRef = useRef<boolean>(false);
  useEffect(() => {
    if (scrubTimeReq.seq !== lastScrubSeqRef.current) {
      lastScrubSeqRef.current = scrubTimeReq.seq;
      timeRef.current = scrubTimeReq.t;
      justScrubbedRef.current = true;
    }
  }, [scrubTimeReq]);

  // Frame camera cleanly when switching to Bird's-Eye, clicking Fit Route, or starting a new replay
  useEffect(() => {
    const persp = camera as THREE.PerspectiveCamera;
    persp.near = Math.max(0.01 * lx, 0.002);
    persp.far = Math.max(arenaData.spanA * 24.0, 1500.0);
    persp.updateProjectionMatrix();

    if (camMode === "birdseye") {
      const aspect = Math.max(size.width / Math.max(size.height, 1), 0.5);
      const tanHalfV = Math.tan(((persp.fov || 38) * Math.PI) / 360);
      const tanHalfH = tanHalfV * aspect;
      const halfX = 0.5 * Math.max(arenaData.maxX - arenaData.minX, 3.0 * lx);
      const halfY = 0.5 * Math.max(arenaData.maxY - arenaData.minY, 2.5 * lx);
      const halfArena = Math.hypot(halfX, halfY);
      // Clear top replay banner & bottom transport deck at 1024x640
      const reqZ = Math.max(halfArena / Math.min(tanHalfH * 0.72, tanHalfV * 0.54), 1.32 * arenaData.spanA);
      camera.position.set(arenaData.cxA + 0.28 * reqZ, arenaData.cyA - 0.36 * reqZ, 0.92 * reqZ);
      if (controlsRef.current) {
        controlsRef.current.target.set(arenaData.cxA, arenaData.cyA, 0);
        controlsRef.current.update();
      }
    } else if (camMode === "stern") {
      const x0 = -(replay.x_m[0] || 0) * sScale;
      const y0 = (replay.y_m[0] || 0) * sScale;
      camera.position.set(x0 + 0.84 * lx, y0 + 0.34 * lx, 0.14 * lx);
      if (controlsRef.current) {
        controlsRef.current.target.set(x0 + 0.45 * lx, y0, -0.45 * draftScene);
        controlsRef.current.update();
      }
    } else if (isSeakeeping) {
      // Quartering bow-shoulder rough-sea framing so incoming 3D multi-directional waves & 6-DOF hull pitching/rolling shine
      camera.position.set(-1.25 * lx, 1.55 * lx, 0.72 * lx);
      if (controlsRef.current) {
        controlsRef.current.target.set(-0.04 * lx, 0, 0.02 * lx);
        controlsRef.current.update();
      }
    } else {
      // Wider Chase Cam framing behind stern (+X in scene) so nearby maneuver markers stay in frame
      const x0 = -(replay.x_m[0] || 0) * sScale;
      const y0 = (replay.y_m[0] || 0) * sScale;
      const psi0 = ((replay.psi_deg[0] || 0) * Math.PI) / 180.0;
      const cPsi = Math.cos(-psi0);
      const sPsi = Math.sin(-psi0);
      const bx = 2.25 * lx;
      const by = 0.95 * lx;
      camera.position.set(x0 + bx * cPsi - by * sPsi, y0 + bx * sPsi + by * cPsi, 0.78 * lx);
      if (controlsRef.current) {
        controlsRef.current.target.set(x0, y0, 0);
        controlsRef.current.update();
      }
    }
  }, [camMode, fitRouteSeq, arenaData, camera, size.width, size.height, controlsRef, lx, draftScene, replay, sScale, isSeakeeping]);

  useFrame(({ clock }, delta) => {
    const ts = replay.t_s;
    const n = ts.length;
    if (n < 2) return;
    const tEnd = Math.max(ts[n - 1], 0.01);

    if (playing) {
      timeRef.current += Math.min(delta, 0.08) * speedMult;
      if (timeRef.current > tEnd + 0.6 * speedMult) {
        timeRef.current = 0;
      }
    }
    const tCur = Math.min(Math.max(timeRef.current, 0), tEnd);

    // Binary search interval [lo, hi] in ts
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] <= tCur) lo = mid;
      else hi = mid;
    }
    const dtSeg = Math.max(ts[hi] - ts[lo], 1e-6);
    const f = Math.min(Math.max((tCur - ts[lo]) / dtSeg, 0), 1);
    const lerp = (arr: number[]) => (arr[lo] ?? 0) + f * ((arr[hi] ?? arr[lo] ?? 0) - (arr[lo] ?? 0));

    const xm = lerp(replay.x_m);
    const ym = lerp(replay.y_m);
    const zm = lerp(replay.z_m);
    const phiDeg = lerp(replay.phi_deg);
    const thetaDeg = lerp(replay.theta_deg);
    const psiDeg = lerp(replay.psi_deg);
    const uMs = lerp(replay.u_ms);
    const nRps = lerp(replay.n_rps);
    const pNorm = lerp(replay.pitch_norm);
    const deltaDeg = lerp(replay.delta_deg);
    const bowAccG = Array.isArray(replay.bow_acc_g) && replay.bow_acc_g.length === n ? lerp(replay.bow_acc_g) : null;
    let cppPitchDeg: number | null = null;
    if (Array.isArray(replay.cpp_pitch_deg) && replay.cpp_pitch_deg.length === n) {
      cppPitchDeg = lerp(replay.cpp_pitch_deg);
    } else if (Array.isArray(replay.frames) && replay.frames.length >= hi + 1 && replay.frames[lo]?.cpp_pitch_deg != null) {
      const c0 = Number(replay.frames[lo]?.cpp_pitch_deg ?? 0);
      const c1 = Number(replay.frames[hi]?.cpp_pitch_deg ?? c0);
      cppPitchDeg = c0 + f * (c1 - c0);
    }
    if (!isCppEff && cppPitchDeg !== null && Math.abs(cppPitchDeg) < 1e-4) {
      cppPitchDeg = null;
    }

    const sx = -xm * sScale;
    const sy = ym * sScale;
    const sz = -zm * sScale;
    const phiRad = (phiDeg * Math.PI) / 180.0;
    const thetaRad = (thetaDeg * Math.PI) / 180.0;
    const psiRad = (psiDeg * Math.PI) / 180.0;
    const deltaRad = (deltaDeg * Math.PI) / 180.0;

    if (shipGroupRef.current) {
      shipGroupRef.current.position.set(sx, sy, sz);
      shipGroupRef.current.rotation.set(-phiRad, thetaRad, -psiRad, "ZYX");
    }
    for (const rg of rudderGroupRefs.current) {
      if (rg) rg.rotation.z = deltaRad;
    }

    // Counter-rotating shaft spin: for CPP slew, shaft keeps turning ahead (+n0) while rigid blades pitch astern!
    const shaftSpinRatio = nRps / Math.max(replay.n0_rps, 0.1);
    const dSpin = shaftSpinRatio * Math.min(delta, 0.06) * 14.0;
    for (let si = 0; si < propSpinRefs.current.length; si++) {
      const pg = propSpinRefs.current[si];
      const epsH = si === 1 ? -1 : 1;
      if (pg) {
        pg.rotation.x -= epsH * dSpin;
      }
    }

    // Pure Rigid-Joint SO(3) CPP Blade + Bolted Palm Rotation around radial hub-palm spindle axis [0, 0, 1]
    let hudDeltaSpindleDeg: number | null = null;
    let hudPhi07Deg: number | null = null;
    if (isCppEff) {
      const phiDesRad = (phi07DesDeg * Math.PI) / 180.0;
      let deltaSpindleRad = 0;
      if (replay.kind === "crash_stop" || Math.abs(pNorm - 1.0) > 0.03) {
        // Exact hydrodynamic pitch kinematics tan(phi_07(t)) = pNorm * tan(phi_07,des)
        deltaSpindleRad = Math.atan(pNorm * Math.tan(phiDesRad)) - phiDesRad;
      } else if (cppPitchDeg !== null) {
        // Payload carries either a Studio-3 spindle offset (|x| <= 10 deg) or an absolute 0.7R pitch angle
        const dDeg = Math.abs(cppPitchDeg) > 10.0 ? cppPitchDeg - phi07DesDeg : cppPitchDeg;
        deltaSpindleRad = (dDeg * Math.PI) / 180.0;
      }
      hudDeltaSpindleDeg = (deltaSpindleRad * 180.0) / Math.PI;
      hudPhi07Deg = phi07DesDeg + hudDeltaSpindleDeg;
      for (let si = 0; si < 2; si++) {
        const epsH = si === 1 ? -1 : 1;
        const joints = spindleJointRefs.current[si] || [];
        for (const jg of joints) {
          if (jg) {
            jg.rotation.set(0, 0, epsH * deltaSpindleRad);
          }
        }
      }
    }

    const isBacking = nRps < -0.02 || pNorm < -0.05;
    const pulseAst = 0.92 + 0.14 * Math.sin(clock.getElapsedTime() * 9.0);
    const pulseAhd = 0.9 + 0.1 * Math.sin(clock.getElapsedTime() * 7.5);
    const isAheadThrust = !isBacking && Math.abs(nRps) > 0.03;
    for (const aw of asternWashRefs.current) {
      if (aw) {
        aw.visible = isBacking;
        if (isBacking) aw.scale.set(pulseAst, pulseAst, pulseAst);
      }
    }
    for (const fw of aheadWashRefs.current) {
      if (fw) {
        fw.visible = isAheadThrust;
        if (isAheadThrust) fw.scale.set(1, pulseAhd, 1);
      }
    }

    // Update 3D Rough-Sea Multi-Directional Irregular Wave Surface in lockstep with 6-DOF ship RAOs
    if (isSeakeeping && seakeepingWaveGrid && replay.wave_components && replay.wave_components.length > 0) {
      const wComps = replay.wave_components;
      const posAttr = seakeepingWaveGrid.geom.getAttribute("position") as THREE.BufferAttribute;
      const colAttr = seakeepingWaveGrid.geom.getAttribute("color") as THREE.BufferAttribute;
      const pArr = posAttr.array as Float32Array;
      const cArr = colAttr.array as Float32Array;
      const bXY = seakeepingWaveGrid.baseXY;
      const hsM = Math.max(Number(replay.markers?.Hs_m || 2.5), 0.25);
      const maxEtaScene = Math.max(0.55 * hsM * sScale, 1e-4);

      for (let v = 0; v < seakeepingWaveGrid.nVerts; v++) {
        const xSc = bXY[v * 2];
        const ySc = bXY[v * 2 + 1];
        // Map scene (xSc = -x_b * sScale, ySc = y_b * sScale) back to ship-centered Fossen meters
        const xShipM = -xSc / Math.max(sScale, 1e-8);
        const yShipM = ySc / Math.max(sScale, 1e-8);
        let zetaUpM = 0;
        for (let m = 0; m < wComps.length; m++) {
          const wc = wComps[m];
          const bRad = (wc.heading_deg * Math.PI) / 180.0;
          const pSgn = wc.phase_sign ?? 1.0;
          const ph = wc.omega_e_rad_s * tCur - pSgn * wc.k_rad_m * (xShipM * Math.cos(bRad) + yShipM * Math.sin(bRad)) + wc.phase_rad;
          zetaUpM += wc.amp_m * (Math.cos(ph) + 0.12 * Math.cos(2.0 * ph));
        }
        const zSc = zetaUpM * sScale;
        pArr[v * 3 + 2] = zSc;

        const tNorm = Math.max(0, Math.min(1, 0.5 + 0.5 * (zSc / maxEtaScene)));
        const foam = Math.pow(Math.max(0, (tNorm - 0.68) / 0.32), 1.6);
        if (darkMode) {
          cArr[v * 3 + 0] = 0.03 * (1 - tNorm) + 0.26 * tNorm + 0.62 * foam;
          cArr[v * 3 + 1] = 0.22 * (1 - tNorm) + 0.72 * tNorm + 0.25 * foam;
          cArr[v * 3 + 2] = 0.46 * (1 - tNorm) + 0.94 * tNorm + 0.06 * foam;
        } else {
          cArr[v * 3 + 0] = 0.02 * (1 - tNorm) + 0.16 * tNorm + 0.78 * foam;
          cArr[v * 3 + 1] = 0.38 * (1 - tNorm) + 0.74 * tNorm + 0.24 * foam;
          cArr[v * 3 + 2] = 0.68 * (1 - tNorm) + 0.94 * tNorm + 0.05 * foam;
        }
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      seakeepingWaveGrid.geom.computeVertexNormals();
    } else {
      // Reveal wake ribbon up to current ship position
      arenaData.wakeGeom.setDrawRange(0, Math.max(1, hi) * 6);
    }

    if (camMode === "stern" && controlsRef.current) {
      const cPsi = Math.cos(-psiRad);
      const sPsi = Math.sin(-psiRad);
      const bx = 0.86 * lx;
      const by = 0.34 * lx;
      const desiredCam = new THREE.Vector3(sx + bx * cPsi - by * sPsi, sy + bx * sPsi + by * cPsi, sz + 0.14 * lx);
      camera.position.lerp(desiredCam, justScrubbedRef.current ? 1.0 : 0.18);
      controlsRef.current.target.lerp(
        new THREE.Vector3(sx + 0.46 * lx * cPsi, sy + 0.46 * lx * sPsi, sz - 0.48 * draftScene),
        justScrubbedRef.current ? 1.0 : 0.22
      );
      controlsRef.current.update();
    } else if (camMode === "chase" && controlsRef.current && !isSeakeeping) {
      const cPsi = Math.cos(-psiRad);
      const sPsi = Math.sin(-psiRad);
      const bx = 2.05 * lx;
      const by = replay.kind === "turning_circle" ? 0.95 * lx : -0.78 * lx;
      const desiredCam = new THREE.Vector3(sx + bx * cPsi - by * sPsi, sy + bx * sPsi + by * cPsi, sz + 0.72 * lx);
      camera.position.lerp(desiredCam, justScrubbedRef.current ? 1.0 : 0.12);
      controlsRef.current.target.lerp(
        new THREE.Vector3(sx - 0.16 * lx * cPsi, sy - 0.16 * lx * sPsi, sz - 0.08 * lx),
        justScrubbedRef.current ? 1.0 : 0.18
      );
      controlsRef.current.update();
    }

    const nowMs = performance.now();
    if (justScrubbedRef.current || nowMs - lastHudEmitRef.current >= 75) {
      justScrubbedRef.current = false;
      lastHudEmitRef.current = nowMs;
      onHudTick({
        idx: lo,
        t_s: tCur,
        u_kn: uMs / 0.514444,
        rpm: nRps * 60.0,
        pitch_norm: pNorm,
        cpp_pitch_deg: isCppEff ? hudDeltaSpindleDeg : cppPitchDeg,
        phi07_cur_deg: hudPhi07Deg,
        delta_deg: deltaDeg,
        psi_deg: psiDeg,
        phi_deg: phiDeg,
        theta_deg: thetaDeg,
        z_heave_m: -zm,
        bow_acc_g: bowAccG,
        x_L: xm / Math.max(replay.L_m, 1e-6),
        y_L: ym / Math.max(replay.L_m, 1e-6),
      });
    }
  });

  const rudChord = Math.max(0.030 * lx, 0.82 * propR);
  const rudSpan = Math.max(0.60 * draftScene, 1.82 * propR);
  const yShaftOff = nPropEff >= 2 ? Math.max(0.24 * ly, 1.18 * propR) : 0;
  const shaftYOffsets = nPropEff >= 2 ? [+yShaftOff, -yShaftOff] : [0];
  const oceanSize = Math.max(arenaData.spanA * 2.8, 16 * lx);
  const badgeW = Math.max(0.38 * lx, 0.062 * arenaData.spanA);
  const m = replay.markers || {};

  return (
    <group>
      {/* Ocean Surface: Dynamic Multi-Directional Irregular 3D Waves (Seakeeping) or Calm Sea-Trial Plane */}
      {isSeakeeping && seakeepingWaveGrid ? (
        <>
          <mesh ref={seaWaveMeshRef} geometry={seakeepingWaveGrid.geom} receiveShadow renderOrder={2}>
            <meshPhysicalMaterial
              color="#ffffff"
              vertexColors
              transparent
              opacity={darkMode ? 0.86 : 0.82}
              roughness={0.16}
              metalness={0.10}
              clearcoat={0.45}
              side={THREE.DoubleSide}
            />
          </mesh>
          <Grid
            position={[0, 0, -0.02 * lx]}
            rotation={[Math.PI / 2, 0, 0]}
            args={[5.4 * lx, 4.0 * lx]}
            cellSize={0.5 * lx}
            sectionSize={lx}
            cellColor={darkMode ? "#1e3a5f" : "#64748b"}
            sectionColor={darkMode ? "#38bdf8" : "#0284c7"}
            fadeDistance={4.2 * lx}
          />
          {(() => {
            const hdgDeg = Number(m.heading_deg ?? 180);
            const hRad = (hdgDeg * Math.PI) / 180.0;
            const wYaw = Math.atan2(Math.sin(hRad), -Math.cos(hRad));
            return (
              <>
                <SingleFlowArrow3D
                  tipPos={[0.55 * lx, -1.05 * lx, 0.16 * lx]}
                  length={0.42 * lx}
                  yawRad={wYaw}
                  color="#0284c7"
                  emissive="#38bdf8"
                  opacity={0.95}
                  pulse={true}
                />
                <ReplayBillboardBadge3D
                  position={[0.65 * lx, -1.32 * lx, 0.36 * lx]}
                  line1={`WAVES β=${hdgDeg.toFixed(0)}° (${m.heading_label || "Rough Sea"})`}
                  line2={`Hs=${Number(m.Hs_m ?? 2.5).toFixed(2)}m · Tp=${Number(m.Tp_s ?? 9.0).toFixed(1)}s`}
                  borderHex="#38bdf8"
                  width={0.44 * lx}
                />
              </>
            );
          })()}
        </>
      ) : (
        <>
          <mesh position={[arenaData.cxA, arenaData.cyA, -0.002 * lx]} receiveShadow>
            <planeGeometry args={[oceanSize, oceanSize]} />
            <meshPhysicalMaterial
              color={darkMode ? "#0c2d48" : "#0ea5e9"}
              transparent
              opacity={darkMode ? 0.58 : 0.24}
              roughness={0.22}
              metalness={0.08}
              depthWrite={false}
            />
          </mesh>
          <Grid
            position={[arenaData.cxA, arenaData.cyA, 0.001 * lx]}
            rotation={[Math.PI / 2, 0, 0]}
            args={[oceanSize, oceanSize]}
            cellSize={lx}
            sectionSize={5 * lx}
            cellColor={darkMode ? "#1e3a5f" : "#64748b"}
            sectionColor={darkMode ? "#38bdf8" : "#0284c7"}
            fadeDistance={oceanSize * 0.72}
          />
        </>
      )}

      {/* Maneuver-Specific Reference Lines & 3D Engineering Callouts (hidden in close-up Stern Prop/Rudder cam) */}
      {!isSeakeeping && camMode !== "stern" && maneuverGuideLines.map((ln, idx) => <primitive key={`guide-${idx}`} object={ln} />)}

      {/* Planned Mission Waypoint Channel & Navigational Gate Buoys */}
      {!isSeakeeping && arenaData.wpLineObj && <primitive object={arenaData.wpLineObj} />}
      {!isSeakeeping &&
        arenaData.wpsScene.map(([wx, wy], idx) => (
          <group key={idx} position={[wx, wy, 0]}>
            <mesh position={[0, 0, 0.14 * lx]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.025 * lx, 0.042 * lx, 0.28 * lx, 16]} />
              <meshStandardMaterial
                color={idx === 0 ? "#0ea5e9" : idx === arenaData.wpsScene.length - 1 ? "#f59e0b" : "#10b981"}
                emissive={idx === arenaData.wpsScene.length - 1 ? "#d97706" : "#059669"}
                emissiveIntensity={0.45}
              />
            </mesh>
            <mesh position={[0, 0, 0.006 * lx]}>
              <ringGeometry args={[0.16 * lx, 0.21 * lx, 28]} />
              <meshBasicMaterial color="#10b981" transparent opacity={0.62} side={THREE.DoubleSide} />
            </mesh>
            <ReplayBillboardBadge3D
              position={[0, 0, 0.36 * lx]}
              line1={`WP${idx}${idx === 0 ? " START" : idx === arenaData.wpsScene.length - 1 ? " FINISH" : ""}`}
              borderHex={idx === 0 ? "#38bdf8" : idx === arenaData.wpsScene.length - 1 ? "#f59e0b" : "#10b981"}
              width={badgeW * 0.56}
            />
          </group>
        ))}

      {/* IMO 35° Turning Circle 3D Reference Beacons & Readout Badges */}
      {replay.kind === "turning_circle" && camMode !== "stern" && (() => {
        const advL = Number(m.advance_over_L ?? 3.1);
        const advM = Number(m.advance_m ?? advL * replay.L_m);
        const trM = Number(m.transfer_m ?? 1.5 * replay.L_m);
        const tdL = Number(m.tactical_diameter_over_L ?? 3.7);
        const tdM = Number(m.tactical_diameter_m ?? tdL * replay.L_m);
        const x180M = Number(m.x_at_180_m ?? 1.4 * replay.L_m);
        const advLimL = Number(m.imo_advance_limit_L ?? 4.5);
        const tdLimL = Number(m.imo_tactical_limit_L ?? 5.0);
        return (
          <>
            <ReplayBillboardBadge3D
              position={[arenaData.startPt[0] + 0.18 * lx, arenaData.startPt[1] - 0.56 * lx, 0.34 * lx]}
              line1={`HELM δ=${Number(m.rudder_cmd_deg ?? 35).toFixed(0)}° STBD`}
              line2={`Start (0L,0L) · Heel ${Number(m.steady_heel_deg ?? 0).toFixed(1)}°`}
              borderHex="#10b981"
              width={badgeW * 0.92}
            />
            <group position={[-advM * sScale, trM * sScale, 0]}>
              <mesh position={[0, 0, 0.11 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                <cylinderGeometry args={[0.024 * lx, 0.036 * lx, 0.22 * lx, 16]} />
                <meshStandardMaterial color="#f59e0b" emissive="#d97706" emissiveIntensity={0.45} />
              </mesh>
              <ReplayBillboardBadge3D
                position={[0, -0.32 * lx, 0.34 * lx]}
                line1={`ψ=90° ADV ${advL.toFixed(2)}L (${advM.toFixed(0)}m)`}
                line2={`IMO ≤ ${advLimL.toFixed(1)}L · ${m.advance_pass !== false ? "PASS" : "CHECK"}`}
                borderHex="#f59e0b"
                width={badgeW * 0.95}
              />
            </group>
            <group position={[-x180M * sScale, tdM * sScale, 0]}>
              <mesh position={[0, 0, 0.11 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                <cylinderGeometry args={[0.024 * lx, 0.036 * lx, 0.22 * lx, 16]} />
                <meshStandardMaterial color="#0ea5e9" emissive="#0284c7" emissiveIntensity={0.45} />
              </mesh>
              <ReplayBillboardBadge3D
                position={[0, 0.32 * lx, 0.34 * lx]}
                line1={`ψ=180° TD ${tdL.toFixed(2)}L (${tdM.toFixed(0)}m)`}
                line2={`IMO ≤ ${tdLimL.toFixed(1)}L · ${m.tactical_pass !== false ? "PASS" : "CHECK"}`}
                borderHex="#38bdf8"
                width={badgeW * 0.95}
              />
            </group>
          </>
        );
      })()}

      {/* IMO 10/10 & 20/20 Zig-Zag Helm Reversal & Heading Overshoot 3D Indicators */}
      {replay.kind === "zigzag" && camMode !== "stern" && (() => {
        const zzDeg = Number(m.zigzag_deg ?? 20);
        const ov1 = Number(m.overshoot_1_deg ?? 0);
        const ov2 = Number(m.overshoot_2_deg ?? 0);
        const ov1Lim = Number(m.imo_ov1_limit_deg ?? 25);
        const p1 = m.peak_1_pt_m as number[] | undefined;
        const p2 = m.peak_2_pt_m as number[] | undefined;
        const execs = (m.exec_pts_m as number[][] | undefined) || [];
        return (
          <>
            {execs.slice(0, 3).map((ep, ei) => (
              <group key={`zz-ex-${ei}`} position={[-ep[0] * sScale, ep[1] * sScale, 0]}>
                <mesh position={[0, 0, 0.08 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                  <cylinderGeometry args={[0.018 * lx, 0.028 * lx, 0.16 * lx, 14]} />
                  <meshStandardMaterial color="#10b981" emissive="#059669" emissiveIntensity={0.4} />
                </mesh>
                <ReplayBillboardBadge3D
                  position={[0, 0, 0.25 * lx]}
                  line1={`EXEC #${ei + 1}  δ → ${ep[2] >= 0 ? `+${ep[2].toFixed(0)}°` : `${ep[2].toFixed(0)}°`}`}
                  borderHex="#10b981"
                  width={badgeW * 0.78}
                />
              </group>
            ))}
            {p1 && p1.length >= 3 && (
              <group position={[-p1[0] * sScale, p1[1] * sScale, 0]}>
                <mesh position={[0, 0, 0.11 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                  <cylinderGeometry args={[0.024 * lx, 0.036 * lx, 0.22 * lx, 16]} />
                  <meshStandardMaterial color="#f59e0b" emissive="#d97706" emissiveIntensity={0.5} />
                </mesh>
                <ReplayBillboardBadge3D
                  position={[0, 0, 0.36 * lx]}
                  line1={`1st OVERSHOOT  +${ov1.toFixed(1)}° (ψ_max = ${p1[2].toFixed(1)}°)`}
                  line2={`IMO ${zzDeg}/${zzDeg} Limit ≤ ${ov1Lim.toFixed(1)}° · ${m.pass !== false ? "PASS ✓" : "CHECK"}`}
                  borderHex="#f59e0b"
                  width={badgeW * 1.12}
                />
              </group>
            )}
            {p2 && p2.length >= 3 && Math.abs(p2[2]) > 0.5 && (
              <group position={[-p2[0] * sScale, p2[1] * sScale, 0]}>
                <mesh position={[0, 0, 0.11 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                  <cylinderGeometry args={[0.024 * lx, 0.036 * lx, 0.22 * lx, 16]} />
                  <meshStandardMaterial color="#ec4899" emissive="#db2777" emissiveIntensity={0.5} />
                </mesh>
                <ReplayBillboardBadge3D
                  position={[0, 0, 0.36 * lx]}
                  line1={`2nd OVERSHOOT  +${ov2.toFixed(1)}° (ψ_min = ${p2[2].toFixed(1)}°)`}
                  borderHex="#ec4899"
                  width={badgeW * 1.02}
                />
              </group>
            )}
          </>
        );
      })()}

      {/* IMO Full-Astern Crash-Stop Ship-Length Distance Markers (0 L, 1 L, 2 L, ...) & Reversal / Stop Callouts */}
      {replay.kind === "crash_stop" && camMode !== "stern" && (() => {
        const hrL = Math.max(Number(m.head_reach_over_L ?? 4.0), 1.5);
        const trL = Number(m.track_reach_over_L ?? hrL);
        const imoLimL = Number(m.imo_track_reach_limit_L ?? 15.0);
        const maxRungL = Math.min(20, Math.max(Math.ceil(hrL) + 1, 5));
        const halfCorridorY = Math.max(0.85 * lx, Math.abs(Number(m.lateral_deviation_over_L ?? 0)) * lx + 0.55 * lx);
        const stepLabel = maxRungL > 10 ? 2 : 1;
        const revPt = m.rev_pt_m as number[] | undefined;
        const stopPt = (m.stop_pt_m as number[] | undefined) || [hrL * replay.L_m, 0];
        return (
          <>
            {Array.from({ length: maxRungL + 1 }, (_, kL) => kL)
              .filter((kL) => kL % stepLabel === 0 || kL === Math.round(hrL))
              .map((kL) => (
                <ReplayBillboardBadge3D
                  key={`cs-rung-${kL}`}
                  position={[-kL * lx, -halfCorridorY * 1.18, 0.22 * lx]}
                  line1={kL === 0 ? "0L ASTERN" : `${kL}L (${(kL * replay.L_m).toFixed(0)}m)`}
                  borderHex={kL === 0 ? "#10b981" : "#38bdf8"}
                  width={badgeW * 0.62}
                />
              ))}
            {revPt && revPt.length >= 2 && (
              <group position={[-revPt[0] * sScale, revPt[1] * sScale, 0]}>
                <mesh position={[0, 0, 0.09 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                  <cylinderGeometry args={[0.02 * lx, 0.03 * lx, 0.18 * lx, 14]} />
                  <meshStandardMaterial color="#f59e0b" emissive="#d97706" emissiveIntensity={0.45} />
                </mesh>
                <ReplayBillboardBadge3D
                  position={[0, 0.35 * lx, 0.34 * lx]}
                  line1={`${isCppEff ? "CPP PITCH" : "SHAFT"} ASTERN @ ${Number(m.shaft_reversal_time_s ?? 0).toFixed(1)}s`}
                  borderHex="#f59e0b"
                  width={badgeW * 0.85}
                />
              </group>
            )}
            <group position={[-stopPt[0] * sScale, stopPt[1] * sScale, 0]}>
              <mesh position={[0, 0, 0.12 * lx]} rotation={[Math.PI / 2, 0, 0]}>
                <cylinderGeometry args={[0.026 * lx, 0.04 * lx, 0.24 * lx, 16]} />
                <meshStandardMaterial color="#ef4444" emissive="#dc2626" emissiveIntensity={0.5} />
              </mesh>
              <ReplayBillboardBadge3D
                position={[0, 0.38 * lx, 0.40 * lx]}
                line1={`STOPPED Track ${trL.toFixed(2)}L · ${Number(m.stop_time_s ?? 0).toFixed(1)}s`}
                line2={`Head ${hrL.toFixed(2)}L ≤ ${imoLimL.toFixed(1)}L · ${m.track_reach_pass !== false ? "PASS" : "CHECK"}`}
                borderHex={m.track_reach_pass !== false ? "#10b981" : "#f59e0b"}
                width={badgeW * 0.98}
              />
            </group>
          </>
        );
      })()}

      {/* Trajectory Guide + Start/End Markers + Growing Kelvin/Astern Wake Ribbon */}
      {!isSeakeeping && (
        <>
          <primitive object={arenaData.trackLineObj} />
          {camMode !== "stern" && (
            <>
              <mesh position={[arenaData.startPt[0], arenaData.startPt[1], 0.008 * lx]}>
                <ringGeometry args={[0.09 * lx, 0.14 * lx, 24]} />
                <meshBasicMaterial color="#10b981" transparent opacity={0.88} side={THREE.DoubleSide} />
              </mesh>
              <mesh position={[arenaData.endPt[0], arenaData.endPt[1], 0.008 * lx]}>
                <ringGeometry args={[0.09 * lx, 0.14 * lx, 24]} />
                <meshBasicMaterial color="#ef4444" transparent opacity={0.88} side={THREE.DoubleSide} />
              </mesh>
            </>
          )}
          <mesh geometry={arenaData.wakeGeom} renderOrder={4}>
            <meshBasicMaterial vertexColors transparent opacity={darkMode ? 0.65 : 0.76} side={THREE.DoubleSide} depthWrite={false} />
          </mesh>
        </>
      )}

      {/* Moving 6-DOF Vessel + Single/Twin Rigid-Joint SO(3) CPP/FPP Propellers + Articulated ±35° Twin/Single Rudders */}
      <group ref={shipGroupRef}>
        {replayHullGeom && (
          <mesh geometry={replayHullGeom} position={[-cxHull, -cyHull, -zWl]} castShadow receiveShadow>
            <meshStandardMaterial vertexColors metalness={0.22} roughness={0.40} side={THREE.DoubleSide} />
          </mesh>
        )}

        {shaftYOffsets.map((ySh, si) => {
          const rGeoms = si === 1 && portRotorGeoms ? portRotorGeoms : stbdRotorGeoms;
          const rHubLoc = (isCppEff ? 0.29 : 0.21) * propR;
          return (
            <React.Fragment key={`shaft-assy-${si}`}>
              <group position={[0.464 * lx, ySh, -0.58 * draftScene]}>
                {/* Exposed Duplex Stainless Tailshaft Strut Barrel */}
                <mesh position={[-0.55 * propR, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
                  <cylinderGeometry args={[0.52 * rHubLoc, 0.58 * rHubLoc, 0.95 * propR, 14]} />
                  <meshStandardMaterial color="#94a3b8" metalness={0.82} roughness={0.24} />
                </mesh>

                <group
                  ref={(el) => {
                    propSpinRefs.current[si] = el;
                  }}
                >
                  {/* Spherical CPP Servo Hub Barrel or Monobloc FPP Boss + Streamlined Boss Cap */}
                  {isCppEff ? (
                    <mesh>
                      <sphereGeometry args={[rHubLoc, 22, 18]} />
                      <meshStandardMaterial color="#b45309" metalness={0.76} roughness={0.26} />
                    </mesh>
                  ) : (
                    <mesh rotation={[0, 0, Math.PI / 2]}>
                      <cylinderGeometry args={[0.88 * rHubLoc, rHubLoc, 0.62 * propR, 18]} />
                      <meshStandardMaterial color="#b45309" metalness={0.76} roughness={0.26} />
                    </mesh>
                  )}
                  <mesh position={[0.92 * rHubLoc, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
                    <coneGeometry args={[0.78 * rHubLoc, 0.95 * rHubLoc, 18]} />
                    <meshStandardMaterial color="#92400e" metalness={0.74} roughness={0.28} />
                  </mesh>

                  {/* Z Individual Rigid Hydrofoil Blades + Conformal Bolted Palm Collars pivoting purely in SO(3) around radial +Z */}
                  {Array.from({ length: zBladesEff }, (_, bi) => (
                    <group key={bi} rotation={[(bi * 2 * Math.PI) / zBladesEff, 0, 0]}>
                      <group
                        ref={(el) => {
                          if (!spindleJointRefs.current[si]) spindleJointRefs.current[si] = [];
                          spindleJointRefs.current[si][bi] = el;
                        }}
                      >
                        <mesh geometry={rGeoms.bladeGeom} castShadow>
                          <meshStandardMaterial color="#eab308" metalness={0.78} roughness={0.22} side={THREE.DoubleSide} />
                        </mesh>
                        {rGeoms.palmGeom && (
                          <mesh geometry={rGeoms.palmGeom}>
                            <meshStandardMaterial color="#d97706" metalness={0.80} roughness={0.24} />
                          </mesh>
                        )}
                        {rGeoms.boltsGeom && (
                          <mesh geometry={rGeoms.boltsGeom}>
                            <meshStandardMaterial color="#e2e8f0" metalness={0.88} roughness={0.18} />
                          </mesh>
                        )}
                      </group>
                    </group>
                  ))}
                </group>

                {/* Astern Braking Wash Ring + Ahead Slipstream Cone */}
                <mesh
                  ref={(el) => {
                    asternWashRefs.current[si] = el;
                  }}
                  visible={false}
                  rotation={[0, Math.PI / 2, 0]}
                >
                  <torusGeometry args={[1.16 * propR, 0.11 * propR, 10, 24]} />
                  <meshBasicMaterial color="#f59e0b" transparent opacity={0.85} />
                </mesh>
                <mesh
                  ref={(el) => {
                    aheadWashRefs.current[si] = el;
                  }}
                  visible={false}
                  position={[1.45 * propR, 0, 0]}
                  rotation={[0, 0, Math.PI / 2]}
                >
                  <coneGeometry args={[1.02 * propR, 2.5 * propR, 18, 1, true]} />
                  <meshBasicMaterial color="#38bdf8" transparent opacity={0.26} side={THREE.DoubleSide} depthWrite={false} />
                </mesh>
              </group>

              {/* Articulated Twin / Single Stern Spade Rudder + Forged Stock rotating live by delta(t) */}
              <group
                ref={(el) => {
                  rudderGroupRefs.current[si] = el;
                }}
                position={[0.490 * lx, ySh, -0.52 * draftScene]}
              >
                <mesh position={[0, 0, 0.56 * rudSpan]}>
                  <cylinderGeometry args={[0.09 * rudChord, 0.09 * rudChord, 0.35 * rudSpan, 12]} />
                  <meshStandardMaterial color="#cbd5e1" metalness={0.85} roughness={0.2} />
                </mesh>
                <mesh position={[0.34 * rudChord, 0, 0]} castShadow>
                  <boxGeometry args={[rudChord, Math.max(0.16 * rudChord, 0.004 * lx), rudSpan]} />
                  <meshStandardMaterial color="#dc2626" emissive="#991b1b" emissiveIntensity={0.24} metalness={0.32} roughness={0.38} />
                </mesh>
              </group>
            </React.Fragment>
          );
        })}
      </group>
    </group>
  );
};

export const Viewport3D: React.FC<{
  activeStudio: string;
  activeSubject?: InspectorSubjectId | null;
  onSelectSubject?: (subject: InspectorSubjectId | null) => void;
  onNotify?: (msg: string, tone?: "ok" | "warn") => void;
  pendingResynth?: boolean;
  propellerEnabled?: boolean;
  axesConfig?: { length_axis?: string; up_axis?: string } | null;
  meshPreviewLoading?: boolean;
  replayMeta?: { mode?: string; method?: string; inputRevision?: string; freshness?: string } | null;
  cfdViewportMeta?: {
    projectName?: string;
    runLabel?: string;
    requestedFlowMode?: "auto" | "bare" | "selfprop";
    stale?: boolean;
    staleReason?: string | null;
  } | null;
  hullScene: DecodedHRBS | null;
  sceneOverlays?: Record<string, any>;
  wavesPreview?: Record<string, any>;
  flowInfo?: {
    speedMs: number;
    speedKn: number;
    froude: number;
    isFullScale: boolean;
    wakeEff: number;
  };
  propulsorKind?: string;
  shaftLayout?: PropulsorShaftLayout | null;
  rotorScene: DecodedHRBS | null;
  cfdScene: DecodedHRBS | null;
  cfdFlowfieldScene?: DecodedHRBS | null;
  onChangeCfdFlowMode?: (mode: "bare" | "selfprop") => void;
  onScrubCfdSectionPos?: (pos: number) => void;
  onChangeCfdDepthIdx?: (idx: number) => void;
  onChangeVortexIso?: (opts: { criterion?: "q" | "lambda2"; level?: number | null }) => void;
  onChangeSuctionLevel?: (level: number | null) => void;
  fluentMeshScene?: DecodedHRBS | null;
  hasOpenWaterMrf?: boolean;
  meshPreviewOpen?: boolean;
  meshPreviewSourceMode?: "auto" | "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf";
  meshPreviewGroups?: Record<string, boolean>;
  meshCutOffsets?: { x: number | null; y: number | null; z: number | null };
  onToggleMeshPreview?: () => void;
  onPreviewPreMesh?: () => void;
  onChangeMeshSourceMode?: (mode: "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf") => void;
  onCreateMeshNow?: () => void;
  onChangeMeshPreviewGroups?: (next: Record<string, boolean>) => void;
  onChangeMeshCutOffsets?: (next: { x: number | null; y: number | null; z: number | null }) => void;
  zWl: number;
  darkMode: boolean;
  scalarMode: string;
  onChangeScalarMode: (m: string) => void;
  pitchDeg: number;
  onChangePitchDeg: (deg: number) => void;
  helmDeg?: number;
  onChangeHelmDeg?: (deg: number) => void;
  unloadedCam: boolean;
  onToggleUnloadedCam: (u: boolean) => void;
  onAssignFaceGroup: (faceIdx: number, group: string) => void;
  onSelectBoi?: (name: string) => void;
  onUpdateDomain?: (patch: Record<string, any>) => void;
  onOpenCompare3D?: () => void;
  seaTrialReplay?: SeaTrialReplayPayload | null;
  onExitSeaTrialReplay?: () => void;
}> = ({
  activeStudio,
  activeSubject,
  onSelectSubject,
  onNotify,
  pendingResynth = false,
  propellerEnabled,
  axesConfig = null,
  meshPreviewLoading = false,
  replayMeta = null,
  cfdViewportMeta = null,
  hullScene,
  sceneOverlays,
  wavesPreview,
  flowInfo,
  propulsorKind = "fpp",
  shaftLayout = null,
  rotorScene,
  cfdScene,
  cfdFlowfieldScene = null,
  onChangeCfdFlowMode,
  onScrubCfdSectionPos,
  onChangeCfdDepthIdx,
  onChangeVortexIso,
  onChangeSuctionLevel,
  fluentMeshScene = null,
  hasOpenWaterMrf = false,
  meshPreviewOpen = false,
  meshPreviewSourceMode = "auto",
  meshPreviewGroups = { hull: true, centre: true, water: true, outer: false },
  meshCutOffsets = { x: null, y: null, z: null },
  onToggleMeshPreview,
  onPreviewPreMesh,
  onChangeMeshSourceMode,
  onCreateMeshNow,
  onChangeMeshPreviewGroups,
  onChangeMeshCutOffsets,
  zWl,
  darkMode,
  scalarMode,
  onChangeScalarMode,
  pitchDeg,
  onChangePitchDeg,
  helmDeg = 0,
  onChangeHelmDeg,
  unloadedCam,
  onToggleUnloadedCam,
  onAssignFaceGroup,
  onSelectBoi,
  onUpdateDomain,
  onOpenCompare3D,
  seaTrialReplay = null,
  onExitSeaTrialReplay,
}) => {
  const controlsRef = useRef<any>(null);
  const canvasDomRef = useRef<HTMLCanvasElement | null>(null);
  const [cameraOrientation, setCameraOrientation] = useState<CameraOrientationId>("iso");
  const [focusTarget, setFocusTarget] = useState<CameraFocusTargetId>("hull");
  const [presetSeq, setPresetSeq] = useState<number>(1);
  const [sectionClipEnabled, setSectionClipEnabled] = useState<boolean>(false);
  const [sectionClipAxis, setSectionClipAxis] = useState<"x" | "y" | "z">("y");
  const [sectionClipNorm, setSectionClipNorm] = useState<number>(0.5);
  const [legendOpen, setLegendOpen] = useState<boolean>(false);
  const [meshSolo, setMeshSolo] = useState<boolean>(false);
  const [flowBadgeMode, setFlowBadgeMode] = useState<"full" | "compact" | "hidden">("full");
  const [preMeshResetSeq, setPreMeshResetSeq] = useState<number>(0);
  const [eventSubject, setEventSubject] = useState<InspectorSubjectId | null>(null);
  const [eventPendingResynth, setEventPendingResynth] = useState<boolean>(false);
  const [eventMeshLoading, setEventMeshLoading] = useState<boolean>(false);
  const effSubject = activeSubject !== undefined ? activeSubject : eventSubject;
  const triggerCamera = (nextOri?: CameraOrientationId, nextTarget?: CameraFocusTargetId) => {
    if (nextOri) setCameraOrientation(nextOri);
    if (nextTarget) setFocusTarget(nextTarget);
    setPresetSeq((s) => s + 1);
  };
  const [replayPlaying, setReplayPlaying] = useState<boolean>(true);
  const [replaySpeed, setReplaySpeed] = useState<number>(4);
  const [replayCam, setReplayCam] = useState<"chase" | "birdseye" | "stern">("birdseye");
  const [replayFitSeq, setReplayFitSeq] = useState<number>(0);
  const [boiFocusSingle, setBoiFocusSingle] = useState<boolean>(false);
  const [replayScrub, setReplayScrub] = useState<{ t: number; seq: number }>({ t: 0, seq: 0 });
  const [replayHud, setReplayHud] = useState<ReplayHudReadout>({
    idx: 0,
    t_s: 0,
    u_kn: 0,
    rpm: 0,
    pitch_norm: 1,
    cpp_pitch_deg: null,
    delta_deg: 0,
    psi_deg: 0,
    phi_deg: 0,
    theta_deg: 0,
    z_heave_m: 0,
    bow_acc_g: null,
    x_L: 0,
    y_L: 0,
  });

  useEffect(() => {
    if (seaTrialReplay && seaTrialReplay.t_s?.length >= 2) {
      setReplayPlaying(true);
      const tMax = seaTrialReplay.t_s[seaTrialReplay.t_s.length - 1] || 20;
      if (seaTrialReplay.kind === "seakeeping") {
        setReplaySpeed(1);
        setReplayCam("chase");
      } else {
        setReplaySpeed(tMax > 55 ? 4 : 1);
        // Default horizontal sea-trial replays (35-deg turn, zig-zag, crash-stop, autopilot) to Bird's-Eye so all route markers start in view
        setReplayCam("birdseye");
        setReplayFitSeq((s) => s + 1);
      }
      setReplayScrub((s) => ({ t: 0, seq: s.seq + 1 }));
    } else {
      setPresetSeq((s) => s + 1);
    }
  }, [seaTrialReplay]);
  const [pickFacesMode, setPickFacesMode] = useState(false);
  const [measureMode, setMeasureMode] = useState(false);
  const [measurePts, setMeasurePts] = useState<Array<[number, number, number]>>([]);
  const [gizmoMode, setGizmoMode] = useState(false);
  const [liveDragDelta, setLiveDragDelta] = useState<{
    kind: "boi" | "disk";
    name: string;
    delta: [number, number, number];
  } | null>(null);
  const [shroudCutaway, setShroudCutaway] = useState(true);
  const [zebraFreq, setZebraFreq] = useState<number>(18.0);
  const [rotorWireframe, setRotorWireframe] = useState<boolean>(false);
  const [rotorClipEnabled, setRotorClipEnabled] = useState<boolean>(false);
  const [rotorClipAxis, setRotorClipAxis] = useState<"x" | "r">("r");
  const [rotorClipFrac, setRotorClipFrac] = useState<number>(0.68);
  const [selectedFaceIdx, setSelectedFaceIdx] = useState<number | null>(null);
  const [customGroupTxt, setCustomGroupTxt] = useState("");
  const [spinActive, setSpinActive] = useState(false);
  const [layersOpen, setLayersOpen] = useState(false);
  const [cfdHullField, setCfdHullField] = useState<string>("hull_cp");
  const [showCfdMeshEdges, setShowCfdMeshEdges] = useState<boolean>(false);
  const [cfdMirrorFull, setCfdMirrorFull] = useState<boolean>(true);
  const [showSectionPlane, setShowSectionPlane] = useState<boolean>(false);
  const [sectionField, setSectionField] = useState<string>("sec_u");
  const [showSectionQuiver, setShowSectionQuiver] = useState<boolean>(true);
  const [localSecPos, setLocalSecPos] = useState<number>(0.72);
  const secDraggingRef = useRef(false);
  const [showCentrePlane, setShowCentrePlane] = useState<boolean>(false);
  const [centreField, setCentreField] = useState<string>("cen_u");
  const [showDepthPlane, setShowDepthPlane] = useState<boolean>(false);
  const [depthField, setDepthField] = useState<string>("dep_u");
  const [showWakeDisk, setShowWakeDisk] = useState<boolean>(true);
  const [wakeDiskField, setWakeDiskField] = useState<string>("disk_wake");
  const [showWakeQuiver, setShowWakeQuiver] = useState<boolean>(true);
  const [showStreamlines, setShowStreamlines] = useState<boolean>(true);
  const [animateFlow, setAnimateFlow] = useState<boolean>(false);
  const [showVortexIso, setShowVortexIso] = useState<boolean>(false);
  const [vortexColorField, setVortexColorField] = useState<string>("vort_hn");
  const [localVortexNorm, setLocalVortexNorm] = useState<number>(0.45);
  const vortDraggingRef = useRef(false);
  const [showSuctionIso, setShowSuctionIso] = useState<boolean>(false);
  const [suctionColorField, setSuctionColorField] = useState<string>("suct_glass");
  const [localSuctionLvl, setLocalSuctionLvl] = useState<number>(0.085);
  const suctDraggingRef = useRef(false);
  const [localPitch, setLocalPitch] = useState(pitchDeg);
  const [localPitchText, setLocalPitchText] = useState(pitchDeg.toFixed(1));
  const pitchDraggingRef = useRef(false);
  const [localHelm, setLocalHelm] = useState(helmDeg);
  const helmDraggingRef = useRef(false);

  useEffect(() => {
    if (!pitchDraggingRef.current) {
      setLocalPitch(pitchDeg);
      setLocalPitchText(Number.isFinite(pitchDeg) ? pitchDeg.toFixed(1) : "0.0");
    }
  }, [pitchDeg]);

  useEffect(() => {
    if (!helmDraggingRef.current) setLocalHelm(helmDeg);
  }, [helmDeg]);

  const [layers, setLayers] = useState<Record<string, boolean>>(() => ({ ...DEFAULT_SCENE_LAYERS }));
  const [hiddenBois, setHiddenBois] = useState<Record<string, boolean>>(() => {
    const cached = (window as any).__adritiHiddenBois;
    return cached && typeof cached === "object" ? { ...cached } : {};
  });
  const autoShownBoisRef = useRef<boolean>(false);
  const effSubjectRef = useRef<InspectorSubjectId | null>(effSubject);
  effSubjectRef.current = effSubject;
  const prevEffSubjectRef = useRef<InspectorSubjectId | null>(effSubject);
  const cameraOrientationRef = useRef<CameraOrientationId>(cameraOrientation);
  cameraOrientationRef.current = cameraOrientation;
  const hasPropOriginRef = useRef<boolean>(false);

  const isPropellerFocusSubject = (sub?: InspectorSubjectId | null) =>
    sub === "propeller" ||
    sub === "propulsor" ||
    sub === "blade_sections" ||
    sub === "parametric_curves" ||
    sub === "propulsor_verification";

  const applyBoisTransition = (nextSub: InspectorSubjectId | null | undefined, prevSub: InspectorSubjectId | null | undefined) => {
    if (nextSub === "refinements" && prevSub !== "refinements") {
      setLayers((prev) => {
        if (prev.bois) return prev;
        autoShownBoisRef.current = true;
        return { ...prev, bois: true };
      });
    } else if (prevSub === "refinements" && nextSub !== "refinements") {
      if (autoShownBoisRef.current) {
        autoShownBoisRef.current = false;
        setLayers((prev) => (prev.bois ? { ...prev, bois: false } : prev));
      }
    }
  };

  const focusForSubject = (subId: InspectorSubjectId) => {
    if (subId === "flow_domain") {
      setFocusTarget("domain");
      setLayers((prev) => ({ ...prev, domain: true }));
    } else if (isPropellerFocusSubject(subId)) {
      setFocusTarget(hasPropOriginRef.current ? "propeller" : "stern");
      setLayers((prev) => (prev.disks && prev.rotor ? prev : { ...prev, disks: true, rotor: true }));
      const curOri = cameraOrientationRef.current;
      if (curOri !== "stern" && curOri !== "suction" && curOri !== "aft" && curOri !== "wake") {
        setCameraOrientation("stern");
      }
    } else if (subId === "refinements") {
      setBoiFocusSingle(false);
      setFocusTarget("subject");
      setLayers((prev) => {
        if (prev.bois) return prev;
        autoShownBoisRef.current = true;
        return { ...prev, bois: true };
      });
    } else if (subId === "appendages") {
      setFocusTarget("subject");
    } else if (subId === "hull_surface" || subId === "waterplane" || subId === "hull_checks") {
      setFocusTarget("hull");
      const curOri = cameraOrientationRef.current;
      if (curOri === "stern" || curOri === "suction" || curOri === "wake" || curOri === "aft") {
        setCameraOrientation("iso");
      }
    } else if (subId === "flow_direction") {
      setFocusTarget("hull");
      setLayers((prev) => ({ ...prev, flow_arrow: true }));
    }
  };

  useEffect(() => {
    const validOrientations = new Set<string>([
      "iso",
      "side",
      "aft",
      "plan",
      "top",
      "front",
      "stern",
      "section",
      "suction",
      "wake",
    ]);
    const handler = (event: Event) => {
      const rawDetail = (event as CustomEvent<any>).detail;
      const value =
        typeof rawDetail === "string"
          ? rawDetail.trim()
          : rawDetail && typeof rawDetail === "object" && typeof rawDetail.action === "string"
          ? rawDetail.action.trim()
          : rawDetail && typeof rawDetail === "object" && typeof rawDetail.kind === "string"
          ? rawDetail.kind.trim()
          : "";
      if (!value) return;
      if (value.startsWith("toggle-")) {
        const rawKey = value.slice(7).trim();
        setLayers((v) => {
          if (rawKey === "rotor" || rawKey === "disks" || rawKey === "propeller" || rawKey === "propulsor") {
            const cur = rawKey === "disks" ? v.disks !== false : v.rotor !== false;
            const next = !cur;
            return { ...v, rotor: next, disks: next };
          }
          if (rawKey === "rudder" || rawKey === "appendages") {
            const next = !(v.rudder !== false);
            return { ...v, rudder: next, appendages: next };
          }
          if (rawKey === "waterline" || rawKey === "waterplane") {
            return { ...v, waterline: !(v.waterline !== false) };
          }
          if (rawKey === "bois" || rawKey === "refinements") {
            const next = !(v.bois !== false);
            // Keep auto-hide-on-exit active if user toggled visibility while inspecting Refinements; pin only if turned ON outside Refinements
            autoShownBoisRef.current = next && effSubjectRef.current === "refinements";
            return { ...v, bois: next };
          }
          if (rawKey === "flow_arrow" || rawKey === "flow_direction") {
            return { ...v, flow_arrow: !(v.flow_arrow !== false) };
          }
          return { ...v, [rawKey]: !(v[rawKey] !== false) };
        });
      } else if (value === "pick-faces") {
        setMeasureMode(false);
        setGizmoMode(false);
        setSelectedFaceIdx(null);
        setPickFacesMode(true);
        setLayers((prev) => ({ ...prev, hull: true }));
      } else if (value === "pick-faces-toggle") {
        setMeasureMode(false);
        setGizmoMode(false);
        setSelectedFaceIdx(null);
        setPickFacesMode((prev) => {
          const next = !prev;
          if (next) setLayers((lv) => ({ ...lv, hull: true }));
          return next;
        });
      } else if (value === "focus-propulsor" || value === "focus-propeller") {
        setFocusTarget(hasPropOriginRef.current ? "propeller" : "stern");
        setCameraOrientation("stern");
        setLayers((prev) => ({ ...prev, rotor: true, disks: true }));
        setPresetSeq((s) => s + 1);
      } else if (value === "fit") {
        setPresetSeq((s) => s + 1);
      } else if (value === "fit-hull") {
        setFocusTarget("hull");
        setCameraOrientation("iso");
        setPresetSeq((s) => s + 1);
      } else if (value === "fit-domain" || value === "fit-mesh" || value === "domain") {
        setFocusTarget("domain");
        setPresetSeq((s) => s + 1);
      } else if (value === "reset" || value === "reset-view") {
        setSectionClipEnabled(false);
        setCameraOrientation(activeStudio === "propulsor" ? "stern" : "iso");
        setFocusTarget(activeStudio === "propulsor" ? (hasPropOriginRef.current ? "propeller" : "stern") : "hull");
        setPresetSeq((s) => s + 1);
      } else if (value === "section") {
        setSectionClipEnabled(true);
        setCameraOrientation("section");
        setPresetSeq((s) => s + 1);
      } else if (validOrientations.has(value)) {
        const mappedOri: CameraOrientationId =
          value === "top" ? "plan" : (value as CameraOrientationId);
        setCameraOrientation(mappedOri);
        setPresetSeq((s) => s + 1);
      }
    };
    const onFocusSubject = (event: Event) => {
      const det = (event as CustomEvent<any>).detail;
      const subId = (typeof det === "string" ? det : det?.subject) as InspectorSubjectId | undefined;
      if (!subId) return;
      const prevSub = prevEffSubjectRef.current;
      prevEffSubjectRef.current = subId;
      effSubjectRef.current = subId;
      setEventSubject(subId);
      applyBoisTransition(subId, prevSub);
      focusForSubject(subId);
      setPresetSeq((s) => s + 1);
    };
    const onBoiVisualVisibility = (event: Event) => {
      const det = (event as CustomEvent<any>).detail;
      if (!det || typeof det !== "object") return;
      if (det.hiddenBois && typeof det.hiddenBois === "object") {
        (window as any).__adritiHiddenBois = { ...det.hiddenBois };
        setHiddenBois({ ...det.hiddenBois });
      } else if (typeof det.name === "string") {
        setHiddenBois((prev) => {
          const nextMap = { ...prev, [det.name]: Boolean(det.hidden) };
          (window as any).__adritiHiddenBois = nextMap;
          return nextMap;
        });
      }
    };
    const onPendingEvt = (event: Event) => {
      setEventPendingResynth(Boolean((event as CustomEvent<any>).detail));
    };
    const onMeshLoadingEvt = (event: Event) => {
      setEventMeshLoading(Boolean((event as CustomEvent<any>).detail));
    };
    const onSelectBrepFace = (event: Event) => {
      const idx = Number((event as CustomEvent<any>).detail);
      if (!Number.isFinite(idx)) return;
      setMeasureMode(false);
      setGizmoMode(false);
      setSelectedFaceIdx(idx);
      setPickFacesMode(true);
      setLayers((prev) => ({ ...prev, hull: true }));
    };
    window.addEventListener("studio-view", handler);
    window.addEventListener("studio-focus-subject", onFocusSubject);
    window.addEventListener("adriti-boi-visual-visibility", onBoiVisualVisibility);
    window.addEventListener("studio-propulsor-pending", onPendingEvt);
    window.addEventListener("studio-mesh-preview-loading", onMeshLoadingEvt);
    window.addEventListener("studio-select-brep-face", onSelectBrepFace);
    return () => {
      window.removeEventListener("studio-view", handler);
      window.removeEventListener("studio-focus-subject", onFocusSubject);
      window.removeEventListener("adriti-boi-visual-visibility", onBoiVisualVisibility);
      window.removeEventListener("studio-propulsor-pending", onPendingEvt);
      window.removeEventListener("studio-mesh-preview-loading", onMeshLoadingEvt);
      window.removeEventListener("studio-select-brep-face", onSelectBrepFace);
    };
  }, [activeStudio]);
  useEffect(() => {
    window.dispatchEvent(new CustomEvent("studio-layers", { detail: layers }));
    window.dispatchEvent(new CustomEvent("studio-layers-changed", { detail: layers }));
  }, [layers]);

  useEffect(() => {
    const sp = cfdFlowfieldScene?.meta?.section_pos;
    if (!secDraggingRef.current && typeof sp === "number" && Number.isFinite(sp)) {
      setLocalSecPos(sp);
    }
  }, [cfdFlowfieldScene?.meta?.section_pos]);

  useEffect(() => {
    const fm = cfdFlowfieldScene?.meta;
    if (!fm?.isosurface_ranges) return;
    const crit = fm.vortex_criterion === "lambda2" ? "lambda2" : "q";
    const cRange = fm.isosurface_ranges[crit];
    const vLvl = fm.vortex_level;
    if (!vortDraggingRef.current && cRange && typeof vLvl === "number" && vLvl > 0) {
      const lo = Math.max(Number(cRange.min || 0.25), 1e-4);
      const hi = Math.max(Number(cRange.max || lo * 10), lo * 1.2);
      const norm = Math.log(Math.min(Math.max(vLvl, lo), hi) / lo) / Math.max(Math.log(hi / lo), 1e-6);
      setLocalVortexNorm(Math.max(0, Math.min(1, norm)));
    }
    const sLvl = fm.suction_level;
    if (!suctDraggingRef.current && typeof sLvl === "number" && sLvl > 0) {
      setLocalSuctionLvl(sLvl);
    }
  }, [
    cfdFlowfieldScene?.meta?.vortex_criterion,
    cfdFlowfieldScene?.meta?.vortex_level,
    cfdFlowfieldScene?.meta?.suction_level,
    cfdFlowfieldScene?.meta?.active_mode,
  ]);

  const [layerOpacity, setLayerOpacity] = useState<Record<string, number>>(() => ({
    ...DEFAULT_LAYER_OPACITY,
  }));
  const [inspectMenuOpen, setInspectMenuOpen] = useState<boolean>(false);
  const [flowMenuOpen, setFlowMenuOpen] = useState<boolean>(false);
  const autoDimmedFsFromRef = useRef<number | null>(null);
  const autoDimmedSectionHullRef = useRef<{ hull: number; cfd_hull: number } | null>(null);

  const setItemOpacity = (key: string, val: number, isAuto: boolean = false) => {
    const clamped = Math.max(0.05, Math.min(1.0, Math.round(val * 100) / 100));
    if (!isAuto) {
      if (key === "cfd_fs") autoDimmedFsFromRef.current = null;
      if (key === "hull" || key === "cfd_hull") autoDimmedSectionHullRef.current = null;
    }
    setLayerOpacity((prev) => ({ ...prev, [key]: clamped }));
  };

  const autoDimFreeSurfaceForOverlay = (dimVal: number) => {
    const curFs = layerOpacity.cfd_fs ?? 0.86;
    if (autoDimmedFsFromRef.current === null && curFs > dimVal + 0.05) {
      autoDimmedFsFromRef.current = curFs;
    }
    if (curFs > dimVal + 0.03) {
      setItemOpacity("cfd_fs", dimVal, true);
    }
  };

  useEffect(() => {
    if (
      !showSectionPlane &&
      !showCentrePlane &&
      !showDepthPlane &&
      !showVortexIso &&
      !showSuctionIso &&
      autoDimmedFsFromRef.current !== null
    ) {
      const restoreVal = autoDimmedFsFromRef.current;
      autoDimmedFsFromRef.current = null;
      setItemOpacity("cfd_fs", restoreVal, true);
    }
  }, [showSectionPlane, showCentrePlane, showDepthPlane, showVortexIso, showSuctionIso]);

  useEffect(() => {
    if (!sectionClipEnabled && autoDimmedSectionHullRef.current) {
      const saved = autoDimmedSectionHullRef.current;
      autoDimmedSectionHullRef.current = null;
      setLayerOpacity((prev) => ({ ...prev, hull: saved.hull, cfd_hull: saved.cfd_hull }));
    }
  }, [sectionClipEnabled]);

  useEffect(() => {
    return () => {
      if (autoDimmedFsFromRef.current !== null) {
        const restoreVal = autoDimmedFsFromRef.current;
        autoDimmedFsFromRef.current = null;
        setLayerOpacity((prev) => ({ ...prev, cfd_fs: restoreVal }));
      }
      if (autoDimmedSectionHullRef.current) {
        const saved = autoDimmedSectionHullRef.current;
        autoDimmedSectionHullRef.current = null;
        setLayerOpacity((prev) => ({ ...prev, hull: saved.hull, cfd_hull: saved.cfd_hull }));
      }
    };
  }, []);

  const hullBounds = (hullScene?.meta?.bounds as [[number, number, number], [number, number, number]]) || null;
  const rotorOrigin = (rotorScene?.meta?.spin_origin as [number, number, number]) || null;
  const rotorDiam = Number(rotorScene?.meta?.D_view_m || sceneOverlays?.propeller_disks?.[0]?.diameter || 0.3);
  const rotorShipDiam = Number(rotorScene?.meta?.D_ship_m || rotorDiam);
  const viewToShipScale = rotorDiam > 1e-6 ? rotorShipDiam / rotorDiam : 1.0;
  const hasRotor = Boolean(rotorScene?.meta?.loaded);
  // Design 0.7R pitch angle phi_07 = atan(P/D / (0.7*pi)) -> CPP feather (0 deg pitch) & full-astern (-26 deg pitch) spindle offsets
  const cppPhi07Deg = (() => {
    const pd = Number(rotorScene?.meta?.P_D_07R || 0);
    return pd > 0.05 ? (Math.atan(pd / (0.7 * Math.PI)) * 180.0) / Math.PI : 28.0;
  })();
  const cppFeatherDeg = -Math.round(cppPhi07Deg * 2) / 2;
  const cppAsternDeg = -Math.round((cppPhi07Deg + 26.0) * 2) / 2;
  const hasNozzle = Boolean(rotorScene?.buffers?.["nozzle_positions"]);
  const hasRudder = Boolean(rotorScene?.meta?.has_rudder || rotorScene?.buffers?.["rudder_positions"]);
  const isTwinRotor = Boolean(
    rotorScene?.meta?.twin_mirror_port || (shaftLayout && Number(shaftLayout.n_propellers || 1) >= 2)
  );
  const ySymModel = Number(
    sceneOverlays?.y_sym_model ??
      hullScene?.meta?.y_sym_model ??
      shaftLayout?.y_sym_model ??
      hullScene?.meta?.offset?.[1] ??
      0
  );
  const bounds: [[number, number, number], [number, number, number]] | null = useMemo(() => {
    if (hullBounds) return hullBounds;
    if (hasRotor && rotorOrigin) {
      const rD = Math.max(rotorDiam, 0.1);
      const yHalf = isTwinRotor ? Math.max(Math.abs(rotorOrigin[1] - ySymModel) + rD, 1.5 * rD) : 1.25 * rD;
      return [
        [rotorOrigin[0] - 1.5 * rD, ySymModel - yHalf, rotorOrigin[2] - 1.25 * rD],
        [rotorOrigin[0] + 1.8 * rD, ySymModel + yHalf, rotorOrigin[2] + 1.25 * rD],
      ];
    }
    return null;
  }, [hullBounds, hasRotor, rotorOrigin, rotorDiam, isTwinRotor, ySymModel]);
  const isCfdOrSelfProp = activeStudio === "cfd" || activeStudio === "selfprop";
  const isEmpiricalBenchView = activeStudio === "cfd" && effSubject === "empirical_bench";
  const showCfd3DInViewport = isCfdOrSelfProp && !isEmpiricalBenchView;
  const diskOrigin0 = (sceneOverlays?.propeller_disks?.[0]?.model as [number, number, number] | undefined) || null;
  hasPropOriginRef.current = Boolean(rotorOrigin || diskOrigin0);
  const hasPropellerConfigured = Boolean(
    hasRotor ||
      propellerEnabled ||
      (sceneOverlays?.propeller_disks?.length ?? 0) > 0 ||
      (hullScene?.meta?.propeller_disks?.length ?? 0) > 0
  );
  const layoutShaftMismatch = useMemo(() => {
    if (!shaftLayout || !rotorScene?.meta?.loaded) return false;
    const layoutN = Number(shaftLayout.n_propellers || 1);
    const rotorTwin = Boolean(
      rotorScene.meta.twin_mirror_port || Number(rotorScene.meta.baked_shaft_count || 1) >= 2
    );
    return (layoutN >= 2 && !rotorTwin) || (layoutN === 1 && rotorTwin);
  }, [shaftLayout, rotorScene]);
  const isBladeRegenerating = Boolean(
    pendingResynth || eventPendingResynth || rotorScene?.meta?.pending_resynth || layoutShaftMismatch
  );
  const isMeshPreviewUpdating = Boolean(meshPreviewLoading || eventMeshLoading);
  const domModelForFit =
    (sceneOverlays?.domain_model as Record<string, number> | undefined) ||
    (hullScene?.meta?.domain_model as Record<string, number> | undefined) ||
    (fluentMeshScene?.meta?.cut_bounds as Record<string, number> | undefined) ||
    null;

  const prevMeshOpenRef = useRef<boolean>(meshPreviewOpen);
  const savedPreMeshViewRef = useRef<{
    focusTarget: CameraFocusTargetId;
    cameraOrientation: CameraOrientationId;
    camPos?: [number, number, number];
    camTarget?: [number, number, number];
  } | null>(null);
  useEffect(() => {
    let rafId: number | null = null;
    if (meshPreviewOpen && !prevMeshOpenRef.current) {
      const ctrl = controlsRef.current;
      const camObj = ctrl?.object;
      savedPreMeshViewRef.current = {
        focusTarget,
        cameraOrientation,
        camPos: camObj ? [camObj.position.x, camObj.position.y, camObj.position.z] : undefined,
        camTarget: ctrl?.target ? [ctrl.target.x, ctrl.target.y, ctrl.target.z] : undefined,
      };
      setFocusTarget("domain");
      setPresetSeq((s) => s + 1);
    } else if (!meshPreviewOpen && prevMeshOpenRef.current) {
      const snap = savedPreMeshViewRef.current;
      savedPreMeshViewRef.current = null;
      setMeshSolo(false);
      setPreMeshResetSeq((s) => s + 1);
      if (snap) {
        const restoredTarget: CameraFocusTargetId = snap.focusTarget === "domain" ? "hull" : snap.focusTarget;
        setFocusTarget(restoredTarget);
        setCameraOrientation(snap.cameraOrientation);
        if (snap.camPos && snap.camTarget && snap.focusTarget !== "domain") {
          const [px, py, pz] = snap.camPos;
          const [tx, ty, tz] = snap.camTarget;
          rafId = window.requestAnimationFrame(() => {
            const ctrl = controlsRef.current;
            if (ctrl?.object && ctrl?.target) {
              ctrl.object.position.set(px, py, pz);
              ctrl.target.set(tx, ty, tz);
              ctrl.object.updateProjectionMatrix?.();
              ctrl.update();
            } else {
              setPresetSeq((s) => s + 1);
            }
          });
        } else {
          setPresetSeq((s) => s + 1);
        }
      } else {
        setFocusTarget("hull");
        setCameraOrientation("iso");
        setPresetSeq((s) => s + 1);
      }
    }
    prevMeshOpenRef.current = meshPreviewOpen;
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meshPreviewOpen]);

  useEffect(() => {
    if (prevEffSubjectRef.current === effSubject) return;
    const prevSub = prevEffSubjectRef.current;
    prevEffSubjectRef.current = effSubject;
    applyBoisTransition(effSubject, prevSub);
    if (effSubject) {
      focusForSubject(effSubject);
      setPresetSeq((s) => s + 1);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effSubject]);

  const prevStudioRef = useRef<string>(activeStudio);
  useEffect(() => {
    const studioChanged = prevStudioRef.current !== activeStudio;
    prevStudioRef.current = activeStudio;
    if (activeStudio !== "hull") {
      setPickFacesMode(false);
      setSelectedFaceIdx(null);
      setGizmoMode(false);
    }
    if (studioChanged) {
      setSectionClipEnabled(false);
      if (autoDimmedFsFromRef.current !== null && !isCfdOrSelfProp) {
        const restoreVal = autoDimmedFsFromRef.current;
        autoDimmedFsFromRef.current = null;
        setLayerOpacity((prev) => ({ ...prev, cfd_fs: restoreVal }));
      }
      const curSub = effSubjectRef.current;
      if (
        curSub &&
        (isPropellerFocusSubject(curSub) ||
          curSub === "refinements" ||
          curSub === "flow_domain" ||
          curSub === "appendages" ||
          curSub === "flow_direction")
      ) {
        focusForSubject(curSub);
        setPresetSeq((s) => s + 1);
      } else if (activeStudio === "propulsor") {
        setCameraOrientation("stern");
        setFocusTarget(hasPropOriginRef.current ? "propeller" : "stern");
        setPresetSeq((s) => s + 1);
      } else if (activeStudio === "hull" || isCfdOrSelfProp || activeStudio === "dynamics" || activeStudio === "studies") {
        setCameraOrientation("iso");
        setFocusTarget("hull");
        setPresetSeq((s) => s + 1);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeStudio, isCfdOrSelfProp, hasRotor]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === "f" || e.key === "F")) {
        e.preventDefault();
        setPresetSeq((s) => s + 1);
      } else if (e.key === "Escape") {
        setPickFacesMode(false);
        setSelectedFaceIdx(null);
        setMeasureMode(false);
        setGizmoMode(false);
        setLayersOpen(false);
        setInspectMenuOpen(false);
        setFlowMenuOpen(false);
        setLegendOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const handleSnapshotPng = () => {
    const cvs = canvasDomRef.current;
    if (!cvs) return;
    try {
      const dataUrl = cvs.toDataURL("image/png");
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = `adriti_studio_${activeStudio}_3d.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    } catch {
      // ignore if canvas tainted
    }
  };

  const handleMeasurePoint = (pt: [number, number, number]) => {
    setMeasurePts((prev) => (prev.length >= 2 ? [pt] : [...prev, pt]));
  };

  const snapSternTipClearance = () => {
    const disk = rotorOrigin || (sceneOverlays?.propeller_disks?.[0]?.model as [number, number, number] | undefined);
    const hullPos = hullScene?.buffers?.["full_positions"] as Float32Array | undefined;
    if (!disk || !hullPos || hullPos.length < 9) return;
    const rTop = 0.5 * rotorDiam * (hasNozzle ? 1.18 : 1.0);
    const ptTip: [number, number, number] = [disk[0], disk[1], disk[2] + rTop];
    let bestPt: [number, number, number] | null = null;
    let bestDist = Infinity;
    for (let i = 0; i < hullPos.length; i += 3) {
      const hx = hullPos[i],
        hy = hullPos[i + 1],
        hz = hullPos[i + 2];
      if (hz < ptTip[2] - 0.02 * rotorDiam) continue;
      if (Math.abs(hx - ptTip[0]) > 0.85 * rotorDiam) continue;
      const d = Math.hypot(hx - ptTip[0], hy - ptTip[1], hz - ptTip[2]);
      if (d < bestDist) {
        bestDist = d;
        bestPt = [hx, hy, hz];
      }
    }
    if (!bestPt) {
      bestPt = [ptTip[0], ptTip[1], zWl];
    }
    setMeasureMode(true);
    setMeasurePts([ptTip, bestPt]);
  };

  const rulerStats = useMemo(() => {
    if (measurePts.length < 2) return null;
    const [a, b] = measurePts;
    const dx = (b[0] - a[0]) * viewToShipScale;
    const dy = (b[1] - a[1]) * viewToShipScale;
    const dz = (b[2] - a[2]) * viewToShipScale;
    const ds = Math.hypot(dx, dy, dz);
    const pctD = rotorShipDiam > 1e-6 ? (100.0 * ds) / rotorShipDiam : null;
    return { dx, dy, dz, ds, pctD };
  }, [measurePts, viewToShipScale, rotorShipDiam]);

  const selectedFaceMeta = useMemo(() => {
    if (selectedFaceIdx === null || !hullScene?.meta?.faces) return null;
    return hullScene.meta.faces.find((f: any) => f.index === selectedFaceIdx) || null;
  }, [selectedFaceIdx, hullScene]);

  const effScalarLookupKey = GLSL_SHADER_MODES[scalarMode]?.scalarKey || scalarMode;
  const activeScalarInfo =
    scalarMode === "glsl_cfd_zones"
      ? null
      : rotorScene?.meta?.parts?.blades?.scalars?.[effScalarLookupKey];
  const refSpan = bounds ? Math.max(bounds[1][0] - bounds[0][0], 0.25) : 1.0;
  const hullKey = String(
    hullScene?.meta?.hull_path || (hasRotor ? `standalone_rotor_${rotorDiam.toFixed(3)}` : "")
  );
  const isHalfDomain = Boolean(sceneOverlays?.symmetry_is_half ?? hullScene?.meta?.symmetry_is_half);
  const cfdAvail = Boolean(cfdScene?.meta?.available);
  const flowAvail = Boolean(cfdFlowfieldScene?.meta?.available);
  const flowMeta = cfdFlowfieldScene?.meta || {};
  const wakePolarMeta = flowMeta.wake_polar_2d || null;
  const wakeOriginModel =
    (wakePolarMeta?.center_model as [number, number, number] | undefined) ||
    (sceneOverlays?.propeller_disks?.[0]?.model as [number, number, number] | undefined) ||
    null;
  const wakeDiamModel = Number(wakePolarMeta?.D_m || sceneOverlays?.propeller_disks?.[0]?.diameter || rotorDiam);
  const cfdHullScalars = (cfdScene?.meta?.layers?.cfd_hull?.scalars || {}) as Record<string, any>;
  const cfdFsInfo = cfdScene?.meta?.layers?.free_surface;
  const hasCfdHullOverlay =
    isCfdOrSelfProp &&
    cfdAvail &&
    cfdHullField !== "cad_solid" &&
    Boolean(cfdHullScalars[cfdHullField]);
  const hasMeshHullOverlay =
    Boolean(meshPreviewOpen && meshPreviewGroups?.hull && fluentMeshScene?.buffers?.["hull_positions"]);
  const clipHalfInViewport =
    isHalfDomain &&
    (activeStudio !== "propulsor" && (activeStudio !== "hull" || meshPreviewOpen || layers.domain)) &&
    !(isCfdOrSelfProp && cfdAvail && cfdMirrorFull);
  const activeCfdScalarInfo = cfdHullField !== "cad_solid" ? cfdHullScalars[cfdHullField] : null;
  const showWavePreview3D = Boolean(
    isCfdOrSelfProp &&
      wavesPreview?.enabled &&
      !(cfdAvail && layers.cfd_fs && cfdFsInfo) &&
      layers.waterline
  );
  const boisOverlayList: Array<Record<string, any>> = sceneOverlays?.bois || hullScene?.meta?.bois || [];
  const visibleBoisOverlayList = useMemo(
    () => boisOverlayList.filter((b) => !hiddenBois[String(b.name)]),
    [boisOverlayList, hiddenBois]
  );
  const activeBoiName = sceneOverlays?.boi_selected ?? hullScene?.meta?.boi_selected;
  const activeBoiMeta = boisOverlayList.find((b) => b.name === activeBoiName) || null;
  const prevBoiSelRef = useRef<string | null>(activeBoiName || null);
  useEffect(() => {
    const nextBoi = activeBoiName || null;
    if (nextBoi && nextBoi !== prevBoiSelRef.current && effSubjectRef.current === "refinements" && !gizmoMode) {
      setBoiFocusSingle(true);
      setFocusTarget("subject");
      setPresetSeq((s) => s + 1);
    }
    prevBoiSelRef.current = nextBoi;
  }, [activeBoiName, gizmoMode]);

  useEffect(() => {
    if (String(propulsorKind || "fpp").toLowerCase() !== "cpp" && Math.abs(pitchDeg) > 0.01) {
      setLocalPitch(0);
      setLocalPitchText("0.0");
      onChangePitchDeg(0);
    }
  }, [propulsorKind, pitchDeg, onChangePitchDeg]);
  const sectionClipState = useMemo(() => {
    if (!sectionClipEnabled || !bounds) return null;
    const [bMin, bMax] = bounds;
    const val =
      sectionClipAxis === "x"
        ? bMin[0] + sectionClipNorm * Math.max(bMax[0] - bMin[0], 1e-4)
        : sectionClipAxis === "y"
        ? bMin[1] + sectionClipNorm * Math.max(bMax[1] - bMin[1], 1e-4)
        : bMin[2] + sectionClipNorm * Math.max(bMax[2] - bMin[2], 1e-4);
    return { enabled: true, axis: sectionClipAxis, value: val };
  }, [sectionClipEnabled, sectionClipAxis, sectionClipNorm, bounds]);

  const isXrayActive =
    (layerOpacity.hull ?? 1.0) < 0.85 ||
    (isCfdOrSelfProp && cfdAvail && (layerOpacity.cfd_hull ?? 1.0) < 0.85) ||
    (activeStudio === "propulsor" && hasNozzle && (layerOpacity.nozzle ?? 1.0) < 0.85);

  const hasOpacityChanges = Object.entries(layerOpacity).some(
    ([k, v]) => Math.abs((v ?? 1) - (DEFAULT_LAYER_OPACITY[k] ?? 1)) > 0.02
  );

  const lengthAxisLabel = String(axesConfig?.length_axis || hullScene?.meta?.length_axis || "+x").toUpperCase();
  const upAxisLabel = String(axesConfig?.up_axis || hullScene?.meta?.up_axis || "+z").toUpperCase();
  const isReplayActive = Boolean(seaTrialReplay && seaTrialReplay.t_s && seaTrialReplay.t_s.length >= 2);
  const replayMaxT = isReplayActive && seaTrialReplay ? seaTrialReplay.t_s[seaTrialReplay.t_s.length - 1] || 1 : 1;
  const effPropKindLower = String(propulsorKind || seaTrialReplay?.propulsor_kind || rotorScene?.meta?.kind || "fpp").toLowerCase();
  const isReplayCpp = effPropKindLower === "cpp";
  const sanitizeReplayText = (txt: string) => {
    if (isReplayCpp) return txt;
    return txt
      .replace(/CPP Blade Slew/gi, "FPP Shaft Reversal")
      .replace(/CPP Pitch Slew/gi, "FPP Shaft Reversal")
      .replace(/CPP Slew/gi, "Shaft Reversal");
  };
  const resolvedReplayMode = isReplayActive && seaTrialReplay
    ? sanitizeReplayText(
        String(
          replayMeta?.mode ||
            (seaTrialReplay.markers as any)?.machinery_label ||
            (seaTrialReplay.kind === "crash_stop"
              ? isReplayCpp
                ? "CPP Pitch Slew"
                : "FPP Shaft Reversal"
              : seaTrialReplay.kind === "seakeeping"
              ? seaTrialReplay.markers?.heading_label || "Rough-Sea 6-DOF"
              : isReplayCpp
              ? "CPP Ahead"
              : "FPP Ahead")
        )
      )
    : "";
  const resolvedReplayMethod = isReplayActive && seaTrialReplay
    ? String(
        replayMeta?.method ||
          (seaTrialReplay.markers as any)?.method ||
          (seaTrialReplay.kind === "seakeeping" ? "2.5D Strip / RAO" : "6-DOF MMG ODE")
      )
    : "";
  const resolvedReplayRevision =
    replayMeta?.inputRevision ||
    ((seaTrialReplay?.markers as any)?.input_revision ? String((seaTrialReplay?.markers as any)?.input_revision) : null);

  return (
    <div
      className="relative w-full h-full min-w-0 min-h-0 overflow-hidden select-none"
      style={{
        background: darkMode
          ? "radial-gradient(circle at 50% 25%, #16243d 0%, #070d19 85%)"
          : "radial-gradient(ellipse at 52% 34%, #f8fafc 0%, #e5eaf0 55%, #cbd4df 100%)",
      }}
    >
      <Canvas
        shadows
        resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}
        camera={{ fov: 38, position: [-3, 4, 2], up: [0, 0, 1] }}
        gl={{ antialias: true, localClippingEnabled: true, preserveDrawingBuffer: true }}
        onCreated={({ gl }) => {
          canvasDomRef.current = gl.domElement;
        }}
      >
        {!isReplayActive && (
          <CameraRig
            presetTick={{ orientation: cameraOrientation, target: focusTarget, seq: presetSeq }}
            hullKey={hullKey}
            bounds={bounds}
            domBounds={domModelForFit}
            activeBoiMeta={activeBoiMeta}
            allBoisMeta={visibleBoisOverlayList}
            boiFocusSingle={boiFocusSingle}
            activeSubject={effSubject}
            rotorOrigin={rotorOrigin}
            diskOrigin={diskOrigin0}
            rotorDiam={rotorDiam}
            wakeOrigin={wakeOriginModel}
            wakeDiam={wakeDiamModel}
            isTwin={isTwinRotor}
            ySymModel={ySymModel}
            resetBoxSigSeq={preMeshResetSeq}
            controlsRef={controlsRef}
          />
        )}
        <ambientLight intensity={darkMode ? 0.72 : 0.94} />
        <hemisphereLight args={[darkMode ? "#93c5fd" : "#ffffff", darkMode ? "#1e293b" : "#64748b", 0.78]} />
        <directionalLight position={[-12, 18, 22]} intensity={1.15} castShadow />
        <directionalLight position={[16, 15, 11]} intensity={1.28} color="#fff7ed" />
        <directionalLight position={[12, -14, -6]} intensity={0.58} color="#e0f2fe" />

        {isReplayActive && seaTrialReplay ? (
          <SeaTrialReplayArena3D
            replay={seaTrialReplay}
            hullScene={hullScene}
            rotorScene={rotorScene}
            shaftLayout={shaftLayout}
            propulsorKind={propulsorKind}
            bounds={bounds}
            zWl={zWl}
            darkMode={darkMode}
            playing={replayPlaying}
            speedMult={replaySpeed}
            camMode={replayCam}
            fitRouteSeq={replayFitSeq}
            scrubTimeReq={replayScrub}
            controlsRef={controlsRef}
            onHudTick={setReplayHud}
          />
        ) : (
          <>
        <HullSceneActors
          hullScene={hullScene}
          sceneOverlays={sceneOverlays}
          has3DRotor={Boolean(
            hasRotor &&
              (activeStudio === "propulsor" || activeStudio === "selfprop" || !cfdAvail) &&
              !(meshPreviewOpen && meshSolo) &&
              layers.rotor !== false
          )}
          clipHalfDomain={clipHalfInViewport}
          ySymModel={ySymModel}
          hideSolidHull={hasCfdHullOverlay || hasMeshHullOverlay}
          dimForMeshOverlay={Boolean(meshPreviewOpen && !hasMeshHullOverlay)}
          zWl={zWl}
          sectionClip={sectionClipState}
          pickFacesMode={pickFacesMode}
          measureMode={measureMode}
          selectedFaceIdx={selectedFaceIdx}
          onPickFace={(idx) => setSelectedFaceIdx(idx)}
          onMeasurePoint={handleMeasurePoint}
          onSelectBoi={(name) => {
            onSelectBoi?.(name);
            onSelectSubject?.("refinements");
          }}
          liveDragDelta={liveDragDelta}
          canSelectBoisIn3D={activeStudio === "hull"}
          hideSymmetryFill={Boolean(meshPreviewOpen && meshPreviewGroups?.centre)}
          hiddenBois={hiddenBois}
          layers={
            meshPreviewOpen && meshSolo
              ? {
                  ...layers,
                  hull: false,
                  waterline: false,
                  domain: false,
                  bois: false,
                  disks: false,
                  flow_arrow: false,
                }
              : showCfd3DInViewport && cfdAvail && (layers.cfd_fs || flowAvail)
              ? {
                  ...layers,
                  waterline: false,
                  domain: false,
                  bois: false,
                  disks: flowAvail && showWakeDisk && layers.cfd_wake_disk !== false ? false : layers.disks,
                }
              : showWavePreview3D || (meshPreviewOpen && meshPreviewGroups?.water)
              ? { ...layers, waterline: false }
              : activeStudio === "propulsor"
              ? { ...layers, domain: false, bois: false }
              : layers
          }
          opacities={layerOpacity}
          darkMode={darkMode}
        />

        <IncidentWavePreviewActors
          visible={showWavePreview3D}
          wavesPreview={wavesPreview}
          dom={sceneOverlays?.domain_model || hullScene?.meta?.domain_model}
          bounds={bounds}
          zWl={zWl}
          clipHalfDomain={clipHalfInViewport}
          ySymModel={ySymModel}
          opacity={
            Math.abs((layerOpacity.waterline ?? 0.24) - 0.24) < 0.005
              ? 0.48
              : layerOpacity.waterline ?? 0.48
          }
          darkMode={darkMode}
        />

        <FlowDirectionActors
          visible={layers.flow_arrow !== false}
          bounds={bounds}
          zWl={zWl}
          clipHalfDomain={clipHalfInViewport}
          ySymModel={ySymModel}
          hasRotor={hasRotor}
          rotorOrigin={rotorOrigin}
          rotorDiam={rotorDiam}
          isTwinRotor={isTwinRotor}
          wavesPreview={wavesPreview}
          flowInfo={flowInfo}
          activeStudio={activeStudio}
          opacity={layerOpacity.flow_arrow ?? 0.95}
          badgeMode={flowBadgeMode}
        />

        {(activeStudio === "propulsor" || activeStudio === "selfprop" || !cfdAvail) && !(meshPreviewOpen && meshSolo) && (
          <RotorSceneActors
            rotorScene={rotorScene}
            shaftLayout={shaftLayout}
            ySymModel={ySymModel}
            scalarMode={scalarMode}
            zebraFreq={zebraFreq}
            rotorWireframe={rotorWireframe}
            clipEnabled={rotorClipEnabled}
            clipAxis={rotorClipAxis}
            clipFrac={rotorClipFrac}
            spinActive={spinActive}
            shroudCutaway={shroudCutaway}
            dimmedForPending={isBladeRegenerating}
            measureMode={measureMode}
            onMeasurePoint={handleMeasurePoint}
            layers={
              activeStudio === "propulsor"
                ? layers
                : { ...layers, vortices: false, cavity: false }
            }
            opacities={layerOpacity}
          />
        )}

        <FluentMeshPreviewActors
          fluentMeshScene={fluentMeshScene}
          visible={Boolean(meshPreviewOpen && layers.mesh_cuts !== false)}
          opacity={layerOpacity.mesh_cuts ?? 0.85}
          darkMode={darkMode}
        />
        <Ruler3DActors points={measurePts} refScale={hasRotor ? rotorDiam : refSpan * 0.25} />
        <InteractiveDomainGizmo
          enabled={gizmoMode}
          hullMeta={hullScene?.meta}
          sceneOverlays={sceneOverlays}
          zWl={zWl}
          controlsRef={controlsRef}
          onLiveDragChange={setLiveDragDelta}
          onUpdateDomain={onUpdateDomain}
        />

        {showCfd3DInViewport && cfdAvail && !meshPreviewOpen && (
          <CfdPostActors
            cfdScene={cfdScene}
            showFreeSurface={Boolean(layers.cfd_fs)}
            cfdHullField={cfdHullField}
            showCfdMeshEdges={showCfdMeshEdges}
            mirrorFullShip={cfdMirrorFull}
            hullOpacity={layers.cfd_hull === false ? 0 : layerOpacity.cfd_hull ?? 1.0}
            fsOpacity={layerOpacity.cfd_fs ?? 0.86}
            darkMode={darkMode}
          />
        )}

        {showCfd3DInViewport && flowAvail && !meshPreviewOpen && (
          <CfdFlowFieldActors
            flowScene={cfdFlowfieldScene}
            showSectionPlane={Boolean(showSectionPlane && layers.cfd_planes !== false)}
            sectionField={sectionField}
            showSectionQuiver={showSectionQuiver}
            showCentrePlane={Boolean(showCentrePlane && layers.cfd_planes !== false)}
            centreField={centreField}
            showDepthPlane={Boolean(showDepthPlane && layers.cfd_planes !== false)}
            depthField={depthField}
            showWakeDisk={Boolean(showWakeDisk && layers.cfd_wake_disk !== false)}
            wakeDiskField={wakeDiskField}
            showWakeQuiver={showWakeQuiver}
            showStreamlines={Boolean(showStreamlines && layers.cfd_streamlines !== false)}
            animateFlow={animateFlow}
            showVortexIso={Boolean(showVortexIso && layers.cfd_vortex !== false)}
            vortexColorField={vortexColorField}
            showSuctionIso={Boolean(showSuctionIso && layers.cfd_suction !== false)}
            suctionColorField={suctionColorField}
            planesOpacity={layerOpacity.cfd_planes ?? 0.88}
            wakeDiskOpacity={layerOpacity.cfd_wake_disk ?? 0.96}
            streamlinesOpacity={layerOpacity.cfd_streamlines ?? 0.94}
            vortexOpacity={layerOpacity.cfd_vortex ?? 0.94}
            suctionOpacity={layerOpacity.cfd_suction ?? 0.48}
            darkMode={darkMode}
          />
        )}

        {bounds && (() => {
          const spanX = Math.max(bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1], 0.1);
          const gSpec = computeAdaptiveGridSpec(spanX);
          return (
            <Grid
              position={[0.5 * (bounds[0][0] + bounds[1][0]), ySymModel, bounds[0][2] - 0.015 * spanX]}
              rotation={[Math.PI / 2, 0, 0]}
              args={[gSpec.sizeW, gSpec.sizeH]}
              cellSize={gSpec.cellSize}
              sectionSize={gSpec.sectionSize}
              cellColor={darkMode ? "#1e293b" : "#94a3b8"}
              sectionColor={darkMode ? "#334155" : "#64748b"}
              fadeDistance={gSpec.fadeDistance}
            />
          );
        })()}
          </>
        )}

        <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />
        <GizmoHelper alignment="bottom-right" margin={[58, 58]}>
          <GizmoViewport axisColors={["#ef4444", "#22c55e", "#3b82f6"]} labelColor="white" />
        </GizmoHelper>
      </Canvas>

      {/* Unified Non-Overlapping Top HUD Bar (Left Camera/Tools + Right Scene Layers & Opacity + Full-Width Contextual Banners) */}
      <div
        data-help-id="vp_navigation_tools"
        data-help-label="Central 3D · Camera, Pick Faces, Ruler & Gizmos"
        onPointerDown={(e) => syncHelpEvent(e, "vp_navigation_tools", "Central 3D · Camera, Pick Faces, Ruler & Gizmos")}
        className="absolute top-2.5 left-2.5 right-2.5 flex flex-col items-start gap-1.5 z-30 pointer-events-none"
      >
        <div className="w-full flex items-start justify-between gap-2">
          {isReplayActive && seaTrialReplay ? (
            <div
              style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
              className="ms-comparator-dark pointer-events-auto flex flex-wrap items-center gap-1.5 bg-slate-950/95 text-white backdrop-blur-md border border-sky-500/55 rounded-lg shadow-lg px-3 py-1.5 text-[11.5px]"
            >
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="font-bold tracking-wide">
                {seaTrialReplay.kind === "seakeeping" ? "ROUGH-SEA 6-DOF" : "SEA-TRIAL REPLAY"}
              </span>
              {resolvedReplayMode && (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] font-semibold bg-slate-800 text-sky-200 border border-slate-600">
                  {resolvedReplayMode}
                </span>
              )}
              <span className="px-1.5 py-0.5 rounded font-mono text-[10px] bg-slate-800/90 text-slate-300 border border-slate-700">
                {resolvedReplayMethod}
              </span>
              {resolvedReplayRevision && (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] bg-slate-800/90 text-slate-300 border border-slate-700">
                  Rev {resolvedReplayRevision}
                </span>
              )}
              <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-amber-500/15 text-amber-200 border border-amber-400/35">
                Replay preview — not live CFD
              </span>
              {seaTrialReplay.kind === "seakeeping" ? (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] font-bold bg-teal-500/25 text-teal-200 border border-teal-400/40">
                  Hs {Number(seaTrialReplay.markers?.Hs_m ?? 2.5).toFixed(1)}m · Tp {Number(seaTrialReplay.markers?.Tp_s ?? 9.0).toFixed(1)}s · β {Number(seaTrialReplay.markers?.heading_deg ?? 180).toFixed(0)}°
                </span>
              ) : (
                <span
                  className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-extrabold ${
                    replayHud.rpm < -0.5 || replayHud.pitch_norm < -0.05
                      ? "bg-amber-500 text-slate-950"
                      : "bg-emerald-500/25 text-emerald-300 border border-emerald-400/40"
                  }`}
                >
                  {replayHud.rpm < -0.5 || replayHud.pitch_norm < -0.05 ? "ASTERN BRAKING" : "AHEAD PROPULSION"}
                </span>
              )}
              {seaTrialReplay.kind === "turning_circle" && seaTrialReplay.markers && (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] font-bold bg-amber-500/20 text-amber-200 border border-amber-400/40">
                  Adv {Number(seaTrialReplay.markers.advance_over_L).toFixed(2)}L · TD {Number(seaTrialReplay.markers.tactical_diameter_over_L).toFixed(2)}L
                </span>
              )}
              {seaTrialReplay.kind === "zigzag" && seaTrialReplay.markers && (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] font-bold bg-amber-500/20 text-amber-200 border border-amber-400/40">
                  1st OV {Number(seaTrialReplay.markers.overshoot_1_deg).toFixed(1)}° · 2nd OV {Number(seaTrialReplay.markers.overshoot_2_deg).toFixed(1)}°
                </span>
              )}
              {seaTrialReplay.kind === "crash_stop" && seaTrialReplay.markers && (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] font-bold bg-rose-500/20 text-rose-200 border border-rose-400/40">
                  Reach {Number(seaTrialReplay.markers.track_reach_over_L).toFixed(2)}L · Stop {Number(seaTrialReplay.markers.stop_time_s).toFixed(1)}s
                </span>
              )}
              {isReplayCpp && replayHud.cpp_pitch_deg !== null && (
                <span className="px-1.5 py-0.5 rounded font-mono text-[10px] font-bold bg-sky-500/25 text-sky-200 border border-sky-400/40">
                  CPP Δφ {replayHud.cpp_pitch_deg >= 0 ? `+${replayHud.cpp_pitch_deg.toFixed(1)}°` : `${replayHud.cpp_pitch_deg.toFixed(1)}°`}
                  {replayHud.phi07_cur_deg != null &&
                    ` (φ0.7R ${replayHud.phi07_cur_deg >= 0 ? "+" : ""}${replayHud.phi07_cur_deg.toFixed(1)}°)`}
                </span>
              )}
              <button
                type="button"
                aria-label="Save 3D replay PNG snapshot"
                onClick={handleSnapshotPng}
                title="Save 3D replay screenshot as PNG"
                className="flex items-center gap-1 px-2 py-0.5 rounded bg-white/10 hover:bg-white/20 text-[10.5px] font-semibold focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
              >
                <Camera className="w-3 h-3 text-sky-400" /> Snapshot
              </button>
            </div>
          ) : (
            <div className="min-w-0 flex-1 flex items-center gap-1.5">
              {/* Separated Focus Target + Camera Orientation + Fit/Reset + Inspection Group */}
              <div className="pointer-events-auto flex flex-wrap items-center bg-[var(--bg-panel)]/95 backdrop-blur-md border border-[var(--border-subtle)] rounded-lg shadow-sm px-1.5 py-1 gap-0.5 text-[10.5px] font-medium">
                {/* Focus Target Selector (Preserved across Orientation changes) */}
                <label className="flex items-center gap-1 pr-1 mr-0.5 border-r border-[var(--border-subtle)]">
                  <Crosshair className="w-3 h-3 text-amber-500 shrink-0" />
                  <span className="hidden xl:inline text-[10px] font-semibold text-[var(--text-muted)]">Target:</span>
                  <select
                    aria-label="Camera focus target"
                    data-testid="viewport-focus-target"
                    value={focusTarget}
                    onChange={(e) => {
                      const nextT = e.target.value as CameraFocusTargetId;
                      triggerCamera(undefined, nextT);
                    }}
                    className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1 py-0.5 text-[10.5px] font-semibold text-[var(--text-primary)] outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
                  >
                    <option value="hull">Hull</option>
                    <option value="stern">Stern</option>
                    <option value="propeller" disabled={!hasPropellerConfigured}>
                      {hasPropellerConfigured ? "Propeller" : "Propeller (none)"}
                    </option>
                    <option value="domain" disabled={!domModelForFit}>
                      Flow Domain
                    </option>
                    <option value="subject">Selected Subject</option>
                  </select>
                </label>

                {/* Camera Orientation Presets (Preserves chosen Focus Target!) */}
                {[
                  { k: "iso" as const, label: "Iso" },
                  { k: "side" as const, label: "Side" },
                  { k: "aft" as const, label: "Aft" },
                  { k: "plan" as const, label: "Plan" },
                  ...(hasPropellerConfigured ? [{ k: "stern" as const, label: "Stern" }] : []),
                  { k: "section" as const, label: "Section" },
                ].map((b) => {
                  const isActiveOri = cameraOrientation === b.k;
                  return (
                    <button
                      key={b.k}
                      type="button"
                      aria-label={`Camera orientation: ${b.label}`}
                      aria-pressed={isActiveOri}
                      onClick={() => {
                        if (b.k === "section") {
                          setSectionClipEnabled(true);
                        }
                        triggerCamera(b.k);
                      }}
                      className={`px-1.5 py-0.5 rounded whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                        isActiveOri
                          ? "bg-sky-600 text-white font-semibold"
                          : "hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                      }`}
                    >
                      {b.label}
                    </button>
                  );
                })}
                {hasRotor && (
                  <button
                    type="button"
                    aria-label="Camera orientation: Suction side"
                    aria-pressed={cameraOrientation === "suction"}
                    onClick={() => triggerCamera("suction")}
                    title="Inspect forward suction side for cavitation & peak -Cp"
                    className={`hidden xl:inline-flex px-1.5 py-0.5 rounded font-semibold whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                      cameraOrientation === "suction"
                        ? "bg-sky-600 text-white"
                        : "hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300"
                    }`}
                  >
                    Suction
                  </button>
                )}

                <button
                  type="button"
                  aria-label="Fit current target to view (Shortcut F)"
                  onClick={() => triggerCamera()}
                  title="Fit current focus target to viewport (F)"
                  className="flex items-center gap-0.5 px-1.5 py-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                >
                  <Maximize2 className="w-3 h-3" />
                  <span className="hidden xl:inline">Fit</span>
                </button>
                <button
                  type="button"
                  data-testid="viewport-fit-hull-btn"
                  aria-label="Fit whole hull to view"
                  onClick={() => triggerCamera("iso", "hull")}
                  title="Whole-hull isometric overview (Fit Hull)"
                  className={`flex items-center gap-0.5 px-1.5 py-0.5 rounded whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                    focusTarget === "hull" && cameraOrientation === "iso"
                      ? "bg-sky-500/15 text-sky-700 dark:text-sky-300 font-semibold"
                      : "hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  <Focus className="w-3 h-3" />
                  <span className="hidden lg:inline">Fit Hull</span>
                </button>
                <button
                  type="button"
                  aria-label="Reset view orientation and focus target"
                  onClick={() => {
                    setSectionClipEnabled(false);
                    const defOri: CameraOrientationId = activeStudio === "propulsor" && hasRotor ? "stern" : "iso";
                    const defTgt: CameraFocusTargetId = activeStudio === "propulsor" && hasRotor ? "propeller" : "hull";
                    triggerCamera(defOri, defTgt);
                  }}
                  title="Reset camera orientation & target to default"
                  className="flex items-center gap-0.5 px-1.5 py-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span className="hidden 2xl:inline">Reset View</span>
                </button>

                <span className="h-3.5 w-px bg-[var(--border-subtle)] mx-1" />

                {/* Grouped Visual Inspection Controls: X-Ray, Clip 3D, Reset Opacity */}
                <button
                  type="button"
                  aria-label="Toggle X-Ray hull translucency"
                  aria-pressed={isXrayActive}
                  onPointerDown={(e) => {
                    (e.nativeEvent as any).__adritiHelpHandled = true;
                    syncHelpPanel("vp_layers_transparency", "Central 3D · X-Ray & Transparency (α)");
                  }}
                  onClick={() => {
                    if (isXrayActive) {
                      setLayerOpacity((prev) => ({
                        ...prev,
                        hull: 1.0,
                        cfd_hull: 1.0,
                        nozzle: 1.0,
                      }));
                    } else {
                      setLayerOpacity((prev) => ({
                        ...prev,
                        hull: 0.38,
                        cfd_hull: 0.42,
                        ...(hasNozzle ? { nozzle: 0.35 } : {}),
                      }));
                    }
                  }}
                  title="Toggle X-Ray translucency on Hull & Shroud"
                  className={`flex items-center gap-1 px-2 py-0.5 rounded transition-colors whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                    isXrayActive
                      ? "bg-cyan-600 text-white font-bold"
                      : "hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                  }`}
                >
                  <Eye className="w-3.5 h-3.5" />
                  <span>X-Ray</span>
                </button>

                {hasOpacityChanges && (
                  <button
                    type="button"
                    aria-label="Reset all layer opacities to default"
                    onClick={() => setLayerOpacity({ ...DEFAULT_LAYER_OPACITY })}
                    title="Reset Opacity to default"
                    className="flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 hover:bg-amber-500/25 font-semibold whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                  >
                    <RotateCcw className="w-2.5 h-2.5" />
                    <span>Reset α</span>
                  </button>
                )}

                {/* 1-Click 3D Flow Direction Indicator */}
                <button
                  type="button"
                  aria-label="Toggle 3D inflow direction glyph"
                  aria-pressed={layers.flow_arrow !== false}
                  onPointerDown={(e) =>
                    syncHelpEvent(e, "vp_navigation_tools", "Central 3D · Flow Direction Arrow (U∞ / V_A)")
                  }
                  onClick={() => setLayers((prev) => ({ ...prev, flow_arrow: prev.flow_arrow === false }))}
                  title="Toggle 3D Inflow Direction Glyph (not a computed wake)"
                  className={`flex items-center gap-1 px-2 py-0.5 rounded transition-colors whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                    layers.flow_arrow !== false
                      ? "bg-sky-500/15 text-sky-700 dark:text-sky-300 font-semibold"
                      : "hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
                  }`}
                >
                  <ArrowRight className="w-3.5 h-3.5" />
                  <span>Flow</span>
                </button>

                {activeStudio === "propulsor" && hasRotor && onOpenCompare3D && (
                  <>
                    <span className="h-3.5 w-px bg-[var(--border-subtle)] mx-1" />
                    <button
                      type="button"
                      aria-label="Open side-by-side 3D before vs after blade comparator"
                      onPointerDown={(e) =>
                        syncHelpEvent(e, "s3_before_after_3d_comparator", "Central 3D · 3D Before vs. After Comparator")
                      }
                      onClick={onOpenCompare3D}
                      title="Open Side-by-Side 3D Before vs. After Propeller Comparator"
                      className="flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-600 text-white font-bold hover:bg-emerald-500 shadow-xs whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                    >
                      <Columns2 className="w-3 h-3" /> Compare blades
                    </button>
                  </>
                )}

                {activeStudio === "hull" && (
                  <>
                    <span className="h-3.5 w-px bg-[var(--border-subtle)] mx-1" />
                    <button
                      type="button"
                      disabled={measureMode}
                      aria-label={pickFacesMode ? "Exit Pick Faces mode" : "Pick B-Rep CAD faces"}
                      aria-pressed={pickFacesMode}
                      onClick={() => {
                        if (measureMode) return;
                        setGizmoMode(false);
                        setSelectedFaceIdx(null);
                        setPickFacesMode((v) => {
                          const next = !v;
                          if (next) setLayers((lv) => ({ ...lv, hull: true }));
                          return next;
                        });
                      }}
                      title={
                        measureMode
                          ? "Disabled while Measure 3D ruler is active"
                          : "Inspect & assign CFD boundary groups on individual STEP B-Rep CAD faces"
                      }
                      className={`flex items-center gap-1 px-2 py-0.5 rounded transition-colors whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                        measureMode
                          ? "opacity-45 cursor-not-allowed text-[var(--text-muted)]"
                          : pickFacesMode
                          ? "bg-amber-500 text-slate-950 font-bold"
                          : "hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                      }`}
                    >
                      <MousePointerClick className="w-3.5 h-3.5" />
                      <span>{pickFacesMode ? "Exit Pick" : "Pick Faces"}</span>
                    </button>
                    {onUpdateDomain && (
                      <button
                        type="button"
                        disabled={measureMode}
                        aria-label="Toggle interactive 3D BOI / Propeller Disk gizmo"
                        aria-pressed={gizmoMode}
                        onClick={() => {
                          if (measureMode) return;
                          const next = !gizmoMode;
                          if (next) {
                            setPickFacesMode(false);
                            setSelectedFaceIdx(null);
                          }
                          setGizmoMode(next);
                          if (next) setLayers((prev) => ({ ...prev, bois: true, disks: true }));
                        }}
                        title={
                          measureMode
                            ? "Disabled while Measure 3D ruler is active"
                            : "Drag selected BOI or Stern Propeller Disk interactively in 3D"
                        }
                        className={`flex items-center gap-1 px-2 py-0.5 rounded transition-colors whitespace-nowrap focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                          measureMode
                            ? "opacity-45 cursor-not-allowed text-[var(--text-muted)]"
                            : gizmoMode
                            ? "bg-amber-500 text-slate-950 font-bold"
                            : "hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                        }`}
                      >
                        <Move className="w-3.5 h-3.5" />
                        <span>Move BOI</span>
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          )}

          {/* Top-Right Compact View Tools & Layers Menu (Measure 3D, Preview Mesh, Legend, Snapshot, Layers & Opacity) */}
          {!isReplayActive && (
            <div
              data-help-id="vp_layers_transparency"
              data-help-label="Central 3D · Scene Layers & Transparency (α)"
              onPointerDown={(e) => {
                (e.nativeEvent as any).__adritiHelpHandled = true;
                syncHelpEvent(e, "vp_layers_transparency", "Central 3D · Scene Layers & Transparency (α)");
              }}
              className="pointer-events-auto flex items-center gap-1 shrink-0"
            >
              {(onPreviewPreMesh || onToggleMeshPreview) &&
                (activeStudio === "hull" ||
                  isCfdOrSelfProp ||
                  (activeStudio === "propulsor" &&
                    (meshPreviewOpen || hasOpenWaterMrf || fluentMeshScene?.meta?.has_openwater_mrf_h5))) && (
                  <button
                    type="button"
                    aria-label="Toggle 3D Mesh Sizing & Cut Planes preview"
                    aria-pressed={meshPreviewOpen}
                    onClick={() => {
                      if (activeStudio === "propulsor" && !meshPreviewOpen && onChangeMeshSourceMode) {
                        onChangeMeshSourceMode("openwater_mrf");
                      } else if (onToggleMeshPreview) {
                        onToggleMeshPreview();
                      } else if (onPreviewPreMesh) {
                        onPreviewPreMesh();
                      }
                    }}
                    title="Preview 3D Mesh Sizing & Cut Planes"
                    className={`flex items-center gap-1 px-2 py-1 rounded-lg backdrop-blur-md border shadow-sm text-[11px] font-medium whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                      meshPreviewOpen
                        ? "bg-sky-600 text-white border-sky-500 font-semibold"
                        : "bg-[var(--bg-panel)]/90 border-[var(--border-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <Grid3X3 className="w-3.5 h-3.5" />
                    <span className="hidden lg:inline">Mesh</span>
                  </button>
                )}
              <button
                type="button"
                aria-label="Toggle Measure 3D clearance ruler"
                aria-pressed={measureMode}
                onClick={() => {
                  const next = !measureMode;
                  setMeasureMode(next);
                  if (next) {
                    setPickFacesMode(false);
                    setGizmoMode(false);
                  }
                }}
                title="Measure 3D Clearance Ruler (Point A to Point B)"
                className={`flex items-center gap-1 px-2 py-1 rounded-lg backdrop-blur-md border shadow-sm text-[11px] font-medium whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                  measureMode
                    ? "bg-emerald-600 text-white border-emerald-500 font-semibold"
                    : "bg-[var(--bg-panel)]/90 border-[var(--border-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                <Ruler className="w-3.5 h-3.5" />
                <span className="hidden lg:inline">Measure 3D</span>
              </button>
              <button
                type="button"
                aria-label="Toggle Axis Triad & Color Legend"
                aria-pressed={legendOpen}
                onClick={() => setLegendOpen((v) => !v)}
                title="Axis Triad & Scene Color Legend"
                className={`flex items-center gap-1 px-2 py-1 rounded-lg backdrop-blur-md border shadow-sm text-[11px] font-medium whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                  legendOpen
                    ? "bg-sky-600 text-white border-sky-500 font-semibold"
                    : "bg-[var(--bg-panel)]/90 border-[var(--border-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                <Compass className="w-3.5 h-3.5" />
                <span className="hidden xl:inline">Legend</span>
              </button>
              <button
                type="button"
                aria-label="Save 3D viewport PNG snapshot"
                onClick={handleSnapshotPng}
                title="Save 3D viewport PNG snapshot (Press F to fit view)"
                className="p-1.5 rounded-lg backdrop-blur-md border border-[var(--border-subtle)] bg-[var(--bg-panel)]/90 shadow-sm text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
              >
                <Camera className="w-3.5 h-3.5 text-sky-500" />
              </button>
              <button
                type="button"
                aria-label="Toggle Scene Layers and Transparency menu"
                aria-pressed={layersOpen}
                onClick={() => setLayersOpen((v) => !v)}
                title="Scene Layers & Transparency (α)"
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg backdrop-blur-md border shadow-sm text-[11.5px] font-medium whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                  layersOpen
                    ? "bg-sky-600 text-white border-sky-500 font-semibold"
                    : "bg-[var(--bg-panel)]/90 border-[var(--border-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                <Layers className={`w-3.5 h-3.5 shrink-0 ${layersOpen ? "text-white" : "text-[var(--accent-cyan)]"}`} />
                <span>Layers</span>
              </button>
            </div>
          )}
        </div>

        {/* Pending Blade Geometry Regeneration Banner (P4) */}
        {!isReplayActive && isBladeRegenerating && (
          <div className="pointer-events-auto max-w-full bg-amber-500/18 border border-amber-500/60 backdrop-blur-md rounded-lg shadow-md px-3 py-1.5 flex items-center gap-2 text-[11px]">
            <Loader2 className="w-3.5 h-3.5 text-amber-500 animate-spin shrink-0" />
            <span className="font-bold text-amber-800 dark:text-amber-200">
              Regenerating 3D blade geometry…
            </span>
            <span className="text-[10.5px] text-amber-900/80 dark:text-amber-200/80">
              Previous rotor dimmed until synthesis finishes.
            </span>
          </div>
        )}

        {/* Bare-Hull / No-Propeller Cue + Flow Glyph Cue + Empirical / CFD Wake Provenance */}
        {!isReplayActive && (
          <div className="flex flex-wrap items-center gap-1.5">
            {hullScene?.meta?.loaded &&
              !hasPropellerConfigured &&
              (activeStudio === "hull" || activeStudio === "propulsor" || activeStudio === "selfprop") && (
                <div className="pointer-events-auto bg-[var(--bg-panel)]/95 backdrop-blur-md border border-[var(--border-subtle)] rounded-md shadow-xs px-2 py-0.5 flex items-center gap-1.5 text-[10.5px] text-[var(--text-secondary)]">
                  <Info className="w-3 h-3 text-sky-500 shrink-0" />
                  <span>No propeller configured (bare hull)</span>
                </div>
              )}
            {layers.flow_arrow !== false && bounds && (
              <div className="pointer-events-auto bg-[var(--bg-panel)]/95 backdrop-blur-md border border-sky-500/40 rounded-md shadow-xs px-2 py-0.5 flex flex-wrap items-center gap-1.5 text-[10.5px] text-sky-700 dark:text-sky-300">
                <ArrowRight className="w-3 h-3 shrink-0" />
                <span>Inflow direction glyph — not a computed wake</span>
                <button
                  type="button"
                  onClick={() =>
                    setFlowBadgeMode((m) => (m === "full" ? "compact" : m === "compact" ? "hidden" : "full"))
                  }
                  title="Cycle 3D inflow plaque size: Full → Compact → Labels Off"
                  aria-label="Toggle compact inflow labels"
                  aria-pressed={flowBadgeMode !== "full"}
                  className="px-1.5 py-0.2 rounded border border-sky-500/35 bg-sky-500/10 hover:bg-sky-500/20 text-[9.5px] font-semibold"
                >
                  {flowBadgeMode === "full" ? "Compact Labels" : flowBadgeMode === "compact" ? "Hide Labels" : "Show Labels"}
                </button>
                <button
                  type="button"
                  onClick={() => setLayers((prev) => ({ ...prev, flow_arrow: false }))}
                  title="Hide 3D inflow glyph"
                  aria-label="Hide 3D inflow glyph"
                  className="px-1 rounded hover:bg-sky-500/15 text-[9.5px] font-semibold"
                >
                  Hide
                </button>
              </div>
            )}
            {layers.bois && effSubject !== "refinements" && !meshPreviewOpen && (
              <div className="pointer-events-auto bg-[var(--bg-panel)]/95 backdrop-blur-md border border-amber-500/45 rounded-md shadow-xs px-2 py-0.5 flex items-center gap-1.5 text-[10.5px] text-amber-800 dark:text-amber-300">
                <span>BOI mesh zones visible</span>
                <button
                  type="button"
                  onClick={() => {
                    autoShownBoisRef.current = false;
                    setLayers((prev) => ({ ...prev, bois: false }));
                  }}
                  className="px-1 rounded bg-amber-500/15 hover:bg-amber-500/25 font-semibold text-[9.5px]"
                >
                  Hide BOI
                </button>
              </div>
            )}
            {activeStudio === "hull" && effSubject === "appendages" && (
              <div
                data-testid="viewport-appendages-scope-pill"
                className="pointer-events-auto bg-[var(--bg-panel)]/95 backdrop-blur-md border border-sky-500/45 rounded-md shadow-xs px-2 py-0.5 flex items-center gap-1.5 text-[10.5px] text-[var(--text-secondary)]"
              >
                <Info className="w-3 h-3 text-sky-500 shrink-0" />
                <span>
                  <strong className="text-[var(--text-primary)]">Empirical Appendages:</strong> scalar ITTC (1+k₂) drag/damping budget (no 3D CAD mesh added) · 3D stern/rudder CAD is in <strong>3 · Propulsor</strong>
                </span>
              </div>
            )}
            {isEmpiricalBenchView && (
              <div
                data-testid="viewport-empirical-scope-pill"
                className="pointer-events-auto bg-[var(--bg-panel)]/95 backdrop-blur-md border border-emerald-500/45 rounded-md shadow-xs px-2 py-0.5 flex items-center gap-1.5 text-[10.5px] text-[var(--text-secondary)]"
              >
                <Info className="w-3 h-3 text-emerald-500 shrink-0" />
                <span>
                  <strong className="text-[var(--text-primary)]">Empirical Holtrop / ITTC-78 View:</strong> 3D CFD wake overlay hidden (select <strong>CFD Forces &amp; Wake</strong> for 3D VOF field)
                </span>
              </div>
            )}
            {showCfd3DInViewport && (cfdAvail || flowAvail) && !meshPreviewOpen && (() => {
              const activeFlowMode = String(cfdFlowfieldScene?.meta?.active_mode || "bare");
              const reqMode = cfdViewportMeta?.requestedFlowMode || "auto";
              const fallbackToBare = reqMode === "selfprop" && activeFlowMode !== "selfprop";
              const srcName =
                activeFlowMode === "selfprop"
                  ? "Coupled Self-Prop VOF (flowfield_selfprop.npz)"
                  : "Towed Bare-Hull VOF (flowfield.npz)";
              const runName = cfdViewportMeta?.runLabel || cfdViewportMeta?.projectName || "Saved Workspace Run";
              const isStale = Boolean(cfdViewportMeta?.stale);
              return (
                <div
                  data-testid="viewport-cfd-provenance-pill"
                  className={`pointer-events-auto bg-[var(--bg-panel)]/95 backdrop-blur-md border rounded-md shadow-xs px-2 py-0.5 flex flex-wrap items-center gap-1.5 text-[10.5px] ${
                    isStale || fallbackToBare
                      ? "border-amber-500/55 text-amber-900 dark:text-amber-200"
                      : activeFlowMode === "selfprop"
                      ? "border-emerald-500/55 text-[var(--text-secondary)]"
                      : "border-sky-500/45 text-[var(--text-secondary)]"
                  }`}
                >
                  <Waves className="w-3 h-3 text-sky-500 shrink-0" />
                  <span
                    className={`px-1.5 py-0.2 rounded font-mono text-[9.5px] font-bold ${
                      activeFlowMode === "selfprop"
                        ? "bg-emerald-500/20 text-emerald-800 dark:text-emerald-300"
                        : fallbackToBare
                        ? "bg-amber-500/20 text-amber-900 dark:text-amber-300"
                        : "bg-sky-500/15 text-sky-800 dark:text-sky-300"
                    }`}
                  >
                    {activeFlowMode === "selfprop"
                      ? "Coupled Self-Prop VOF"
                      : fallbackToBare
                      ? "Towed-Wake Fallback"
                      : "Towed Bare-Hull VOF"}
                  </span>
                  <span>{srcName}</span>
                  <span className="opacity-50">·</span>
                  <span className="font-mono">{runName}</span>
                  <span className="opacity-50">·</span>
                  <span className="font-semibold">
                    {isStale
                      ? "STALE vs edited inputs"
                      : fallbackToBare
                      ? "No self-prop flowfield on disk — showing towed bare-hull VOF"
                      : "Saved 3D visualization (not live solver)"}
                  </span>
                </div>
              );
            })()}
          </div>
        )}

        {/* Section Clip Plane Inspection Banner (P1, Proposal 4) */}
        {!isReplayActive && sectionClipEnabled && sectionClipState && (
          <div className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/95 backdrop-blur-md border border-amber-500/55 rounded-lg shadow-lg px-3 py-1.5 flex flex-wrap items-center gap-2 text-[11px]">
            <Scissors className="w-3.5 h-3.5 text-amber-500 shrink-0" />
            <span className="font-bold text-[var(--text-primary)]">
              Section Clip Plane ({sectionClipState.axis.toUpperCase()} ={" "}
              {sectionClipState.value >= 0 ? "+" : ""}
              {sectionClipState.value.toFixed(3)} m)
            </span>
            <div className="flex items-center rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10px] font-bold">
              {(["x", "y", "z"] as const).map((ax) => (
                <button
                  key={ax}
                  type="button"
                  aria-label={`Section clip axis ${ax.toUpperCase()}`}
                  aria-pressed={sectionClipAxis === ax}
                  onClick={() => setSectionClipAxis(ax)}
                  className={`px-1.5 py-0.5 rounded uppercase ${
                    sectionClipAxis === ax ? "bg-amber-500 text-slate-950" : "text-[var(--text-secondary)]"
                  }`}
                >
                  {ax}
                </button>
              ))}
            </div>
            <input
              type="range"
              aria-label="Section clipping plane position"
              min={0.02}
              max={0.98}
              step={0.01}
              value={sectionClipNorm}
              onChange={(e) => setSectionClipNorm(parseFloat(e.target.value))}
              className="w-24 accent-amber-500 cursor-pointer"
            />
            <button
              type="button"
              aria-label="Toggle X-Ray Hull from Section view"
              aria-pressed={isXrayActive}
              onClick={() => {
                if (isXrayActive) {
                  autoDimmedSectionHullRef.current = null;
                  setLayerOpacity((prev) => ({
                    ...prev,
                    hull: 1.0,
                    cfd_hull: 1.0,
                  }));
                } else {
                  autoDimmedSectionHullRef.current = {
                    hull: layerOpacity.hull ?? 1.0,
                    cfd_hull: layerOpacity.cfd_hull ?? 1.0,
                  };
                  setLayerOpacity((prev) => ({
                    ...prev,
                    hull: 0.38,
                    cfd_hull: 0.42,
                  }));
                }
              }}
              className={`flex items-center gap-1 px-2 py-0.5 rounded border font-semibold text-[10.5px] ${
                isXrayActive
                  ? "bg-cyan-600 text-white border-cyan-500"
                  : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)] text-[var(--text-primary)]"
              }`}
            >
              <Eye className="w-3 h-3" /> X-Ray Hull
            </button>
            <button
              type="button"
              aria-label="Open Measure 3D from Section view"
              aria-pressed={measureMode}
              onClick={() => {
                setMeasureMode((v) => !v);
                setPickFacesMode(false);
                setGizmoMode(false);
              }}
              className={`flex items-center gap-1 px-2 py-0.5 rounded border font-semibold text-[10.5px] ${
                measureMode
                  ? "bg-emerald-600 text-white border-emerald-500"
                  : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)] text-[var(--text-primary)]"
              }`}
            >
              <Ruler className="w-3 h-3" /> Measure 3D
            </button>
            <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-800 dark:text-amber-200 border border-amber-500/35 text-[10px] font-semibold">
              Visual clearance check only — not a numeric calculation
            </span>
            <button
              type="button"
              aria-label="Close section clip plane"
              onClick={() => setSectionClipEnabled(false)}
              className="p-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] ml-auto focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
              title="Close section clip plane"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* 3D Measurement Ruler Readout Banner */}
        {(measureMode || rulerStats) && (
          <div className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/95 backdrop-blur-md border border-emerald-500/50 rounded-lg shadow-lg px-3 py-1.5 flex flex-wrap items-center gap-2 text-[11.5px]">
            <Ruler className="w-4 h-4 text-emerald-500 shrink-0" />
            {rulerStats ? (
              <div className="font-mono text-[11px] flex flex-wrap items-center gap-2">
                <span className="font-bold text-[var(--text-primary)]">
                  Δs = {(rulerStats.ds * 1000).toFixed(1)} mm ({rulerStats.ds.toFixed(4)} m)
                </span>
                {rulerStats.pctD !== null && (
                  <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 font-bold">
                    {rulerStats.pctD.toFixed(2)}% D
                  </span>
                )}
                <span className="text-[var(--text-muted)]">
                  Δx {rulerStats.dx.toFixed(3)}m · Δy {rulerStats.dy.toFixed(3)}m · Δz {rulerStats.dz.toFixed(3)}m
                </span>
              </div>
            ) : (
              <span className="text-[var(--text-secondary)]">
                {measurePts.length === 0
                  ? "Point A → Point B: Click Point A on Hull, Shroud, or Blade…"
                  : "Point A set — Click Point B to measure 3D clearance (mm & %D)…"}
              </span>
            )}
            <span className="px-1.5 py-0.5 rounded bg-amber-500/12 text-amber-800 dark:text-amber-200 border border-amber-500/30 text-[10px] font-semibold">
              Visual clearance check only — not a numeric calculation
            </span>
            <div className="flex items-center gap-1 ml-auto">
              {hullScene?.meta?.loaded && (
                <button
                  type="button"
                  onClick={snapSternTipClearance}
                  className="px-2 py-0.5 rounded bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-700 dark:text-emerald-300 font-semibold text-[10.5px]"
                >
                  Auto Stern Clearance
                </button>
              )}
              <button
                type="button"
                aria-label="Close 3D measurement ruler"
                onClick={() => {
                  setMeasurePts([]);
                  setMeasureMode(false);
                }}
                className="p-1 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                title="Close ruler"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* Active 8-Zone 3D Mesh Cut-Plane Inspector & Live X/Y/Z Slice Sliders Banner */}
        {meshPreviewOpen && !measureMode && !rulerStats && (() => {
          const mMeta = fluentMeshScene?.meta;
          const cb = mMeta?.cut_bounds || { x_min: -4.5, x_max: 7.5, y_min: -4.5, y_max: 4.5, z_min: -3.0, z_max: 1.5 };
          const actCuts = mMeta?.active_cuts || { x: 0, y: 0, z: 0 };
          const curX = meshCutOffsets?.x ?? actCuts.x ?? 0;
          const curY = meshCutOffsets?.y ?? actCuts.y ?? 0;
          const curZ = meshCutOffsets?.z ?? actCuts.z ?? 0;
          const presets: Array<{ axis: "x" | "y" | "z"; label: string; value: number }> = mMeta?.cut_presets || [];
          const isH5 = mMeta?.source === "fluent_h5";

          const cutButtons = [
            { k: "hull", lbl: "Hull", activeCls: "bg-sky-600 text-white border-sky-500" },
            { k: "centre", lbl: "Y-Cut (Sym)", activeCls: "bg-blue-600 text-white border-blue-500" },
            { k: "water", lbl: "Z-Cut (WL)", activeCls: "bg-cyan-600 text-white border-cyan-500" },
            { k: "station_x", lbl: "X-Station", activeCls: "bg-amber-500 text-slate-950 border-amber-500 font-bold" },
            { k: "stations_rake", lbl: "5-Frame Rake", activeCls: "bg-purple-600 text-white border-purple-500" },
            { k: "boi_zones", lbl: "BOI Mesh", activeCls: "bg-emerald-600 text-white border-emerald-500" },
            { k: "prop_disk", lbl: "Prop Disk", activeCls: "bg-orange-600 text-white border-orange-500" },
            { k: "outer", lbl: "Outer", activeCls: "bg-slate-600 text-white border-slate-500" },
          ];

          return (
            <div
              onPointerDown={(e) =>
                syncHelpEvent(e, "vp_mesh_cuts_slicer", "Central 3D · 8-Zone Mesh Cuts & X/Y/Z Slicer")
              }
              className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/95 backdrop-blur-md border border-sky-500/50 rounded-lg shadow-md px-2.5 py-1.5 space-y-1.5 text-[11px]"
            >
              <div className="flex flex-wrap items-center gap-1">
                <HelpIconButton topicId="vp_mesh_cuts_slicer" label="3D Pre-Mesh & 8-Zone Mesh Slicer" />
                {(mMeta?.has_saved_h5 || mMeta?.has_openwater_mrf_h5 || mMeta?.has_behind_mrf_h5) && onChangeMeshSourceMode ? (
                  <div className="flex items-center rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10px] font-bold">
                    <button
                      type="button"
                      onClick={() => onChangeMeshSourceMode("pre_mesh")}
                      title="Preview live pre-mesh Poly-Hexcore, BOI & y+ Prism sizing before running Fluent Meshing"
                      className={`px-1.5 py-0.5 rounded transition-colors ${
                        !isH5 ? "bg-sky-600 text-white" : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      Pre-Mesh (Live)
                    </button>
                    {mMeta?.has_saved_h5 && (
                      <button
                        type="button"
                        onClick={() => onChangeMeshSourceMode("fluent_h5")}
                        title="Inspect existing generated Fluent .msh.h5 volume mesh on disk"
                        className={`px-1.5 py-0.5 rounded transition-colors ${
                          isH5 && mMeta?.source_mode !== "openwater_mrf" && mMeta?.source_mode !== "behind_mrf"
                            ? "bg-emerald-600 text-white"
                            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        Saved .msh.h5
                      </button>
                    )}
                    {mMeta?.has_behind_mrf_h5 && (
                      <button
                        type="button"
                        onClick={() => onChangeMeshSourceMode("behind_mrf")}
                        title="Inspect Full 3D Blade-Behind-Hull MRF VOF .msh.h5 volume mesh (hull + VOF + rotating 3D blades)"
                        className={`px-1.5 py-0.5 rounded transition-colors ${
                          mMeta?.source_mode === "behind_mrf"
                            ? "bg-amber-500 text-slate-950"
                            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        Behind MRF .h5
                      </button>
                    )}
                    {mMeta?.has_openwater_mrf_h5 && (
                      <button
                        type="button"
                        onClick={() => onChangeMeshSourceMode("openwater_mrf")}
                        title="Inspect 3D Propeller Open-Water MRF .msh.h5 volume mesh"
                        className={`px-1.5 py-0.5 rounded transition-colors ${
                          mMeta?.source_mode === "openwater_mrf"
                            ? "bg-teal-600 text-white"
                            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        OW 3D MRF .h5
                      </button>
                    )}
                  </div>
                ) : null}
                <span
                  className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold border ${
                    isH5
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/40"
                      : "bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/40"
                  }`}
                >
                  {isH5
                    ? `Generated ${
                        mMeta?.source_mode === "openwater_mrf"
                          ? "OW 3D MRF .h5"
                          : mMeta?.source_mode === "behind_mrf"
                          ? "3D Blade-Behind-Hull MRF .h5"
                          : "Fluent .msh.h5"
                      } · ${Number(mMeta?.cell_count || 0).toLocaleString("en-US")} cells`
                    : mMeta?.pre_mesh_budget?.est_cells
                    ? `Pre-Mesh Sizing Preview (Estimate) · ~${Number(mMeta.pre_mesh_budget.est_cells).toLocaleString("en-US")} cells (${mMeta.pre_mesh_budget.ram_gb} GB RAM)`
                    : "Pre-Mesh Sizing Preview (Estimate)"}
                </span>
                {isMeshPreviewUpdating && (
                  <span className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-700 dark:text-amber-300 text-[10px] font-semibold">
                    <Loader2 className="w-2.5 h-2.5 animate-spin" /> Updating mesh preview…
                  </span>
                )}
                {!isH5 && mMeta?.pre_mesh_budget && (
                  <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] font-mono text-[9.5px] text-[var(--text-secondary)]">
                    {String(mMeta.pre_mesh_budget.quality || "medium")} · sf {mMeta.pre_mesh_budget.size_factor} · y+ {mMeta.pre_mesh_budget.target_yplus} · BL {mMeta.pre_mesh_budget.n_bl_layers}L
                  </span>
                )}
                <button
                  type="button"
                  aria-label="Fit mesh preview and flow domain to view"
                  onClick={() => triggerCamera("iso", "domain")}
                  title="Fit Flow Domain & Mesh Preview to view"
                  className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold text-[var(--text-primary)] flex items-center gap-0.5 focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                >
                  <Maximize2 className="w-2.5 h-2.5" /> Fit Preview
                </button>
                <button
                  type="button"
                  aria-label="Solo mesh preview overlay"
                  aria-pressed={meshSolo}
                  onClick={() => setMeshSolo((v) => !v)}
                  title="Hide background hull/domain layers to solo the mesh preview"
                  className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                    meshSolo
                      ? "bg-cyan-600 text-white border-cyan-500"
                      : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)] text-[var(--text-secondary)]"
                  }`}
                >
                  Solo
                </button>
                {cutButtons.map((g) => {
                  const active = Boolean(meshPreviewGroups?.[g.k]);
                  const nf = mMeta?.groups?.[g.k]?.n_faces;
                  return (
                    <button
                      key={g.k}
                      type="button"
                      onClick={() =>
                        onChangeMeshPreviewGroups?.({
                          ...meshPreviewGroups,
                          [g.k]: !active,
                        })
                      }
                      className={`px-2 py-0.5 rounded font-mono text-[10.5px] font-semibold border transition-colors ${
                        active
                          ? g.activeCls
                          : "bg-[var(--bg-card)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
                      }`}
                    >
                      {g.lbl}
                      {active && nf ? ` (${nf.toLocaleString("en-US")})` : ""}
                    </button>
                  );
                })}
                <button
                  type="button"
                  onClick={() => {
                    onChangeMeshCutOffsets?.({ x: null, y: null, z: null });
                    onChangeMeshPreviewGroups?.({
                      hull: true,
                      centre: true,
                      water: true,
                      station_x: true,
                      stations_rake: false,
                      boi_zones: true,
                      prop_disk: false,
                      outer: false,
                    });
                  }}
                  title="Reset mesh cut planes to default"
                  className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold text-[var(--text-secondary)] ml-auto flex items-center gap-0.5"
                >
                  <RotateCcw className="w-2.5 h-2.5" /> Reset
                </button>
                {!isH5 && onCreateMeshNow && (
                  <button
                    type="button"
                    onClick={onCreateMeshNow}
                    title="Happy with the pre-mesh sizing? Launch Fluent Meshing (hydro → check → geometry → mesh) now"
                    className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-[10px] font-bold flex items-center gap-1 shadow-xs"
                  >
                    <Play className="w-2.5 h-2.5 fill-current" /> Create Mesh
                  </button>
                )}
                {(onToggleMeshPreview || onPreviewPreMesh) && (
                  <button
                    type="button"
                    aria-label="Close mesh preview"
                    onClick={onToggleMeshPreview || onPreviewPreMesh}
                    title="Close mesh preview"
                    className="p-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              {/* Interactive X / Y / Z Slice Plane Sliders + 1-Click Naval Station Presets */}
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-1 border-t border-[var(--border-subtle)]/70">
                {/* X-Station Transverse Slice Slider */}
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      onChangeMeshPreviewGroups?.({
                        ...meshPreviewGroups,
                        station_x: !meshPreviewGroups?.station_x,
                      })
                    }
                    className={`font-mono text-[10.5px] font-bold px-1 rounded ${
                      meshPreviewGroups?.station_x
                        ? "bg-amber-500/20 text-amber-700 dark:text-amber-300"
                        : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                    title="Toggle Transverse X-Station Cut"
                  >
                    X-Cut:
                  </button>
                  <input
                    type="range"
                    min={cb.x_min}
                    max={cb.x_max}
                    step={Math.max(0.005, (cb.x_max - cb.x_min) / 240)}
                    value={curX}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      if (!meshPreviewGroups?.station_x) {
                        onChangeMeshPreviewGroups?.({ ...meshPreviewGroups, station_x: true });
                      }
                      onChangeMeshCutOffsets?.({ ...meshCutOffsets, x: val });
                    }}
                    className="w-24 accent-amber-500 cursor-pointer"
                    title="Slide transverse X-station cut from Bow Inflow (-x) through Hull & Stern Propeller Plane (+x)"
                  />
                  <span className="font-mono text-[10px] w-14 tabular-nums text-[var(--text-primary)]">
                    {curX >= 0 ? `+${curX.toFixed(2)}m` : `${curX.toFixed(2)}m`}
                  </span>
                </div>

                {/* Y-Buttock Slice Slider */}
                {meshPreviewGroups?.centre && cb.y_max - cb.y_min > 1e-3 && (
                  <div className="flex items-center gap-1.5 border-l border-[var(--border-subtle)] pl-2.5">
                    <span className="font-mono text-[10.5px] font-bold text-sky-600 dark:text-sky-400">Y-Cut:</span>
                    <input
                      type="range"
                      min={cb.y_min}
                      max={cb.y_max}
                      step={Math.max(0.005, (cb.y_max - cb.y_min) / 200)}
                      value={curY}
                      onChange={(e) => onChangeMeshCutOffsets?.({ ...meshCutOffsets, y: parseFloat(e.target.value) })}
                      className="w-20 accent-sky-500 cursor-pointer"
                      title="Slide longitudinal Y-buttock cut across beam"
                    />
                    <span className="font-mono text-[10px] w-14 tabular-nums text-[var(--text-primary)]">
                      {curY >= 0 ? `+${curY.toFixed(2)}m` : `${curY.toFixed(2)}m`}
                    </span>
                  </div>
                )}

                {/* Z-Depth Slice Slider */}
                {meshPreviewGroups?.water && cb.z_max - cb.z_min > 1e-3 && (
                  <div className="flex items-center gap-1.5 border-l border-[var(--border-subtle)] pl-2.5">
                    <span className="font-mono text-[10.5px] font-bold text-cyan-600 dark:text-cyan-400">Z-Cut:</span>
                    <input
                      type="range"
                      min={cb.z_min}
                      max={cb.z_max}
                      step={Math.max(0.002, (cb.z_max - cb.z_min) / 200)}
                      value={curZ}
                      onChange={(e) => onChangeMeshCutOffsets?.({ ...meshCutOffsets, z: parseFloat(e.target.value) })}
                      className="w-20 accent-cyan-500 cursor-pointer"
                      title="Slide horizontal Z-waterplane cut from keel/bottom to air"
                    />
                    <span className="font-mono text-[10px] w-14 tabular-nums text-[var(--text-primary)]">
                      {curZ >= 0 ? `+${curZ.toFixed(2)}m` : `${curZ.toFixed(2)}m`}
                    </span>
                  </div>
                )}

                {/* 1-Click Naval Station Jump Presets */}
                {presets.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1 border-l border-[var(--border-subtle)] pl-2">
                    {presets
                      .filter((p) => ["Bow FP", "Midship", "Stern", "Prop Plane", "Near Wake", "WL z=0", "Shaft z"].includes(p.label))
                      .map((p) => (
                        <button
                          key={`${p.axis}-${p.label}`}
                          type="button"
                          onClick={() => {
                            if (p.axis === "x") {
                              onChangeMeshPreviewGroups?.({ ...meshPreviewGroups, station_x: true });
                              onChangeMeshCutOffsets?.({ ...meshCutOffsets, x: p.value });
                            } else if (p.axis === "y") {
                              onChangeMeshPreviewGroups?.({ ...meshPreviewGroups, centre: true });
                              onChangeMeshCutOffsets?.({ ...meshCutOffsets, y: p.value });
                            } else {
                              onChangeMeshPreviewGroups?.({ ...meshPreviewGroups, water: true });
                              onChangeMeshCutOffsets?.({ ...meshCutOffsets, z: p.value });
                            }
                          }}
                          className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] font-mono text-[9.5px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          title={`Jump ${p.axis.toUpperCase()}-Cut to ${p.label} (${p.value} m)`}
                        >
                          {p.label}
                        </button>
                      ))}
                  </div>
                )}
              </div>
            </div>
          );
        })()}

        {/* Pick Faces Instruction & Role Color Legend Banner (Shown immediately when entering Pick Faces) */}
        {pickFacesMode && !selectedFaceMeta && (
          <div className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/95 backdrop-blur-md border border-amber-500/55 rounded-lg shadow-lg px-3 py-1.5 flex flex-wrap items-center gap-2.5 text-[11px]">
            <span className="font-bold text-amber-600 dark:text-amber-400">Click any hull CAD face to assign boundary role:</span>
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-[#386bad]" /> Hull</span>
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-[#e0473d]" /> Transom</span>
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-[#29a373]" /> Deck</span>
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-[#8c9eb8]" /> Symmetry</span>
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-[#f59e0b]" /> Selected</span>
          </div>
        )}

        {/* Active BOI Summary Pill in Studio 1 */}
        {activeStudio === "hull" &&
          layers.bois &&
          activeBoiMeta &&
          !pickFacesMode &&
          !measureMode &&
          !rulerStats &&
          !meshPreviewOpen && (
            <div className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/90 backdrop-blur-md border border-amber-500/40 rounded-lg shadow-xs px-2.5 py-1 flex flex-wrap items-center gap-2 text-[10.5px] font-mono tabular-nums">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  activeBoiMeta.enabled === false ? "bg-slate-400" : "bg-amber-500"
                }`}
              />
              <span className="font-bold text-[var(--text-primary)]">
                BOI: {activeBoiMeta.name} ({activeBoiMeta.shape})
              </span>
              {activeBoiMeta.enabled === false && (
                <span className="px-1 py-0.2 rounded bg-slate-500/20 text-[var(--text-secondary)] text-[9.5px] font-semibold">
                  (mesh off)
                </span>
              )}
              {hiddenBois[String(activeBoiMeta.name)] && (
                <span className="px-1 py-0.2 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 text-[9.5px] font-semibold">
                  (hidden in 3D)
                </span>
              )}
              <span className="text-[var(--text-secondary)]">
                Δx = {(Number(activeBoiMeta.size_mesh || 0.04) * 1000).toFixed(1)} mm · ~
                {Math.max(1, Math.round(Number(activeBoiMeta.est_cells || 0) / 1000)).toLocaleString("en-US")}k cells
              </span>
              <span className="text-[var(--text-muted)] hidden 2xl:inline">(Click any BOI in 3D to select)</span>
            </div>
          )}

        {/* Live Studio 2 Open-Channel Incident Wave Preview Pill */}
        {showWavePreview3D && wavesPreview && (
          <div className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/92 backdrop-blur-md border border-sky-500/45 rounded-lg shadow-sm px-2.5 py-1 flex flex-wrap items-center gap-2 text-[11px]">
            <Waves className="w-3.5 h-3.5 text-sky-500 shrink-0" />
            <span className="font-semibold text-[var(--text-primary)]">3D Incident Wave Preview:</span>
            <span className="font-mono text-[10.5px] text-[var(--text-secondary)]">
              λ = {Number(wavesPreview.wavelength_m || 0).toFixed(2)} m ({Number(wavesPreview.wavelength_over_L || 0).toFixed(2)} L) · H ={" "}
              {(Number(wavesPreview.wave_height_m || 0) * 1000).toFixed(1)} mm · Heading {Number(wavesPreview.heading_deg ?? 180).toFixed(0)}°
            </span>
          </div>
        )}

        {/* Selected B-Rep CAD Face Role Assignment Pill */}
        {pickFacesMode && selectedFaceMeta && (
          <div className="pointer-events-auto max-w-full bg-[var(--bg-panel)]/95 backdrop-blur-md border border-amber-500/50 rounded-lg shadow-lg px-3 py-2 flex flex-wrap items-center gap-2 text-[11.5px]">
            <div>
              <div className="font-bold text-[var(--text-primary)]">
                {selectedFaceMeta.name} <span className="font-mono text-[11px] opacity-75">({selectedFaceMeta.area_m2.toFixed(3)} m²)</span>
              </div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Detected: {selectedFaceMeta.role}</div>
            </div>
            <div className="flex flex-wrap items-center gap-1 border-l border-[var(--border-subtle)] pl-2">
              {["ship", "transom", "deck", "bulb", "skeg", "appendage"].map((grp) => (
                <button
                  key={grp}
                  type="button"
                  onClick={() => onAssignFaceGroup(selectedFaceMeta.index, grp)}
                  className={`px-2 py-1 rounded text-[11px] font-semibold capitalize ${
                    selectedFaceMeta.group === grp
                      ? "bg-adriti-navy text-white dark:bg-sky-500"
                      : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
                  }`}
                >
                  {grp}
                </button>
              ))}
              <input
                type="text"
                value={customGroupTxt}
                placeholder="custom…"
                onChange={(e) => setCustomGroupTxt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && customGroupTxt.trim()) {
                    onAssignFaceGroup(selectedFaceMeta.index, customGroupTxt.trim());
                    setCustomGroupTxt("");
                  }
                }}
                className="w-20 px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] text-[11px] font-mono outline-none"
              />
            </div>
          </div>
        )}
      </div>

      {/* Scene Layers & Transparency (α) Dropdown Popover */}
      {layersOpen && !isReplayActive && (
        <div
          data-help-id="vp_layers_transparency"
          data-help-label="Central 3D · Scene Layers & Transparency (α)"
          onPointerDown={(e) => syncHelpEvent(e, "vp_layers_transparency", "Central 3D · Scene Layers & Transparency (α)")}
          className="absolute top-12 right-2.5 z-40"
        >
          <div className="fixed inset-0 z-20" onClick={() => setLayersOpen(false)} />
          <div className="relative w-80 max-h-[80vh] overflow-y-auto rounded-lg bg-[var(--bg-panel)]/96 backdrop-blur-md border border-[var(--border-subtle)] shadow-xl p-2.5 space-y-2 text-[11px] z-30">
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1.5">
              <span className="font-bold text-[11.5px] text-[var(--text-primary)]">
                Scene Layers &amp; Transparency (α)
              </span>
              <button
                type="button"
                onClick={() => {
                  setLayerOpacity({ ...DEFAULT_LAYER_OPACITY });
                  setLayers({ ...DEFAULT_SCENE_LAYERS });
                }}
                className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10.5px] font-semibold bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] border border-[var(--border-subtle)]"
              >
                <RotateCcw className="w-2.5 h-2.5" /> Reset
              </button>
            </div>

              {/* 1-Click CAE Transparency Presets */}
              <div className="grid grid-cols-4 gap-1">
                <button
                  type="button"
                  onClick={() =>
                    setLayerOpacity((p) => ({
                      ...p,
                      hull: 1.0,
                      cfd_hull: 1.0,
                      rotor: 1.0,
                      nozzle: 1.0,
                      rudder: 1.0,
                    }))
                  }
                  className="px-1.5 py-1 rounded bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] text-[10px] font-semibold text-[var(--text-primary)]"
                >
                  Solid 100%
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setLayerOpacity((p) => ({
                      ...p,
                      hull: 0.38,
                      cfd_hull: 0.42,
                    }))
                  }
                  className="px-1.5 py-1 rounded bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-[10px] font-semibold text-cyan-700 dark:text-cyan-300"
                >
                  X-Ray Hull
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setLayerOpacity((p) => ({
                      ...p,
                      nozzle: 0.35,
                      rudder: 0.65,
                    }))
                  }
                  className="px-1.5 py-1 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-[10px] font-semibold text-amber-700 dark:text-amber-300"
                >
                  Ghost Shroud
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setLayerOpacity((p) => ({
                      ...p,
                      waterline: 0.1,
                      cfd_fs: 0.38,
                    }))
                  }
                  className="px-1.5 py-1 rounded bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-[10px] font-semibold text-sky-700 dark:text-sky-300"
                >
                  Clear Water
                </button>
              </div>

              <div className="flex items-center justify-between gap-2 px-1.5 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10.5px]">
                <span className="font-semibold text-[var(--text-secondary)]">Inflow 3D Plaque Labels</span>
                <div className="inline-flex rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-0.5 font-mono text-[9.5px] font-bold">
                  {(["full", "compact", "hidden"] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setFlowBadgeMode(m)}
                      className={`px-1.5 py-0.5 rounded capitalize ${
                        flowBadgeMode === m
                          ? "bg-sky-600 text-white"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {m === "hidden" ? "Off" : m}
                    </button>
                  ))}
                </div>
              </div>
              {[
                {
                  section: "Geometry & Mesh Domain",
                  items: [
                    { k: "hull", label: "Hull Geometry (Wet/Dry)" },
                    { k: "flow_arrow", label: "Flow Direction Arrow (U∞ / V_A)" },
                    { k: "waterline", label: "Waterline / Incident Waves" },
                    { k: "domain", label: "CFD Tow-Tank Domain" },
                    { k: "bois", label: "BOI Refinement Volumes" },
                    { k: "disks", label: "Propeller Actuator Disk" },
                    { k: "mesh_cuts", label: "3D Mesh Cut-Planes" },
                  ],
                },
                {
                  section: "Propulsor & CFD Results",
                  items: [
                    { k: "rotor", label: "3D Rotor (Blades & Cp/FEM)" },
                    { k: "nozzle", label: "Kort Shroud / PBCF / PSS" },
                    { k: "rudder", label: "Rudder / Costa Bulb / Stock" },
                    { k: "cavity", label: "3D Sheet-Cavity Vapor" },
                    { k: "vortices", label: "Helical Tip & Hub Vortices" },
                    { k: "cfd_hull", label: "CFD Hull Scalar Contours" },
                    { k: "cfd_fs", label: "CFD Kelvin Free Surface" },
                    { k: "cfd_planes", label: "3D CFD Flow-Field Planes" },
                    { k: "cfd_wake_disk", label: "3D Stern Wake Disk" },
                    { k: "cfd_streamlines", label: "3D Volumetric Streamlines" },
                    { k: "cfd_vortex", label: "3D Vortex Cores (Q* / −λ₂*)" },
                    { k: "cfd_suction", label: "3D Suction Pockets (−Cp)" },
                  ],
                },
              ].map((grp) => (
                <div key={grp.section} className="space-y-0.5">
                  <div className="text-[9.5px] font-bold uppercase tracking-wider text-[var(--text-muted)] px-1 pt-0.5">
                    {grp.section}
                  </div>
                  {grp.items.map((item) => {
                    const isVis = Boolean(layers[item.k]);
                    const opVal = layerOpacity[item.k] ?? DEFAULT_LAYER_OPACITY[item.k] ?? 1.0;
                    return (
                      <div
                        key={item.k}
                        className="flex items-center gap-1.5 px-1.5 py-1 rounded hover:bg-[var(--bg-hover)]"
                      >
                        <label className="flex items-center gap-1.5 flex-1 min-w-0 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={isVis}
                              onChange={(e) => {
                                const checked = e.target.checked;
                                if (item.k === "bois") {
                                  autoShownBoisRef.current = false;
                                }
                                setLayers((prev) => {
                                  if (item.k === "rotor" || item.k === "disks") {
                                    return { ...prev, rotor: checked, disks: checked };
                                  }
                                  if (item.k === "rudder") {
                                    return { ...prev, rudder: checked, appendages: checked };
                                  }
                                  return { ...prev, [item.k]: checked };
                                });
                              }}
                            className="accent-sky-600 shrink-0"
                          />
                          <span
                            className={`truncate ${
                              isVis ? "text-[var(--text-primary)]" : "text-[var(--text-muted)] line-through"
                            }`}
                          >
                            {item.label}
                          </span>
                          {!hasPropellerConfigured && (item.k === "rotor" || item.k === "disks") && (
                            <span className="text-[9.5px] text-[var(--text-muted)] shrink-0">(bare hull)</span>
                          )}
                        </label>
                        <input
                          type="range"
                          min={0.05}
                          max={1.0}
                          step={0.05}
                          disabled={!isVis}
                          value={opVal}
                          onChange={(e) => setItemOpacity(item.k, parseFloat(e.target.value))}
                          title={`${item.label} opacity: ${Math.round(opVal * 100)}%`}
                          className="w-20 accent-sky-500 cursor-pointer disabled:opacity-35 shrink-0"
                        />
                        <span className="w-8 text-right font-mono text-[10px] tabular-nums text-[var(--text-secondary)] shrink-0">
                          {Math.round(opVal * 100)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
        </div>
      )}

      {/* Axis Triad & Scene Color Legend Card (H7, H10, P2, Proposal 4) */}
      {legendOpen && !isReplayActive && (
        <div
          data-testid="viewport-legend-card"
          className="absolute bottom-3 right-28 z-30 w-72 max-w-[82vw] rounded-xl bg-[var(--bg-panel)]/96 backdrop-blur-md border border-[var(--border-subtle)] shadow-xl p-2.5 space-y-2 text-[10.5px]"
        >
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1">
            <span className="font-bold text-[11px] text-[var(--text-primary)] flex items-center gap-1">
              <Compass className="w-3.5 h-3.5 text-sky-500" />
              Axis Triad &amp; Color Legend
            </span>
            <button
              type="button"
              aria-label="Close legend"
              onClick={() => setLegendOpen(false)}
              className="p-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
          <div className="flex items-center justify-between rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] px-2 py-1 font-mono text-[10px]">
            <span>Stern→Bow: <strong>{lengthAxisLabel}</strong></span>
            <span>Up: <strong>{upAxisLabel}</strong></span>
            <span className="flex items-center gap-1">
              <span className="text-red-500 font-bold">X</span>
              <span className="text-emerald-500 font-bold">Y</span>
              <span className="text-blue-500 font-bold">Z</span>
            </span>
          </div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[10px]">
            <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-xs bg-[#37749a] shrink-0" /> Wetted Hull</span>
            <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-xs bg-[#0284c7] border border-sky-300 shrink-0" /> Waterplane</span>
            <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-xs border border-sky-500 bg-emerald-500/30 shrink-0" /> Flow Domain</span>
            <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-xs bg-[#06b6d4] shrink-0" /> BOI / Refinements</span>
            <span className="col-span-2 flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[#38bdf8] shrink-0" /> Cyan Inflow Glyph (not computed wake)</span>
          </div>
          <div className="pt-1 border-t border-[var(--border-subtle)] text-[9.5px] text-[var(--text-secondary)] space-y-0.5">
            <div className="font-semibold text-[var(--text-primary)]">
              Mesh Overlay Mode:{" "}
              {fluentMeshScene?.meta?.source === "fluent_h5" ? (
                <span className="text-emerald-600 dark:text-emerald-400">Generated .msh.h5 Volume Mesh</span>
              ) : (
                <span className="text-sky-600 dark:text-sky-400">Pre-Mesh Sizing Preview (Estimate)</span>
              )}
            </div>
            <div>Hull (Sky) · FS Water (Cyan) · BOIs (Emerald) · Core/X-Station (Amber)</div>
          </div>
        </div>
      )}

      {/* Compact Single-Row Bottom Stage 2 / Stage 4 Flow Toolbar + Slices & Opacity Popover */}
      {(cfdAvail || flowAvail) && isCfdOrSelfProp && !meshPreviewOpen && !isReplayActive && (
        <div
          className={`absolute top-14 bottom-3 left-2.5 right-2.5 pointer-events-none flex flex-col justify-end items-start ${
            flowMenuOpen ? "z-40" : "z-20"
          }`}
        >
          {/* Anchored Slices, Iso-Surfaces & Transparency Popover */}
          <div
            className={
              flowMenuOpen
                ? "pointer-events-auto mb-2 w-[360px] max-w-[min(85vw,100%)] min-h-0 max-h-[min(320px,calc(100%-3.5rem))] overflow-y-auto rounded-xl bg-[var(--bg-panel)] backdrop-blur-md border border-[var(--border-subtle)] shadow-xl p-3 space-y-2.5 text-[11px]"
                : "hidden"
            }
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1.5">
              <span className="font-bold text-[11.5px] text-[var(--text-primary)]">3D Flow Slices &amp; Transparency</span>
              <button
                type="button"
                aria-label="Close 3D flow slices popover"
                onClick={() => setFlowMenuOpen(false)}
                className="p-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            {flowAvail && (
              <div className="space-y-2">
                {/* Plane Toggles */}
                <div className="flex flex-wrap items-center gap-1.5">
                  {flowMeta.layers?.section_plane && (
                    <button
                      type="button"
                      onClick={() => {
                        const next = !showSectionPlane;
                        setShowSectionPlane(next);
                        if (next) autoDimFreeSurfaceForOverlay(0.34);
                      }}
                      className={`px-2 py-1 rounded font-semibold border transition-colors ${
                        showSectionPlane
                          ? "bg-indigo-600 text-white border-indigo-500"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                      }`}
                    >
                      X-Slice
                    </button>
                  )}
                  {flowMeta.layers?.centre_plane && (
                    <button
                      type="button"
                      onClick={() => {
                        const next = !showCentrePlane;
                        setShowCentrePlane(next);
                        if (next) autoDimFreeSurfaceForOverlay(0.34);
                      }}
                      className={`px-2 py-1 rounded font-semibold border transition-colors ${
                        showCentrePlane
                          ? "bg-cyan-600 text-white border-cyan-500"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                      }`}
                    >
                      Centre y=0
                    </button>
                  )}
                  {flowMeta.layers?.depth_plane && (
                    <button
                      type="button"
                      onClick={() => {
                        const next = !showDepthPlane;
                        setShowDepthPlane(next);
                        if (next) autoDimFreeSurfaceForOverlay(0.34);
                      }}
                      className={`px-2 py-1 rounded font-semibold border transition-colors ${
                        showDepthPlane
                          ? "bg-teal-600 text-white border-teal-500"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                      }`}
                    >
                      Depth Z
                    </button>
                  )}
                  {flowMeta.isosurface_ranges &&
                    (flowMeta.isosurface_ranges.q?.available || flowMeta.isosurface_ranges.lambda2?.available) && (
                      <button
                        type="button"
                        onClick={() => {
                          const next = !showVortexIso;
                          setShowVortexIso(next);
                          if (next) autoDimFreeSurfaceForOverlay(0.3);
                        }}
                        className={`px-2 py-1 rounded font-semibold border transition-colors ${
                          showVortexIso
                            ? "bg-violet-600 text-white border-violet-500"
                            : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                        }`}
                      >
                        Vortex Cores
                      </button>
                    )}
                  {flowMeta.isosurface_ranges?.suction?.available && (
                    <button
                      type="button"
                      onClick={() => {
                        const next = !showSuctionIso;
                        setShowSuctionIso(next);
                        if (next) autoDimFreeSurfaceForOverlay(0.3);
                      }}
                      className={`px-2 py-1 rounded font-semibold border transition-colors ${
                        showSuctionIso
                          ? "bg-cyan-600 text-white border-cyan-500"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                      }`}
                    >
                      Suction (−Cp)
                    </button>
                  )}
                </div>

                {/* Active Slice Controls */}
                {showSectionPlane && (
                  <div className="flex flex-wrap items-center gap-1.5 p-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                    <select
                      value={sectionField}
                      onChange={(e) => setSectionField(e.target.value)}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      <option value="sec_u">Axial Speed (u/V)</option>
                      <option value="sec_wake">Wake (1−u/V)</option>
                      <option value="sec_vort_x">Swirl Vorticity</option>
                      <option value="sec_cross">Cross-Flow</option>
                      <option value="sec_tke">Turbulence</option>
                    </select>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={localSecPos}
                      onPointerDown={() => {
                        secDraggingRef.current = true;
                      }}
                      onPointerUp={() => {
                        secDraggingRef.current = false;
                        onScrubCfdSectionPos?.(localSecPos);
                      }}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setLocalSecPos(v);
                        onScrubCfdSectionPos?.(v);
                      }}
                      className="flex-1 min-w-[90px] accent-indigo-500 cursor-pointer"
                    />
                    <label className="flex items-center gap-1 text-[10px] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showSectionQuiver}
                        onChange={(e) => setShowSectionQuiver(e.target.checked)}
                        className="accent-indigo-600"
                      />
                      <span>Vectors</span>
                    </label>
                  </div>
                )}

                {showDepthPlane && Array.isArray(flowMeta.depths) && flowMeta.depths.length > 1 && (
                  <div className="flex items-center gap-1.5 p-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                    <span className="text-[10.5px] text-[var(--text-muted)]">Depth:</span>
                    <select
                      value={Number(flowMeta.depth_idx ?? 1)}
                      onChange={(e) => onChangeCfdDepthIdx?.(parseInt(e.target.value, 10))}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      {flowMeta.depths.map((d: any) => (
                        <option key={d.idx} value={d.idx}>
                          {Math.round(d.frac * 100)}% Draft ({d.z_cfd}m)
                        </option>
                      ))}
                    </select>
                    <select
                      value={depthField}
                      onChange={(e) => setDepthField(e.target.value)}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      <option value="dep_u">u / V</option>
                      <option value="dep_wake">Wake 1−u/V</option>
                      <option value="dep_cp">Pressure Cp</option>
                    </select>
                  </div>
                )}

                {showWakeDisk && (
                  <div className="flex items-center justify-between gap-2 p-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                    <span className="text-[10.5px] font-semibold">Wake Disk Field:</span>
                    <select
                      value={wakeDiskField}
                      onChange={(e) => setWakeDiskField(e.target.value)}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      <option value="disk_wake">{flowMeta.active_mode === "selfprop" ? "Jet (1−u_a/V)" : "Wake Fraction"}</option>
                      <option value="disk_ua">Axial Speed</option>
                      <option value="disk_ut">Tangential Swirl</option>
                      <option value="disk_ur">Radial Inflow</option>
                    </select>
                    <label className="flex items-center gap-1 text-[10px] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showWakeQuiver}
                        onChange={(e) => setShowWakeQuiver(e.target.checked)}
                        className="accent-amber-500"
                      />
                      <span>Arrows</span>
                    </label>
                  </div>
                )}

                {showVortexIso && flowMeta.isosurface_ranges && (
                  <div className="flex flex-wrap items-center gap-1.5 p-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                    <select
                      value={flowMeta.vortex_criterion === "lambda2" ? "lambda2" : "q"}
                      onChange={(e) => onChangeVortexIso?.({ criterion: e.target.value === "lambda2" ? "lambda2" : "q", level: null })}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      <option value="q">Q-Criterion</option>
                      <option value="lambda2">λ₂ Vortex</option>
                    </select>
                    <select
                      value={vortexColorField}
                      onChange={(e) => setVortexColorField(e.target.value)}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      <option value="vort_hn">Helicity</option>
                      <option value="vort_u">u / V</option>
                      <option value="vort_tke">TKE</option>
                    </select>
                    <input
                      type="range"
                      min={0.05}
                      max={0.95}
                      step={0.05}
                      value={localVortexNorm}
                      onPointerDown={() => {
                        vortDraggingRef.current = true;
                      }}
                      onPointerUp={() => {
                        vortDraggingRef.current = false;
                        const crit = flowMeta.vortex_criterion === "lambda2" ? "lambda2" : "q";
                        const rng = flowMeta.isosurface_ranges?.[crit];
                        if (rng && typeof rng.min === "number" && typeof rng.max === "number") {
                          const lvl = rng.min + localVortexNorm * (rng.max - rng.min);
                          onChangeVortexIso?.({ criterion: crit, level: lvl });
                        }
                      }}
                      onChange={(e) => setLocalVortexNorm(parseFloat(e.target.value))}
                      className="flex-1 min-w-[75px] accent-violet-500 cursor-pointer"
                    />
                  </div>
                )}

                {showSuctionIso && flowMeta.isosurface_ranges?.suction?.available && (
                  <div className="flex flex-wrap items-center gap-1.5 p-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                    <span className="text-[10.5px] font-semibold">Suction −Cp:</span>
                    <select
                      value={suctionColorField}
                      onChange={(e) => setSuctionColorField(e.target.value)}
                      className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] outline-none"
                    >
                      <option value="suct_glass">Glass Iso</option>
                      <option value="suct_cp">−Cp Field</option>
                    </select>
                    <input
                      type="range"
                      min={Number(flowMeta.isosurface_ranges.suction.min ?? 0.02)}
                      max={Number(flowMeta.isosurface_ranges.suction.max ?? 0.45)}
                      step={0.005}
                      value={localSuctionLvl}
                      onPointerDown={() => {
                        suctDraggingRef.current = true;
                      }}
                      onPointerUp={() => {
                        suctDraggingRef.current = false;
                        onChangeSuctionLevel?.(localSuctionLvl);
                      }}
                      onChange={(e) => setLocalSuctionLvl(parseFloat(e.target.value))}
                      className="flex-1 min-w-[80px] accent-cyan-500 cursor-pointer"
                    />
                  </div>
                )}
              </div>
            )}

            {cfdAvail && (
              <div className="pt-2 border-t border-[var(--border-subtle)] space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  {Boolean(cfdScene?.buffers?.["cfd_hull_edges"]) && (
                    <button
                      type="button"
                      onClick={() => setShowCfdMeshEdges((v) => !v)}
                      className={`flex items-center gap-1 px-2 py-0.5 rounded font-semibold border transition-colors ${
                        showCfdMeshEdges
                          ? "bg-amber-500 text-slate-950 border-amber-500 font-bold"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                      }`}
                    >
                      <Grid3X3 className="w-3 h-3" />
                      <span>CFD Mesh</span>
                    </button>
                  )}
                  {cfdScene?.meta?.is_half_domain_cfd && (
                    <label className="flex items-center gap-1 cursor-pointer text-[11px]">
                      <input
                        type="checkbox"
                        checked={cfdMirrorFull}
                        onChange={(e) => setCfdMirrorFull(e.target.checked)}
                        className="accent-sky-600"
                      />
                      <span>Mirror Full Ship</span>
                    </label>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-2 text-[10.5px]">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[var(--text-muted)] font-semibold">Hull α:</span>
                    <input
                      type="range"
                      min={0.05}
                      max={1.0}
                      step={0.05}
                      value={cfdHullField === "cad_solid" ? layerOpacity.hull ?? 1.0 : layerOpacity.cfd_hull ?? 1.0}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setLayerOpacity((prev) => ({ ...prev, cfd_hull: v, hull: v }));
                      }}
                      className="flex-1 accent-cyan-500 cursor-pointer"
                    />
                  </div>
                  {cfdFsInfo && layers.cfd_fs && (
                    <div className="flex items-center gap-1.5">
                      <span className="text-[var(--text-muted)] font-semibold">Wave α:</span>
                      <input
                        type="range"
                        min={0.05}
                        max={1.0}
                        step={0.05}
                        value={layerOpacity.cfd_fs ?? 0.86}
                        onChange={(e) => setItemOpacity("cfd_fs", parseFloat(e.target.value))}
                        className="flex-1 accent-sky-500 cursor-pointer"
                      />
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Single-Row Main Flow & Surface Bar */}
          <div
            onPointerDown={(e) =>
              syncHelpEvent(e, "vp_flowfield_wakedisk", "Central 3D · Flow-Field & Surface Contours")
            }
            className="pointer-events-auto shrink-0 max-w-full flex flex-wrap items-center gap-1 bg-[var(--bg-panel)]/95 backdrop-blur-md border border-[var(--border-subtle)] rounded-lg shadow-md px-2 py-1.5 text-[10.5px]"
          >
            {flowAvail &&
              Array.isArray(flowMeta.available_modes) &&
              flowMeta.available_modes.includes("bare") &&
              flowMeta.available_modes.includes("selfprop") && (
                <div className="flex items-center rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-semibold">
                  <button
                    type="button"
                    onClick={() => onChangeCfdFlowMode?.("bare")}
                    className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
                      flowMeta.active_mode === "bare"
                        ? "bg-sky-600 text-white"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    Towed Wake
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeCfdFlowMode?.("selfprop")}
                    className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
                      flowMeta.active_mode === "selfprop"
                        ? "bg-amber-500 text-slate-950 font-bold"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    Self-Prop
                  </button>
                </div>
              )}

            {cfdAvail && (
              <select
                value={cfdHullField}
                onChange={(e) => setCfdHullField(e.target.value)}
                className="max-w-[138px] truncate bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--text-primary)] outline-none"
              >
                {cfdHullScalars.hull_cp && <option value="hull_cp">Hull Pressure (Cp)</option>}
                {cfdHullScalars.hull_yplus && <option value="hull_yplus">Boundary Layer (y+)</option>}
                {cfdHullScalars.hull_pressure && <option value="hull_pressure">Dynamic Pressure (Pa)</option>}
                {cfdHullScalars.hull_wall_shear && <option value="hull_wall_shear">Wall Shear (Pa)</option>}
                {cfdHullScalars.hull_vof && <option value="hull_vof">Waterline Fraction</option>}
                <option value="cad_solid">Hull Paint</option>
              </select>
            )}

            {cfdAvail && cfdFsInfo && (
              <button
                type="button"
                onClick={() => setLayers((prev) => ({ ...prev, cfd_fs: !prev.cfd_fs }))}
                className={`px-2 py-0.5 rounded font-semibold border transition-colors whitespace-nowrap ${
                  layers.cfd_fs
                    ? "bg-sky-600 text-white border-sky-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                Waves
              </button>
            )}

            {flowAvail && flowMeta.layers?.streamlines && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    const next = !showStreamlines;
                    setShowStreamlines(next);
                    if (next) {
                      autoDimFreeSurfaceForOverlay(0.38);
                    } else if (
                      !showSectionPlane &&
                      !showCentrePlane &&
                      !showDepthPlane &&
                      !showVortexIso &&
                      !showSuctionIso &&
                      autoDimmedFsFromRef.current !== null
                    ) {
                      const restoreVal = autoDimmedFsFromRef.current;
                      autoDimmedFsFromRef.current = null;
                      setItemOpacity("cfd_fs", restoreVal, true);
                    }
                  }}
                  className={`px-2 py-0.5 rounded font-semibold border transition-colors whitespace-nowrap ${
                    showStreamlines
                      ? "bg-emerald-600 text-white border-emerald-500"
                      : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                  }`}
                >
                  Streamlines
                </button>
                {showStreamlines && (
                  <button
                    type="button"
                    aria-label={animateFlow ? "Pause flow streamline pulses" : "Animate flow streamline pulses"}
                    aria-pressed={animateFlow}
                    onClick={() => setAnimateFlow((a) => !a)}
                    title="Animate flow pulses"
                    className={`p-1 rounded border transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                      animateFlow
                        ? "bg-rose-600 text-white border-rose-500"
                        : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                    }`}
                  >
                    {animateFlow ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                  </button>
                )}
              </>
            )}

            {flowAvail && flowMeta.layers?.wake_disk && (
              <button
                type="button"
                onClick={() => setShowWakeDisk((v) => !v)}
                className={`px-2 py-0.5 rounded font-semibold border transition-colors whitespace-nowrap ${
                  showWakeDisk
                    ? "bg-amber-500 text-slate-950 border-amber-500 font-bold"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                Wake Disk
              </button>
            )}

            <button
              type="button"
              onClick={() => setFlowMenuOpen((v) => !v)}
              className={`flex items-center gap-1 px-2 py-0.5 rounded font-semibold border transition-colors whitespace-nowrap ${
                flowMenuOpen || showSectionPlane || showCentrePlane || showDepthPlane || showVortexIso || showSuctionIso
                  ? "bg-adriti-navy text-white dark:bg-sky-600 border-sky-500"
                  : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
              }`}
            >
              <SlidersHorizontal className="w-3 h-3" />
              <span>Slices</span>
              <ChevronDown className="w-3 h-3 opacity-75" />
            </button>
          </div>
        </div>
      )}

      {/* Compact Single-Row Stage 3 Rotor Toolbar + Plain-Language Surface Modes + Inspect Popover */}
      {hasRotor && activeStudio === "propulsor" && !isReplayActive && (
        <div
          data-help-id="vp_layers_transparency"
          data-help-label="Central 3D · Propeller Surface, Spin & Pitch Toolbar"
          onPointerDown={(e) => syncHelpEvent(e, "vp_layers_transparency", "Central 3D · Propeller Surface, Spin & Pitch Toolbar")}
          className={`absolute top-14 bottom-3 left-2.5 right-2.5 pointer-events-none flex flex-col justify-end items-start ${
            inspectMenuOpen ? "z-40" : "z-20"
          }`}
        >
          {/* Anchored 3D Inspection Popover (Always mounted with hidden class when closed so test selectors remain accessible) */}
          <div
            className={
              inspectMenuOpen
                ? "pointer-events-auto mb-2 w-[340px] max-w-[min(85vw,100%)] min-h-0 max-h-[min(320px,calc(100%-3.5rem))] overflow-y-auto rounded-xl bg-[var(--bg-panel)] backdrop-blur-md border border-[var(--border-subtle)] shadow-xl p-3 space-y-2.5 text-[11px]"
                : "hidden"
            }
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1.5">
              <span className="font-bold text-[11.5px] text-[var(--text-primary)]">3D Blade &amp; Section Inspection</span>
              <button
                type="button"
                aria-label="Close 3D blade inspection menu"
                onClick={() => setInspectMenuOpen(false)}
                className="p-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                aria-label="Toggle X-Ray translucency"
                aria-pressed={isXrayActive}
                onClick={() =>
                  setLayerOpacity((prev) => ({
                    ...prev,
                    hull: isXrayActive ? 1.0 : 0.38,
                    nozzle: isXrayActive ? 1.0 : 0.35,
                  }))
                }
                className={`flex items-center gap-1 px-2 py-1 rounded font-semibold border transition-colors ${
                  isXrayActive
                    ? "bg-cyan-600 text-white border-cyan-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Eye className="w-3 h-3" />
                <span>X-Ray</span>
              </button>

              <button
                type="button"
                data-testid="rotor-wireframe-toggle"
                aria-label="Toggle rotor surface wireframe"
                aria-pressed={rotorWireframe}
                onClick={() => setRotorWireframe((w) => !w)}
                title="Overlay analytical (u, v) surface mesh wireframe"
                className={`px-2 py-1 rounded font-semibold border transition-colors ${
                  rotorWireframe
                    ? "bg-sky-600 text-white border-sky-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                Wireframe
              </button>

              <button
                type="button"
                data-testid="rotor-clip-toggle"
                aria-label="Toggle 3D blade section clip"
                aria-pressed={rotorClipEnabled}
                onClick={() => setRotorClipEnabled((c) => !c)}
                title="Slice 3D blade along cylindrical or axial plane"
                className={`flex items-center gap-1 px-2 py-1 rounded font-semibold border transition-colors ${
                  rotorClipEnabled
                    ? "bg-amber-500 text-slate-950 border-amber-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Scissors className="w-3 h-3" />
                <span>Clip 3D</span>
              </button>

              <button
                type="button"
                aria-label="Reset layer opacities"
                onClick={() => setLayerOpacity({ ...DEFAULT_LAYER_OPACITY })}
                className="flex items-center gap-1 px-2 py-1 rounded font-semibold border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset α</span>
              </button>

              <label className="flex items-center gap-1.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] cursor-pointer font-medium">
                <input
                  type="checkbox"
                  checked={unloadedCam}
                  onChange={(e) => onToggleUnloadedCam(e.target.checked)}
                  className="accent-amber-500"
                />
                <span>Unloaded CNC</span>
              </label>
            </div>

            <div className={rotorClipEnabled ? "flex items-center gap-2 p-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-subtle)]" : "hidden"}>
              <select
                data-testid="rotor-clip-axis"
                value={rotorClipAxis}
                onChange={(e) => setRotorClipAxis(e.target.value as "x" | "r")}
                className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[10.5px] font-mono"
              >
                <option value="r">Cyl R</option>
                <option value="x">Axial X</option>
              </select>
              <input
                data-testid="rotor-clip-slider"
                type="range"
                min={0.1}
                max={0.98}
                step={0.02}
                value={rotorClipFrac}
                onChange={(e) => setRotorClipFrac(parseFloat(e.target.value))}
                className="flex-1 accent-amber-500 cursor-pointer"
              />
              <span className="font-mono text-[10px] w-9 text-right">{Math.round(rotorClipFrac * 100)}%</span>
            </div>

            {scalarMode === "glsl_zebra" && (
              <div className="flex items-center gap-2">
                <span className="text-[var(--text-muted)] font-semibold">Stripe Count:</span>
                <input
                  type="range"
                  min={6}
                  max={42}
                  step={1}
                  value={zebraFreq}
                  onChange={(e) => setZebraFreq(parseFloat(e.target.value))}
                  className="flex-1 accent-amber-500 cursor-pointer"
                />
                <span className="font-mono w-6 text-right">{zebraFreq}</span>
              </div>
            )}

            {String(propulsorKind || "fpp").toLowerCase() === "cpp" && (
              <div className="flex items-center justify-between gap-1.5 pt-1 border-t border-[var(--border-subtle)]">
                <span className="text-[10.5px] text-[var(--text-muted)] font-semibold">Quick Pitch:</span>
                <div className="flex items-center gap-1 text-[10.5px] font-semibold">
                  {[
                    { lbl: "Ahead", val: 0 },
                    { lbl: "Feather", val: cppFeatherDeg },
                    { lbl: "Astern", val: cppAsternDeg },
                  ].map((pr) => (
                    <button
                      key={pr.lbl}
                      type="button"
                      onClick={() => {
                        setLocalPitch(pr.val);
                        onChangePitchDeg(pr.val);
                      }}
                      className={`px-2 py-0.5 rounded border transition-colors ${
                        Math.abs(localPitch - pr.val) < 0.6
                          ? "bg-amber-500 text-slate-950 border-amber-500 font-bold"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)] text-[var(--text-secondary)]"
                      }`}
                    >
                      {pr.lbl}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {hasNozzle && (
              <div className="pt-1 border-t border-[var(--border-subtle)] space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setShroudCutaway((v) => !v)}
                    className={`flex items-center gap-1 px-2 py-0.5 rounded font-semibold border transition-colors ${
                      shroudCutaway
                        ? "bg-amber-500/18 text-amber-800 dark:text-amber-300 border-amber-500/45"
                        : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border border-[var(--border-subtle)]"
                    }`}
                  >
                    <Scissors className="w-3 h-3" />
                    <span>{shroudCutaway ? "Shroud: 270° Cutaway" : "Shroud: 360° Full"}</span>
                  </button>
                  <div className="flex items-center gap-1.5 flex-1">
                    <span className="text-[var(--text-muted)] text-[10.5px]">Opacity:</span>
                    <input
                      type="range"
                      min={0.05}
                      max={1.0}
                      step={0.05}
                      value={layerOpacity.nozzle ?? 1.0}
                      onChange={(e) => setItemOpacity("nozzle", parseFloat(e.target.value))}
                      className="flex-1 accent-amber-500 cursor-pointer"
                    />
                  </div>
                </div>
              </div>
            )}

            {hasRudder && onChangeHelmDeg && (
              <div className="flex items-center gap-2 pt-1 border-t border-[var(--border-subtle)]">
                <span className="text-[var(--text-muted)] font-semibold">Rudder Helm:</span>
                <input
                  type="range"
                  min={-35}
                  max={35}
                  step={1}
                  value={localHelm}
                  onPointerDown={() => {
                    helmDraggingRef.current = true;
                  }}
                  onPointerUp={() => {
                    helmDraggingRef.current = false;
                    onChangeHelmDeg(localHelm);
                  }}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setLocalHelm(v);
                    onChangeHelmDeg(v);
                  }}
                  className="flex-1 accent-rose-600 cursor-pointer"
                />
                <span className="font-mono w-10 text-right tabular-nums font-semibold">
                  {localHelm >= 0 ? `+${localHelm.toFixed(0)}°` : `${localHelm.toFixed(0)}°`}
                </span>
              </div>
            )}
          </div>

          {/* Single-Row Main Rotor Pill */}
          <div className="pointer-events-auto shrink-0 max-w-full flex flex-wrap items-center gap-1.5 bg-[var(--bg-panel)]/94 backdrop-blur-md border border-[var(--border-subtle)] rounded-lg shadow-md px-2 py-1.5 text-[11px]">
            <div className="flex items-center gap-1">
              <Eye className="w-3.5 h-3.5 text-amber-500 shrink-0" />
              <select
                data-testid="rotor-shader-select"
                value={scalarMode}
                onChange={(e) => onChangeScalarMode(e.target.value)}
                className="max-w-[154px] truncate bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[11px] font-medium text-[var(--text-primary)] outline-none"
              >
                <optgroup label="Appearance &amp; Surface Check">
                  <option value="glsl_metallic_bronze">Bronze Alloy</option>
                  <option value="glsl_metallic_cfrp">Carbon Composite (CFRP)</option>
                  <option value="glsl_zebra">Zebra Smoothness Stripes</option>
                  <option value="glsl_curvature_H">Surface Curvature (Mean)</option>
                  <option value="glsl_curvature_K">Surface Curvature (Gaussian)</option>
                  <option value="glsl_cfd_zones">CFD Boundary Zones</option>
                  <option value="glsl_jax_sens">Shape-Change Impact</option>
                </optgroup>
                <optgroup label="Physics &amp; Blade Strength">
                  <option value="solid_bronze">Cast Bronze (Standard)</option>
                  <option value="surface_cp">Surface Pressure (Cp)</option>
                  <option value="thickness_mm">Blade Thickness (mm)</option>
                  <option value="von_mises_mpa">Blade Stress (MPa)</option>
                  <option value="elastic_disp_mm">Blade Deflection (mm)</option>
                  <option value="r_over_R">Radial Span (r/R)</option>
                </optgroup>
              </select>
            </div>

            {scalarMode === "glsl_cfd_zones" && (
              <div className="hidden xl:flex items-center gap-1.5 px-2 border-l border-[var(--border-subtle)] text-[10px] font-mono">
                {[
                  { lbl: "Suct", col: "#38bdf8" },
                  { lbl: "Pres", col: "#f59e0b" },
                  { lbl: "LE", col: "#ef4444" },
                  { lbl: "Tip", col: "#10b981" },
                  { lbl: "Fillet", col: "#ec4899" },
                ].map((z) => (
                  <span key={z.lbl} className="inline-flex items-center gap-0.5">
                    <span className="w-2 h-2 rounded-full inline-block" style={{ backgroundColor: z.col }} />
                    <span>{z.lbl}</span>
                  </span>
                ))}
              </div>
            )}

            {activeScalarInfo &&
              scalarMode !== "solid_bronze" &&
              scalarMode !== "glsl_metallic_bronze" &&
              scalarMode !== "glsl_metallic_cfrp" &&
              scalarMode !== "glsl_zebra" && (
                <div className="hidden xl:flex items-center gap-1.5 px-2 border-l border-[var(--border-subtle)] font-mono text-[10px]">
                  <span>{(activeScalarInfo.display_min ?? activeScalarInfo.min).toFixed(2)}</span>
                  <div
                    className="w-16 h-2 rounded-full"
                    style={{
                      background:
                        scalarMode === "glsl_jax_sens"
                          ? "linear-gradient(90deg, #1a5ce6 0%, #f5f7fc 50%, #e02438 100%)"
                          : "linear-gradient(90deg, #14388c 0%, #05addf 28%, #1fc76b 55%, #f09e14 78%, #db2626 100%)",
                    }}
                  />
                  <span>{(activeScalarInfo.display_max ?? activeScalarInfo.max).toFixed(2)}</span>
                </div>
              )}

            <button
              type="button"
              onClick={() => setSpinActive((s) => !s)}
              className={`flex items-center gap-1 px-2.5 py-0.5 rounded font-semibold transition-colors whitespace-nowrap ${
                spinActive
                  ? "bg-emerald-600 text-white"
                  : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border border-[var(--border-subtle)]"
              }`}
            >
              {spinActive ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              <span>{spinActive ? "Spinning" : "Spin Rotor"}</span>
            </button>

            {/* CPP Rigid Spindle Joint / Blade Pitch Preview (Active ONLY for CPP; FPP renders non-interactive badge) */}
            {String(propulsorKind || "fpp").toLowerCase() === "cpp" ? (
              <div
                className="flex items-center gap-1.5 border-l border-[var(--border-subtle)] pl-2 whitespace-nowrap"
                title="Preview Controllable-Pitch Propeller (CPP) blade pitch rotation Δφ"
              >
                <span className="text-[var(--text-muted)] font-semibold text-[11px]">CPP Δφ:</span>
                <input
                  type="range"
                  aria-label="Blade pitch offset slider"
                  min={Math.min(-30, Math.floor(cppAsternDeg - 2))}
                  max={35}
                  step={0.5}
                  value={localPitch}
                  onPointerDown={() => {
                    pitchDraggingRef.current = true;
                  }}
                  onPointerUp={() => {
                    pitchDraggingRef.current = false;
                    onChangePitchDeg(localPitch);
                  }}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setLocalPitch(v);
                    setLocalPitchText(v.toFixed(1));
                    onChangePitchDeg(v);
                  }}
                  className="w-14 xl:w-20 accent-amber-500 cursor-pointer"
                />
                <input
                  type="number"
                  step="any"
                  aria-label="Blade pitch offset degrees"
                  data-testid="cpp-pitch-numeric-input"
                  value={localPitchText}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setLocalPitchText(raw);
                    const v = parseFloat(raw);
                    if (Number.isFinite(v)) {
                      const lo = Math.min(-30, Math.floor(cppAsternDeg - 2));
                      const hi = 35;
                      const clamped = Math.max(lo, Math.min(hi, v));
                      setLocalPitch(clamped);
                      onChangePitchDeg(clamped);
                    }
                  }}
                  onBlur={() => setLocalPitchText(localPitch.toFixed(1))}
                  className="w-14 px-1 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] font-mono text-[11px] text-right tabular-nums text-[var(--text-primary)] outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
                />
                <span className="font-mono text-[11px] text-[var(--text-muted)]">°</span>
                <button
                  type="button"
                  aria-label="Reset pitch to 0 degrees"
                  data-testid="cpp-pitch-reset-btn"
                  onClick={() => {
                    setLocalPitch(0);
                    setLocalPitchText("0.0");
                    onChangePitchDeg(0);
                  }}
                  title="Reset pitch to 0°"
                  className={`flex items-center gap-0.5 px-1.5 py-0.5 rounded border text-[10px] font-semibold transition-colors focus-visible:ring-2 focus-visible:ring-sky-400 focus-visible:outline-none ${
                    Math.abs(localPitch) > 0.01
                      ? "border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300 hover:bg-amber-500/25"
                      : "border-[var(--border-subtle)] bg-[var(--bg-card)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  <span>0°</span>
                </button>
              </div>
            ) : (
              <div
                data-testid="cpp-pitch-disabled-badge"
                title="Controllable pitch preview applies only when Pitch Mechanism is set to CPP in Propulsor Setup."
                className="flex items-center gap-1 border-l border-[var(--border-subtle)] pl-2 whitespace-nowrap text-[10.5px] font-semibold text-[var(--text-muted)] select-none"
              >
                <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                  FPP · Fixed Pitch (CPP bar active only for CPP)
                </span>
              </div>
            )}

            <button
              type="button"
              data-testid="rotor-inspect-menu-btn"
              onClick={() => setInspectMenuOpen((v) => !v)}
              title="Open 3D Blade Inspection Tools (Wireframe, Clip 3D Section, Unloaded CNC, Helm)"
              className={`flex items-center gap-1 px-2 py-0.5 rounded font-semibold border transition-colors whitespace-nowrap ${
                inspectMenuOpen || rotorWireframe || rotorClipEnabled || unloadedCam || Math.abs(localHelm) > 0.1
                  ? "bg-adriti-navy text-white dark:bg-sky-600 border-sky-500"
                  : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
              }`}
            >
              <SlidersHorizontal className="w-3 h-3" />
              <span>Inspect</span>
              {(rotorWireframe || rotorClipEnabled || unloadedCam) && (
                <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
              )}
              <ChevronDown className="w-3 h-3 opacity-75" />
            </button>
          </div>
        </div>
      )}

      {/* 6-DOF 3D Sea-Trial Replay Floating Telemetry & Playback Deck */}
      {isReplayActive && seaTrialReplay && (
        <div
          data-help-id="vp_sea_trial_replay"
          data-help-label="Central 3D · 6-DOF Sea-Trial Replay Arena"
          onPointerDown={(e) => syncHelpEvent(e, "vp_sea_trial_replay", "Central 3D · 6-DOF Sea-Trial Replay Arena")}
          style={{ backgroundColor: "rgba(9, 20, 38, 0.94)" }}
          className="absolute bottom-2.5 left-2.5 right-20 sm:right-24 z-30 pointer-events-auto text-slate-100 border border-sky-500/50 rounded-xl shadow-2xl backdrop-blur-md px-2.5 py-1.5 sm:px-3 sm:py-2 flex flex-col gap-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              <span className="px-1.5 py-0.5 rounded bg-sky-500/20 border border-sky-400/40 text-sky-300 text-[9.5px] font-extrabold uppercase tracking-wider shrink-0">
                6-DOF Replay
              </span>
              <span className="text-[11.5px] font-bold text-white truncate max-w-[240px]">
                {sanitizeReplayText(seaTrialReplay.title)}
              </span>
              <HelpIconButton topicId="vp_sea_trial_replay" label="Central 3D · 6-DOF Sea-Trial Replay" />
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {/* Camera Mode Toggle */}
              <div className="flex items-center bg-slate-900 rounded-md p-0.5 border border-slate-700/80 text-[11px] font-semibold">
                <button
                  type="button"
                  onClick={() => setReplayCam("chase")}
                  className={`px-2 py-0.5 rounded transition-colors ${
                    replayCam === "chase" ? "bg-sky-600 text-white" : "text-slate-200 hover:text-white"
                  }`}
                >
                  {seaTrialReplay.kind === "seakeeping" ? "Wave Tank" : "Chase Cam"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setReplayCam("birdseye");
                    setReplayFitSeq((s) => s + 1);
                  }}
                  className={`px-2 py-0.5 rounded transition-colors ${
                    replayCam === "birdseye" ? "bg-sky-600 text-white" : "text-slate-200 hover:text-white"
                  }`}
                >
                  Bird&apos;s-Eye
                </button>
                <button
                  type="button"
                  onClick={() => setReplayCam("stern")}
                  title="Close-up tracking camera on stern rudders & propeller blades"
                  className={`px-2 py-0.5 rounded transition-colors ${
                    replayCam === "stern" ? "bg-amber-500 text-slate-950 font-bold" : "text-slate-200 hover:text-white"
                  }`}
                >
                  Stern Prop/Rudder
                </button>
              </div>
              {seaTrialReplay.kind !== "seakeeping" && (
                <button
                  type="button"
                  onClick={() => {
                    setReplayCam("birdseye");
                    setReplayFitSeq((s) => s + 1);
                  }}
                  title="Frame complete route & IMO markers in view"
                  className="px-2 py-0.5 rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-600 text-sky-200 text-[11px] font-semibold flex items-center gap-1"
                >
                  <Maximize2 className="w-3 h-3" /> Fit Route
                </button>
              )}

              {/* Speed Multiplier */}
              <div className="flex items-center bg-slate-900 rounded-md p-0.5 border border-slate-700/80 text-[10px] font-mono">
                {[0.5, 1, 4, 10].map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => setReplaySpeed(sp)}
                    className={`px-1.5 py-0.5 rounded transition-colors ${
                      replaySpeed === sp ? "bg-emerald-600 text-white font-bold" : "text-slate-300 hover:text-white"
                    }`}
                  >
                    {sp}×
                  </button>
                ))}
              </div>

              {onExitSeaTrialReplay && (
                <button
                  type="button"
                  aria-label="Exit 3D Replay"
                  onClick={() => {
                    onExitSeaTrialReplay();
                    window.dispatchEvent(new CustomEvent("studio-replay-exit"));
                  }}
                  className="flex items-center gap-1 px-2 py-1 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-[10.5px] font-bold shadow-xs focus-visible:ring-2 focus-visible:ring-rose-300 focus-visible:outline-none"
                >
                  <X className="w-3.5 h-3.5" /> Exit 3D Replay
                </button>
              )}
            </div>
          </div>

          {/* Scrubber + Live 6-DOF Digital Marine Telemetry */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-label={replayPlaying ? "Pause 3D replay" : "Play 3D replay"}
              onClick={() => setReplayPlaying((v) => !v)}
              className="flex items-center gap-1 px-2 py-1 rounded-md bg-sky-600 hover:bg-sky-500 text-white text-[10.5px] font-bold shrink-0"
            >
              {replayPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              <span>{replayPlaying ? "Pause" : "Play"}</span>
            </button>
            <button
              type="button"
              aria-label="Restart replay from 0 seconds"
              onClick={() => {
                setReplayScrub((s) => ({ t: 0, seq: s.seq + 1 }));
                setReplayPlaying(true);
              }}
              title="Restart maneuver from t = 0 s"
              className="flex items-center gap-1 px-1.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 text-[10.5px] font-semibold border border-slate-700 shrink-0"
            >
              <RotateCcw className="w-3 h-3" /> 0s
            </button>

            <input
              type="range"
              aria-label="Replay timeline scrubber"
              min={0}
              max={replayMaxT}
              step={Math.max(replayMaxT / 400, 0.02)}
              value={Math.min(replayHud.t_s, replayMaxT)}
              onChange={(e) => {
                const tv = parseFloat(e.target.value);
                setReplayHud((h) => ({ ...h, t_s: tv }));
                setReplayScrub((s) => ({ t: tv, seq: s.seq + 1 }));
              }}
              className="flex-1 min-w-[100px] accent-sky-400 cursor-pointer"
            />

            <div className="flex flex-wrap items-center gap-2.5 font-mono tabular-nums text-[11.5px] text-slate-100">
              <span className="text-slate-200">
                t=<strong className="text-white">{replayHud.t_s.toFixed(1)}s</strong>/{replayMaxT.toFixed(0)}s
              </span>
              <span className="text-slate-200">
                U=<strong className="text-emerald-300">{replayHud.u_kn.toFixed(2)} kn</strong>
              </span>
              {seaTrialReplay.kind === "seakeeping" ? (
                <>
                  <span className="text-slate-200">
                    Heave z=
                    <strong className="text-cyan-300">
                      {replayHud.z_heave_m >= 0 ? `+${replayHud.z_heave_m.toFixed(2)}m` : `${replayHud.z_heave_m.toFixed(2)}m`}
                    </strong>
                  </span>
                  <span className="text-slate-200">
                    Pitch θ=
                    <strong className="text-amber-300">
                      {replayHud.theta_deg >= 0 ? `+${replayHud.theta_deg.toFixed(2)}°` : `${replayHud.theta_deg.toFixed(2)}°`}
                    </strong>
                  </span>
                  <span className="text-slate-200">
                    Roll φ=
                    <strong className="text-emerald-300">
                      {replayHud.phi_deg >= 0 ? `+${replayHud.phi_deg.toFixed(2)}°` : `${replayHud.phi_deg.toFixed(2)}°`}
                    </strong>
                  </span>
                  {replayHud.bow_acc_g !== null && (
                    <span className="text-slate-200">
                      Bow a_z=
                      <strong className="text-rose-300">
                        {replayHud.bow_acc_g >= 0 ? `+${replayHud.bow_acc_g.toFixed(3)}g` : `${replayHud.bow_acc_g.toFixed(3)}g`}
                      </strong>
                    </span>
                  )}
                </>
              ) : (
                <>
                  <span className="text-slate-200 flex items-center gap-1">
                    Shaft=
                    <strong className={replayHud.rpm < -0.5 || replayHud.pitch_norm < -0.05 ? "text-amber-300" : "text-sky-300"}>
                      {replayHud.rpm.toFixed(0)} RPM
                    </strong>
                    <span
                      className={`px-1 py-0 rounded text-[9.5px] font-bold ${
                        replayHud.rpm < -0.5 || replayHud.pitch_norm < -0.05
                          ? "bg-amber-500/25 text-amber-200 border border-amber-400/45"
                          : "bg-emerald-500/25 text-emerald-200 border border-emerald-400/40"
                      }`}
                    >
                      {replayHud.rpm < -0.5 || replayHud.pitch_norm < -0.05 ? "ASTERN" : "AHEAD"}
                    </span>
                  </span>
                  {isReplayCpp && replayHud.cpp_pitch_deg !== null && (
                    <span className="text-slate-200">
                      CPP Δφ=
                      <strong className={replayHud.cpp_pitch_deg < -0.5 ? "text-amber-300" : "text-emerald-300"}>
                        {replayHud.cpp_pitch_deg >= 0 ? `+${replayHud.cpp_pitch_deg.toFixed(1)}°` : `${replayHud.cpp_pitch_deg.toFixed(1)}°`}
                      </strong>
                      {replayHud.phi07_cur_deg != null && (
                        <span className="text-slate-200">
                          {" "}(φ0.7R={replayHud.phi07_cur_deg >= 0 ? "+" : ""}
                          {replayHud.phi07_cur_deg.toFixed(1)}°)
                        </span>
                      )}
                    </span>
                  )}
                  <span className="text-slate-200">
                    δ=<strong className="text-rose-300">{replayHud.delta_deg >= 0 ? `+${replayHud.delta_deg.toFixed(1)}°` : `${replayHud.delta_deg.toFixed(1)}°`}</strong>
                  </span>
                  <span className="text-slate-200">
                    ψ=<strong className="text-white">{replayHud.psi_deg.toFixed(1)}°</strong>
                  </span>
                  <span className="text-slate-200">
                    φ=<strong className="text-sky-200">{replayHud.phi_deg >= 0 ? `+${replayHud.phi_deg.toFixed(1)}°` : `${replayHud.phi_deg.toFixed(1)}°`}</strong>
                  </span>
                  <span className="text-slate-200 hidden xl:inline">
                    ({replayHud.x_L.toFixed(1)}L, {replayHud.y_L.toFixed(1)}L)
                  </span>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
