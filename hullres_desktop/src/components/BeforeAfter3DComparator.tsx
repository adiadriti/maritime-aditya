import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import {
  Award,
  Columns2,
  Eye,
  Focus,
  Layers,
  Loader2,
  Pause,
  Play,
  Sparkles,
  X,
} from "lucide-react";
import { DecodedHRBS } from "../api/hrbs";
import { PropulsorShaftInstance, PropulsorShaftLayout, StudioState } from "../types";
import { resolvePropulsorRegimeDisplay } from "./studios/CommercialCards";
import { HelpIconButton, renderKpiLabel, syncHelpEvent } from "./ui/Primitives";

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

function buildGeom(
  positions?: Float32Array,
  normals?: Float32Array,
  indices?: Uint32Array,
  colors?: Float32Array
): THREE.BufferGeometry | null {
  if (!positions || positions.length < 9 || !indices || indices.length < 3) return null;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  if (normals && normals.length === positions.length) {
    g.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  } else {
    g.computeVertexNormals();
  }
  g.setIndex(new THREE.BufferAttribute(indices, 1));
  if (colors && colors.length === positions.length) {
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  g.computeBoundingSphere();
  return g;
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

function mirrorGeomAcrossY(src: THREE.BufferGeometry | null | undefined, ySym: number = 0): THREE.BufferGeometry | null {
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
  if (colAttr) out.setAttribute("color", colAttr);
  out.computeBoundingSphere();
  return out;
}

interface SyncCamState {
  pos: [number, number, number];
  target: [number, number, number];
  activePane: string | null;
  rev: number;
}

const SyncedCameraController: React.FC<{
  paneId: string;
  syncRef: React.MutableRefObject<SyncCamState>;
  presetTick: { kind: string; seq: number };
  rotorOrigin: [number, number, number];
  rotorDiam: number;
  isTwin: boolean;
  ySymModel?: number;
}> = ({ paneId, syncRef, presetTick, rotorOrigin, rotorDiam, isTwin, ySymModel = 0 }) => {
  const { camera, size } = useThree();
  const controlsRef = useRef<any>(null);
  const lastRevRef = useRef<number>(-1);
  const lastFitSigRef = useRef<string>("");

  useEffect(() => {
    camera.up.set(0, 0, 1);
  }, [camera]);

  const aspectBucket = Math.round((size.width / Math.max(size.height, 1)) * 20) / 20;

  useEffect(() => {
    const fitSig = `${presetTick.seq}:${presetTick.kind}:${rotorOrigin[0].toFixed(3)},${rotorOrigin[1].toFixed(3)},${rotorOrigin[2].toFixed(3)}:${rotorDiam.toFixed(3)}:${isTwin}:${aspectBucket}`;
    if (fitSig === lastFitSigRef.current) return;
    lastFitSigRef.current = fitSig;

    const persp = camera as THREE.PerspectiveCamera;
    const aspect = Math.max(size.width / Math.max(size.height, 1), 0.42);
    const tanHalfV = Math.tan(((persp.fov || 38) * Math.PI) / 360);
    const tanHalfH = tanHalfV * aspect;
    // Account for top header badge + bottom 2-row KPI cards inside narrow split panes (e.g. 1024x640)
    const effTanMin = Math.min(tanHalfH * 0.72, tanHalfV * 0.54);

    const rD = Math.max(rotorDiam, 0.08);
    const tY = isTwin ? ySymModel : rotorOrigin[1];
    const halfSpan = Math.max(
      isTwin ? Math.abs(rotorOrigin[1] - ySymModel) + rD * 1.45 : rD * 1.75,
      0.14
    );
    const dist = Math.max((halfSpan / Math.max(effTanMin, 0.12)) * 1.10, rD * 3.0);
    const targetZ = rotorOrigin[2] - rD * 0.08;

    let dir: [number, number, number] = [0.64, isTwin ? 0.56 : 0.70, 0.28];
    if (presetTick.kind === "suction") {
      dir = [-0.62, 0.74, 0.18];
    } else if (presetTick.kind === "aft") {
      dir = [0.99, 0.04, 0.06];
    } else if (presetTick.kind === "side") {
      dir = [0.0, 0.99, 0.06];
    }
    const dNorm = Math.hypot(dir[0], dir[1], dir[2]) || 1;
    const nextPos: [number, number, number] = [
      rotorOrigin[0] + (dir[0] / dNorm) * dist,
      tY + (dir[1] / dNorm) * dist,
      targetZ + (dir[2] / dNorm) * dist,
    ];

    camera.near = Math.max(rD * 0.008, 0.0004);
    camera.far = Math.max(dist * 60.0, 600.0);
    camera.position.set(nextPos[0], nextPos[1], nextPos[2]);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.set(rotorOrigin[0], tY, targetZ);
      controlsRef.current.update();
    }
    syncRef.current.pos = nextPos;
    syncRef.current.target = [rotorOrigin[0], tY, targetZ];
    syncRef.current.rev += 1;
    lastRevRef.current = syncRef.current.rev;
  }, [presetTick.seq, presetTick.kind, rotorOrigin[0], rotorOrigin[1], rotorOrigin[2], rotorDiam, isTwin, ySymModel, aspectBucket, size.width, size.height, camera, syncRef]);

  useFrame(() => {
    const s = syncRef.current;
    if (s.activePane && s.activePane !== paneId && s.rev !== lastRevRef.current) {
      lastRevRef.current = s.rev;
      camera.position.set(s.pos[0], s.pos[1], s.pos[2]);
      if (controlsRef.current) {
        controlsRef.current.target.set(s.target[0], s.target[1], s.target[2]);
        controlsRef.current.update();
      }
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.09}
      onStart={() => {
        syncRef.current.activePane = paneId;
      }}
      onEnd={() => {
        if (syncRef.current.activePane === paneId) {
          syncRef.current.activePane = null;
        }
      }}
      onChange={() => {
        if (syncRef.current.activePane === paneId && controlsRef.current) {
          const p = camera.position;
          const t = controlsRef.current.target;
          syncRef.current.pos = [p.x, p.y, p.z];
          syncRef.current.target = [t.x, t.y, t.z];
          syncRef.current.rev += 1;
          lastRevRef.current = syncRef.current.rev;
        }
      }}
    />
  );
};

const ComparatorInflowArrow: React.FC<{
  visible: boolean;
  rotorOrigin: [number, number, number];
  rotorDiam: number;
  isTwin: boolean;
}> = ({ visible, rotorOrigin, rotorDiam, isTwin }) => {
  const badgeTex = useMemo(() => {
    if (typeof document === "undefined") return null;
    const cvs = document.createElement("canvas");
    cvs.width = 420;
    cvs.height = 84;
    const ctx = cvs.getContext("2d");
    if (!ctx) return null;
    ctx.fillStyle = "rgba(11, 25, 46, 0.90)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.roundRect(6, 6, 408, 72, 16);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.font = "800 27px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("INFLOW  V_A", 210, 42);
    const tex = new THREE.CanvasTexture(cvs);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  }, []);

  useEffect(() => {
    return () => {
      badgeTex?.dispose();
    };
  }, [badgeTex]);

  if (!visible) return null;
  const rD = Math.max(rotorDiam, 0.08);
  const L = 0.74 * rD;
  const coneLen = 0.28 * L;
  const shaftLen = 0.72 * L;
  const rShaft = 0.032 * L;
  const rCone = 0.092 * L;
  const bw = 0.88 * L;
  const bh = bw * 0.2;

  return (
    <group position={[rotorOrigin[0] - 0.22 * rD, rotorOrigin[1] + (isTwin ? 0 : 0.88 * rD), rotorOrigin[2] + 0.16 * rD]}>
      <mesh position={[-coneLen - 0.5 * shaftLen, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <cylinderGeometry args={[rShaft, rShaft, shaftLen, 18]} />
        <meshStandardMaterial color="#0284c7" emissive="#0ea5e9" emissiveIntensity={0.3} metalness={0.3} roughness={0.25} />
      </mesh>
      <mesh position={[-0.5 * coneLen, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[rCone, coneLen, 22]} />
        <meshStandardMaterial color="#0284c7" emissive="#0ea5e9" emissiveIntensity={0.38} metalness={0.35} roughness={0.22} />
      </mesh>
      {badgeTex && (
        <sprite position={[-0.5 * L, 0, rCone * 2.3 + 0.5 * bh]} scale={[bw, bh, 1]}>
          <spriteMaterial map={badgeTex} transparent depthWrite={false} />
        </sprite>
      )}
    </group>
  );
};

const EMPTY_HRBS_BUFFERS: Record<string, Float32Array | Uint32Array> = {};

const ComparatorSternHullActor: React.FC<{
  hullScene: DecodedHRBS | null;
  opacity: number;
  zWl: number;
  darkMode: boolean;
}> = ({ hullScene, opacity, zWl, darkMode }) => {
  const bufs = hullScene?.buffers || EMPTY_HRBS_BUFFERS;
  const fullGeom = useMemo(
    () =>
      buildGeom(
        bufs["full_positions"] as Float32Array,
        bufs["full_normals"] as Float32Array,
        bufs["full_indices"] as Uint32Array
      ),
    [bufs]
  );

  const wetPlanes = useMemo(() => [new THREE.Plane(new THREE.Vector3(0, 0, -1), zWl)], [zWl]);
  const dryPlanes = useMemo(() => [new THREE.Plane(new THREE.Vector3(0, 0, 1), -zWl)], [zWl]);
  useDisposeGeometries([fullGeom]);

  if (!fullGeom || opacity <= 0.02) return null;
  const isTrans = opacity < 0.96;

  return (
    <group>
      <mesh geometry={fullGeom}>
        <meshStandardMaterial
          color="#b83b2b"
          metalness={0.18}
          roughness={0.45}
          transparent={isTrans}
          opacity={opacity}
          depthWrite={!isTrans}
          clippingPlanes={wetPlanes}
          side={THREE.DoubleSide}
        />
      </mesh>
      <mesh geometry={fullGeom}>
        <meshStandardMaterial
          color={darkMode ? "#cbd5e1" : "#1e3a5f"}
          metalness={0.2}
          roughness={0.42}
          transparent={isTrans}
          opacity={opacity}
          depthWrite={!isTrans}
          clippingPlanes={dryPlanes}
          side={THREE.DoubleSide}
        />
      </mesh>
    </group>
  );
};

const ComparatorRotorActor: React.FC<{
  rotorScene: DecodedHRBS | null;
  shaftLayout?: PropulsorShaftLayout | null;
  ySymModel?: number;
  scalarMode: string;
  sharedScalarRange: [number, number] | null;
  spinActive: boolean;
  showCavity: boolean;
  showVortices: boolean;
  showAppendages: boolean;
  ghostStyle?: "none" | "baseline_ghost";
}> = ({
  rotorScene,
  shaftLayout = null,
  ySymModel = 0,
  scalarMode,
  sharedScalarRange,
  spinActive,
  showCavity,
  showVortices,
  showAppendages,
  ghostStyle = "none",
}) => {
  const spinGroupRefs = useRef<Array<THREE.Group | null>>([]);
  const spinHandMirrorFlags = useRef<boolean[]>([]);
  const meta = rotorScene?.meta;
  const bufs = rotorScene?.buffers || EMPTY_HRBS_BUFFERS;

  const bladeGeom = useMemo(() => {
    const pos = bufs["blades_positions"] as Float32Array | undefined;
    const nrm = bufs["blades_normals"] as Float32Array | undefined;
    const idx = bufs["blades_indices"] as Uint32Array | undefined;
    if (!pos || !idx) return null;

    let colors: Float32Array | undefined;
    if (scalarMode !== "solid_bronze" && ghostStyle === "none") {
      const scArr = bufs[`blades_${scalarMode}`] as Float32Array | undefined;
      const scInfo = meta?.parts?.blades?.scalars?.[scalarMode];
      if (scArr && (sharedScalarRange || scInfo) && scArr.length * 3 === pos.length) {
        colors = new Float32Array(pos.length);
        const lo = sharedScalarRange ? sharedScalarRange[0] : (scInfo.display_min ?? scInfo.min);
        const hi = sharedScalarRange ? sharedScalarRange[1] : (scInfo.display_max ?? scInfo.max);
        const span = Math.max(hi - lo, 1e-6);
        for (let i = 0; i < scArr.length; i++) {
          const [r, g, b] = scalarToRgb((scArr[i] - lo) / span);
          colors[i * 3] = r;
          colors[i * 3 + 1] = g;
          colors[i * 3 + 2] = b;
        }
      }
    }
    return buildGeom(pos, nrm, idx, colors);
  }, [bufs, meta, scalarMode, sharedScalarRange, ghostStyle]);

  const hubGeom = useMemo(
    () =>
      buildGeom(
        bufs["hub_positions"] as Float32Array,
        bufs["hub_normals"] as Float32Array,
        bufs["hub_indices"] as Uint32Array
      ),
    [bufs]
  );

  const pbcfGeom = useMemo(
    () =>
      buildGeom(
        bufs["pbcf_positions"] as Float32Array,
        bufs["pbcf_normals"] as Float32Array,
        bufs["pbcf_indices"] as Uint32Array
      ),
    [bufs]
  );

  const cavityGeom = useMemo(
    () =>
      buildGeom(
        bufs["cavity_positions"] as Float32Array,
        bufs["cavity_normals"] as Float32Array,
        bufs["cavity_indices"] as Uint32Array
      ),
    [bufs]
  );

  const tipVortexGeom = useMemo(
    () =>
      buildGeom(
        (bufs["tip_vortices_positions"] || bufs["tip_vortex_positions"]) as Float32Array,
        (bufs["tip_vortices_normals"] || bufs["tip_vortex_normals"]) as Float32Array,
        (bufs["tip_vortices_indices"] || bufs["tip_vortex_indices"]) as Uint32Array
      ),
    [bufs]
  );

  const hubVortexGeom = useMemo(
    () =>
      buildGeom(
        bufs["hub_vortex_positions"] as Float32Array,
        bufs["hub_vortex_normals"] as Float32Array,
        bufs["hub_vortex_indices"] as Uint32Array
      ),
    [bufs]
  );

  const nozzleGeom = useMemo(
    () =>
      buildGeom(
        (bufs["nozzle_cutaway_positions"] || bufs["nozzle_positions"]) as Float32Array,
        (bufs["nozzle_cutaway_normals"] || bufs["nozzle_normals"]) as Float32Array,
        (bufs["nozzle_cutaway_indices"] || bufs["nozzle_indices"]) as Uint32Array
      ),
    [bufs]
  );

  const pssGeom = useMemo(
    () =>
      buildGeom(
        bufs["pss_positions"] as Float32Array,
        bufs["pss_normals"] as Float32Array,
        bufs["pss_indices"] as Uint32Array
      ),
    [bufs]
  );

  const rudderGeom = useMemo(
    () =>
      buildGeom(
        bufs["rudder_positions"] as Float32Array,
        bufs["rudder_normals"] as Float32Array,
        bufs["rudder_indices"] as Uint32Array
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
    if (ghostStyle === "baseline_ghost" || meta?.multi_shaft_baked || Number(meta?.baked_shaft_count || 1) > 1) {
      return [{ index: 0, id: "primary", label: "Primary", model_m: primaryOrig, mirror_y_from_primary: false }];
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
  }, [meta, shaftLayout, effYSym, ghostStyle]);

  const needsMirrored = useMemo(
    () => effShafts.some((s) => s.index > 0 && Boolean(s.mirror_y_from_primary)),
    [effShafts]
  );

  const bladeMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(bladeGeom, effYSym) : null), [needsMirrored, bladeGeom, effYSym]);
  const hubMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(hubGeom, effYSym) : null), [needsMirrored, hubGeom, effYSym]);
  const pbcfMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(pbcfGeom, effYSym) : null), [needsMirrored, pbcfGeom, effYSym]);
  const cavityMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(cavityGeom, effYSym) : null), [needsMirrored, cavityGeom, effYSym]);
  const tipVortexMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(tipVortexGeom, effYSym) : null), [needsMirrored, tipVortexGeom, effYSym]);
  const hubVortexMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(hubVortexGeom, effYSym) : null), [needsMirrored, hubVortexGeom, effYSym]);
  const nozzleMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(nozzleGeom, effYSym) : null), [needsMirrored, nozzleGeom, effYSym]);
  const pssMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(pssGeom, effYSym) : null), [needsMirrored, pssGeom, effYSym]);
  const rudderMirGeom = useMemo(() => (needsMirrored ? mirrorGeomAcrossY(rudderGeom, effYSym) : null), [needsMirrored, rudderGeom, effYSym]);

  useDisposeGeometries([
    bladeGeom,
    hubGeom,
    pbcfGeom,
    cavityGeom,
    tipVortexGeom,
    hubVortexGeom,
    nozzleGeom,
    pssGeom,
    rudderGeom,
    bladeMirGeom,
    hubMirGeom,
    pbcfMirGeom,
    cavityMirGeom,
    tipVortexMirGeom,
    hubVortexMirGeom,
    nozzleMirGeom,
    pssMirGeom,
    rudderMirGeom,
  ]);

  useFrame((_, delta) => {
    if (!spinActive || !meta?.loaded) return;
    const sign = meta.hand === "left" ? 1 : -1;
    const dTheta = sign * delta * 2.1;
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

  if (!meta?.loaded) return null;
  const spinOrigin = (meta.spin_origin as [number, number, number]) || [0, 0, 0];
  const isGhost = ghostStyle === "baseline_ghost";
  const hasColors = scalarMode !== "solid_bronze" && !isGhost && Boolean(bladeGeom?.getAttribute("color"));

  const renderSpinning = (mirrored: boolean, localPivot: [number, number, number]) => {
    const bG = mirrored ? bladeMirGeom : bladeGeom;
    const hG = mirrored ? hubMirGeom : hubGeom;
    const pbG = mirrored ? pbcfMirGeom : pbcfGeom;
    const cavG = mirrored ? cavityMirGeom : cavityGeom;
    const tvG = mirrored ? tipVortexMirGeom : tipVortexGeom;
    const hvG = mirrored ? hubVortexMirGeom : hubVortexGeom;
    return (
      <group position={[-localPivot[0], -localPivot[1], -localPivot[2]]}>
        {bG && (
          <mesh geometry={bG} renderOrder={isGhost ? 9 : 1}>
            {isGhost ? (
              <meshPhysicalMaterial
                color="#38bdf8"
                emissive="#0284c7"
                emissiveIntensity={0.22}
                transparent
                opacity={0.36}
                roughness={0.2}
                metalness={0.1}
                depthWrite={false}
                side={THREE.DoubleSide}
              />
            ) : hasColors ? (
              <meshStandardMaterial
                key={`cmp-blade-scalar-${scalarMode}`}
                color="#ffffff"
                vertexColors
                metalness={0.18}
                roughness={0.34}
                side={THREE.DoubleSide}
              />
            ) : (
              <meshStandardMaterial
                key="cmp-blade-bronze"
                color="#b8842e"
                metalness={0.82}
                roughness={0.22}
                side={THREE.DoubleSide}
              />
            )}
          </mesh>
        )}
        {isGhost && bG && (
          <mesh geometry={bG} renderOrder={10}>
            <meshBasicMaterial color="#38bdf8" wireframe transparent opacity={0.34} depthWrite={false} />
          </mesh>
        )}
        {hG && !isGhost && (
          <mesh geometry={hG}>
            <meshStandardMaterial
              color={hasColors ? "#475569" : "#9e6d20"}
              metalness={hasColors ? 0.45 : 0.80}
              roughness={0.25}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {showAppendages && pbG && !isGhost && (
          <mesh geometry={pbG}>
            <meshStandardMaterial color="#10b981" metalness={0.62} roughness={0.28} side={THREE.DoubleSide} />
          </mesh>
        )}
        {showCavity && cavG && !isGhost && (
          <mesh geometry={cavG}>
            <meshPhysicalMaterial
              color="#bae6fd"
              emissive="#38bdf8"
              emissiveIntensity={0.32}
              transparent
              opacity={0.78}
              depthWrite={false}
              roughness={0.12}
              side={THREE.DoubleSide}
            />
          </mesh>
        )}
        {showVortices && tvG && !isGhost && (
          <mesh geometry={tvG}>
            <meshStandardMaterial
              color="#38bdf8"
              emissive="#0284c7"
              emissiveIntensity={0.24}
              transparent
              opacity={0.58}
              depthWrite={false}
              roughness={0.25}
            />
          </mesh>
        )}
        {showVortices && hvG && !isGhost && (
          <mesh geometry={hvG}>
            <meshStandardMaterial color="#0ea5e9" transparent opacity={0.54} depthWrite={false} roughness={0.3} />
          </mesh>
        )}
      </group>
    );
  };

  const renderStationary = (mirrored: boolean) => {
    if (!showAppendages || isGhost) return null;
    const nozG = mirrored ? nozzleMirGeom : nozzleGeom;
    const psG = mirrored ? pssMirGeom : pssGeom;
    const rudG = mirrored ? rudderMirGeom : rudderGeom;
    return (
      <>
        {nozG && (
          <mesh geometry={nozG}>
            <meshStandardMaterial color="#273449" metalness={0.46} roughness={0.34} side={THREE.DoubleSide} />
          </mesh>
        )}
        {psG && (
          <mesh geometry={psG}>
            <meshStandardMaterial color="#1e3a8a" metalness={0.6} roughness={0.32} side={THREE.DoubleSide} />
          </mesh>
        )}
        {rudG && (
          <mesh geometry={rudG}>
            <meshStandardMaterial color="#b91c1c" metalness={0.34} roughness={0.35} side={THREE.DoubleSide} />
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
          <group key={sh.id || `cmp-shaft-${idx}`} position={residualOffset}>
            <group position={basePivot}>
              <group
                ref={(el) => {
                  spinGroupRefs.current[idx] = el;
                }}
              >
                {renderSpinning(isMirrored, basePivot)}
              </group>
            </group>
            {renderStationary(isMirrored)}
          </group>
        );
      })}
    </group>
  );
};

export const BeforeAfter3DComparator: React.FC<{
  state: StudioState;
  hullScene: DecodedHRBS | null;
  afterRotorScene: DecodedHRBS | null;
  beforeRotorScene: DecodedHRBS | null;
  shaftLayout?: PropulsorShaftLayout | null;
  loadingBaseline: boolean;
  scalarMode: string;
  onChangeScalarMode: (m: string) => void;
  zWl: number;
  darkMode: boolean;
  onClose: () => void;
  onSynthesizeUpgrade?: () => void;
}> = ({
  state,
  hullScene,
  afterRotorScene,
  beforeRotorScene,
  shaftLayout = null,
  loadingBaseline,
  scalarMode,
  onChangeScalarMode,
  zWl,
  darkMode,
  onClose,
  onSynthesizeUpgrade,
}) => {
  const [compareLayout, setCompareLayout] = useState<"split" | "ghost">("split");
  const [presetTick, setPresetTick] = useState<{ kind: string; seq: number }>({ kind: "stern", seq: 1 });
  const [spinActive, setSpinActive] = useState<boolean>(false);
  const [showCavity, setShowCavity] = useState<boolean>(true);
  const [showVortices, setShowVortices] = useState<boolean>(true);
  const [showAppendages, setShowAppendages] = useState<boolean>(true);
  const [showFlowArrow, setShowFlowArrow] = useState<boolean>(true);
  const [hullOpacity, setHullOpacity] = useState<number>(0.34);

  const rotorOrigin = (afterRotorScene?.meta?.spin_origin as [number, number, number]) ||
    (beforeRotorScene?.meta?.spin_origin as [number, number, number]) || [0, 0, 0];
  const rotorDiam = Number(afterRotorScene?.meta?.D_view_m || beforeRotorScene?.meta?.D_view_m || 0.3);
  const isTwin = Boolean(
    afterRotorScene?.meta?.twin_mirror_port || (shaftLayout && Number(shaftLayout.n_propellers || 1) >= 2)
  );
  const ySymModel = Number(
    state.scene_overlays?.y_sym_model ??
      hullScene?.meta?.y_sym_model ??
      shaftLayout?.y_sym_model ??
      0
  );

  const syncCamRef = useRef<SyncCamState>({
    pos: [rotorOrigin[0] + rotorDiam * 2.5, rotorOrigin[1] + rotorDiam * 2.8, rotorOrigin[2] + rotorDiam * 0.9],
    target: [rotorOrigin[0], isTwin ? ySymModel : rotorOrigin[1], rotorOrigin[2]],
    activePane: null,
    rev: 1,
  });

  // Compute unified min/max scalar colorbar across BOTH Before & After rotors for true apples-to-apples physics comparison
  const sharedScalarRange = useMemo<[number, number] | null>(() => {
    if (scalarMode === "solid_bronze") return null;
    const sBefore = beforeRotorScene?.meta?.parts?.blades?.scalars?.[scalarMode];
    const sAfter = afterRotorScene?.meta?.parts?.blades?.scalars?.[scalarMode];
    if (!sBefore && !sAfter) return null;
    const loB = sBefore ? Number(sBefore.display_min ?? sBefore.min) : Infinity;
    const hiB = sBefore ? Number(sBefore.display_max ?? sBefore.max) : -Infinity;
    const loA = sAfter ? Number(sAfter.display_min ?? sAfter.min) : Infinity;
    const hiA = sAfter ? Number(sAfter.display_max ?? sAfter.max) : -Infinity;
    const lo = Math.min(loB, loA);
    const hi = Math.max(hiB, hiA);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return null;
    return [lo, hi];
  }, [scalarMode, beforeRotorScene, afterRotorScene]);

  const pb = state.commercial?.propeller_benchmark;
  const reg = useMemo(
    () =>
      resolvePropulsorRegimeDisplay(
        state,
        Number(beforeRotorScene?.meta?.D_m || 0),
        Number(afterRotorScene?.meta?.D_m || 0)
      ),
    [state, beforeRotorScene?.meta?.D_m, afterRotorScene?.meta?.D_m]
  );
  const bgGrad = darkMode
    ? "radial-gradient(circle at 50% 30%, #152540 0%, #070d19 88%)"
    : "linear-gradient(180deg, #d5e0ee 0%, #b8c8dc 100%)";

  const renderLights = () => (
    <>
      <ambientLight intensity={darkMode ? 0.74 : 0.72} />
      <hemisphereLight args={[darkMode ? "#93c5fd" : "#f8fafc", darkMode ? "#1e293b" : "#475569", 0.76]} />
      <directionalLight position={[-10, 16, 20]} intensity={1.45} />
      <directionalLight position={[15, 14, 10]} intensity={1.55} color="#fff7ed" />
      <directionalLight position={[-14, -12, 16]} intensity={0.95} color="#e0f2fe" />
      <directionalLight position={[10, -12, -5]} intensity={0.58} color="#e0f2fe" />
    </>
  );

  return (
    <div
      data-help-id="s3_before_after_3d_comparator"
      data-help-label="Studio 3 · 3D Before vs. After Comparator"
      onPointerDown={(e) => syncHelpEvent(e, "s3_before_after_3d_comparator", "Studio 3 · 3D Before vs. After Comparator")}
      className="relative w-full h-full flex flex-col overflow-hidden select-none bg-[var(--bg-app)]"
    >
      {/* Top Synchronized Comparator Header Bar */}
      <div className="px-3 py-1.5 bg-[var(--bg-panel)] border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2 z-20 shrink-0 text-[11.5px]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-emerald-600 text-white font-bold text-[11px]">
            <Columns2 className="w-3.5 h-3.5" /> 3D Before vs. After Comparator
          </span>
          {Boolean(state.blade?.pending_resynth) && (
            <span
              role="status"
              title="Shaft or blade parameters changed after the last 3D synthesis — click Update & Check to regenerate current blade geometry."
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-amber-500/45 bg-amber-500/15 text-amber-700 dark:text-amber-300 font-bold text-[10.5px]"
            >
              Preview Out-of-Date · Pending Regeneration
            </span>
          )}

          {/* Split vs Ghost Superimpose Toggle */}
          <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-bold">
            <button
              type="button"
              onClick={() => setCompareLayout("split")}
              className={`px-2 py-0.5 rounded transition-colors ${
                compareLayout === "split"
                  ? "bg-adriti-navy text-white dark:bg-sky-600"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              Side-by-Side (Synced Camera)
            </button>
            <button
              type="button"
              onClick={() => setCompareLayout("ghost")}
              className={`px-2 py-0.5 rounded transition-colors flex items-center gap-1 ${
                compareLayout === "ghost"
                  ? "bg-amber-500 text-slate-950"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
              title="Superimpose Client/Stock ghost wireframe over Adriti solid 3D blade on the same shaft"
            >
              <Layers className="w-3 h-3" /> Ghost Overlay (1-Shaft)
            </button>
          </div>

          {/* Camera Presets */}
          <div className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-semibold">
            {[
              { k: "stern", lbl: "Stern 3/4" },
              { k: "suction", lbl: "Suction Back" },
              { k: "aft", lbl: "Aft Disk" },
              { k: "side", lbl: "Side Rake" },
            ].map((c) => (
              <button
                key={c.k}
                type="button"
                onClick={() => setPresetTick((p) => ({ kind: c.k, seq: p.seq + 1 }))}
                className="px-2 py-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
              >
                {c.lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Shared Field & Layer Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1">
            <Eye className="w-3.5 h-3.5 text-amber-500" />
            <select
              aria-label="Blade scalar color field"
              value={scalarMode}
              onChange={(e) => onChangeScalarMode(e.target.value)}
              className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-2 py-0.5 text-[11px] font-semibold text-[var(--text-primary)] outline-none"
            >
              <option value="solid_bronze">Cu3-NAB Solid</option>
              <option value="surface_cp">Suction Pressure Cp (Shared Scale)</option>
              <option value="von_mises_mpa">Tet10 von Mises [MPa]</option>
              <option value="elastic_disp_mm">Tip Deflection [mm]</option>
              <option value="thickness_mm">Section Thickness [mm]</option>
            </select>
          </div>

          {sharedScalarRange && scalarMode !== "solid_bronze" && (
            <div className="hidden xl:flex items-center gap-1 px-1.5 font-mono tabular-nums text-[10px]">
              <span>{sharedScalarRange[0].toFixed(2)}</span>
              <div
                className="w-16 h-2 rounded-full"
                style={{
                  background: "linear-gradient(90deg, #14388c 0%, #05addf 28%, #1fc76b 55%, #f09e14 78%, #db2626 100%)",
                }}
              />
              <span>{sharedScalarRange[1].toFixed(2)}</span>
            </div>
          )}

          <label className="flex items-center gap-1 cursor-pointer text-[11px]">
            <input
              type="checkbox"
              checked={showCavity}
              onChange={(e) => setShowCavity(e.target.checked)}
              className="accent-sky-500"
            />
            <span>Sheet Cavity</span>
          </label>

          <label className="flex items-center gap-1 cursor-pointer text-[11px]">
            <input
              type="checkbox"
              checked={showVortices}
              onChange={(e) => setShowVortices(e.target.checked)}
              className="accent-sky-500"
            />
            <span>Vortices</span>
          </label>

          <label className="flex items-center gap-1 cursor-pointer text-[11px]">
            <input
              type="checkbox"
              checked={hullOpacity > 0.05}
              onChange={(e) => setHullOpacity(e.target.checked ? 0.34 : 0.0)}
              className="accent-amber-500"
            />
            <span>Stern Hull</span>
          </label>

          <label className="flex items-center gap-1 cursor-pointer text-[11px]">
            <input
              type="checkbox"
              checked={showFlowArrow}
              onChange={(e) => setShowFlowArrow(e.target.checked)}
              className="accent-sky-500"
            />
            <span>Flow ➔</span>
          </label>

          <button
            type="button"
            onClick={() => setSpinActive((s) => !s)}
            className={`px-2 py-0.5 rounded font-semibold flex items-center gap-1 border text-[10.5px] ${
              spinActive
                ? "bg-emerald-600 text-white border-emerald-500"
                : "bg-[var(--bg-card)] border-[var(--border-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            }`}
          >
            {spinActive ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{spinActive ? "Spinning" : "Spin"}</span>
          </button>

          <HelpIconButton topicId="s3_before_after_3d_comparator" label="3D Before vs. After Comparator" />

          <button
            type="button"
            onClick={onClose}
            className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-white font-semibold flex items-center gap-1 text-[11px]"
            title="Exit Before vs. After 3D Comparator and return to standard 3D Viewport"
          >
            <X className="w-3.5 h-3.5" /> Single 3D
          </button>
        </div>
      </div>

      {/* Main 3D Split-Screen or Ghost Superimpose Stage */}
      {compareLayout === "split" ? (
        <div className="flex-1 grid grid-cols-2 grid-rows-[minmax(0,1fr)] min-h-0 overflow-hidden relative">
          {/* LEFT PANE: BEFORE (Client Baseline or Stock Wageningen B-Series) */}
          <div className="relative h-full min-h-0 min-w-0 overflow-hidden border-r border-[var(--border-subtle)]" style={{ background: bgGrad }}>
            <Canvas
              resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}
              camera={{ fov: 38, position: [2, 2, 1], up: [0, 0, 1] }}
              gl={{ antialias: true, localClippingEnabled: true, preserveDrawingBuffer: true }}
            >
              <SyncedCameraController
                paneId="before"
                syncRef={syncCamRef}
                presetTick={presetTick}
                rotorOrigin={rotorOrigin}
                rotorDiam={rotorDiam}
                isTwin={isTwin}
                ySymModel={ySymModel}
              />
              {renderLights()}
              <ComparatorInflowArrow visible={showFlowArrow} rotorOrigin={rotorOrigin} rotorDiam={rotorDiam} isTwin={isTwin} />
              <ComparatorSternHullActor hullScene={hullScene} opacity={hullOpacity} zWl={zWl} darkMode={darkMode} />
              <ComparatorRotorActor
                rotorScene={beforeRotorScene}
                shaftLayout={shaftLayout}
                ySymModel={ySymModel}
                scalarMode={scalarMode}
                sharedScalarRange={sharedScalarRange}
                spinActive={spinActive}
                showCavity={showCavity}
                showVortices={showVortices}
                showAppendages={showAppendages}
              />
            </Canvas>

            {/* Left Pane Header Badge */}
            <div className="absolute top-2.5 left-2.5 right-2.5 pointer-events-none flex items-start justify-between gap-2">
              <div
                style={{ backgroundColor: "rgba(15, 23, 42, 0.92)" }}
                className="ms-comparator-dark bg-slate-900/90 text-white backdrop-blur-md rounded-lg px-3 py-1.5 border border-slate-700/80 shadow-lg max-w-[95%]"
              >
                <div className="flex items-center gap-1.5">
                  <span className="px-1.5 py-0.5 rounded bg-slate-600 text-[9.5px] font-black uppercase tracking-wider">
                    BEFORE · CLIENT BLADE
                  </span>
                  <span className="font-bold text-[11.5px] truncate">{reg.theirLabel}</span>
                </div>
                <div className="text-[10px] font-mono text-slate-300 mt-0.5 truncate">
                  {reg.theirSpecs || `Z=${beforeRotorScene?.meta?.Z || 4} · Unadapted Uniform Pitch`}
                </div>
              </div>
            </div>

            {loadingBaseline && (
              <div className="absolute inset-0 flex items-center justify-center bg-slate-950/45 backdrop-blur-sm z-10">
                <div className="px-3 py-2 rounded-lg bg-slate-900 text-white text-[12px] font-semibold flex items-center gap-2 shadow-xl">
                  <Loader2 className="w-4 h-4 animate-spin text-sky-400" />
                  <span>Generating 3D Baseline Rotor Mesh &amp; BEM Fields…</span>
                </div>
              </div>
            )}

            {/* Left Pane Bottom KPI Strip */}
            {pb?.available && (
              <div className="absolute bottom-2.5 left-2.5 right-2.5 pointer-events-none grid grid-cols-3 gap-1.5">
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className="ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border border-slate-500/80 shadow-lg"
                >
                  <div className="text-[10.5px] uppercase tracking-wider text-white/90 font-bold truncate">
                    {renderKpiLabel("Open-Water η₀")}
                  </div>
                  <div className="text-[14px] font-mono tabular-nums font-extrabold text-white">{pb.eta_theirs_pct?.toFixed(1)}%</div>
                </div>
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className="ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border border-slate-500/80 shadow-lg"
                >
                  <div className="text-[10.5px] uppercase tracking-wider text-white/90 font-bold truncate">
                    {renderKpiLabel(reg.powerTitle)}
                  </div>
                  <div className="text-[14px] font-mono tabular-nums font-extrabold text-white truncate">
                    {reg.pTheirs.toFixed(1)} {reg.powerUnit}
                  </div>
                </div>
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className="ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border border-slate-500/80 shadow-lg"
                >
                  <div className="text-[10.5px] uppercase tracking-wider text-white/90 font-bold truncate">
                    {renderKpiLabel("1×BPF Hull Pulse")}
                  </div>
                  <div className="text-[14px] font-mono tabular-nums font-extrabold text-amber-300">{pb.pulse_theirs_kpa} kPa</div>
                </div>
              </div>
            )}
          </div>

          {/* RIGHT PANE: AFTER (Adriti Wake-Adapted Redesign) */}
          <div className="relative h-full min-h-0 min-w-0 overflow-hidden" style={{ background: bgGrad }}>
            <Canvas
              resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}
              camera={{ fov: 38, position: [2, 2, 1], up: [0, 0, 1] }}
              gl={{ antialias: true, localClippingEnabled: true, preserveDrawingBuffer: true }}
            >
              <SyncedCameraController
                paneId="after"
                syncRef={syncCamRef}
                presetTick={presetTick}
                rotorOrigin={rotorOrigin}
                rotorDiam={rotorDiam}
                isTwin={isTwin}
                ySymModel={ySymModel}
              />
              {renderLights()}
              <ComparatorInflowArrow visible={showFlowArrow} rotorOrigin={rotorOrigin} rotorDiam={rotorDiam} isTwin={isTwin} />
              <ComparatorSternHullActor hullScene={hullScene} opacity={hullOpacity} zWl={zWl} darkMode={darkMode} />
              <ComparatorRotorActor
                rotorScene={afterRotorScene}
                shaftLayout={shaftLayout}
                ySymModel={ySymModel}
                scalarMode={scalarMode}
                sharedScalarRange={sharedScalarRange}
                spinActive={spinActive}
                showCavity={showCavity}
                showVortices={showVortices}
                showAppendages={showAppendages}
              />
            </Canvas>

            {/* Right Pane Header Badge */}
            <div className="absolute top-2.5 left-2.5 right-2.5 pointer-events-none flex items-start justify-between gap-2">
              <div
                style={{ backgroundColor: "rgba(15, 23, 42, 0.92)" }}
                className="ms-comparator-dark bg-slate-900/90 text-white backdrop-blur-md rounded-lg px-3 py-1.5 border border-emerald-500/60 shadow-lg max-w-[95%]"
              >
                <div className="flex items-center gap-1.5">
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500 text-slate-950 text-[9.5px] font-black uppercase tracking-wider">
                    AFTER · ADRITI OPTIMAL
                  </span>
                  <span className="font-bold text-[11.5px] text-emerald-300 truncate">{reg.ourLabel}</span>
                </div>
                <div className="text-[10px] font-mono text-slate-200 mt-0.5 truncate">
                  {reg.ourSpecs || `Z=${afterRotorScene?.meta?.Z || 5} · Wake-Adapted Inverse Eppler`}
                </div>
              </div>
            </div>

            {pb?.is_client_currently_loaded && onSynthesizeUpgrade && (
              <div className="absolute top-16 left-2.5 z-10">
                <button
                  type="button"
                  onClick={onSynthesizeUpgrade}
                  className="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11.5px] shadow-lg flex items-center gap-1.5"
                >
                  <Sparkles className="w-3.5 h-3.5" /> Synthesize Adriti Wake-Adapted Upgrade Now
                </button>
              </div>
            )}

            {/* Right Pane Bottom KPI Delta Strip */}
            {pb?.available && (
              <div className="absolute bottom-2.5 left-2.5 right-2.5 pointer-events-none grid grid-cols-2 xl:grid-cols-4 gap-1.5">
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className={`ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border ${
                    reg.effGainNum >= 0 ? "border-emerald-400/65" : "border-amber-400/65"
                  } shadow-lg`}
                >
                  <div
                    className={`text-[10.5px] uppercase tracking-wider font-bold truncate ${
                      reg.effGainNum >= 0 ? "text-emerald-100" : "text-amber-100"
                    }`}
                  >
                    {renderKpiLabel("Open-Water η₀")}
                  </div>
                  <div
                    className={`text-[13.5px] font-mono tabular-nums font-black leading-tight truncate ${
                      reg.effGainNum > 0
                        ? "text-emerald-300"
                        : reg.effGainNum < 0
                        ? "text-amber-300"
                        : "text-white"
                    }`}
                  >
                    {pb.eta_ours_pct?.toFixed(1)}%
                  </div>
                  <div
                    className={`text-[10.5px] font-mono tabular-nums font-semibold leading-tight truncate ${
                      reg.effGainNum > 0
                        ? "text-emerald-100"
                        : reg.effGainNum < 0
                        ? "text-rose-200"
                        : "text-slate-200"
                    }`}
                  >
                    {reg.effGainFmt} vs Before
                  </div>
                </div>
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className={`ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border ${
                    reg.pSaved >= 0 ? "border-emerald-400/65" : "border-amber-400/65"
                  } shadow-lg`}
                >
                  <div
                    className={`text-[10.5px] uppercase tracking-wider font-bold truncate ${
                      reg.pSaved >= 0 ? "text-emerald-100" : "text-amber-100"
                    }`}
                  >
                    {renderKpiLabel(reg.powerTitle)}
                  </div>
                  <div
                    className={`text-[13.5px] font-mono tabular-nums font-black leading-tight truncate ${
                      reg.pSaved > 0 ? "text-emerald-300" : reg.pSaved < 0 ? "text-amber-300" : "text-white"
                    }`}
                  >
                    {reg.pOurs.toFixed(1)} {reg.powerUnit}
                  </div>
                  <div
                    className={`text-[10.5px] font-mono tabular-nums font-semibold leading-tight truncate ${
                      reg.pSaved > 0 ? "text-emerald-100" : reg.pSaved < 0 ? "text-rose-200" : "text-slate-200"
                    }`}
                  >
                    {reg.pSavedAbsFmt}
                  </div>
                </div>
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className={`ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border ${
                    (reg.isModel ? reg.eriImproved : reg.fuelSavedNum >= 0)
                      ? "border-teal-400/65"
                      : "border-amber-400/65"
                  } shadow-lg`}
                >
                  {reg.isModel ? (
                    <>
                      <div
                        className={`text-[10.5px] uppercase tracking-wider font-bold truncate ${
                          reg.eriImproved ? "text-teal-100" : "text-amber-100"
                        }`}
                      >
                        Cavitation ERI
                      </div>
                      <div
                        className={`text-[13.5px] font-mono tabular-nums font-black leading-tight truncate ${
                          reg.eriImproved ? "text-teal-300" : "text-amber-300"
                        }`}
                      >
                        {Number(pb.eri_ours ?? 0).toFixed(3)}
                      </div>
                      <div className="text-[10.5px] font-mono tabular-nums font-semibold text-white/90 leading-tight truncate">
                        vs {Number(pb.eri_theirs ?? 0).toFixed(3)}
                      </div>
                    </>
                  ) : (
                    <>
                      <div
                        className={`text-[10.5px] uppercase tracking-wider font-bold truncate ${
                          reg.fuelSavedNum >= 0 ? "text-teal-100" : "text-amber-100"
                        }`}
                      >
                        {reg.fuelSavedNum >= 0 ? "Fuel Rate Cut" : "Fuel Rate Delta"}
                      </div>
                      <div
                        className={`text-[13.5px] font-mono tabular-nums font-black leading-tight truncate ${
                          reg.fuelSavedNum > 0
                            ? "text-emerald-300"
                            : reg.fuelSavedNum < 0
                            ? "text-rose-300"
                            : "text-white"
                        }`}
                      >
                        {reg.fuelCutFmt}
                      </div>
                      <div
                        className={`text-[10.5px] font-mono tabular-nums font-semibold leading-tight truncate ${
                          reg.fuelSavedNum > 0
                            ? "text-teal-100"
                            : reg.fuelSavedNum < 0
                            ? "text-amber-100"
                            : "text-slate-200"
                        }`}
                      >
                        {reg.co2CutFmt}
                      </div>
                    </>
                  )}
                </div>
                <div
                  style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                  className={`ms-comparator-dark min-w-0 bg-slate-950/95 text-white backdrop-blur-md rounded-md px-2.5 py-1.5 border ${
                    reg.pulseRedNum >= 0 ? "border-slate-500" : "border-amber-400/65"
                  } shadow-lg`}
                >
                  <div className="text-[10.5px] uppercase tracking-wider text-white/90 font-bold truncate">Hull Pulse</div>
                  <div
                    className={`text-[13.5px] font-mono tabular-nums font-bold leading-tight truncate ${
                      reg.pulseRedNum >= 0 ? "text-emerald-300" : "text-amber-300"
                    }`}
                  >
                    {pb.pulse_ours_kpa} kPa
                  </div>
                  <div
                    className={`text-[10.5px] font-mono tabular-nums font-semibold leading-tight truncate ${
                      reg.pulseRedNum > 0
                        ? "text-emerald-100"
                        : reg.pulseRedNum < 0
                        ? "text-rose-200"
                        : "text-slate-200"
                    }`}
                  >
                    {reg.pulseDeltaFmt} Pulse
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Center Floating VS Pill */}
          {pb?.available && (
            <div className="pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 z-10 flex flex-col items-center">
              <div
                style={{ backgroundColor: "rgba(2, 6, 23, 0.94)" }}
                className={`ms-comparator-dark px-3 py-1.5 rounded-full bg-slate-950/95 text-white border-2 ${
                  reg.effGainNum >= 0 && reg.pSaved >= 0 ? "border-emerald-400" : "border-amber-400"
                } shadow-xl flex items-center gap-1.5 text-[11.5px] font-black`}
              >
                <Award className="w-3.5 h-3.5 text-amber-400" />
                <span className={reg.effGainNum > 0 ? "text-emerald-300" : reg.effGainNum < 0 ? "text-rose-300" : "text-slate-200"}>
                  {reg.effGainFmt} η
                </span>
                <span className="opacity-45">·</span>
                <span className={reg.pSaved > 0 ? "text-emerald-300" : reg.pSaved < 0 ? "text-rose-300" : "text-sky-300"}>
                  {reg.pSavedAbsFmt}
                </span>
              </div>
            </div>
          )}
        </div>
      ) : (
        /* GHOST OVERLAY MODE: Single 3D Canvas superimposing Baseline Cyan Wireframe + Adriti Solid Bronze */
        <div className="flex-1 relative min-h-0 overflow-hidden" style={{ background: bgGrad }}>
          <Canvas
            resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}
            camera={{ fov: 38, position: [2, 2, 1], up: [0, 0, 1] }}
            gl={{ antialias: true, localClippingEnabled: true, preserveDrawingBuffer: true }}
          >
            <SyncedCameraController
              paneId="ghost"
              syncRef={syncCamRef}
              presetTick={presetTick}
              rotorOrigin={rotorOrigin}
              rotorDiam={rotorDiam}
              isTwin={false}
              ySymModel={ySymModel}
            />
            {renderLights()}
            <ComparatorInflowArrow visible={showFlowArrow} rotorOrigin={rotorOrigin} rotorDiam={rotorDiam} isTwin={false} />
            <ComparatorSternHullActor hullScene={hullScene} opacity={hullOpacity} zWl={zWl} darkMode={darkMode} />
            <ComparatorRotorActor
              rotorScene={afterRotorScene}
              shaftLayout={null}
              ySymModel={ySymModel}
              scalarMode={scalarMode}
              sharedScalarRange={sharedScalarRange}
              spinActive={spinActive}
              showCavity={showCavity}
              showVortices={showVortices}
              showAppendages={showAppendages}
            />
            <ComparatorRotorActor
              rotorScene={beforeRotorScene}
              scalarMode="solid_bronze"
              sharedScalarRange={null}
              spinActive={spinActive}
              showCavity={false}
              showVortices={false}
              showAppendages={false}
              ghostStyle="baseline_ghost"
            />
          </Canvas>

          <div
            style={{ backgroundColor: "rgba(15, 23, 42, 0.92)" }}
            className="ms-comparator-dark absolute top-3 left-3 pointer-events-none bg-slate-900/90 text-white backdrop-blur-md rounded-lg px-3 py-2 border border-slate-700 shadow-lg space-y-1 text-[11px]"
          >
            <div className="font-bold flex items-center gap-2">
              <Focus className="w-3.5 h-3.5 text-amber-400" /> Co-Axial 1-Shaft 3D Geometry Overlay (Skew, Rake, Chord &amp; PBCF Delta)
            </div>
            <div className="flex items-center gap-4 text-[10.5px] font-mono">
              <span className="flex items-center gap-1.5 text-sky-300">
                <span className="w-2.5 h-2.5 rounded-sm bg-sky-400/60 border border-sky-300" />
                BEFORE Ghost: {reg.theirLabel} ({reg.theirSpecs})
              </span>
              <span className="flex items-center gap-1.5 text-amber-300">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#c8963e] border border-amber-200" />
                AFTER Solid: {reg.ourLabel} ({reg.ourSpecs})
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
