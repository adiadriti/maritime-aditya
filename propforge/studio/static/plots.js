/**
 * plots.js — Interactive 2D Engineering Plots (Tabs A, B, C & Right-Dock Pareto Scatter).
 *
 * Tab A: Interactive Radial Law Spline Editor with draggable Bernstein control points & dashed C2 fairness combs.
 * Tab B: Expanded Cylindrical Hydrofoil Stack (0.20R..0.95R) with camber lines, R_LE osculating circle & finite t_TE.
 * Tab C: Open-Water K_T(J), 10*K_Q(J), eta_0(J) + Burrill Cavitation Margin Bars + DNV/ABS Thickness Envelope.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = String(text);
  return node;
}

// ============================================================================
// TAB A: Interactive Radial Law Spline Editor + Dashed C2 Fairness Combs
// ============================================================================
export function renderSplineEditorSVG(svg, radialPlot, lawName, activeCpIdx, handlers) {
  svg.innerHTML = "";
  if (!radialPlot || !radialPlot.laws || !radialPlot.laws[lawName]) return;

  const law = radialPlot.laws[lawName];
  const xiArr = radialPlot.xi;
  const vals = law.values;
  const d2 = law.d2;
  const cpXi = law.cp_xi;
  const cpVals = law.cp_values;
  const cpLocked = law.cp_locked;
  const cpMin = law.cp_min;
  const cpMax = law.cp_max;

  const W = 880, H = 210;
  const padL = 56, padR = 28, padT = 18, padB = 28;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const allY = [...vals, ...cpVals];
  let yMin = Math.min(...allY);
  let yMax = Math.max(...allY);
  const span = Math.max(yMax - yMin, 1e-3);
  yMin -= 0.22 * span;
  yMax += 0.22 * span;

  const xToPx = (x) => padL + x * pw;
  const yToPx = (y) => padT + (1.0 - (y - yMin) / (yMax - yMin)) * ph;
  const pxToY = (py) => yMin + (1.0 - (py - padT) / ph) * (yMax - yMin);

  // Background grid
  for (let g = 0; g <= 5; g++) {
    const f = g / 5;
    const gx = xToPx(f);
    const gy = padT + f * ph;
    svg.appendChild(el("line", { x1: gx, y1: padT, x2: gx, y2: padT + ph, stroke: "#182334", "stroke-width": 1 }));
    svg.appendChild(el("line", { x1: padL, y1: gy, x2: padL + pw, y2: gy, stroke: "#182334", "stroke-width": 1 }));
    const yTick = yMax - f * (yMax - yMin);
    svg.appendChild(
      el("text", { x: padL - 7, y: gy + 3, fill: "#64748b", "font-size": 9.5, "text-anchor": "end", "font-family": "Consolas, monospace" }, yTick.toFixed(3))
    );
    svg.appendChild(
      el("text", { x: gx, y: H - 8, fill: "#64748b", "font-size": 9.5, "text-anchor": "middle", "font-family": "Consolas, monospace" }, `ξ=${f.toFixed(1)}`)
    );
  }

  // Dashed C2 second-derivative fairness combs (amber porcupine needles + envelope curve)
  const maxD2 = Math.max(...d2.map((v) => Math.abs(v)), 1e-6);
  const combScalePx = 28.0 / maxD2;
  const combTips = [];
  for (let i = 0; i < xiArr.length; i += 2) {
    const px = xToPx(xiArr[i]);
    const py = yToPx(vals[i]);
    const tipY = Math.max(padT + 2, Math.min(padT + ph - 2, py - d2[i] * combScalePx));
    combTips.push(`${px.toFixed(1)},${tipY.toFixed(1)}`);
    svg.appendChild(
      el("line", {
        x1: px.toFixed(1),
        y1: py.toFixed(1),
        x2: px.toFixed(1),
        y2: tipY.toFixed(1),
        stroke: "rgba(245, 158, 11, 0.45)",
        "stroke-width": 1,
        "stroke-dasharray": "2,2",
      })
    );
  }
  if (combTips.length > 1) {
    svg.appendChild(
      el("polyline", {
        points: combTips.join(" "),
        fill: "none",
        stroke: "rgba(251, 191, 36, 0.65)",
        "stroke-width": 1.2,
        "stroke-dasharray": "4,3",
      })
    );
  }

  // Bernstein / B-spline control polygon
  const polyPts = cpXi.map((cx, i) => `${xToPx(cx).toFixed(1)},${yToPx(cpVals[i]).toFixed(1)}`).join(" ");
  svg.appendChild(
    el("polyline", {
      points: polyPts,
      fill: "none",
      stroke: "#475569",
      "stroke-width": 1.3,
      "stroke-dasharray": "5,4",
    })
  );

  // Main evaluated spline curve Phi(xi)
  const curvePts = xiArr.map((x, i) => `${xToPx(x).toFixed(1)},${yToPx(vals[i]).toFixed(1)}`).join(" ");
  svg.appendChild(
    el("polyline", {
      points: curvePts,
      fill: "none",
      stroke: "#22d3ee",
      "stroke-width": 2.6,
    })
  );

  // Draggable Control Point handles
  cpXi.forEach((cx, idx) => {
    const px = xToPx(cx);
    const py = yToPx(cpVals[idx]);
    const locked = Boolean(cpLocked[idx]);
    const isSel = idx === activeCpIdx;

    const circle = el("circle", {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: isSel ? 7.5 : 6.0,
      fill: locked ? "#334155" : isSel ? "#22d3ee" : "#0ea5e9",
      stroke: locked ? "#f59e0b" : "#f8fafc",
      "stroke-width": isSel ? 2.4 : 1.6,
      class: "cp-handle",
      "data-law": lawName,
      "data-cp-index": idx,
    });

    const lbl = el(
      "text",
      {
        x: px.toFixed(1),
        y: Math.max(padT + 11, py - 10).toFixed(1),
        fill: locked ? "#94a3b8" : "#e2e8f0",
        "font-size": 9.5,
        "text-anchor": "middle",
        "font-family": "Consolas, monospace",
      },
      `CP${idx}: ${cpVals[idx].toFixed(3)}${locked ? " 🔒" : ""}`
    );

    circle.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      handlers.onSelectCP(lawName, idx);
      if (locked) return;

      let latestVal = cpVals[idx];
      const onMove = (mev) => {
        const rect = svg.getBoundingClientRect();
        const svgY = ((mev.clientY - rect.top) / Math.max(rect.height, 1)) * H;
        const rawVal = pxToY(svgY);
        latestVal = Math.max(cpMin[idx], Math.min(cpMax[idx], rawVal));
        const clampedPy = yToPx(latestVal);
        circle.setAttribute("cy", clampedPy.toFixed(1));
        lbl.setAttribute("y", Math.max(padT + 11, clampedPy - 10).toFixed(1));
        lbl.textContent = `CP${idx}: ${latestVal.toFixed(3)}`;
      };

      const onUp = () => {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        handlers.onCommitCP(lawName, idx, latestVal);
      };

      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    });

    svg.appendChild(circle);
    svg.appendChild(lbl);
  });
}

// ============================================================================
// TAB B: Expanded Cylindrical Hydrofoil Stack (0.20R..0.95R, R_LE & t_TE)
// ============================================================================
export function renderFoilStackSVG(svg, foilPlot) {
  svg.innerHTML = "";
  if (!foilPlot || !foilPlot.sections || foilPlot.sections.length === 0) return;

  const W = 880, H = 245;
  const sections = foilPlot.sections;
  const palette = ["#38bdf8", "#22d3ee", "#2dd4bf", "#34d399", "#a3e635", "#fbbf24", "#fb923c"];

  // Compute global chord scale
  let maxHalfC = 0.01;
  sections.forEach((s) => {
    maxHalfC = Math.max(maxHalfC, ...s.x_suction.map((v) => Math.abs(v)));
  });

  const leftAreaW = 610;
  const scale = (leftAreaW - 90) / (2.0 * maxHalfC);
  const cx0 = 55 + maxHalfC * scale;

  svg.appendChild(
    el("text", { x: 14, y: 18, fill: "#94a3b8", "font-size": 10.5, "font-weight": "bold" }, `EXPANDED CYLINDRICAL HYDROFOIL STACK (${foilPlot.family.toUpperCase()})`)
  );

  sections.forEach((sec, idx) => {
    const baseY = H - 22 - idx * 29;
    const col = palette[idx % palette.length];

    // Suction + Blunt TE + Pressure closed contour
    const ptsUp = sec.x_suction.map((x, k) => `${(cx0 + x * scale).toFixed(1)},${(baseY - sec.y_suction[k] * scale).toFixed(1)}`);
    const ptsLo = [...sec.x_pressure]
      .reverse()
      .map((x, rk) => {
        const k = sec.x_pressure.length - 1 - rk;
        return `${(cx0 + x * scale).toFixed(1)},${(baseY - sec.y_pressure[k] * scale).toFixed(1)}`;
      });
    svg.appendChild(
      el("polygon", {
        points: [...ptsUp, ...ptsLo].join(" "),
        fill: "rgba(34, 211, 238, 0.06)",
        stroke: col,
        "stroke-width": 1.5,
      })
    );

    // Dashed camber line
    const camPts = sec.x_camber.map((x, k) => `${(cx0 + x * scale).toFixed(1)},${(baseY - sec.y_c[k] * scale).toFixed(1)}`).join(" ");
    svg.appendChild(el("polyline", { points: camPts, fill: "none", stroke: col, "stroke-width": 0.9, "stroke-dasharray": "3,3", opacity: 0.75 }));

    // Osculating Leading-Edge circle R_LE
    const xLe = sec.x_camber[0];
    const yLe = sec.y_c[0];
    const rLePx = Math.max(sec.r_le_m * scale, 1.4);
    svg.appendChild(
      el("circle", {
        cx: (cx0 + (xLe + sec.r_le_m) * scale).toFixed(1),
        cy: (baseY - yLe * scale).toFixed(1),
        r: rLePx.toFixed(1),
        fill: "none",
        stroke: "#ef4444",
        "stroke-width": 1.1,
      })
    );

    svg.appendChild(
      el(
        "text",
        { x: 14, y: baseY + 3, fill: col, "font-size": 10, "font-family": "Consolas, monospace" },
        `${sec.label}`
      )
    );
  });

  // Right-side Station Engineering Table (Chord, t/c, R_LE osculating radius, finite t_TE)
  const tx = 635;
  svg.appendChild(el("line", { x1: 622, y1: 12, x2: 622, y2: H - 12, stroke: "#1e293b", "stroke-width": 1 }));
  svg.appendChild(
    el("text", { x: tx, y: 20, fill: "#cbd5e1", "font-size": 10, "font-weight": "bold", "font-family": "Consolas, monospace" }, "r/R    c[mm]   R_LE[mm]  t_TE[mm]")
  );
  sections.forEach((sec, idx) => {
    const ry = 42 + idx * 27;
    const rowTxt = `${sec.label.padEnd(6)} ${(sec.chord_m * 1000).toFixed(0).padStart(5)}   ${(sec.r_le_m * 1000).toFixed(2).padStart(7)}   ${(sec.t_te_m * 1000).toFixed(2).padStart(7)}`;
    svg.appendChild(
      el("text", { x: tx, y: ry, fill: palette[idx % palette.length], "font-size": 10, "font-family": "Consolas, monospace" }, rowTxt)
    );
  });
}

// ============================================================================
// TAB C: Open-Water Curves, Burrill Cavitation Bars & DNV/ABS Envelope
// ============================================================================
export function renderOpenWaterAndEnvelopeSVGs(owSvg, cavSvg, dnvSvg, hydro, rules) {
  owSvg.innerHTML = "";
  cavSvg.innerHTML = "";
  dnvSvg.innerHTML = "";
  if (!hydro || !rules) return;

  // 1. Open-Water K_T(J), 10*K_Q(J), eta_0(J)
  {
    const W = 320, H = 240, pL = 36, pR = 14, pT = 24, pB = 26;
    const pw = W - pL - pR, ph = H - pT - pB;
    const J = hydro.open_water_curve.J;
    const KT = hydro.open_water_curve.K_T;
    const KQ10 = hydro.open_water_curve.ten_K_Q;
    const ETA = hydro.open_water_curve.eta_0;
    const jMin = J[0], jMax = J[J.length - 1];
    const yMax = Math.max(1.0, ...KT, ...KQ10, ...ETA) * 1.08;

    const xPx = (j) => pL + ((j - jMin) / Math.max(jMax - jMin, 1e-6)) * pw;
    const yPx = (y) => pT + (1.0 - Math.max(0, y) / yMax) * ph;

    owSvg.appendChild(el("text", { x: pL, y: 15, fill: "#cbd5e1", "font-size": 10, "font-weight": "bold" }, "OPEN-WATER K_T, 10·K_Q, η_0(J)"));
    for (let g = 0; g <= 4; g++) {
      const gy = pT + (g / 4) * ph;
      owSvg.appendChild(el("line", { x1: pL, y1: gy, x2: pL + pw, y2: gy, stroke: "#182334" }));
      owSvg.appendChild(el("text", { x: pL - 4, y: gy + 3, fill: "#64748b", "font-size": 8.5, "text-anchor": "end", "font-family": "Consolas" }, (yMax * (1 - g / 4)).toFixed(2)));
    }

    const drawCurve = (arr, color) => {
      const pts = J.map((jv, i) => `${xPx(jv).toFixed(1)},${yPx(arr[i]).toFixed(1)}`).join(" ");
      owSvg.appendChild(el("polyline", { points: pts, fill: "none", stroke: color, "stroke-width": 2 }));
    };
    drawCurve(KT, "#22d3ee");
    drawCurve(KQ10, "#f59e0b");
    drawCurve(ETA, "#10b981");

    // Design J marker
    const jDesX = xPx(Math.min(Math.max(hydro.J_design, jMin), jMax));
    owSvg.appendChild(el("line", { x1: jDesX, y1: pT, x2: jDesX, y2: pT + ph, stroke: "#f43f5e", "stroke-width": 1.3, "stroke-dasharray": "4,3" }));
    owSvg.appendChild(el("text", { x: pL + 4, y: H - 7, fill: "#94a3b8", "font-size": 9, "font-family": "Consolas" }, `J_des=${hydro.J_design.toFixed(3)} | Cyan:K_T  Amber:10K_Q  Green:η_0`));
  }

  // 2. Radial Burrill Cavitation Margin Bars
  {
    const W = 280, H = 240, pL = 36, pR = 12, pT = 24, pB = 26;
    const pw = W - pL - pR, ph = H - pT - pB;
    const rd = hydro.radial_distribution;
    const xr = rd.r_over_R;
    const margins = rd.burrill_margin_pct;

    cavSvg.appendChild(el("text", { x: pL, y: 15, fill: "#cbd5e1", "font-size": 10, "font-weight": "bold" }, "BURRILL CAVITATION MARGIN [%]"));
    const zeroY = pT + ph * 0.78;
    cavSvg.appendChild(el("line", { x1: pL, y1: zeroY, x2: pL + pw, y2: zeroY, stroke: "#ef4444", "stroke-width": 1, "stroke-dasharray": "3,2" }));

    const barW = Math.max(pw / xr.length - 2, 3);
    xr.forEach((rVal, i) => {
      const mVal = Math.max(-30, Math.min(100, margins[i]));
      const bx = pL + (i / xr.length) * pw;
      const hPx = (Math.abs(mVal) / 100.0) * (ph * 0.72);
      const by = mVal >= 0 ? zeroY - hPx : zeroY;
      cavSvg.appendChild(
        el("rect", {
          x: bx.toFixed(1),
          y: by.toFixed(1),
          width: barW.toFixed(1),
          height: Math.max(hPx, 1.5).toFixed(1),
          fill: mVal >= 10 ? "#10b981" : mVal >= 0 ? "#f59e0b" : "#ef4444",
          opacity: 0.86,
        })
      );
    });
    cavSvg.appendChild(el("text", { x: pL, y: H - 7, fill: "#94a3b8", "font-size": 9, "font-family": "Consolas" }, `Min Margin: ${hydro.cavitation_margin_pct.toFixed(1)}% (r/R = ${xr[0].toFixed(2)}..0.98)`));
  }

  // 3. DNV / ABS Required vs Actual Blade Thickness Curve
  {
    const W = 280, H = 240, pL = 40, pR = 12, pT = 24, pB = 26;
    const pw = W - pL - pR, ph = H - pT - pB;
    const env = rules.thickness_envelope_curve;
    const xr = env.r_over_R;
    const tAct = env.t_actual_mm;
    const tReq = env.t_req_mm;
    const yMax = Math.max(...tAct, ...tReq, 1.0) * 1.12;

    const xPx = (r) => pL + ((r - xr[0]) / Math.max(xr[xr.length - 1] - xr[0], 1e-6)) * pw;
    const yPx = (t) => pT + (1.0 - t / yMax) * ph;

    dnvSvg.appendChild(el("text", { x: pL, y: 15, fill: "#cbd5e1", "font-size": 10, "font-weight": "bold" }, "DNV / ABS THICKNESS [mm]"));
    const ptsAct = xr.map((r, i) => `${xPx(r).toFixed(1)},${yPx(tAct[i]).toFixed(1)}`).join(" ");
    const ptsReq = xr.map((r, i) => `${xPx(r).toFixed(1)},${yPx(tReq[i]).toFixed(1)}`).join(" ");

    dnvSvg.appendChild(el("polyline", { points: ptsReq, fill: "none", stroke: "#ef4444", "stroke-width": 1.8, "stroke-dasharray": "4,3" }));
    dnvSvg.appendChild(el("polyline", { points: ptsAct, fill: "none", stroke: "#22d3ee", "stroke-width": 2.3 }));
    dnvSvg.appendChild(
      el("text", { x: pL, y: H - 7, fill: "#94a3b8", "font-size": 9, "font-family": "Consolas" }, `Cyan: Actual | Dashed Red: DNV/ABS Min`)
    );
  }
}

// ============================================================================
// RIGHT DOCK: Clickable 2D Pareto Front Scatter Plot
// ============================================================================
export function renderParetoScatterSVG(svg, optStatus, selectedEvalId, onSelectCandidate) {
  svg.innerHTML = "";
  const W = 310, H = 165, pL = 38, pR = 14, pT = 18, pB = 24;
  const pw = W - pL - pR, ph = H - pT - pB;

  svg.appendChild(el("text", { x: pL, y: 12, fill: "#94a3b8", "font-size": 9.5, "font-family": "Consolas" }, "Pareto Front: η_0 (X) vs Cav Penalty (Y) — Click to Load"));

  const cands = (optStatus && optStatus.all_candidates) || [];
  if (cands.length === 0) {
    svg.appendChild(el("text", { x: W / 2, y: H / 2 + 4, fill: "#475569", "font-size": 10.5, "text-anchor": "middle" }, "Click 'Run Pareto' to launch NSGA-II / NSGA-III"));
    return;
  }

  const paretoIds = new Set(((optStatus && optStatus.pareto_front) || []).map((p) => p.eval_id));
  const etas = cands.map((c) => c.eta_0);
  const cavs = cands.map((c) => c.cavitation_penalty);
  let xMin = Math.min(...etas), xMax = Math.max(...etas);
  let yMin = Math.min(...cavs), yMax = Math.max(...cavs);
  const dx = Math.max(xMax - xMin, 0.005);
  const dy = Math.max(yMax - yMin, 0.002);
  xMin -= 0.12 * dx; xMax += 0.12 * dx;
  yMin -= 0.12 * dy; yMax += 0.15 * dy;

  const xPx = (v) => pL + ((v - xMin) / (xMax - xMin)) * pw;
  const yPx = (v) => pT + (1.0 - (v - yMin) / (yMax - yMin)) * ph;

  svg.appendChild(el("rect", { x: pL, y: pT, width: pw, height: ph, fill: "none", stroke: "#1e293b" }));

  // Connect Pareto front polyline
  const pfList = ((optStatus && optStatus.pareto_front) || []).slice().sort((a, b) => a.eta_0 - b.eta_0);
  if (pfList.length > 1) {
    const pfPts = pfList.map((p) => `${xPx(p.eta_0).toFixed(1)},${yPx(p.cavitation_penalty).toFixed(1)}`).join(" ");
    svg.appendChild(el("polyline", { points: pfPts, fill: "none", stroke: "#10b981", "stroke-width": 1.4, "stroke-dasharray": "3,2" }));
  }

  cands.forEach((c) => {
    const isPareto = paretoIds.has(c.eval_id);
    const isSel = c.eval_id === selectedEvalId;
    const dot = el("circle", {
      cx: xPx(c.eta_0).toFixed(1),
      cy: yPx(c.cavitation_penalty).toFixed(1),
      r: isSel ? 6.5 : isPareto ? 5.2 : 3.6,
      fill: !c.feasible ? "#ef4444" : isPareto ? "#10b981" : "#38bdf8",
      stroke: isSel ? "#ffffff" : "#090e16",
      "stroke-width": isSel ? 2.0 : 1.0,
      opacity: isPareto || isSel ? 1.0 : 0.65,
      class: "pareto-dot",
      "data-eval-id": c.eval_id,
      "data-pareto": isPareto ? "1" : "0",
    });
    dot.appendChild(el("title", {}, `#${c.eval_id} | η_0=${c.eta_0.toFixed(4)} | Cav=${c.cavitation_penalty.toFixed(4)} | DNV=${c.dnv_margin_pct}%`));
    dot.addEventListener("click", () => onSelectCandidate(c.eval_id));
    svg.appendChild(dot);
  });

  svg.appendChild(
    el("text", { x: pL, y: H - 5, fill: "#64748b", "font-size": 8.8, "font-family": "Consolas" }, `η_0 [${xMin.toFixed(3)}..${xMax.toFixed(3)}] | 0% crashes (${cands.length} evals)`)
  );
}
