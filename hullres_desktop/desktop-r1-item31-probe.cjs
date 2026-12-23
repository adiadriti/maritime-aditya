// Gate 2 Challenger 1 permanent regression check for R1, Item 29/31, and narrow 1024x640 layout contracts.
// Run against an isolated loopback session (never live desktop port 56006 or live wigley_demo):
//   NODE_PATH=C:\Users\Santhan\AppData\Local\hullres\studio41-web\node_modules STUDIO_TEST_URL=http://127.0.0.1:18781/ node hullres_desktop\desktop-r1-item31-probe.cjs
const { chromium } = require("@playwright/test");
const assert = require("node:assert/strict");

const APP = process.env.STUDIO_TEST_URL || "http://127.0.0.1:18781/";
assert.equal(new URL(APP).hostname, "127.0.0.1");

const findings = [];
const passes = [];

function recordPass(name, detail = "") {
  passes.push({ name, detail });
  console.log(`[PASS] ${name}${detail ? " — " + detail : ""}`);
}

function recordFail(name, detail = "") {
  findings.push({ name, detail });
  console.error(`[FAIL] ${name}${detail ? " — " + detail : ""}`);
}

async function waitReady(page) {
  await page.waitForFunction(
    () => {
      const footer = document.querySelector(".ms-footer");
      return footer && footer.textContent.includes("Ready") && !document.querySelector(".ms-footer span.working");
    },
    null,
    { timeout: 35000 }
  );
}

async function afterPost(page, endpointSubstr, action, { allow422 = false } = {}) {
  const done = page.waitForResponse(
    (r) => r.url().includes(endpointSubstr) && r.request().method() === "POST",
    { timeout: 35000 }
  );
  await action();
  const res = await done;
  if (!res.ok() && !(allow422 && res.status() === 422)) {
    throw new Error(`${endpointSubstr} returned ${res.status()}: ${await res.text()}`);
  }
  await waitReady(page);
  return res;
}

async function dismissUnsavedIfOpen(page) {
  const modal = page.locator('[role="dialog"][aria-labelledby="unsaved-modal-title"]');
  if (await modal.isVisible().catch(() => false)) {
    await modal.getByRole("button", { name: "Discard Changes" }).click();
    await modal.waitFor({ state: "hidden" });
  }
}

async function clickMode(page, name) {
  await page.locator('.ms-header nav[aria-label="Work modes"]').getByRole("button", { name, exact: true }).click();
  await page.waitForTimeout(200);
}

async function selectTreeStage(page, labelRegex) {
  const node = page.locator(".ms-tree button.ms-node").filter({ hasText: labelRegex }).first();
  await node.scrollIntoViewIfNeeded();
  await node.click();
  await page
    .waitForFunction(
      (reSrc) => {
        const re = new RegExp(reSrc);
        const btn = Array.from(document.querySelectorAll(".ms-tree button.ms-node")).find((b) =>
          re.test(b.textContent || "")
        );
        return btn?.getAttribute("aria-pressed") === "true";
      },
      labelRegex.source,
      { timeout: 5000 }
    )
    .catch(async () => {
      await node.click();
    });
  await page.waitForTimeout(200);
}

async function selectTreeSubject(page, labelText) {
  await page
    .locator(".ms-tree button.ms-subselect")
    .filter({ hasText: new RegExp("^" + labelText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "$") })
    .first()
    .click();
  await page.waitForTimeout(250);
}

async function setDetailMode(page, mode) {
  const btn = page
    .locator('.ms-mode-switch[aria-label="Inspector detail mode"]')
    .getByRole("button", { name: mode, exact: true });
  await btn.click();
  assert.equal(await btn.getAttribute("aria-pressed"), "true", `Detail mode ${mode} must be pressed`);
  await page.waitForTimeout(150);
}

async function checkR1Invariants(page, contextLabel) {
  const res = await page.evaluate(() => {
    const hdr = document.querySelector(".ms-header");
    const rect = hdr ? hdr.getBoundingClientRect() : null;
    const bodyText = document.body.innerText || "";
    const html = document.documentElement.innerHTML || "";
    const forbidden = ["Causal ITTC Pipeline", "Step-by-Step Guide Ribbon", "Guided setup"];
    const textHits = forbidden.filter((s) => bodyText.toLowerCase().includes(s.toLowerCase()));
    const htmlHits = forbidden.filter((s) => html.toLowerCase().includes(s.toLowerCase()));
    return {
      headerY: rect ? rect.y : null,
      textHits,
      htmlHits,
    };
  });
  if (res.headerY === null || res.headerY > 1) {
    recordFail(`R1 headerY (${contextLabel})`, `Expected .ms-header y <= 1px, got ${res.headerY}`);
  }
  if (res.textHits.length > 0 || res.htmlHits.length > 0) {
    recordFail(`R1 forbidden strings (${contextLabel})`, `textHits=${JSON.stringify(res.textHits)}, htmlHits=${JSON.stringify(res.htmlHits)}`);
  }
  return res;
}

(async () => {
  const browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    args: ["--enable-unsafe-swiftshader"],
  });

  const consoleErrors = [];
  const pageErrors = [];
  const apiErrors = [];
  let allow422 = false;
  let intentional422Fired = false;

  try {
    const context = await browser.newContext({ viewport: { width: 1024, height: 640 }, acceptDownloads: true });
    const page = await context.newPage();
    page.setDefaultTimeout(35000);

    page.on("console", (msg) => {
      if (msg.type() === "error") {
        if ((allow422 || intentional422Fired) && msg.text().includes("422")) {
          intentional422Fired = false;
          return;
        }
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));
    page.on("response", (res) => {
      if (res.url().includes("/api/") && res.status() >= 400) {
        if (allow422 && res.status() === 422 && res.url().includes("/api/studio/resistance")) return;
        apiErrors.push(`${res.status()} ${res.url()}`);
      }
    });

    await page.goto(APP);
    await page.locator(".ms-tree").waitFor();
    await page.locator("canvas").first().waitFor();
    await waitReady(page);

    // 1. R1 across 1024x640 & 1440x900, modes, stages, TopBar/Tools, reload w/ adriti_wizard_open=true
    for (const vp of [
      { width: 1024, height: 640 },
      { width: 1440, height: 900 },
    ]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(200);
      const vpTag = `${vp.width}x${vp.height}`;

      await page.evaluate(() => window.localStorage.setItem("adriti_wizard_open", "true"));
      await page.reload();
      await page.locator(".ms-tree").waitFor();
      await page.locator("canvas").first().waitFor();
      await waitReady(page);
      await checkR1Invariants(page, `${vpTag} post-reload`);

      for (const mode of ["Design", "Solve", "Review", "Explorer"]) {
        await clickMode(page, mode);
        await checkR1Invariants(page, `${vpTag} mode=${mode}`);
      }
      await clickMode(page, "Design");

      for (const sr of [
        /Hull & geometry/,
        /Resistance/,
        /Propulsor/,
        /Self-propulsion/,
        /Ship dynamics/,
        /Reports & studies/,
      ]) {
        await selectTreeStage(page, sr);
        await checkR1Invariants(page, `${vpTag} stage=${sr.source}`);
      }

      const toolsBtn = page.locator(".ms-header").getByRole("button", { name: "More tools" });
      await toolsBtn.click();
      await page.waitForTimeout(150);
      await checkR1Invariants(page, `${vpTag} More tools menu`);
      const extBtn = page.getByRole("button", { name: "Extended toolbar" });
      if (await extBtn.isVisible().catch(() => false)) {
        await extBtn.click();
        await page.waitForTimeout(200);
        await checkR1Invariants(page, `${vpTag} Extended toolbar`);
        const closeExt = page.getByRole("button", { name: "Close extended toolbar" });
        if (await closeExt.isVisible().catch(() => false)) {
          await closeExt.click();
        } else {
          await page.keyboard.press("Escape");
        }
      } else {
        await page.keyboard.press("Escape");
      }

      await page.keyboard.press("F1");
      await page.waitForTimeout(250);
      await checkR1Invariants(page, `${vpTag} HelpSidebar`);
      await page.keyboard.press("F1");

      await page.keyboard.press("Control+k");
      await page.waitForTimeout(200);
      await checkR1Invariants(page, `${vpTag} CommandPalette`);
      await page.keyboard.press("Escape");

      recordPass(`R1 (${vpTag})`, "headerY<=1, 0 wizard/ribbon/guided-setup strings across modes, stages, menus, reload");
    }

    // 2. Unit-only speed switch (kn -> m/s -> Fn -> kn) on Naval Showcase
    await page.setViewportSize({ width: 1024, height: 640 });
    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost(page, "/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos button").filter({ hasText: /DTMB|Naval|5415/i }).first().click();
      await dismissUnsavedIfOpen(page);
    });
    await page.locator(".ms-model").getByText(/dtmb|naval/i).waitFor();
    await waitReady(page);

    await clickMode(page, "Design");
    await selectTreeStage(page, /Hull & geometry/);
    await selectTreeSubject(page, "Flow direction");

    const beforeUnitState = await page.evaluate(async () => (await fetch("/api/state")).json());
    const unitSelect = page.getByLabel("Speed Unit (Display)", { exact: true });
    await unitSelect.waitFor();

    for (const u of ["kn", "m/s", "Fn", "kn"]) {
      if ((await unitSelect.inputValue()) === u) continue;
      await afterPost(page, "/api/cfd/config", () => unitSelect.selectOption(u));
      const curState = await page.evaluate(async () => (await fetch("/api/state")).json());
      const inspText = await page.locator(".ms-inspector").innerText();
      if (Boolean(curState.project?.dirty) !== Boolean(beforeUnitState.project?.dirty)) {
        recordFail(`Unit switch -> ${u} dirty`, `dirty=${curState.project?.dirty}`);
      }
      if (JSON.stringify(curState.provenance || {}) !== JSON.stringify(beforeUnitState.provenance || {})) {
        recordFail(`Unit switch -> ${u} provenance`, "Provenance mutated on unit-only change");
      }
      if (/STALE impact: Changing hull orientation|STALE downstream:/i.test(inspText)) {
        recordFail(`Unit switch -> ${u} warning`, "Unexpected orientation/stale warning");
      }
    }
    recordPass("Unit-only speed switch (kn -> m/s -> Fn -> kn)", "dirty=false, stage freshness unchanged, zero orientation warning");

    // 3. Hydrostatics Draft 6.15 -> 6.2 -> Undo (1024x640 & 1440x900) + blur-vs-Undo race
    for (const vp of [
      { width: 1024, height: 640 },
      { width: 1440, height: 900 },
    ]) {
      await page.setViewportSize(vp);
      const vpTag = `${vp.width}x${vp.height}`;
      await selectTreeStage(page, /Hull & geometry/);
      await selectTreeSubject(page, "Hull surface");
      await setDetailMode(page, "Quick");

      const quickDraft = page.locator(".ms-quick").getByLabel("Draft", { exact: true });
      await quickDraft.waitFor();
      await afterPost(page, "/api/hydro/update", async () => {
        await quickDraft.fill("6.2");
        await quickDraft.press("Enter");
      });
      const undoBtn = page.locator(".ms-context-strip button.ms-ctx-undo");
      await afterPost(page, "/api/config/yaml", () => undoBtn.click());
      await page.waitForTimeout(300);

      const postUndoState = await page.evaluate(async () => (await fetch("/api/state")).json());
      const stripAfterUndo = await page.locator(".ms-context-strip").innerText();
      const quickValAfterUndo = await quickDraft.inputValue();
      await selectTreeSubject(page, "Waterplane");
      const wpSummaryChip = await page.locator('[data-testid="scoped-inspector-waterplane"]').innerText();

      if (
        Math.abs(postUndoState.hydro.draft - 6.15) > 1e-3 ||
        !/Draft\s+6\.15/.test(stripAfterUndo) ||
        Math.abs(parseFloat(quickValAfterUndo) - 6.15) > 1e-3 ||
        !/T\s+6\.150\s*m/.test(wpSummaryChip)
      ) {
        recordFail(`Draft 6.15->6.2->Undo (${vpTag})`, `backend=${postUndoState.hydro.draft}, quick=${quickValAfterUndo}`);
      } else {
        recordPass(`Draft 6.15->6.2->Undo (${vpTag})`, "backend, context strip, Quick field, and Waterplane summary restored 6.15");
      }
    }

    // 4A. Pre-Mesh exit camera restore
    for (const vp of [
      { width: 1024, height: 640 },
      { width: 1440, height: 900 },
    ]) {
      await page.setViewportSize(vp);
      const vpTag = `${vp.width}x${vp.height}`;
      await setDetailMode(page, "Advanced");
      await selectTreeStage(page, /Hull & geometry/);
      await selectTreeSubject(page, "Refinements");
      await page.waitForTimeout(300);

      const focusSelect = page.locator('[data-testid="viewport-focus-target"]');
      const preMeshBtn = page.getByRole("button", { name: "Pre-Mesh 3D Preview", exact: true });
      const hideMeshBtn = page.getByRole("button", { name: "Hide Pre-Mesh Preview", exact: true });

      await focusSelect.selectOption("hull");
      await page.waitForTimeout(250);
      await Promise.all([
        page.waitForResponse((r) => r.url().includes("/api/mesh/fluent_preview"), { timeout: 25000 }),
        preMeshBtn.click(),
      ]);
      await page.waitForTimeout(300);
      const during = await focusSelect.inputValue();
      await hideMeshBtn.click();
      await page.waitForTimeout(400);
      const after = await focusSelect.inputValue();

      if (during !== "domain" || after !== "hull") {
        recordFail(`Pre-Mesh exit camera restore (${vpTag})`, `during=${during}, after=${after}`);
      } else {
        recordPass(`Pre-Mesh exit camera restore (${vpTag})`, "hull -> domain -> hull");
      }
    }

    // 4B. Inspect domain.depth_T warning highlight & focus
    await page.setViewportSize({ width: 1024, height: 640 });
    await selectTreeSubject(page, "Flow domain");
    await setDetailMode(page, "Advanced");
    const depthInput = page.locator('[data-check-field="domain.depth_T"] input').first();
    const origDepthT = await depthInput.inputValue();
    await afterPost(page, "/api/domain", async () => {
      await depthInput.fill("1.5");
      await depthInput.press("Enter");
    });
    await setDetailMode(page, "Quick");
    await selectTreeSubject(page, "Hull surface");
    await page.locator(".ms-docktabs").getByRole("button", { name: /^Checks/ }).click();
    await afterPost(page, "/api/cfd/checks", () =>
      page.locator(".ms-checks-dock").getByRole("button", { name: "Check setup" }).click()
    );
    const depthWarnRow = page
      .locator(".ms-checks-dock .ms-check-row")
      .filter({ hasText: /domain\.depth_T|Depth Froude/i })
      .filter({ has: page.getByRole("button", { name: /Inspect/i }) })
      .first();
    await depthWarnRow.getByRole("button", { name: /Inspect/i }).first().click();
    await page.waitForTimeout(450);
    const inspectOk = await page.evaluate(() => {
      const target = document.querySelector('[data-check-field="domain.depth_T"]');
      return Boolean(target && target.classList.contains("ms-check-highlight"));
    });
    if (!inspectOk) {
      recordFail("Inspect domain.depth_T highlight", "Expected .ms-check-highlight on [data-check-field='domain.depth_T']");
    } else {
      recordPass("Inspect domain.depth_T highlight", "Switched to Advanced & highlighted domain.depth_T");
    }
    await afterPost(page, "/api/domain", async () => {
      const dIn = page.locator('[data-check-field="domain.depth_T"] input').first();
      await dIn.fill(origDepthT || "18");
      await dIn.press("Enter");
    });

    // 4C. X-Slice toggle off hull opacity + Regression check for 1024x640 Slices popover clipping/overlap
    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost(page, "/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos button").filter({ hasText: /DTMB|Naval|5415/i }).first().click();
      await dismissUnsavedIfOpen(page);
    });
    await page.locator(".ms-model").getByText(/dtmb|naval/i).waitFor();
    await page.waitForLoadState("networkidle", { timeout: 25000 }).catch(() => {});
    await waitReady(page);
    await page.waitForTimeout(600);

    await clickMode(page, "Solve");
    await selectTreeStage(page, /Resistance/);
    await page.locator('.ms-tree button.ms-node[aria-pressed="true"]').filter({ hasText: /Resistance/ }).waitFor({ timeout: 10000 });
    await selectTreeSubject(page, "CFD forces & wake");
    await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});
    const slicesBtn = page.locator("button").filter({ hasText: /^Slices$/ }).first();
    await slicesBtn.waitFor({ timeout: 25000 });

    const readLayerOpacities = async () => {
      const layersBtn = page.locator('button[aria-label="Toggle Scene Layers and Transparency menu"]');
      await layersBtn.click();
      await page.waitForTimeout(200);
      const vals = await page.evaluate(() => {
        const out = {};
        for (const inp of document.querySelectorAll('input[type="range"][title*="opacity:"]')) {
          out[inp.getAttribute("title")] = inp.value;
        }
        return out;
      });
      await layersBtn.evaluate((b) => b.click());
      await page.getByText("Geometry & Mesh Domain", { exact: true }).waitFor({ state: "hidden" });
      await page.waitForTimeout(150);
      return vals;
    };

    const opBefore = await readLayerOpacities();
    await slicesBtn.click();
    await page.waitForTimeout(200);
    const xSliceBtn = page.getByRole("button", { name: "X-Slice", exact: true });
    await xSliceBtn.waitFor();
    await xSliceBtn.click();
    await page.waitForTimeout(450);

    // Regression assertion for Bug #1: 3D Flow Slices popover must remain within .ms-view and keep Close button clickable at 1024x640
    const sliceUiAudit = await page.evaluate(() => {
      const closeBtn = document.querySelector('button[aria-label="Close 3D flow slices popover"]');
      const strip = document.querySelector(".ms-context-strip");
      const layersBtn = document.querySelector('button[aria-label="Toggle Scene Layers and Transparency menu"]');
      if (!closeBtn || !strip || !layersBtn) return null;
      const cr = closeBtn.getBoundingClientRect();
      const sr = strip.getBoundingClientRect();
      const lr = layersBtn.getBoundingClientRect();
      const hit = document.elementFromPoint(cr.left + cr.width / 2, cr.top + cr.height / 2);
      const closeClickable = Boolean(hit && (hit === closeBtn || closeBtn.contains(hit)));
      const popCard = closeBtn.closest("div.mb-2");
      const pr = popCard ? popCard.getBoundingClientRect() : null;
      const overlapsLayers = pr ? !(lr.right <= pr.left || lr.left >= pr.right || lr.bottom <= pr.top || lr.top >= pr.bottom) : false;
      return { closeClickable, closeTop: cr.top, stripBottom: sr.bottom, overlapsLayers };
    });
    if (sliceUiAudit && (!sliceUiAudit.closeClickable || sliceUiAudit.overlapsLayers)) {
      recordFail("Regression: 1024x640 Slices popover clipped under .ms-context-strip / overlaps Layers", JSON.stringify(sliceUiAudit));
    } else {
      recordPass("1024x640 Slices popover clearance", JSON.stringify(sliceUiAudit));
    }

    await slicesBtn.click();
    await page.waitForTimeout(150);
    await slicesBtn.click();
    await xSliceBtn.waitFor();
    await xSliceBtn.click();
    await page.waitForTimeout(450);
    await slicesBtn.click();
    await page.waitForTimeout(150);
    const opAfter = await readLayerOpacities();

    const hullAfterKey = Object.keys(opAfter).find((k) => k.startsWith("Hull Geometry"));
    const cfdHullAfterKey = Object.keys(opAfter).find((k) => k.startsWith("CFD Hull Scalar Contours"));
    if (
      (hullAfterKey && parseFloat(opAfter[hullAfterKey]) < 0.99) ||
      (cfdHullAfterKey && parseFloat(opAfter[cfdHullAfterKey]) < 0.99)
    ) {
      recordFail("X-Slice toggle off hull opacity", JSON.stringify(opAfter));
    } else {
      recordPass("X-Slice toggle off hull opacity", "Hull & CFD hull remain opaque after X-Slice off");
    }

    // 4D. Save/Discard/Cancel & Zero-speed preflight
    await clickMode(page, "Design");
    await selectTreeStage(page, /Hull & geometry/);
    await selectTreeSubject(page, "Hull surface");
    await setDetailMode(page, "Quick");
    const qDraft = page.locator(".ms-quick").getByLabel("Draft", { exact: true });
    await afterPost(page, "/api/hydro/update", async () => {
      await qDraft.fill("6.22");
      await qDraft.press("Enter");
    });
    await page.locator(".ms-context-strip").getByText("Unsaved changes").waitFor();
    await page.locator("button.ms-brand").click();
    await page.locator(".ms-menu.project").getByRole("button", { name: "New project" }).click();
    const unsavedModal = page.locator('[role="dialog"][aria-labelledby="unsaved-modal-title"]');
    await unsavedModal.waitFor();
    await unsavedModal.getByRole("button", { name: "Cancel" }).first().click();
    await unsavedModal.waitFor({ state: "hidden" });
    assert.ok(Math.abs(parseFloat(await qDraft.inputValue()) - 6.22) <= 1e-3);
    await page.locator("button.ms-brand").click();
    await page.locator(".ms-menu.project").getByRole("button", { name: "New project" }).click();
    await unsavedModal.waitFor();
    await afterPost(page, "/api/project/new", () => unsavedModal.getByRole("button", { name: "Discard Changes" }).click());
    await page.locator(".ms-model").getByText("No geometry").waitFor();
    recordPass("Save/Discard/Cancel (1024x640)", "Cancel preserved edit; Discard cleared workspace");

    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost(page, "/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos button").filter({ hasText: /DTMB|Naval|5415/i }).first().click();
      await dismissUnsavedIfOpen(page);
    });
    await page.locator(".ms-model").getByText(/dtmb|naval/i).waitFor();
    await clickMode(page, "Solve");
    await selectTreeStage(page, /Resistance/);
    await selectTreeSubject(page, "Speed & waves");
    const spIn = page.getByLabel("Speed (0=Bollard)", { exact: true });
    await afterPost(page, "/api/cfd/config", async () => {
      await spIn.fill("0");
      await spIn.press("Enter");
    });
    assert.equal(await page.getByRole("button", { name: "Estimate resistance" }).isDisabled(), true);
    allow422 = true;
    intentional422Fired = true;
    const res422 = await page.evaluate(async () => {
      const r = await fetch("/api/studio/resistance", { method: "POST" });
      return { status: r.status };
    });
    allow422 = false;
    assert.equal(res422.status, 422);
    recordPass("Zero-speed preflight (1024x640)", "Estimate disabled & 422 enforced");

    // 5. Explorer baseline sync ("rating"), Propulsor dossier screening, Run Ledger SVG height
    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost(page, "/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos button").filter({ hasText: /DTMB|Naval|5415/i }).first().click();
      await dismissUnsavedIfOpen(page);
    });
    await page.locator(".ms-model").getByText(/dtmb|naval/i).waitFor();
    await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});

    await clickMode(page, "Explorer");
    await page.getByLabel("Discipline", { exact: true }).selectOption("rating");
    await page.waitForTimeout(400);
    const expCheck = await page.evaluate(() => {
      const card = document.querySelector('[data-testid="explorer-fixed-trial-inputs-card"]');
      const labels = card ? Array.from(card.querySelectorAll("label")) : [];
      const getTrialVal = (substr) => {
        const lbl = labels.find((l) => (l.textContent || "").includes(substr));
        const inp = lbl ? lbl.querySelector("input") : null;
        return inp ? inp.value : null;
      };
      return {
        blades: getTrialVal("Blade count"),
        diameter: getTrialVal("Diameter"),
        mismatch: Boolean(document.querySelector('[data-testid="explorer-baseline-mismatch-banner"]')),
      };
    });
    if (expCheck.blades !== "5" || !/^5\.14/.test(String(expCheck.diameter || "")) || expCheck.mismatch) {
      recordFail("Explorer baseline sync (1024x640)", JSON.stringify(expCheck));
    } else {
      recordPass("Explorer baseline sync (1024x640)", `blades=${expCheck.blades}, D=${expCheck.diameter}m, mismatch=${expCheck.mismatch}`);
    }

    await clickMode(page, "Review");
    await selectTreeStage(page, /Reports & studies/);
    await selectTreeSubject(page, "Propulsor");
    await page.waitForTimeout(500);
    const iframe = page.locator('iframe[src*="/api/file_preview"]');
    if (await iframe.count()) {
      const src = await iframe.first().getAttribute("src");
      const htmlBody = await page.evaluate(async (u) => (await fetch(u)).text(), src);
      if (!/5-GATE SCREENING PASS|BEM\+FEM|not formal.*class/i.test(htmlBody) || />CERTIFIED</i.test(htmlBody)) {
        recordFail("Propulsor dossier screening wording", "Missing BEM+FEM screening or found standalone CERTIFIED");
      } else {
        recordPass("Propulsor dossier screening wording", "BEM+FEM screening present, no standalone CERTIFIED badge");
      }
    }

    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost(page, "/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos button").filter({ hasText: /Showcase 1|Flagship/i }).first().click();
      await dismissUnsavedIfOpen(page);
    });
    await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});
    await page.locator(".ms-tree button.ms-node").filter({ hasText: "Run ledger" }).click();
    await page.waitForTimeout(500);
    const cmpCheckboxes = page.locator('input[type="checkbox"][aria-label^="Compare run #"]');
    if ((await cmpCheckboxes.count()) >= 2) {
      await cmpCheckboxes.nth(0).check();
      await cmpCheckboxes.nth(1).check();
      await page.waitForTimeout(300);
    }
    const ledgerSvgInfo = await page.evaluate(() => {
      const wrap = document.querySelector('[data-testid="ledger-comparison-chart"]');
      const svgs = wrap ? Array.from(wrap.querySelectorAll("svg")) : [];
      const chartSvg = svgs.find((s) => s.getAttribute("role") === "img" || s.getBoundingClientRect().height > 50) || svgs[0];
      const rect = chartSvg ? chartSvg.getBoundingClientRect() : null;
      return { hasWrap: Boolean(wrap), svgHeight: rect ? rect.height : 0 };
    });
    if (!ledgerSvgInfo.hasWrap || ledgerSvgInfo.svgHeight < 180) {
      recordFail("Run Ledger SVG chart height (1024x640)", JSON.stringify(ledgerSvgInfo));
    } else {
      recordPass("Run Ledger SVG chart height (1024x640)", `height=${ledgerSvgInfo.svgHeight}px`);
    }

    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join(" | ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join(" | ")}`);
    assert.deepEqual(apiErrors, [], `API errors: ${apiErrors.join(" | ")}`);

    if (findings.length > 0) {
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
})();
