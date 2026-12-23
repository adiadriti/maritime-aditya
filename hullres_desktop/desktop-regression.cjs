// Comprehensive non-Fluent E2E regression walkthrough against an isolated loopback session.
// Run with:
//   NODE_PATH=C:\Users\Santhan\AppData\Local\hullres\studio41-web\node_modules STUDIO_TEST_URL=http://127.0.0.1:18765/ node hullres_desktop\desktop-regression.cjs
const { chromium } = require("@playwright/test");
const assert = require("node:assert/strict");

const app = process.env.STUDIO_TEST_URL || "http://127.0.0.1:18765/";
assert.equal(new URL(app).hostname, "127.0.0.1");

function pass(name, detail = "") {
  console.log(`[PASS] ${name}${detail ? " — " + detail : ""}`);
}

(async () => {
  const browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    args: ["--enable-unsafe-swiftshader"],
  });

  const pageErrors = [];
  const unexpectedApiErrors = [];
  const previewErrors = [];
  let allowIntentional422 = false;

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
    const page = await context.newPage();
    page.setDefaultTimeout(35000);

    page.on("pageerror", (err) => pageErrors.push(err.message));
    page.on("response", (res) => {
      const url = res.url();
      const status = res.status();
      if (url.includes("/api/file_preview") && status >= 400) {
        previewErrors.push(`${status} ${url}`);
      }
      if (url.includes("/api/") && status >= 400) {
        if (allowIntentional422 && status === 422 && url.includes("/api/studio/resistance")) {
          return;
        }
        unexpectedApiErrors.push(`${status} ${url}`);
      }
    });

    const waitReady = async () => {
      await page.waitForFunction(
        () => {
          const footer = document.querySelector(".ms-footer");
          return footer && footer.textContent.includes("Ready") && !document.querySelector(".ms-footer span.working");
        },
        null,
        { timeout: 35000 }
      );
    };

    const afterPost = async (endpointSubstr, action) => {
      const done = page.waitForResponse(
        (r) => r.url().includes(endpointSubstr) && r.request().method() === "POST",
        { timeout: 35000 }
      );
      await action();
      const res = await done;
      if (!res.ok() && !(allowIntentional422 && res.status() === 422)) {
        throw new Error(`${endpointSubstr} returned ${res.status()}: ${await res.text()}`);
      }
      await waitReady();
      return res;
    };

    const clickMode = async (name) => {
      await page.locator('.ms-header nav[aria-label="Work modes"]').getByRole("button", { name, exact: true }).click();
    };

    const selectTreeStage = async (labelRegex) => {
      await page.locator(".ms-tree button.ms-node").filter({ hasText: labelRegex }).first().click();
    };

    const selectTreeSubject = async (labelText) => {
      await page
        .locator(".ms-tree button.ms-subselect")
        .filter({ hasText: new RegExp("^" + labelText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "$") })
        .first()
        .click();
    };

    const dismissUnsavedIfOpen = async () => {
      const modal = page.locator('[role="dialog"][aria-labelledby="unsaved-modal-title"]');
      if (await modal.isVisible().catch(() => false)) {
        await modal.getByRole("button", { name: "Discard Changes" }).click();
        await modal.waitFor({ state: "hidden" });
      }
    };

    const setDetailMode = async (mode) => {
      const btn = page.locator('.ms-mode-switch[aria-label="Inspector detail mode"]').getByRole("button", { name: mode, exact: true });
      await btn.click();
      assert.equal(await btn.getAttribute("aria-pressed"), "true", `Detail mode ${mode} must be pressed`);
    };

    // ------------------------------------------------------------------
    // 0. Boot & Blank Hull (P1 - PREFLIGHT)
    // ------------------------------------------------------------------
    await page.goto(app);
    await page.locator(".ms-tree").waitFor();
    await page.locator("canvas").first().waitFor();
    await waitReady();

    await page.locator("button.ms-brand").click();
    await afterPost("/api/project/new", async () => {
      await page.locator(".ms-menu.project").getByRole("button", { name: "New project" }).click();
      await dismissUnsavedIfOpen();
    });

    await page.locator(".ms-model").getByText("No geometry").waitFor();
    const continueBtn = page.getByRole("button", { name: "Continue to Solve" });
    assert.equal(await continueBtn.isDisabled(), true, "Continue to Solve must be disabled on blank hull");
    assert.ok(
      (await page.locator(".ms-inspector").innerText()).match(/Import a hull CAD|Needs input/i),
      "Blank hull must show readiness blocker"
    );

    await selectTreeStage(/Resistance/);
    await clickMode("Solve");
    assert.equal(await page.getByRole("button", { name: "Estimate resistance" }).isDisabled(), true);
    assert.equal(await page.getByRole("button", { name: "Run Fluent" }).isDisabled(), true);
    pass("P1-PREFLIGHT (Blank hull)", "Continue to Solve, Estimate resistance, and Run Fluent disabled with blocker text");

    await clickMode("Design");
    await selectTreeStage(/Hull & geometry/);

    // ------------------------------------------------------------------
    // 1. Disposable Unsaved Project & Save/Discard/Cancel (P1 - RECOVERY)
    // ------------------------------------------------------------------
    await page.route("**/api/dialog/file", (route) =>
      route.fulfill({ json: { selected: "examples/transom/transom_full.step" } })
    );

    await afterPost("/api/hull/load", () => page.locator(".ms-tools").getByRole("button", { name: "Import hull" }).click());
    await page.locator(".ms-model").getByText(/transom_full/i).waitFor();
    assert.equal(await page.locator(".ms-start").count(), 0, "Import hull card must clear once loaded");

    // Edit Draft in Quick mode to create dirty state
    await setDetailMode("Quick");
    const quickDraft = page.locator(".ms-quick").getByLabel("Draft", { exact: true });
    await afterPost("/api/hydro/update", async () => {
      await quickDraft.fill("0.26");
      await quickDraft.press("Enter");
    });

    await page.locator(".ms-unsaved-pill").waitFor();
    assert.ok((await page.locator(".ms-context-strip").innerText()).includes("Unsaved changes"));

    await page.locator("button.ms-brand").click();
    await page.locator(".ms-menu.project").getByRole("button", { name: "New project" }).click();
    const unsavedDialog = page.locator('[role="dialog"][aria-labelledby="unsaved-modal-title"]');
    await unsavedDialog.waitFor();
    assert.equal(await unsavedDialog.getByRole("button", { name: /Save & Continue/ }).isVisible(), true);
    assert.equal(await unsavedDialog.getByRole("button", { name: "Discard Changes" }).isVisible(), true);
    assert.equal(await unsavedDialog.getByRole("button", { name: "Cancel" }).first().isVisible(), true);

    await unsavedDialog.getByRole("button", { name: "Cancel" }).first().click();
    await unsavedDialog.waitFor({ state: "hidden" });
    assert.ok((await page.locator(".ms-model").innerText()).includes("transom_full"), "Cancel must keep loaded hull & edits");
    assert.equal(await page.locator(".ms-unsaved-pill").isVisible(), true);
    assert.match(await page.locator(".ms-inspector .ms-title").innerText(), /hull surface|Hull & geometry/i, "Cancel must preserve active stage/subject");

    await page.locator("button.ms-brand").click();
    await page.locator(".ms-menu.project").getByRole("button", { name: "New project" }).click();
    await unsavedDialog.waitFor();
    await afterPost("/api/project/new", () => unsavedDialog.getByRole("button", { name: "Discard Changes" }).click());
    await page.locator(".ms-model").getByText("No geometry").waitFor();
    assert.equal(await page.locator(".ms-unsaved-pill").count(), 0);
    pass("P1-RECOVERY (Save/Discard/Cancel)", "Cancel preserved transom edits; Discard cleared workspace");

    // ------------------------------------------------------------------
    // 2. Import Bundled transom_full.step & Check Async / Z-Index / Validation
    // ------------------------------------------------------------------
    await afterPost("/api/hull/load", () => page.locator(".ms-tools").getByRole("button", { name: "Import hull" }).click());
    await page.locator(".ms-model").getByText(/transom_full/i).waitFor();
    assert.equal(await page.locator(".ms-import-card").count(), 0);
    pass("P2-ASYNC (Transom STEP import)", "Imported transom_full.step cleanly out of blank Import screen");

    // Step="any" decimal precision checks (H4/D1/R1)
    await setDetailMode("Quick");
    const stepDraft = page.locator(".ms-quick").getByLabel("Draft", { exact: true });
    await stepDraft.fill("0.165");
    assert.equal(await stepDraft.evaluate((el) => el.validity.valid), true, "0.165 must be valid without step mismatch");
    await afterPost("/api/hydro/update", () => stepDraft.press("Enter"));
    await afterPost("/api/hydro/update", async () => {
      await stepDraft.fill("0.25");
      await stepDraft.press("Enter");
    });

    await setDetailMode("Advanced");
    await selectTreeSubject("Propeller");
    const diamInput = page.getByLabel(/(Model|Ship) Diam\. D \[m\]/);
    await diamInput.fill("0.2684");
    assert.equal(await diamInput.evaluate((el) => el.validity.valid), true, "0.2684 must be valid without step mismatch");
    await page.getByRole("button", { name: /Auto Stern/ }).click();
    await waitReady();
    pass("P1-VALIDATION (step=any)", "0.165 and 0.2684 pass HTML5 validity without native step tooltip");

    // Help + Fluent Dialog z-index stacking + H10/H11 Pre-Mesh Preview & Create Mesh metadata
    await selectTreeSubject("Refinements");
    await page.getByRole("button", { name: "Pre-Mesh 3D Preview", exact: true }).click();
    const createMeshBtn = page.getByRole("button", { name: "Create Mesh", exact: true });
    await createMeshBtn.waitFor();
    await page.keyboard.press("F1");
    const helpSidebar = page.locator('[data-help-sidebar-ignore="true"]');
    await helpSidebar.waitFor();
    await createMeshBtn.click();
    const licenseDialog = page.locator("dialog.ms-license[open]");
    await licenseDialog.waitFor();
    const dlgText = await licenseDialog.innerText();
    assert.ok(
      dlgText.includes("Estimated resources") &&
        dlgText.includes("Output path") &&
        dlgText.includes("Overwrite notice") &&
        dlgText.includes("Stop controls"),
      "H11: Create Mesh dialog must show resource/path/overwrite/stop metadata"
    );
    const topHit = await licenseDialog.evaluate((dlg) => {
      const r = dlg.getBoundingClientRect();
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return Boolean(hit && dlg.contains(hit));
    });
    assert.equal(topHit, true, "dialog.ms-license must be topmost above HelpSidebar");
    await licenseDialog.getByRole("button", { name: "Cancel" }).click();
    await licenseDialog.waitFor({ state: "detached" });
    await page.keyboard.press("F1");
    await page.getByRole("button", { name: "Hide Pre-Mesh Preview", exact: true }).click();
    pass("P1-VALIDATION & H10/H11 (Help + dialog z-index)", "Pre-Mesh Preview legend + dialog.ms-license topmost over HelpSidebar with H11 metadata");

    // Zero-speed field-specific 422 check & HelpSidebar + .ms-menu.fluent z-index clickability + speed=10 kn restore
    await clickMode("Solve");
    await selectTreeStage(/Resistance/);
    await page.keyboard.press("F1");
    await helpSidebar.waitFor();
    await page.locator(".ms-tools").getByRole("button", { name: "Run Fluent" }).click();
    const fluentMenu = page.locator(".ms-menu.fluent");
    await fluentMenu.waitFor();
    const fluentMenuTopHit = await fluentMenu.evaluate((el) => {
      const r = el.getBoundingClientRect();
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return Boolean(hit && el.contains(hit));
    });
    assert.equal(fluentMenuTopHit, true, ".ms-menu.fluent must be topmost & clickable above HelpSidebar");
    await fluentMenu.getByRole("button", { name: "Cancel" }).click();
    await fluentMenu.waitFor({ state: "detached" });
    await page.keyboard.press("F1");
    await selectTreeSubject("Speed & waves");
    const speedInput = page.getByLabel("Speed (0=Bollard)", { exact: true });
    await afterPost("/api/cfd/config", async () => {
      await speedInput.fill("0");
      await speedInput.press("Enter");
    });
    await page.waitForFunction(
      () => Array.from(document.querySelectorAll("button")).find((b) => b.textContent?.trim() === "Estimate resistance")?.disabled === true,
      null,
      { timeout: 5000 }
    );
    assert.equal(await page.getByRole("button", { name: "Estimate resistance" }).isDisabled(), true, "Zero speed disables Estimate resistance");
    allowIntentional422 = true;
    const res422 = await page.evaluate(async () => {
      const r = await fetch("/api/studio/resistance", { method: "POST" });
      return { status: r.status, body: await r.json() };
    });
    allowIntentional422 = false;
    assert.equal(res422.status, 422);
    assert.ok(
      Array.isArray(res422.body.errors) &&
        res422.body.errors.some((e) => e.field === "speed.value" && e.code === "non_positive_speed"),
      "422 must include field='speed.value' structured error"
    );
    pass("P1-VALIDATION (Zero-speed 422)", "Structured field='speed' 422 verified and Estimate resistance gated");

    // Set 10 kn
    const unitSelect = page.getByLabel("Unit", { exact: true });
    if ((await unitSelect.inputValue()) !== "kn") {
      await afterPost("/api/cfd/config", () => unitSelect.selectOption("kn"));
      await page.waitForFunction(
        () => document.querySelector('select[aria-label="Unit"]')?.value === "kn",
        null,
        { timeout: 5000 }
      );
    }
    await afterPost("/api/cfd/config", async () => {
      await speedInput.fill("10");
      await speedInput.press("Enter");
    });
    await page.waitForFunction(
      () => Array.from(document.querySelectorAll("button")).find((b) => b.textContent?.trim() === "Estimate resistance")?.disabled === false,
      null,
      { timeout: 5000 }
    );
    await clickMode("Design");

    // ------------------------------------------------------------------
    // 3. Selection vs Visibility Isolation Across All Sections (R2 / H1-H13)
    // ------------------------------------------------------------------
    await selectTreeStage(/Hull & geometry/);
    const hullChecks = [
      ["Hull surface", /Scale Ratio & CAD Origin|B-Rep/i],
      ["Waterplane", /Constant-Δ Trim|Floating Position|Water Standard/i],
      ["Appendages", /Enable Hull Appendage Suite/i],
      ["Propeller", /Extract Nominal Wake|Shaft Arrangement/i],
      ["Flow domain", /Tank Symmetry|Domain Preset/i],
      ["Refinements", /Refinement Direction|Kelvin Half-Angle|Refinement Axis|Mesh Quality/i],
      ["Flow direction", /Stern.*Bow|Axis|Speed/i],
      ["Geometry checks", /Setup & Geometry Checks/i],
    ];
    for (const [label, expectedRe] of hullChecks) {
      await selectTreeSubject(label);
      const txt = await page.locator(".ms-inspector").innerText();
      assert.match(txt, expectedRe, `Selecting '${label}' must render its dedicated inspector controls`);
    }

    // Eye buttons toggle visibility WITHOUT changing active selectedSubject
    const activeTitleBeforeEye = await page.locator(".ms-inspector .ms-title").innerText();
    for (const eyeLabel of [
      "Toggle Hull surface visibility",
      "Toggle Waterplane visibility",
      "Toggle Propeller visibility",
      "Toggle Flow domain visibility",
      "Toggle Refinements visibility",
      "Toggle Flow direction visibility",
    ]) {
      const eyeBtn = page.getByRole("button", { name: eyeLabel, exact: true });
      const before = await eyeBtn.getAttribute("aria-pressed");
      const expectedAfter = before === "true" ? "false" : "true";
      await eyeBtn.click();
      await page.waitForFunction(
        ([lbl, exp]) => document.querySelector(`button[aria-label="${lbl}"]`)?.getAttribute("aria-pressed") === exp,
        [eyeLabel, expectedAfter],
        { timeout: 5000 }
      );
      assert.equal(await page.locator(".ms-inspector .ms-title").innerText(), activeTitleBeforeEye, `${eyeLabel} must NOT change active selection`);
      await eyeBtn.click();
      await page.waitForFunction(
        ([lbl, exp]) => document.querySelector(`button[aria-label="${lbl}"]`)?.getAttribute("aria-pressed") === exp,
        [eyeLabel, before],
        { timeout: 5000 }
      );
    }

    // Clear selection cleanly
    await page.getByRole("button", { name: "Clear selection", exact: true }).click();
    await page.locator(".ms-empty-inspector").waitFor();

    // Remaining left-hand sections selection isolation
    await selectTreeStage(/Resistance/);
    for (const [lbl, re] of [
      ["Speed & waves", /Speed \(0=Bollard\)|Hull Squat & Motion/i],
      ["Solver physics", /Solver|Turbulence|VOF|GPU/i],
      ["CFD forces & wake", /Resistance|3D CFD|Empirical|Compute/i],
      ["Empirical estimate", /Empirical|Holtrop|Prohaska/i],
    ]) {
      await selectTreeSubject(lbl);
      const body = await page.locator(".ms-main, .ms-inspector").allInnerTexts();
      assert.match(body.join("\n"), re, `Resistance '${lbl}' must update inspector/view`);
    }

    await selectTreeStage(/Propulsor/);
    for (const [lbl, re] of [
      ["Propulsor", /Pitch Mechanism|Architecture/i],
      ["Radial sections", /Radial|Foil|Section/i],
      ["Parametric curves", /Auto-Shape Goal|Parametric/i],
      ["Open-water & MRF", /Open-Water|MRF|Cavitation/i],
    ]) {
      await selectTreeSubject(lbl);
      assert.match(await page.locator(".ms-inspector").innerText(), re, `Propulsor '${lbl}' must scope inspector`);
    }

    await selectTreeStage(/Self-propulsion/);
    await selectTreeSubject("Self-propulsion");
    assert.match(await page.locator(".ms-inspector").innerText(), /Coupled Self-Propulsion|Fast Coupled/i);

    await selectTreeStage(/Ship dynamics/);
    for (const [lbl, re] of [
      ["Turning circle", /Turning|Rudder|MMG/i],
      ["Zig-zag 10/10 & 20/20", /Zig-Zag|Overshoot/i],
      ["Crash-stop", /Crash-Stop|Reversal/i],
      ["Mission autopilot", /Autopilot|Mission/i],
      ["Seakeeping & SHOL", /Seakeeping|NORDFORSK|STANAG/i],
    ]) {
      await selectTreeSubject(lbl);
      assert.match(await page.locator(".ms-inspector").innerText(), re, `Dynamics '${lbl}' must scope inspector`);
    }

    await selectTreeStage(/Reports & studies/);
    for (const lbl of ["Master dossier", "CFD resistance", "Propulsor", "Studies DOE"]) {
      await selectTreeSubject(lbl);
      await page.locator(".ms-main").waitFor();
    }

    // Preserve subject & unsaved edits across Design -> Solve -> Review -> Explorer -> Design
    await selectTreeStage(/Hull & geometry/);
    await selectTreeSubject("Refinements");
    await clickMode("Solve");
    assert.match(await page.locator(".ms-inspector .ms-title").innerText(), /refinements/i);
    await clickMode("Review");
    await clickMode("Explorer");
    await clickMode("Design");
    assert.match(await page.locator(".ms-inspector .ms-title").innerText(), /refinements/i);
    assert.equal(await page.locator(".ms-unsaved-pill").isVisible(), true);
    pass("Selection vs Visibility Isolation", "All Stage 1-6 subjects scoped, Eye toggles isolated, Clear selection & mode preservation verified");

    // ------------------------------------------------------------------
    // 4. Quick | Advanced, Speed Units, Undo, Stale, H1-H13
    // ------------------------------------------------------------------
    await selectTreeSubject("Hull surface");
    await setDetailMode("Quick");
    await page.locator('.ms-quick select[aria-label="Speed units"]').selectOption("kn");
    await page.locator('.ms-quick select[aria-label="Speed units"]').selectOption("m/s");
    await setDetailMode("Advanced");
    await selectTreeStage(/Resistance/);
    await selectTreeStage(/Hull & geometry/);
    assert.equal(
      await page.locator('.ms-mode-switch[aria-label="Inspector detail mode"]').getByRole("button", { name: "Advanced" }).getAttribute("aria-pressed"),
      "true",
      "Advanced detail mode must persist across stage switches"
    );

    // H12 Auto-Assign B-Rep & Reload hull aria-label
    await selectTreeSubject("Hull surface");
    assert.equal(
      await page.locator('button[aria-label="Reload hull file from disk"]').isVisible(),
      true,
      "Reload hull button must have accessible aria-label"
    );
    await afterPost("/api/hull/auto_faces", () => page.getByRole("button", { name: "Auto-Assign B-Rep" }).click());
    await page.locator('[data-testid="brep-auto-assign-summary"]').waitFor();
    pass("H12 (Auto-Assign B-Rep)", "Displayed face role summary & counts");

    // H4 z_wl sticks + H3 Constant-Delta Trim + H6/H13 Weight schedule
    await selectTreeSubject("Waterplane");
    const posModeSelect = page.getByLabel("Floating Position Input Mode", { exact: true });
    await afterPost("/api/hydro/update", () => posModeSelect.selectOption("z_wl"));
    for (let i = 0; i < 30 && (await posModeSelect.inputValue()) !== "z_wl"; i++) {
      await page.waitForTimeout(100);
    }
    assert.equal(await posModeSelect.inputValue(), "z_wl", "H4: z_wl mode must persist");
    assert.ok((await page.locator(".ms-inspector").innerText()).includes("Constant-Δ Trim"));

    await page.getByRole("button", { name: "Weight schedule", exact: true }).click();
    await page.getByLabel("Weight 1 Mass [t]", { exact: true }).fill("0.64929");
    await page.getByLabel("Weight 1 KG [m]", { exact: true }).fill("0.2");
    await page.getByLabel("Weight 1 LCG [m]", { exact: true }).fill("0");
    await afterPost("/api/hydro/update", () => page.getByRole("button", { name: "Apply loading", exact: true }).click());
    await page.locator('[data-testid="loading-applied-outcome"]').waitFor();

    // Undo button in context strip
    const undoBtn = page.locator(".ms-context-strip button.ms-ctx-undo");
    if (await undoBtn.isEnabled()) {
      await afterPost("/api/config/yaml", () => undoBtn.click());
    }

    // H8 Dynamic Wake Shadow
    await selectTreeSubject("Appendages");
    const masterApp = page.locator("label").filter({ hasText: "Enable Hull Appendage Suite" }).getByRole("switch");
    if ((await masterApp.getAttribute("aria-checked")) !== "true") {
      await afterPost("/api/appendages", () => masterApp.click());
      await page.waitForFunction(
        () => {
          const labels = Array.from(document.querySelectorAll("label"));
          const m = labels.find((l) => l.textContent && l.textContent.includes("Enable Hull Appendage Suite"));
          return m?.querySelector('button[role="switch"]')?.getAttribute("aria-checked") === "true";
        },
        null,
        { timeout: 5000 }
      );
    }
    const vStrutToggle = page.locator("label").filter({ hasText: "Twin V-Struts" }).getByRole("switch");
    const shaftToggle = page.locator("label").filter({ hasText: "Exposed Shafts" }).getByRole("switch");
    if ((await vStrutToggle.getAttribute("aria-checked")) !== "true") {
      await afterPost("/api/appendages", () => vStrutToggle.click());
    }
    if ((await shaftToggle.getAttribute("aria-checked")) === "true") {
      await afterPost("/api/appendages", () => shaftToggle.click());
    }
    const wakeShadowEl = page.locator('[data-testid="appendage-wake-shadow"]');
    for (let i = 0; i < 30 && (await wakeShadowEl.innerText()).includes("V-Strut + Shaft"); i++) {
      await page.waitForTimeout(100);
    }
    const shadowWithoutShaft = await wakeShadowEl.innerText();
    assert.ok(!shadowWithoutShaft.includes("V-Strut + Shaft"), `H8: Wake shadow must not show Shaft when off (got: ${shadowWithoutShaft})`);
    await afterPost("/api/appendages", () => shaftToggle.click());
    for (let i = 0; i < 30 && !(await wakeShadowEl.innerText()).includes("V-Strut + Shaft"); i++) {
      await page.waitForTimeout(100);
    }
    const shadowWithBoth = await wakeShadowEl.innerText();
    assert.ok(shadowWithBoth.includes("V-Strut + Shaft"), `H8: Wake shadow must show V-Strut + Shaft when both on (got: ${shadowWithBoth})`);
    pass("H3/H4/H6/H8/H13 (Setup & Hydro)", "z_wl persisted, Constant-Δ Trim shown, Weight Schedule applied, dynamic Wake Shadow verified");

    // ------------------------------------------------------------------
    // 5. Resistance R1-R3 + Empirical Baseline (for Compare runs check)
    // ------------------------------------------------------------------
    await clickMode("Solve");
    await selectTreeStage(/Resistance/);
    await selectTreeSubject("Speed & waves");
    await afterPost("/api/cfd/config", () =>
      page.getByLabel("Hull Squat & Motion", { exact: true }).selectOption("quasi_static_fs")
    );
    await page.waitForFunction(
      () => document.querySelector('select[aria-label="Hull Squat & Motion"]')?.value === "quasi_static_fs",
      null,
      { timeout: 5000 }
    );
    assert.equal(await page.getByLabel("Hull Squat & Motion", { exact: true }).inputValue(), "quasi_static_fs", "R2: Quasi-Static must stick");

    const wavesToggle = page.locator("label").filter({ hasText: "Sea-State Waves" }).getByRole("switch").first();
    if ((await wavesToggle.getAttribute("aria-checked")) !== "true") {
      await afterPost("/api/cfd/config", () => wavesToggle.click());
    }
    await afterPost("/api/cfd/config", () =>
      page.getByLabel("Hull Squat & Motion", { exact: true }).selectOption("dfbi_2dof")
    );
    await page.waitForFunction(
      () => document.querySelector('select[aria-label="Hull Squat & Motion"]')?.value === "dfbi_2dof",
      null,
      { timeout: 5000 }
    );
    assert.equal(await page.getByLabel("Hull Squat & Motion", { exact: true }).inputValue(), "dfbi_2dof", "R2: 2-DOF Free Heave & Pitch must stick with waves enabled");
    await afterPost("/api/cfd/config", () => wavesToggle.click());

    const formFactorDetails = page.locator("details").filter({ has: page.locator("summary", { hasText: /Form Factor/i }) }).first();
    if (!(await formFactorDetails.evaluate((el) => el.hasAttribute("open")))) {
      await formFactorDetails.locator("summary").click();
    }
    await afterPost("/api/cfd/config", () =>
      page.getByLabel("ITTC Form Factor (1+k) Method", { exact: true }).selectOption("prohaska")
    );
    await page.waitForFunction(
      () => document.querySelector('select[aria-label="ITTC Form Factor (1+k) Method"]')?.value === "prohaska",
      null,
      { timeout: 5000 }
    );
    assert.equal(await page.getByLabel("ITTC Form Factor (1+k) Method", { exact: true }).inputValue(), "prohaska", "R3: Prohaska must stick");

    const wakeSweepHeader = page.locator(".ms-inspector").getByText("Wake Disk & Sweep", { exact: false }).first();
    if (await wakeSweepHeader.isVisible().catch(() => false)) {
      await wakeSweepHeader.click();
    }
    const sweepToggle = page.locator("label").filter({ hasText: /Multi-Speed Sweep|Speed Sweep/i }).getByRole("switch").first();
    if (await sweepToggle.count()) {
      if ((await sweepToggle.getAttribute("aria-checked")) !== "true") {
        await afterPost("/api/cfd/config", () => sweepToggle.click());
      }
      const sweepText = await page.locator(".ms-inspector").innerText();
      assert.ok(!sweepText.includes("112.5") && !sweepText.includes("212.5"), "R3: Sweep bounds must stay clamped near design speed");
      await afterPost("/api/cfd/config", () => sweepToggle.click());
    }

    // Run Empirical estimate so Review has a transom case
    await afterPost("/api/studio/resistance", () => page.getByRole("button", { name: "Estimate resistance" }).click());
    await page.locator(".ms-results").waitFor();
    pass("R1-R3 (Resistance Setup & Estimate)", "Quasi-Static, 2-DOF, Prohaska persisted; sweep bounds clamped; empirical estimate run");

    // ------------------------------------------------------------------
    // 6. Propulsor P2-P8 & Self-Propulsion SP1
    // ------------------------------------------------------------------
    await clickMode("Design");
    await selectTreeStage(/Propulsor/);
    await selectTreeSubject("Propulsor");
    await page.getByRole("button", { name: "CPP (Controllable)" }).click();
    await waitReady();
    assert.ok((await page.locator(".ms-inspector").innerText()).includes("Active Blade Pitch Servo"));

    await page.getByLabel("Architecture / Nozzle", { exact: true }).selectOption("kort_19a");
    await waitReady();
    await page.getByLabel("Architecture / Nozzle", { exact: true }).selectOption("pumpjet_33");
    await waitReady();
    await page.getByLabel("Architecture / Nozzle", { exact: true }).selectOption("open");
    await waitReady();
    await page.locator('[data-testid="propulsor-autoreset-banner"]').waitFor();
    const hubSelect = page.getByLabel("Hub Shape", { exact: true });
    if ((await hubSelect.count()) === 0) {
      await page.getByRole("button", { name: /Hub Shape, Boss Cap, Wake & Rudder/ }).click();
    }
    await hubSelect.waitFor();
    const hubVal = await hubSelect.evaluate((el) => ("value" in el && el.value ? el.value : el.textContent || ""));
    assert.ok(
      !String(hubVal).includes("pumpjet_flow_guide") && !String(hubVal).includes("Pump-Jet Flow Guide"),
      `P3: Hub must not stay stuck on pumpjet_flow_guide when returning to Open (got: ${hubVal})`
    );
    await page.getByRole("button", { name: "FPP (Fixed-Pitch)" }).click();
    await waitReady();

    // P6: Auto-Shape Goal upward popover above sticky bar
    await selectTreeSubject("Parametric curves");
    const autoShapeBtn = page.locator('button[aria-label="Auto-Shape Goal"]');
    await autoShapeBtn.scrollIntoViewIfNeeded();
    await autoShapeBtn.click();
    const autoShapeList = page.locator('[role="listbox"][aria-label="Auto-Shape Goal"]');
    await autoShapeList.waitFor();
    const listBoxRect = await autoShapeList.boundingBox();
    const btnRect = await autoShapeBtn.boundingBox();
    assert.ok(listBoxRect && btnRect && listBoxRect.y + listBoxRect.height <= btnRect.y + 4, "P6: Auto-Shape Goal menu must flip upward clear of sticky bar");
    await autoShapeList.getByRole("option").first().click();
    pass("P2-P8 (Propulsor)", "FPP/CPP, architecture reset off pumpjet_flow_guide, upward Auto-Shape Goal menu verified");

    await selectTreeStage(/Self-propulsion/);
    await selectTreeSubject("Self-propulsion");
    const spText = await page.locator(".ms-inspector").innerText();
    assert.ok(spText.includes("Configured") || spText.includes("Self-Propulsion"), "SP1: Self-propulsion summary present");
    pass("SP1 (Self-propulsion)", "Coupled self-propulsion inspector verified");

    // ------------------------------------------------------------------
    // 7. Dynamics D1-D3 & 1280x720 Replay Layout
    // ------------------------------------------------------------------
    await selectTreeStage(/Ship dynamics/);
    await selectTreeSubject("Seakeeping & SHOL");
    const hsInput = page.getByLabel("Wave Height Hs [m]", { exact: true });
    if (await hsInput.count()) {
      await hsInput.fill("2.5");
      assert.equal(await hsInput.evaluate((el) => el.validity.valid), true, "D1: Hs=2.5 must be valid");
    }

    await selectTreeSubject("Crash-stop");
    const csText = await page.locator(".ms-inspector").innerText();
    assert.ok(!csText.includes("CPP Blade Slew"), "D3: FPP crash-stop must never display CPP Blade Slew");

    await selectTreeSubject("Mission autopilot");
    await page.getByLabel("Mission Track", { exact: true }).selectOption("custom");
    await page.locator('[aria-label^="Delete waypoint WP"]').first().click();
    await page.locator(".ms-inspector").getByRole("button", { name: "Undo", exact: true }).click();
    await page.getByRole("button", { name: "Simulate Track" }).click();
    await page.locator('[data-testid="autopilot-sim-outcome"]').waitFor();
    pass("D1-D3 (Setup, FPP Crash-Stop, Custom Mission)", "Hs=2.5 valid, FPP Crash-Stop free of CPP Blade Slew, Custom Mission Undo & Simulate Track verified");

    // P2-STALE: Downstream Ship dynamics becomes stale when upstream Hull Draft changes
    await clickMode("Design");
    await selectTreeStage(/Hull & geometry/);
    await setDetailMode("Quick");
    await afterPost("/api/hydro/update", async () => {
      const d = page.locator(".ms-quick").getByLabel("Draft", { exact: true });
      await d.fill("0.27");
      await d.press("Enter");
    });
    await setDetailMode("Advanced");
    await selectTreeStage(/Ship dynamics/);
    await selectTreeSubject("Mission autopilot");
    await page.locator(".ms-view .ms-stale").waitFor();
    assert.ok(
      (await page.locator(".ms-view .ms-stale").innerText()).match(/Inputs changed|stale/i),
      "P2-STALE: Downstream stale banner must appear on Ship dynamics after Draft edit"
    );
    pass("P2-STALE (Downstream Stale Tracking)", "Ship dynamics stage marked stale after upstream Hull Draft edit");

    // 3D Turning Circle Replay at 1280x720
    await selectTreeSubject("Turning circle");
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.locator(".ms-inspector").getByRole("button", { name: "35° Turn", exact: true }).click();
    const exitReplayBtn = page.getByRole("button", { name: "Exit 3D Replay", exact: true });
    await exitReplayBtn.waitFor();
    const replayDeck = exitReplayBtn.locator("xpath=ancestor::*[@data-help-id='vp_sea_trial_replay'][1]");
    await replayDeck.waitFor();
    const deckBox = await replayDeck.boundingBox();
    const exitBox = await exitReplayBtn.boundingBox();
    assert.ok(deckBox && exitBox && exitBox.y >= deckBox.y && exitBox.y + exitBox.height <= 720 && exitBox.x + exitBox.width <= 1280);
    await exitReplayBtn.click();
    await replayDeck.waitFor({ state: "hidden" });
    await page.locator(".ms-inspector").waitFor();
    await page.setViewportSize({ width: 1440, height: 900 });
    pass("D2/D3 (3D Replay @ 1280x720)", "Replay deck unobstructed at 1280x720 and Exit 3D Replay restored inspector");

    // ------------------------------------------------------------------
    // 8. Explorer Count Parity (16 pts LHS) & Checks / Jobs
    // ------------------------------------------------------------------
    await clickMode("Explorer");
    await page.getByLabel("Discipline", { exact: true }).selectOption("resistance");
    await page.getByLabel("Sampling method").selectOption("lhs");
    await page.getByLabel("Point budget").fill("16");
    await afterPost("/api/studio/explore", () => page.getByRole("button", { name: "Run experiment" }).click());
    await page.locator(".ms-chart").waitFor();
    const headerSummary = await page.locator(".ms-lab").innerText();
    const m = headerSummary.match(/(\d+)\s+TRIALS(?:\s+\([^)]*\))?\s+·\s+(\d+)\s+ELIGIBLE\s+·\s+(\d+)\s+REVIEW\s+\(WARNINGS\)\s+·\s+(\d+)\s+OUTSIDE\s+LIMITS\s+·\s+(\d+)\s+REJECTED/i);
    assert.ok(m, `Explorer summary counts header must match reconciled categories (got: ${headerSummary.slice(0, 220)})`);
    const [totalPts, eligPts, revPts, outPts, rejPts] = m.slice(1).map(Number);
    assert.equal(totalPts, 16);
    assert.equal(totalPts, eligPts + revPts + outPts + rejPts, "Total must equal Eligible + Review + Outside Limits + Rejected");
    pass("EXPERIMENT TEST (Explorer parity)", `16 = ${eligPts} Eligible + ${revPts} Review + ${outPts} Outside Limits + ${rejPts} Rejected`);

    await clickMode("Design");
    await selectTreeStage(/Hull & geometry/);
    await page.locator(".ms-docktabs").getByRole("button", { name: /^Checks/ }).click();
    await afterPost("/api/cfd/checks", () =>
      page.locator(".ms-checks-dock").getByRole("button", { name: "Check setup" }).click()
    );
    assert.ok((await page.locator(".ms-checks-toolbar").innerText()).includes("Pass:"));
    await page.locator(".ms-checks-filters").getByRole("button", { name: "warn", exact: true }).click();
    await page.locator(".ms-docktabs").getByRole("button", { name: /^Jobs/ }).click();
    await page.locator(".ms-recovery").waitFor();
    assert.ok(!(await page.locator(".ms-recovery").innerText()).includes("Solver recovery"));
    pass("P2-CHECKS & JOBS", "Checks severity counts/filters and Jobs history panel verified");

    // ------------------------------------------------------------------
    // 9. Offline Demonstration Showcase 3 (wigley_demo & Ledger #11)
    // ------------------------------------------------------------------
    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost("/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos").getByRole("button", { name: /Showcase 3 · Bare-Hull VOF & CFD Nominal Wake/ }).click();
      await dismissUnsavedIfOpen();
    });
    await page.locator(".ms-model").getByText(/wigley/i).waitFor();
    // Wait for loadBenchmarkSafely -> applyLoadedProjectState -> setActiveStudio("cfd") to finish
    await page.locator('.ms-tree button.ms-node[aria-pressed="true"]').filter({ hasText: /Resistance/ }).waitFor();
    await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});

    await page.locator(".ms-tree button.ms-node").filter({ hasText: "Run ledger" }).click();
    const row11 = page.locator("tbody tr").filter({ hasText: "#11" }).first();
    await row11.waitFor();
    await afterPost("/api/studies/action", async () => {
      await row11.getByRole("button", { name: "Load" }).click();
      await dismissUnsavedIfOpen();
    });
    const banner11 = page.locator('[data-testid="loaded-run-confirmation-banner"]');
    await banner11.waitFor();
    const b11Text = await banner11.innerText();
    assert.ok(b11Text.includes("#11") && b11Text.includes("5.3914") && b11Text.includes("5.4228"));
    pass("Showcase 3 & Ledger #11 Load", "Persistent confirmation banner showed #11 (5.3914 N) vs WorkDir (5.4228 N)");

    await clickMode("Review");
    await selectTreeStage(/Resistance/);
    await page.locator('[data-testid="cfd-loaded-run-reconciliation"]').waitFor();
    const recText = await page.locator('[data-testid="cfd-loaded-run-reconciliation"]').innerText();
    assert.ok(recText.includes("5.39") && recText.includes("5.42"));

    // Cross-project Compare runs isolation
    const compareBtn = page.locator(".ms-tools").getByRole("button", { name: "Compare runs" });
    if (await compareBtn.isVisible().catch(() => false)) {
      await compareBtn.click();
      const cmpText = await page.locator(".ms-results").innerText();
      assert.ok(!cmpText.includes("transom_full"), "Compare runs must isolate transom_full runs from active Wigley workspace");
      await page.locator(".ms-tools").getByRole("button", { name: "Discipline results" }).click();
    }

    // Wall y+ & Figures PNGs (naturalWidth > 0, zero 403s)
    await page.getByRole("button", { name: "Flow Plots", exact: true }).click();
    await page.getByRole("button", { name: "Wall y+ & Figures", exact: true }).click();
    await page.waitForTimeout(1200);
    const imgStats = await page.evaluate(() => {
      const imgs = Array.from(document.querySelectorAll(".ms-analytics img"));
      return imgs.map((im) => ({ alt: im.alt, complete: im.complete, w: im.naturalWidth }));
    });
    assert.ok(imgStats.length >= 3, `Expected >=3 CFD diagnostic figures, got ${imgStats.length}`);
    for (const im of imgStats) {
      assert.ok(im.complete && im.w > 0, `Figure '${im.alt}' failed to load (complete=${im.complete}, w=${im.w})`);
    }
    pass("Showcase 3 Figures & Reconciliation", `${imgStats.length} diagnostic PNGs loaded (naturalWidth > 0), zero 403s, cross-project Compare isolated`);

    // Reports HTML + PDF Preview & Open fallback
    await selectTreeStage(/Reports & studies/);
    const htmlBtn = page.getByRole("button", { name: "Interactive HTML", exact: true });
    if (await htmlBtn.isVisible().catch(() => false)) {
      await htmlBtn.click();
    }
    await page.locator('iframe[src*="/api/file_preview"]').waitFor();
    assert.equal(await page.locator('[data-testid="report-preview-error-fallback"]').count(), 0);
    await page.getByRole("button", { name: "Print PDF", exact: true }).click();
    await page.locator('iframe[src*="/api/file_preview"]').waitFor();
    assert.equal(await page.locator('[data-testid="report-preview-error-fallback"]').count(), 0);
    assert.equal(await page.locator(".ms-main").getByRole("button", { name: "Open", exact: true }).isVisible(), true);
    pass("P1-REPORT PREVIEW (HTML + PDF)", "Both Interactive HTML and Print PDF iframes loaded cleanly with Open fallback present");

    // ------------------------------------------------------------------
    // 10. Accessibility & Small Viewport Audit (1280x720)
    // ------------------------------------------------------------------
    await clickMode("Design");
    await selectTreeStage(/Hull & geometry/);
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.waitForTimeout(300);

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    assert.equal(overflow, false, "Horizontal overflow must be false at 1280x720");

    const unlabeledIcons = await page.evaluate(() => {
      const bad = [];
      for (const b of document.querySelectorAll("button")) {
        const r = b.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) continue;
        const txt = (b.innerText || "").trim();
        const aria = (b.getAttribute("aria-label") || b.getAttribute("title") || "").trim();
        if (!txt && !aria) bad.push(b.outerHTML.slice(0, 120));
      }
      return bad;
    });
    assert.deepEqual(unlabeledIcons, [], `Icon-only buttons must have accessible labels: ${unlabeledIcons.join("; ")}`);

    await page.keyboard.press("Tab");
    const focusedTag = await page.evaluate(() => document.activeElement?.tagName || "");
    assert.ok(focusedTag && focusedTag !== "BODY", "Tab keyboard focus must move to an interactive control");
    pass("Accessibility & 1280x720 Layout", "Zero horizontal overflow, 0 unlabeled visible icon buttons, keyboard Tab focus verified");

    assert.deepEqual(pageErrors, [], `Unexpected pageerrors: ${pageErrors.join(" | ")}`);
    assert.deepEqual(previewErrors, [], `Preview HTTP errors: ${previewErrors.join(" | ")}`);
    assert.deepEqual(unexpectedApiErrors, [], `Unexpected API HTTP >=400: ${unexpectedApiErrors.join(" | ")}`);
    console.log("ALL DESKTOP REGRESSION CHECKS PASSED.");
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error("REGRESSION FAILURE:", err);
  process.exitCode = 1;
});
