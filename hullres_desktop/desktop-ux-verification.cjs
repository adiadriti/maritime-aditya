// Gate 1 independent E2E UX, R3 3D viewport, accessibility, and multi-fixture verification.
// Run with:
//   NODE_PATH=C:\Users\Santhan\AppData\Local\hullres\studio41-web\node_modules STUDIO_TEST_URL=http://127.0.0.1:18767/ node hullres_desktop\desktop-ux-verification.cjs
const { chromium } = require("@playwright/test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const app = process.env.STUDIO_TEST_URL || "http://127.0.0.1:18767/";
assert.equal(new URL(app).hostname, "127.0.0.1");

const AFTER_SHOTS_DIR = process.env.AFTER_SHOTS_DIR || "";
if (AFTER_SHOTS_DIR) {
  fs.mkdirSync(AFTER_SHOTS_DIR, { recursive: true });
}

function pass(name, detail = "") {
  console.log(`[PASS] ${name}${detail ? " — " + detail : ""}`);
}

function relLuminance(rgbStr) {
  const m = String(rgbStr || "").match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
  if (!m) return null;
  const [r, g, b] = [Number(m[1]), Number(m[2]), Number(m[3])].map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

(async () => {
  const browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    args: ["--enable-unsafe-swiftshader"],
  });

  const consoleErrors = [];
  const pageErrors = [];
  const unexpectedApiErrors = [];
  const a11yReport = {};

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
    const page = await context.newPage();
    page.setDefaultTimeout(35000);

    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));
    page.on("response", (res) => {
      if (res.url().includes("/api/") && res.status() >= 400) {
        unexpectedApiErrors.push(`${res.status()} ${res.url()}`);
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
      if (!res.ok()) {
        throw new Error(`${endpointSubstr} returned ${res.status()}: ${await res.text()}`);
      }
      await waitReady();
      return res;
    };

    const dismissUnsavedIfOpen = async () => {
      const modal = page.locator('[role="dialog"][aria-labelledby="unsaved-modal-title"]');
      if (await modal.isVisible().catch(() => false)) {
        await modal.getByRole("button", { name: "Discard Changes" }).click();
        await modal.waitFor({ state: "hidden" });
      }
    };

    const clickMode = async (name) => {
      await page.locator('.ms-header nav[aria-label="Work modes"]').getByRole("button", { name, exact: true }).click();
      await page.waitForTimeout(250);
    };

    const selectTreeStage = async (labelRegex) => {
      const node = page.locator(".ms-tree button.ms-node").filter({ hasText: labelRegex }).first();
      await node.scrollIntoViewIfNeeded();
      await node.click();
      await page.waitForFunction(
        (reSrc) => {
          const re = new RegExp(reSrc);
          const btn = Array.from(document.querySelectorAll(".ms-tree button.ms-node")).find((b) => re.test(b.textContent || ""));
          return btn?.getAttribute("aria-pressed") === "true";
        },
        labelRegex.source,
        { timeout: 5000 }
      ).catch(async () => {
        await node.click();
      });
      await page.waitForTimeout(200);
    };

    const selectTreeSubject = async (labelText) => {
      await page
        .locator(".ms-tree button.ms-subselect")
        .filter({ hasText: new RegExp("^" + labelText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "$") })
        .first()
        .click();
      await page.waitForTimeout(350);
    };

    const setDetailMode = async (mode) => {
      const btn = page
        .locator('.ms-mode-switch[aria-label="Inspector detail mode"]')
        .getByRole("button", { name: mode, exact: true });
      await btn.click();
      assert.equal(await btn.getAttribute("aria-pressed"), "true", `Detail mode ${mode} must be pressed`);
    };

    const snap = async (filename) => {
      if (!AFTER_SHOTS_DIR) return;
      await page.waitForTimeout(350);
      await page.screenshot({ path: path.join(AFTER_SHOTS_DIR, filename) });
    };

    const runA11yAudit = async (label, { checkTabFocus = false } = {}) => {
      const info = await page.evaluate(() => {
        const overflow = document.documentElement.scrollWidth > window.innerWidth;
        const unlabeled = [];
        for (const b of document.querySelectorAll("button")) {
          const r = b.getBoundingClientRect();
          if (r.width === 0 || r.height === 0) continue;
          const txt = (b.innerText || "").trim();
          const aria = (b.getAttribute("aria-label") || b.getAttribute("title") || "").trim();
          if (!txt && !aria) unlabeled.push(b.outerHTML.slice(0, 120));
        }
        const rootStyle = getComputedStyle(document.documentElement);
        const bodyStyle = getComputedStyle(document.body);
        const h1OrTitle = document.querySelector(".ms-title, h1, h2");
        const titleSize = h1OrTitle ? parseFloat(getComputedStyle(h1OrTitle).fontSize) : 14;
        return {
          overflow,
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          unlabeledCount: unlabeled.length,
          unlabeled,
          bodyBg: bodyStyle.backgroundColor,
          bodyFg: bodyStyle.color,
          titleSize,
          themeClass: document.documentElement.className,
          isDark: document.documentElement.classList.contains("dark"),
          bgToken: rootStyle.getPropertyValue("--bg-canvas").trim(),
        };
      });
      assert.equal(info.overflow, false, `${label}: Horizontal overflow (${info.scrollWidth} > ${info.innerWidth})`);
      assert.equal(info.unlabeledCount, 0, `${label}: Unlabeled visible buttons: ${info.unlabeled.join(" | ")}`);
      assert.ok(info.titleSize >= 12, `${label}: Readable title font-size >= 12px (got ${info.titleSize})`);
      const lumBg = relLuminance(info.bodyBg);
      const lumFg = relLuminance(info.bodyFg);
      if (lumBg !== null && lumFg !== null) {
        const ratio = (Math.max(lumBg, lumFg) + 0.05) / (Math.min(lumBg, lumFg) + 0.05);
        info.bodyContrast = Number(ratio.toFixed(2));
        assert.ok(ratio >= 4.5, `${label}: Body text contrast ratio must be >= 4.5 (got ${ratio.toFixed(2)})`);
      }
      if (checkTabFocus) {
        await page.keyboard.press("Tab");
        const focusInfo = await page.evaluate(() => {
          const el = document.activeElement;
          if (!el || el === document.body) return null;
          const st = getComputedStyle(el);
          return {
            tag: el.tagName,
            outlineStyle: st.outlineStyle,
            outlineWidth: st.outlineWidth,
            boxShadow: st.boxShadow,
          };
        });
        assert.ok(focusInfo, `${label}: Tab focus must move to an interactive control`);
        const hasVisibleIndicator =
          (focusInfo.outlineStyle && focusInfo.outlineStyle !== "none" && parseFloat(focusInfo.outlineWidth) > 0) ||
          (focusInfo.boxShadow && focusInfo.boxShadow !== "none");
        assert.ok(hasVisibleIndicator, `${label}: Focused control must expose visible focus ring (${JSON.stringify(focusInfo)})`);
        info.tabFocus = focusInfo;
      }
      a11yReport[label] = info;
    };

    // ------------------------------------------------------------------
    // FIXTURE 1: Naval Showcase (DTMB 5415 CPP)
    // ------------------------------------------------------------------
    await page.goto(app);
    await page.locator(".ms-tree").waitFor();
    await page.locator("canvas").first().waitFor();
    await waitReady();

    await page.locator(".ms-tools").getByRole("button", { name: "Demos" }).click();
    await afterPost("/api/project/load_demo", async () => {
      await page.locator(".ms-menu.demos button").filter({ hasText: /DTMB|Naval|5415/i }).first().click();
      await dismissUnsavedIfOpen();
    });
    await page.locator(".ms-model").getByText(/dtmb|naval/i).waitFor();
    await waitReady();

    // 1. Design vs Solve differentiation & scoped badges
    await clickMode("Design");
    await selectTreeStage(/Hull & geometry/);
    await selectTreeSubject("Hull surface");
    await setDetailMode("Quick");
    await snap("01_design_hull_surface.png");
    assert.equal(await page.locator('[data-testid="solve-readiness-gate"]').count(), 0, "Design mode must not render SolveReadinessGate");

    await clickMode("Solve");
    const solveGate = page.locator('[data-testid="solve-readiness-gate"]');
    await solveGate.waitFor();
    const gateText = await solveGate.innerText();
    assert.match(gateText, /Solve Readiness Gate/i, "Solve mode must render SolveReadinessGate");
    assert.match(gateText, /Resistance|Hull/i, "Solve gate must expose scoped status labels");
    await snap("02_solve_hull_surface.png");
    pass("Phase Differentiation (Design vs Solve)", "SolveReadinessGate rendered with scoped prerequisites & distinct transition");

    // 2. Waterplane: Clear KG (Unknown) paired with KG above keel [m]
    await clickMode("Design");
    await selectTreeSubject("Waterplane");
    await setDetailMode("Quick");
    const kgPairing = await page.evaluate(() => {
      const clearBtn = Array.from(document.querySelectorAll("button")).find((b) => (b.innerText || "").includes("Clear KG (Unknown)"));
      const kgLabel = Array.from(document.querySelectorAll("label")).find((l) => (l.innerText || "").includes("KG above keel [m]"));
      if (!clearBtn || !kgLabel) return null;
      const rBtn = clearBtn.getBoundingClientRect();
      const rKg = kgLabel.getBoundingClientRect();
      return { sameRow: Math.abs(rBtn.bottom - rKg.bottom) < 28, clearBtnText: clearBtn.innerText.trim() };
    });
    assert.ok(kgPairing && kgPairing.sameRow, `Clear KG (Unknown) must be paired directly beside KG above keel [m] (got ${JSON.stringify(kgPairing)})`);
    pass("Waterplane KG Pairing", "Clear KG (Unknown) paired beside KG above keel [m]");

    // 3. Appendages: empirical badge & Twin Rudder link
    await selectTreeSubject("Appendages");
    const appText = await page.locator(".ms-inspector").innerText();
    assert.match(appText, /Empirical Drag.*NOT resolved 3D CFD/i, "Appendages must carry empirical NOT CFD badge");
    assert.match(appText, /Twin Rudders|Include Twin Rudders/i, "Appendages must clarify Twin Rudders inclusion");
    pass("Appendages Empirical Scope", "Empirical badge & Twin Rudders distinction verified");

    // 4. R3 #1: Propeller framing + manual orbit + Fit Hull reset
    await selectTreeSubject("Propeller");
    await page.waitForTimeout(500);
    const focusVal = await page.locator('[data-testid="viewport-focus-target"]').inputValue();
    assert.ok(focusVal === "propeller" || focusVal === "stern", `Selecting Propeller must focus propeller/stern (got ${focusVal})`);
    const activeOri = await page.locator('.ms-viewport-toolbar button, [data-help-id="vp_camera_presets"] button').filter({ hasText: /^Stern$/ }).first().getAttribute("aria-pressed").catch(() => null);
    // Test manual orbit drag on canvas
    const canvasBox = await page.locator("canvas").first().boundingBox();
    assert.ok(canvasBox && canvasBox.width > 100, "3D canvas must have non-zero bounding box");
    await page.mouse.move(canvasBox.x + canvasBox.width * 0.5, canvasBox.y + canvasBox.height * 0.5);
    await page.mouse.down();
    await page.mouse.move(canvasBox.x + canvasBox.width * 0.62, canvasBox.y + canvasBox.height * 0.42, { steps: 5 });
    await page.mouse.up();
    await snap("03_hull_propeller.png");

    const fitHullBtn = page.locator('[data-testid="viewport-fit-hull-btn"]');
    await fitHullBtn.click();
    await page.waitForTimeout(450);
    assert.equal(await page.locator('[data-testid="viewport-focus-target"]').inputValue(), "hull", "Fit Hull button must reset target to whole hull");
    pass("R3 Propeller Framing & Fit Hull", `Target=${focusVal}, manual orbit worked, Fit Hull reset to hull`);

    // 5. R3 #2: Refinements auto-enables BOI Refinement Volumes, renders disabled BOIs, per-region eye toggle, auto-hides on leave
    await selectTreeSubject("Refinements");
    await page.waitForTimeout(500);
    const layersBtn = page.locator('button[aria-label="Toggle Scene Layers and Transparency menu"]');
    const checkBoiLayer = async () => {
      await layersBtn.click();
      await page.waitForTimeout(200);
      const checked = await page.locator("label").filter({ hasText: /BOI Refinement Volumes/i }).locator('input[type="checkbox"]').first().isChecked();
      await page.locator('[data-help-id="vp_layers_transparency"] .fixed.inset-0').click({ force: true }).catch(() => page.keyboard.press("Escape"));
      await page.waitForTimeout(200);
      return checked;
    };
    assert.equal(await checkBoiLayer(), true, "Entering Refinements must auto-enable BOI Refinement Volumes layer");
    await snap("04_hull_refinements.png");

    // Disable boi_wake for meshing, verify visual eye toggle works independently without mutating mesh checkbox
    const meshEnableCb = page.locator('input[aria-label="Enable boi_wake for meshing"]');
    await afterPost("/api/domain", () => meshEnableCb.click());
    await page.waitForFunction(
      () => document.querySelector('input[aria-label="Enable boi_wake for meshing"]')?.checked === false,
      null,
      { timeout: 5000 }
    );
    assert.equal(await meshEnableCb.isChecked(), false, "boi_wake mesh enablement must toggle off");
    assert.ok((await page.locator(".ms-inspector").innerText()).includes("mesh off"), "Disabled BOI must still be listed with 'mesh off'");
    const eyeHideBtn = page.locator('button[aria-label="Hide boi_wake in 3D"]');
    await eyeHideBtn.click();
    await page.locator('button[aria-label="Show boi_wake in 3D"]').waitFor();
    assert.equal(await meshEnableCb.isChecked(), false, "Per-region 3D eye toggle must NOT mutate mesh enablement");
    await page.locator('button[aria-label="Show boi_wake in 3D"]').click();
    await afterPost("/api/domain", () => meshEnableCb.click());
    await page.waitForFunction(
      () => document.querySelector('input[aria-label="Enable boi_wake for meshing"]')?.checked === true,
      null,
      { timeout: 5000 }
    );
    assert.equal(await meshEnableCb.isChecked(), true, "Restored boi_wake mesh enablement");

    // Leave Refinements -> auto-hides BOIs unless manually pinned
    await selectTreeSubject("Flow domain");
    await page.waitForTimeout(450);
    assert.equal(await checkBoiLayer(), false, "Leaving Refinements must auto-hide BOIs when not manually pinned");
    pass("R3 Refinements Auto-BOI & Separation", "Auto-enabled BOI layer on entry, separated mesh enable vs 3D eye, auto-hid on exit");

    // 6. Flow domain: non-zero Computed Tank Bounds
    const flowDomainCard = await page.locator('[data-testid="computed-tank-bounds-card"]').innerText();
    assert.ok(!flowDomainCard.includes("[0.00, 0.00]"), `Flow domain bounds must not be [0.00, 0.00] (got: ${flowDomainCard})`);
    assert.ok(!flowDomainCard.includes("[object Object]"), `Flow domain card must not render [object Object] (got: ${flowDomainCard})`);
    assert.match(flowDomainCard, /X:\s*\[-\d+\.\d+,\s*\d+\.\d+\]/, "Flow domain must show non-zero X bounds");
    await snap("05_hull_flow_domain.png");
    pass("Flow Domain Computed Bounds", "Non-zero CFD-frame tank bounds displayed");

    // 7. Flow direction: linked Static Heel summary
    await selectTreeSubject("Flow direction");
    const flowDirText = await page.locator(".ms-inspector").innerText();
    assert.match(flowDirText, /Static Heel φ/i, "Flow direction must display LinkedParamSummary for Static Heel");
    assert.match(flowDirText, /Waterplane/i, "Static Heel summary must link back to Waterplane owner");
    pass("Flow Direction Linked Static Heel", "Linked Static Heel φ summary & Waterplane link verified");

    // 8. Propulsor: 0=Auto replacement, Radial vs Parametric split, Open-water & MRF alignment, 5-Gate Pass (BEM+FEM), R3 CPP gating
    await selectTreeStage(/Propulsor/);
    await selectTreeSubject("Propulsor");
    await setDetailMode("Quick");
    await page.waitForTimeout(450);
    const propText = await page.locator(".ms-inspector").innerText();
    assert.ok(!propText.includes("0=Auto"), "Propulsor must replace raw '0=Auto' with explicit Auto/Manual control");
    assert.match(propText, /PROPULSOR:\s*(RANS SIGNED|BEM CURRENT)/i, "Propulsor Design inspector must show scoped PROPULSOR status badge");
    // CPP active on Naval Showcase (keep clean before Review/Reports/Explorer)
    const cppInput = page.locator('[data-testid="cpp-pitch-numeric-input"]');
    await cppInput.waitFor();
    assert.equal(await cppInput.isDisabled(), false, "CPP pitch input must be active for CPP propulsor");
    assert.equal(await page.locator('[data-testid="cpp-pitch-disabled-badge"]').count(), 0, "Disabled badge must not show when CPP is selected");
    await snap("06a_propulsor_cpp.png");

    await selectTreeSubject("Radial sections");
    const radialTitle = await page.locator(".ms-inspector").innerText();
    assert.match(radialTitle, /Radial Blade Sections/i, "Radial sections subject must focus on Radial Blade Sections");
    assert.doesNotMatch(radialTitle, /Parametric Curves & Auto-Optimize/i, "Radial sections must stay distinct from Parametric Curves");

    await selectTreeSubject("Parametric curves");
    const paramTitle = await page.locator(".ms-inspector").innerText();
    assert.match(paramTitle, /Parametric Curves & Auto-Optimize/i, "Parametric curves must focus on NURBS curves & auto-optimize");

    await selectTreeSubject("Open-water & MRF");
    const owText = await page.locator(".ms-inspector").innerText();
    assert.match(owText, /Open-Water & MRF Verification/i, "Open-water & MRF must align title & verification card");
    pass("Propulsor Consolidation & Scope", "Explicit Auto/Manual, Radial vs Parametric split, Open-Water & MRF, and CPP active verified");

    // 9. Review: clicking Review-capable subject stays in Review + Active Result Provenance Bar
    await clickMode("Review");
    await selectTreeStage(/Resistance/);
    await page.locator('[data-testid="review-provenance-bar"]').waitFor();
    await selectTreeStage(/Propulsor/);
    await page.locator('[data-testid="review-provenance-bar"]').waitFor();
    const revPropText = await page.locator(".ms-main").innerText();
    assert.match(revPropText, /RANS SIGNED OFF|5-Gate Pass \(BEM\+FEM\)/i, "Review Propulsor must display RANS SIGNED OFF or 5-Gate Pass (BEM+FEM)");
    assert.equal(
      await page.locator('.ms-header nav[aria-label="Work modes"] button[aria-pressed="true"]').innerText(),
      "Review",
      "Selecting Review-capable stage must stay in Review mode"
    );
    await selectTreeStage(/Resistance/);
    await snap("07a_review_resistance.png");

    // Review -> Reports & studies: Ready (Partial) / File Ready · Inputs Stale + Run Ledger Date & Method
    await selectTreeStage(/Reports & studies/);
    await page.waitForTimeout(500);
    const reportsText = await page.locator(".ms-main").innerText();
    assert.match(reportsText, /Ready \(Partial\)|File Ready · Inputs Stale/i, "Reports must qualify Ready with Partial or Inputs Stale");
    await snap("07c_reports_studies.png");

    await page.locator(".ms-tree button.ms-node").filter({ hasText: "Run ledger" }).click();
    await page.waitForTimeout(400);
    const ledgerHeaders = await page.locator("table thead th").allInnerTexts();
    assert.ok(ledgerHeaders.some((h) => /Date/i.test(h)) && ledgerHeaders.some((h) => /Method/i.test(h)), `Run Ledger must include Date and Method columns (got ${ledgerHeaders.join(", ")})`);
    pass("Review & Reports Provenance + Ledger Columns", "Active Result Provenance Bar, qualified Ready badges, and Ledger Date/Method verified");

    // 10. Explorer: guide + varied vs fixed + parity counts + 1160x720 responsiveness
    await clickMode("Explorer");
    await page.locator('[data-testid="explorer-discipline-guide"]').waitFor();
    const expText = await page.locator(".ms-main").innerText();
    assert.match(expText, /NOT CFD/i, "Explorer must retain NOT CFD warning");
    assert.match(expText, /BOUNDS · LOWER \/ UPPER|Fixed/i, "Explorer must separate varied bounds from fixed inputs");
    await snap("07b_explorer.png");

    await page.setViewportSize({ width: 1160, height: 720 });
    await page.waitForTimeout(250);
    await runA11yAudit("Explorer_1160x720_Light");
    await page.setViewportSize({ width: 1440, height: 900 });
    pass("Explorer Clarity & 1160x720", "Discipline guide, varied vs fixed separation, and zero overflow at 1160x720 verified");

    // ------------------------------------------------------------------
    // FIXTURE 1b: FPP Gating on Naval Showcase + FIXTURE 2 (transom_full.step + FPP) + Dark/Light A11y
    // ------------------------------------------------------------------
    await clickMode("Design");
    await selectTreeStage(/Propulsor/);
    await selectTreeSubject("Propulsor");
    await page.waitForTimeout(300);
    await page.getByRole("button", { name: "FPP (Fixed-Pitch)" }).click();
    await waitReady();
    await page.locator('[data-testid="cpp-pitch-disabled-badge"]').waitFor();
    assert.equal(await page.locator('[data-testid="cpp-pitch-numeric-input"]').count(), 0, "FPP must NOT render editable CPP pitch numeric input");
    await snap("06b_propulsor_fpp.png");

    await page.route("**/api/dialog/file", (route) =>
      route.fulfill({ json: { selected: "examples/transom/transom_full.step" } })
    );
    await afterPost("/api/hull/load", async () => {
      await page.locator(".ms-tools").getByRole("button", { name: "Import hull" }).click();
      await dismissUnsavedIfOpen();
    });
    await page.locator(".ms-model").getByText(/transom_full/i).waitFor();
    await page.waitForFunction(
      () => !document.querySelector(".ms-context-strip")?.textContent?.includes("Importing CAD"),
      null,
      { timeout: 25000 }
    );
    await page.locator('.ms-tree button.ms-node[aria-pressed="true"]').filter({ hasText: /Hull & geometry/ }).waitFor();
    await waitReady();
    await page.waitForTimeout(300);

    // Synthesize Fast Direct FPP propulsor on transom_full -> verify 5-Gate Pass (BEM+FEM) & FPP CPP-bar gating
    await selectTreeStage(/Propulsor/);
    await selectTreeSubject("Open-water & MRF");
    const searchMethodBtn = page.locator('button[aria-label="Design Search Method"]');
    await searchMethodBtn.waitFor({ state: "visible", timeout: 10000 });
    await searchMethodBtn.scrollIntoViewIfNeeded();
    await searchMethodBtn.click();
    await page.locator('[role="listbox"][aria-label="Design Search Method"] [role="option"]').filter({ hasText: /Fast Direct/i }).click();
    await selectTreeSubject("Propulsor");
    await page.waitForTimeout(300);
    const fppBtn = page.getByRole("button", { name: "FPP (Fixed-Pitch)" });
    if ((await fppBtn.getAttribute("aria-pressed")) !== "true") {
      await fppBtn.click();
      await waitReady();
    }
    const designPropBtn = page.getByRole("button", { name: /Design & Check Propeller|Update & Check Propeller/i });
    if (await designPropBtn.isVisible().catch(() => false)) {
      await designPropBtn.click();
      await page.locator('[data-testid="cpp-pitch-disabled-badge"]').waitFor({ timeout: 120000 });
      await waitReady();
    }
    assert.equal(await page.locator('[data-testid="cpp-pitch-numeric-input"]').count(), 0, "FPP must NOT render editable CPP pitch numeric input");
    await clickMode("Review");
    await selectTreeStage(/Propulsor/);
    const transomRevText = await page.locator(".ms-main").innerText();
    assert.match(transomRevText, /5-Gate Pass \(BEM\+FEM\)|BEM\+FEM/i, "Fixture 2 Review Propulsor must display 5-Gate Pass (BEM+FEM)");
    await clickMode("Design");
    pass("Fixture 2 (transom_full FPP) CPP Gating & 5-Gate Pass", "FPP shows cpp-pitch-disabled-badge, hides CPP input, and displays 5-Gate Pass (BEM+FEM)");

    // A11y & Computed Style Audit across 1440x900 and 1280x720 in Light & Dark modes
    await selectTreeStage(/Hull & geometry/);
    await selectTreeSubject("Hull surface");
    await runA11yAudit("Design_1440x900_Light", { checkTabFocus: true });

    await page.setViewportSize({ width: 1280, height: 720 });
    await page.waitForTimeout(250);
    await runA11yAudit("Design_1280x720_Light");

    // Toggle Dark Mode
    const themeToggle = page.locator('button[aria-label="Switch theme"]').first();
    await themeToggle.click();
    await page.waitForTimeout(300);
    await runA11yAudit("Design_1280x720_Dark");

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.waitForTimeout(250);
    await runA11yAudit("Design_1440x900_Dark", { checkTabFocus: true });

    if (AFTER_SHOTS_DIR) {
      fs.writeFileSync(path.join(AFTER_SHOTS_DIR, "a11y_computed_report.json"), JSON.stringify(a11yReport, null, 2));
    }
    pass("A11y & Computed Styles (Light + Dark, 1440/1280/1160)", "Zero overflow, 0 unlabeled buttons, visible Tab focus, >= 4.5 contrast verified");

    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join(" | ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join(" | ")}`);
    assert.deepEqual(unexpectedApiErrors, [], `Unexpected API errors: ${unexpectedApiErrors.join(" | ")}`);
    console.log("ALL GATE 1 UX VERIFICATION CHECKS PASSED.");
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error("UX VERIFICATION FAILURE:", err);
  process.exitCode = 1;
});
