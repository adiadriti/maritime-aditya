// Run against an isolated loopback test session. Only the native file picker is substituted.
const { chromium } = require("@playwright/test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { validationWorkspace } = require("./src/features.json");
const app = process.env.STUDIO_TEST_URL || "http://127.0.0.1:18765/";
assert.equal(new URL(app).hostname, "127.0.0.1");
(async () => {
  const browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    args: ["--enable-unsafe-swiftshader"],
  });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
    page.setDefaultTimeout(65000);
    page.on("pageerror", (err) => errors.push(err.message));
    page.on("request", (r) => {
      const route = new URL(r.url()).pathname;
      if (!validationWorkspace && /^\/api\/(studio\/(validation|qualification)|project\/(benchmarks|load_benchmark))$/.test(route)) {
        errors.push("Hidden validation request " + route);
      }
    });
    page.on("response", (r) => {
      if (r.status() >= 400 && r.url().includes("/api/")) errors.push(r.status() + " " + r.url());
    });
    const click = (name) => page.getByRole("button", { name, exact: true }).first().click();
    const snap = async (name) => {
      if (process.env.STUDIO_SHOTS) {
        await page.waitForTimeout(1250);
        await page.screenshot({ path: path.join(process.env.STUDIO_SHOTS, name + ".png") });
      }
    };
    const settling = () =>
      page.getByText("Ready", { exact: false }).filter({ visible: true }).last().waitFor({ timeout: 35000 });
    const after = async (endpoint, action) => {
      const done = page.waitForResponse((r) => r.url().endsWith(endpoint) && r.request().method() === "POST");
      await action();
      const r = await done;
      if (!r.ok()) throw new Error(endpoint + " " + (await r.text()));
      const s = await r.json();
      await page.waitForFunction(() => document.querySelector(".ms-footer")?.textContent.includes("Ready"));
      return s;
    };
    await page.goto(app);
    await page.locator(".ms-tree").waitFor();
    await page.locator("canvas").first().waitFor();
    const noValidation = async (scope) => {
      assert.doesNotMatch(await scope.innerText(),
        /(?:^|\n)Validation(?:\n|$)|Release qualification|CFD vs\.? EFD|EFD benchmarks|P4119|Ka 4-70|ITTC Standard Wigley Hull/i);
      assert.equal(await page.locator(".ms-validation, .ms-qualification, .ms-bench").count(), 0);
    };
    if (!validationWorkspace) {
      assert.deepEqual(await page.locator(".ms-header nav button").allTextContents(), ["Design", "Solve", "Review", "Explorer"]);
      await click("Demos");
      const demos = page.locator(".ms-menu.demos");
      await demos.getByText(/DTMB 5415/).waitFor();
      await noValidation(demos);
      await page.keyboard.press("Escape");
      await click("More tools");
      await click("Extended toolbar");
      const extended = page.locator(".ms-more");
      await extended.locator('button[data-help-id="ws_topbar_projects"]').click();
      await extended.getByText("Offline demonstrations", { exact: true }).waitFor();
      await noValidation(extended);
      await extended.locator(".fixed.inset-0").click({ position: { x: 970, y: 600 } });
      await click("Close extended toolbar");
      await page.keyboard.press("Control+k");
      await page.getByPlaceholder(/Type a studio command/).waitFor();
      await noValidation(page.locator("body"));
      await page.keyboard.press("Escape");
      await page.keyboard.press("F1");
      const help = page.locator('[data-help-sidebar-ignore="true"]');
      await help.getByText(/Studio Help, Terms/).waitFor();
      await noValidation(help);
      await page.keyboard.press("F1");
    }
    await snap("Design");
    await page.route("**/api/dialog/file", (route) =>
      route.fulfill({ json: { selected: "examples/wigley/wigley_full.step" } }),
    );
    const project = await after("/api/hull/load", () => click("Import hull"));
    assert.equal(project.project.hull_loaded, true);
    console.log("CAD import", project.project.hull_name);
    const edit = async (value) =>
      after("/api/hydro/update", async () => {
        const draft = page.getByLabel("Draft", { exact: true });
        await draft.fill(value);
        await draft.press("Enter");
      });
    const draft1 = await edit("0.16");
    assert.ok(Math.abs(draft1.hydro.draft - 0.16) < 0.0001);
    const m = await after("/api/domain/update", () => click("fine"));
    assert.equal(m.mesh_details.quality, "fine");
    const meshed = page.waitForResponse((r) => r.url().includes("/api/mesh/fluent_preview?"));
    await click("Preview mesh sizing");
    const preview = await meshed;
    assert.ok(preview.ok() && (await preview.body()).length > 256);
    await snap("Mesh");
    await click("Hide mesh sizing");
    const run = async (checks = false) => {
      await click("Solve");
      if (checks) {
        await click("Jobs");
        const recovery = page.locator(".ms-recovery[aria-busy=false]");
        await recovery.waitFor();
        assert.ok((await recovery.getByRole("status").innerText()).trim().length > 0);
        assert.equal(await recovery.getByRole("button", { name: /Resume/ }).count(), 0);
        await click("Properties");
        await page.locator(".ms-plan summary").click();
        const preview = await after("/api/studio/refinement/plan", () => click("Preview levels"));
        assert.equal(preview.levels.length, 4);
        assert.deepEqual(preview.levels.map((r) => r.enabled), [true, true, true, false]);
        await page.locator(".ms-plan-result").waitFor();
        assert.equal(await page.locator(".ms-plan-level").count(), 5);
        const apply = page.getByRole("button", { name: "Apply mesh plan" });
        assert.equal(await apply.isEnabled(), preview.can_apply);
        await page.getByLabel("Target GCI · %").fill("1.5");
        assert.equal(await apply.count(), 0, "Changing inputs must discard a mesh preview");
        await page.locator(".ms-plan summary").click();
      }
      await click("Estimate resistance");
      await page.locator(".ms-results").waitFor();
    };
    await run(true);
    await click("Design");
    await edit("0.17");
    await run();
    const rows = page.locator(".ms-results tbody tr");
    assert.ok((await rows.count()) >= 2);
    await snap("Review");
    const download = page.waitForEvent("download");
    await click("Export CSV");
    const file = await download;
    const csv = await fs.readFile(await file.path(), "utf8");
    assert.ok(csv.includes("0.16") && csv.includes("0.17") && csv.includes("Empirical"));
    console.log("Resistance comparison", await rows.count(), "CSV lines", csv.split("\n").length);
    await click("Explorer");
    await page.getByLabel("Discipline", { exact: true }).selectOption("design");
    await page.getByLabel("Sampling method").selectOption("adaptive");
    await page.setViewportSize({ width: 1160, height: 720 });
    const runIsVisible = async () => {
      const box = await page.getByRole("button", { name: "Run experiment" }).boundingBox();
      assert.ok(box && box.x >= 0 && box.y > 0 && box.x + box.width <= 1160 && box.y + box.height <= 720);
      assert.equal(await page.locator(".ms-study-options").evaluate((e) => e.scrollWidth <= e.clientWidth), true);
    };
    await runIsVisible();
    await page.getByLabel("Point budget").fill("48");
    await page.getByLabel("Minimum KT").fill("0.12");
    await runIsVisible();
    const study = await after("/api/studio/explore", () => click("Run experiment"));
    assert.equal(study.request.secondary_min, 0.12);
    assert.equal(study.rows.length, 48);
    assert.ok(study.rows.some((r) => r.phase === "adaptive"));
    assert.ok(study.gp?.prediction_enabled && study.gp.calibration >= 9);
    assert.ok(study.advice.next && study.advice.eligible > 0);
    await page.locator(".ms-chart").waitFor();
    await runIsVisible();
    await snap("ExplorerCompact");
    await page.setViewportSize({ width: 1440, height: 900 });
    await snap("Explorer");
    assert.equal(await page.locator(".ms-lab tbody tr").count(), study.rows.length);
    const fit = study.rows.findIndex((r) => r.role === "fit") + 1;
    assert.ok(fit > 0);
    await click("Select trial " + fit);
    await page.locator(".ms-predict summary").click();
    await click("Load suggestion");
    const prediction = page.locator(".ms-predict");
    assert.equal(Number(await prediction.locator("input").first().inputValue()), study.advice.next.a);
    await click("Use trial " + fit);
    await click("Estimate");
    await prediction.getByText("90% calibrated model interval").waitFor();
    console.log("Prediction", await prediction.getByRole("status").textContent());
    await click("Design");
    await click("Explorer");
    await page.getByLabel("Study history").selectOption({ index: 1 });
    await page.locator(".ms-chart").waitFor();
    assert.equal(await page.locator(".ms-lab tbody tr").count(), study.rows.length);
    assert.equal(Number(await page.getByLabel("Minimum KT").inputValue()), 0.12);
    if (validationWorkspace) {
      const qualification = page.waitForResponse((r) =>
        new URL(r.url()).pathname === "/api/studio/qualification" && r.ok());
      const evidence = page.waitForResponse((r) =>
        new URL(r.url()).pathname === "/api/studio/validation" && r.ok());
      await click("Validation");
      const { benchmarks } = await (await evidence).json();
      await page.locator(".ms-bench").first().waitFor();
      const gate = await (await qualification).json();
      await page.locator(".ms-qualification-status strong").waitFor();
      await snap("Validation");
      await page.locator(".ms-qualification summary").click();
      assert.equal(await page.locator(".ms-qualification li").count(), gate.checks.length);
      assert.equal(await page.locator(".ms-qualification-status strong").textContent(), gate.status);
      await page.getByLabel(/Show open checks only/).check();
      assert.equal(await page.locator(".ms-qualification li").count(), gate.checks.filter((c) => c.status !== "PASS").length);
      const markdown = page.waitForEvent("download");
      await click("Save report");
      assert.equal(await fs.readFile(await (await markdown).path(), "utf8"), gate.report);
      await page.locator(".ms-qualification summary").click();
      assert.equal(await page.locator(".ms-bench").count(), 3);
      for (const [index, expected] of [[1, "28.29"], [2, "2.36"]]) {
        await page.locator(".ms-bench").nth(index).click();
        const entry = benchmarks[index];
        const history = page.getByRole("group", { name: "Dataset history" });
        const selector = page.getByLabel("Select dataset", { exact: true });
        const latest = entry.comparisons.at(-1);
        const prefix = index === 2 ? "Ka" : "P4119";
        assert.equal(await history.locator("button").count(), 1 + entry.comparisons.length);
        assert.equal(await selector.inputValue(), latest.label);
        await snap(prefix + "Rerun");
        const diagnostics = page.locator(".ms-diagnostics:not(.ms-grid-study)");
        const results = page.getByRole("region", { name: "Benchmark point results" });
        const exceptions = page.getByRole("button", { name: /^Exceptions/ });
        let checkedScopedCsv = false;
        for (const run of entry.comparisons.filter((c) => c.label !== "Reference audit")) {
          await selector.selectOption(run.label);
          const active = history.locator("button[aria-pressed=true]");
          assert.equal(await active.locator("b").innerText(), run.label);
          const keys = Object.keys(run.monitor_summary ?? {}).sort((a,b) => Number(a) - Number(b));
          if (keys.length === 1) {
            assert.ok((await active.innerText()).includes("J = " + Number(keys[0]).toFixed(3)));
          }
          const evaluated = run.points.filter((p) => Number.isFinite(p.error_pct)).length;
          assert.equal(await active.locator("small").textContent(), evaluated + "/" + run.points.length + " points");
          assert.deepEqual(await results.locator("tbody tr td:last-child").allTextContents(),
            run.points.map((p) => p.verdict));
          if (run.scoped_condition || run.points.some((p) => p.verdict === "MISSING")) {
            const failures = run.points.filter((p) => p.verdict !== "PASS");
            assert.ok((await exceptions.innerText()).includes("(" + failures.length + ")"));
            await exceptions.click();
            assert.deepEqual(await results.locator("tbody tr td:last-child").allTextContents(),
              failures.map((p) => p.verdict));
            await exceptions.click();
          }
          if (run.scoped_condition) {
            assert.deepEqual(await results.locator("tbody td:first-child").allTextContents(),
              run.points.map(() => run.scoped_condition));
            if (!checkedScopedCsv) {
              const exported = page.waitForEvent("download");
              await click("Export CSV");
              const contents = await fs.readFile(await (await exported).path(), "utf8");
              const baseline = [...contents.matchAll(/^"Original","[^"]*","([^"]*)"/gm)];
              assert.deepEqual(baseline.map((m) => m[1]), run.points.map(() => run.scoped_condition));
              checkedScopedCsv = true;
            }
          }
          if (!keys.length && !run.checkpoint) continue;
          await diagnostics.locator("summary").click();
          const monitors = diagnostics.getByRole("table", {name:"Monitor values by advance ratio"});
          assert.deepEqual(await monitors.locator("tbody th").allTextContents(), keys);
          const walls = diagnostics.getByRole("table", {name:"Wall y plus at the final checkpoint"});
          assert.equal(await walls.locator("tbody tr").count(), Object.keys(run.checkpoint?.walls ?? {}).length);
          if (run === latest) {
            if (run.checkpoint) await walls.scrollIntoViewIfNeeded();
            await snap(prefix + "Diagnostics");
          }
          await diagnostics.locator("summary").click();
        }
        const studies = ["refinement", "structured_refinement", "extended_refinement"].filter((key) => entry[key]);
        assert.equal(await page.locator(".ms-grid-study").count(), studies.length);
        for (const key of studies) {
          const study = entry[key];
          const family = key === "refinement" ? "" : key === "extended_refinement" ? "Extended blade"
            : entry.code === "MARIN_KA470_19A" ? "Structured duct" : "Structured blade";
          const grids = page.locator('.ms-grid-study[data-study="' + key + '"]');
          assert.equal(await grids.locator("summary strong").textContent(),
            family ? "Grid convergence · " + family : "Grid convergence");
          if (key === "extended_refinement") {
            assert.equal(entry.code, "DTMB_P4119");
            assert.deepEqual(study.rows.map((row) => row.j), [1.1, 1.1, 1.1]);
            assert.equal(study.levels.length, 3);
            for (const level of study.levels) {
              assert.ok(!entry.structured_refinement.levels.some((initial) => initial.source === level.source));
              const run = entry.comparisons.find((sample) => sample.source === level.source);
              assert.ok(run?.scoped_condition && run.checkpoint);
              const count = await page.evaluate((n) => n.toLocaleString(), run.checkpoint.solver_iteration);
              assert.ok((await grids.locator("summary").textContent()).includes(count + " iterations"));
            }
          }
          await grids.locator("summary").click();
          const box = grids.getByRole("region", {name:/Grid convergence.*results/});
          assert.deepEqual(await box.locator("tbody td:first-child").allTextContents(),
            study.rows.map((row) => row.j.toFixed(3)));
          for (const [i, level] of study.levels.entries()) {
            const label = await grids.locator(".ms-grid-levels > div").nth(i).innerText();
            assert.ok(label.includes("×" + level.copies));
            const match = entry.comparisons.find((run) => run.source === level.source);
            if (match) {
              assert.ok(label.includes(match.label));
              const option = await selector.locator('option[value="' + match.label + '"]').textContent();
              assert.ok(option.includes(level.label));
              if (family) assert.ok(option.includes(family));
            }
          }
          await box.scrollIntoViewIfNeeded();
          await snap(prefix + (key === "extended_refinement" ? "ExtendedGrids" : family ? "StructuredGrids" : "Grids"));
          await grids.locator("summary").click();
        }
        const audit = history.getByRole("button", { name: /Reference audit/ });
        await audit.click();
        assert.ok((await audit.innerText()).includes(expected));
        await page.getByText("Geometry differs", { exact: true }).waitFor();
        await snap(index === 2 ? "KaReference" : "P4119Reference");
        await history.getByRole("button", { name: /Original/ }).click();
        assert.ok((await history.locator("button[aria-pressed=true]").innerText()).includes("FAIL"));
      }
    }
    await click("Design");
    await click("Switch theme");
    await page.setViewportSize({ width: 1160, height: 720 });
    await snap("Dark");
    assert.ok(await page.locator("html.dark").count());
    for (const name of ["Propulsor", "Self-propulsion", "Ship dynamics", "Reports & studies"]) {
      await click(name);
      await page.waitForTimeout(500);
      await page.locator(".ms-shell").waitFor();
    }
    if (!validationWorkspace) {
      await page.getByText("Engineering Dossiers", { exact: true }).waitFor();
      await noValidation(page.locator(".ms-shell"));
      assert.equal(await page.getByRole("button", { name: /Validation|Release qualification/ }).count(), 0);
      console.log("Validation hidden from navigation, demonstrations, tools, help, commands and reports.");
    }
    assert.deepEqual(errors, []);
    console.log("Verified Design → Solve → Review → CSV, adaptive DOE and all six stage views.");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
