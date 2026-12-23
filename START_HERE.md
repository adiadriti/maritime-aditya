# Adriti Maritime Studio 0.46.0 · Windows engineering preview

[Solver recovery](docs/RECOVERY.md) · [Design exploration and optimisation](docs/OPTIMISATION.md)

Place the matching Setup executable and ZIP in one folder. Run Setup, then open the installed folder. For portable use, extract the complete folder to a short, writable local path such as `C:\Marine\MaritimeStudio`. Start **Adriti_Maritime_Studio.exe** or double-click **Launch_Client_Demo.bat**. Keep the executable beside its folders. This unsigned preview is for engineering evaluation.

## Workstation setup

- Use 64-bit Windows with the Microsoft Edge WebView2 runtime and Visual C++ x64 runtime installed. For disconnected deployment, stage WebView2 ahead of time. The included small WebView2 bootstrap requires internet on machines lacking the runtime.
- The offline build includes Python 3.12, the local wheelhouse and 50 saved HDF5 files. Initial Python setup can take several minutes. After installing the libraries, the launcher allows up to six minutes for the local service and reports progress every 15 seconds. The online build needs internet during setup and omits the large solver checkpoints. Its processed demo views remain available.
- Fluent is a separate installation requiring a license. The estimate, experiments and file review work without starting Fluent. Use the **System** button to inspect your installation. Avoid online upgrade on a controlled or disconnected workstation.
- Work on a copy of a demonstration before running a solver. Open only trusted project archives and geometry. The API binds to loopback. The desktop uses the current Windows account for files and processes.

## First resistance comparison

1. In **Design**, use **Import hull** to open a STEP, IGES or mesh file. The full Wigley example is in `examples\wigley\wigley_full.step`. Check dimensions, orientation, water density, model scale and speed. An automatically proposed operating point needs review.
2. Edit draft and press Enter. Try 0.16 m and 0.17 m for the bundled 3 m Wigley hull. Use **Advanced** for loading, centre of gravity, appendages, boundaries and refinement. Select mesh quality and **Preview mesh sizing**. The preview estimates cell layout. Only a generated mesh can establish actual quality.
3. Run **Checks**, read the dock and continue to **Solve**. Choose **Estimate resistance** for an empirical speed curve. This does not consume a solver license or depend on the selected CFD mesh. **Run Fluent** is a separate, licensed pipeline.
4. In **Review**, inspect each operating point and any regression warnings. Return to **Design** and change the draft. Estimate again, select runs to overlay, then **Export CSV**. Run 1 is the reference for the percentage difference. Export before closing the window. These quick comparisons are session data.
5. Save the project with Ctrl+S. Use the results option to include saved solver data where available.

## Propellers and experiments

**Propulsor** offers new geometry synthesis and existing geometry or table import. After import use **Rate fixed propeller** to evaluate the same blade at a new speed or leave RPM blank to seek thrust balance. Quantities are per shaft. A measured curve describes performance, while a displayed reconstruction from a table remains approximate. Review thrust residual, panel sensitivity and engine limits before using a result in self-propulsion.

In **Explorer**, select the discipline, axes, budget, seed and sampling method. Trials use a snapshot and do not change the active design. Review rejected points and warnings before comparing the Pareto set. Use the experiment history to reopen saved studies from the current working folder. An adaptive trial is always evaluated with the selected screening calculation. Interpolation is separately labelled and can decline a prediction.

## Reports and engineering limits

Use Reports & studies to export the active project's results. New integrated reports and their index are stored separately from reports saved by earlier builds. Review the run conditions, warnings and uncertainty before applying a result. This preview is intended for engineering evaluation. Light-load propeller thrust and bollard performance require independent checks before use in design decisions.

F fits the scene, F11 toggles presentation, F1 opens help, Ctrl+K opens the command palette, Ctrl+1 through Ctrl+6 select a discipline and Ctrl+O opens a project.
