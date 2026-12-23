"""
hullres — Hull resistance automation suite built on PyAnsys
===========================================================

Geometry  : PyAnsys Geometry (ansys-geometry-core)  -> ``geometry_pygeometry``
Meshing   : PyFluent meshing mode, Watertight workflow -> ``meshing_pyfluent``
Solver    : PyFluent solver settings API (VOF, open channel, SST) -> ``solver_pyfluent``
Post      : PyFluent field data / reduction / graphics + PyFluent-Visualization -> ``post_pyfluent``
Progress  : live stage / iteration / residual / convergence reporting, stop and terminate -> ``progress``, ``convergence``
Reports   : Adriti-style PDF (``report_pdf``) and the interactive HTML report with the CFD solution in 3-D (``report_html``)
Hydro     : trimesh based hydrostatics and waterline search (NAPA HYD-style output) -> ``hydrostatics``
Theory    : ITTC-57, Holtrop-Mennen (1984), ITTC-78 extrapolation -> ``naval_arch``

The reference case is the Ansys "Free Surface Flow Around a Wigley Hull" workshop
(Fluent 2023 R2): half-domain VOF, open-channel pressure-inlet/outlet, SST,
poly-hexcore mesh with uniform prism layers around the free surface, coupled
pseudo-transient solver.  Every setting of that workshop is reproduced here and
made parametric in the hull length, draft and speed.

Adriti Techno Engineering — WDB (Warship Design Bureau) still-water resistance demo.
"""

__version__ = "0.46.0"
