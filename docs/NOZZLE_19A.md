# Ka 4-70 in a 19A nozzle

The series describes a four-bladed Kaplan propeller with broad tips. The
benchmark uses uniform pitch `P/D = 1.0`, diameter 240 mm, hub ratio 0.167
and nozzle length 120 mm. All dimensions below refer to model scale.

## What the evidence establishes

- [Oosterveld (1970), pp. 29–32, figures 19–20 and tables 3A–3B](https://repository.tudelft.nl/file/File_cbc42650-631d-40f7-aa29-89a0674e4059?preview=1#page=31)
  shows a **rounded, thick trailing edge** for the 19A. Figure 17 shows the
  earlier 19 with a sharp edge. The text under figure 20 specifies a 1 mm
  tip clearance for the open-water models. [DST report 2327, table 6.7](https://www.bmv.de/SharedDocs/DE/Anlage/G/forschungsprojekt-untersuchung-duesenpropeller-binnenschifffahrt.pdf?__blob=publicationFile#page=91)
  reports tests at 240 and 107 mm, with pitch ratio 1.0 and a gap of
  about 0.4% of propeller diameter. [Figures 6.42–6.44](https://www.bmv.de/SharedDocs/DE/Anlage/G/forschungsprojekt-untersuchung-duesenpropeller-binnenschifffahrt.pdf?__blob=publicationFile#page=98)
  compare the effects of 0.47% and 1.4% clearances on the computed flow
  and loads. Both rotor and nozzle thrust depend on the gap.
- [Schneekluth and Bertram (1998), drawing reproduced in figure 8](https://jsnak.org/xml/38741/38741.pdf#page=4)
  labels the end diameters as fractions of nozzle length, 5.57% at the
  inlet and 3.78% at the outlet. The straight exterior slopes at 8°49′.
  [A second reproduction, figure 2](https://www.dspace.espol.edu.ec/bitstream/123456789/1759/1/3498.pdf#page=2)
  gives the same dimensions.
- [Kuiper (1992), tables reproduced in appendices A–B](https://aaltodoc.aalto.fi/server/api/core/bitstreams/b686af84-158f-4552-a244-f16b673da5ad/content#page=88)
  gives the nozzle heights above the throat and the series blade offsets.
  Table A.1 lists two different heights at 100% length. Connecting those
  points directly makes a flat face 4.8 mm tall. A rounded cap cannot pass
  through both coordinates at the maximum axial extent.

## Section used for the rounded geometry

`hullres.blade.ka470_reference.rounded_nozzle_profile()` returns two arrays
of 176 coordinates `(x/D, r/D)`, starting at the inlet and following the
inner surface downstream. Connect the last point to the first. Subtract
0.25 from `x/D` to place the rotor on the origin. This centers the rotor
in the cylindrical throat, consistent with the drawing. The axial setting
is a reconstruction assumption.

The interpolation retains all nozzle coordinates through 95% of length.
The aft construction gives precedence to the dimensioned drawing over
the pair of end ordinates. The legacy `nozzle()` function still returns
the original table endpoints for comparison with prior calculations.

1. Use `s = x/L` and `h = (r − 121 mm)/L`. At the nose, interpolate both
   sides in `sqrt(s)` with opposite endpoint slopes of magnitude
   `sqrt(0.0557)`. The two curves share a vertical tangent and a 3.342 mm
   radius of curvature. Away from the nose they pass through the listed
   coordinates. The exterior becomes straight at `s = 0.05`.
2. The outlet arc has radius `0.0189 L = 2.268 mm`. Its center lies at
   `(s, h) = (0.9811, 0.04445476)`, one radius upstream of the end and
   one radius normal to the straight exterior. The outer contact occurs
   at `s = 0.983997`.
3. A quadratic continues the inner surface from `s = 0.95` with its local
   slope. Solve for tangency to the circle at `s = 0.987151`. The exact
   transition between the last stations is unpublished. The quadratic
   is a modeling choice. The analytic joins are tangent, and the sampled
   profile turns at most 8.12° between adjacent panels.
4. The throat radius is 121 mm between `s = 0.4` and `0.6`. The 120 mm
   tip radius leaves a minimum 1 mm radial gap. At this pitch the two tip
   edges project to `s ≈ 0.382` and `0.618`, just outside the cylindrical
   portion. The polyline therefore has about 1.02 mm radial clearance at
   those extremes. A faceted 3D mesh can introduce further differences.

## Rotor cross-checks

The developed chord uses the sum of the two arms in Oosterveld table 3A.
Both tip arms are 56.44% of the chord at 0.6R. Their sum is 112.88%, while
the printed total is 122.88%. The arm sum gives a tip chord of 0.388956D.
The later Ka 4-55 example in appendix B uses a slightly different tip factor
of 2.237, compared with 2.2226 from those arms. Integration of the source
planform from 0.167R yields an expanded area ratio of 0.69834. This includes
a short extrapolation inward from the first station at 0.2R. No adjustment
to force the nominal 0.70 was applied.

The developed mid-chord lies toward the leading edge at the root, with
skew −3.53° at 0.2R in the Studio convention. The arms become equal from
0.7R to the tip and the generator rake is zero. In table 3B the pressure
face offset is added to the section thickness to obtain the suction
ordinate. At 0.2R and 80% of the distance from maximum thickness toward
the trailing edge, 7.29% plus 38.23% gives 45.52% of maximum thickness,
matching appendix B. The source gives zero section thickness at the two
blade edges and a flat face from 0.6R outward. It does not fix a precise
blade edge radius, root fillet or fairing.

The focused tests in `tests/test_ka470_reference.py` verify the dimensions,
orientation, sampled contour, endpoint tangency and clearance. They provide
geometry checks only. An assessment of thrust or torque requires a separate
flow solution and comparison with the model-test series.
