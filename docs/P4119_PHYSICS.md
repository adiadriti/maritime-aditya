# P4119 reference geometry and test conditions

The workshop specification supports the current finite trailing edge, chord-normal offsets and symmetric hub ends. The source does not warrant changing pitch, camber, rotation or the high-advance reference coefficients to close a simulation gap.

## Blade definition

[Koyama, 20th ITTC Propulsor Committee workshop, Appendix A, Tables 1.1.1(a–c)](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=62) supplies the radial proportions and the suction and pressure ordinates in inches. The tables give both surfaces against one fraction of chord. The footnotes identify the nose-to-tail line as their datum.

The interpretation can be checked numerically. At the 15 listed radii and 17 fractions of chord, multiply the returned upper and lower ordinates from `section_offsets` by the local chord in inches. Across the resulting 510 source values, the maximum absolute discrepancy is 0.000073 inch and the root-mean-square discrepancy is 0.000027 inch. The table itself prints four decimal places.

As a countercheck, rotating the same half-thickness vectors around the camber-line normal and resampling at the original chord fractions produces a maximum interior discrepancy of 0.00747 inch. Near the root the difference is visible even in the first few decimal places.

| At r/R = 0.20 and x/c = 0.01 | Upper, inch | Lower, inch |
|---|---:|---:|
| Table 1.1.1(b) | 0.0780 | −0.0697 |
| Current chord-normal profile | 0.07800 | −0.06972 |
| Thickness applied normal to camber | 0.08450 | −0.06383 |

The upper surface faces upstream on this right-hand propeller. With positive axial distance downstream and positive polar angle from +z toward +y, the shaft vector is −2πn along x. At fixed chord fraction the pressure face lies downstream of the suction face. The reference places the mid-chord of the pitch line in the reference plane, with zero skew and rake.

## Hub

[Appendix A, Figure 1.1.2](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=71) gives a cylindrical barrel of radius 0.200R extending 0.292R either side of the disk. Each end is a half-ellipsoid of axial extent 0.400R. In diameter units the barrel half-length is 0.146D and each cap is 0.200D long. These proportions apply to the prescribed calculation geometry. The drawing alone does not establish the exact shaft, hub fairing or tare correction of every tank experiment.

## Which experiment

[Table 1.3.1](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=69) gives KT = 0.034 and 10KQ = 0.106 at J = 1.100. The printed efficiency of 0.575 differs from 0.56155 calculated from those two coefficients. Preserve both figures and their respective origins. There is no basis in that table for solving backwards from the printed efficiency to replace either measured coefficient.

[Figure 1.3.1](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=72) labels the open-water curve at a Reynolds number of one million. [The workshop conditions](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=60) specify 10 revolutions per second at J = 0.833 and 1.100. For the current model water, evaluating Re at 0.7R from chord and resultant incident velocity gives approximately 0.964, 1.005 and 1.051 million at J = 0.500, 0.833 and 1.100. Holding speed constant does not keep Re exactly fixed.

The [22nd ITTC report, Table 7.2 and surrounding discussion](https://ittc.info/media/1492/propulsion-committee.pdf#page=24) distinguishes open-water towing tests from the separate tunnel velocity measurements. The latter involved two roughened blades and measurements from the smooth blade. The tunnel preparation does not establish the surface treatment for the earlier open-water coefficient curve.

## Interpreting model differences

[Sánchez-Caja, VTT, Table 2](https://cris.vtt.fi/files/52893683/grenvtt8.pdf) reports a change from KT = 0.013 to 0.0203 between two grids at J = 1.100, while the corresponding pair at J = 0.833 is 0.140 and 0.144. This is independent evidence of sensitivity under light loading. The study used a different numerical model and Reynolds-scaled fluid conditions.

[Baltazar, Melo and Rijpkema, Table 3](https://upcommons.upc.edu/bitstream/handle/2117/330016/Marine-2019-39_Analysis%20of%20the%20blade%20boundary.pdf#page=8) show that introducing transition at design loading changes both pressure and friction. Thrust increased and torque decreased relative to fully turbulent SST in their calculations. That result cannot predict the sign or magnitude of either correction at J = 1.100. A controlled comparison needs consistent geometry, resolved wall layers, common loading points and separately documented inlet turbulence conditions.
