"""Help topics: the glossary (terms of ship resistance, hydrostatics, propulsion and CFD)."""

G = "Glossary"


def T(id, title, keys, what, why, read, where="", related=()):
    return {"id": id, "group": G, "title": title, "keys": list(keys), "what": what, "why": why, "read": read, "where": where,
            "related": list(related)}


TOPICS = [
    # ------------------------------------------------------------------ resistance
    T("gl_still_water", "Still-water resistance", ["calm water", "towing", "R_T"],
      "The force that opposes a ship moving at steady speed through water without waves or wind. It is what a towing tank measures "
      "when it pulls a model at constant speed, and what this program computes.",
      "Resistance times speed is the power the propulsion must deliver, so it sets the engine size, the fuel bill and the speed a hull "
      "can reach.",
      "It grows steeply with speed: roughly with V² at low speed and faster once the hull makes large waves. Compare hulls through the "
      "coefficient C_T rather than through the force, because the force depends on the size.",
      related=["gl_ct", "gl_effective_power", "gl_fn"]),
    T("gl_ct", "C_T — total resistance coefficient", ["CT", "total", "coefficient", "drag coefficient"],
      "The total resistance made dimensionless: C_T = R_T / (½ ρ V² S), with ρ the water density, V the speed and S the wetted "
      "surface of the hull at rest.",
      "It lets you compare a 3 m model with a 200 m ship, or two hull forms of different size, on one scale.",
      "Typical values are 0.003 to 0.006 for models (Reynolds number around 10⁶ to 10⁷) and 0.0015 to 0.003 for ships. It falls "
      "slowly with size because friction falls with the Reynolds number, and it rises with the Froude number as waves grow. "
      "C_T = C_F + C_P in the CFD: friction plus pressure.",
      "Results page, card 'CFD coefficients (post stage)'; reports, section 'Resistance at the design speed'.",
      related=["gl_cf", "gl_cp_pressure", "gl_cr", "gl_wetted_surface"]),
    T("gl_cf", "C_F — frictional resistance coefficient", ["CF", "friction", "skin friction", "viscous"],
      "The part of the resistance that comes from water rubbing along the hull surface (the wall shear stress integrated over the "
      "wetted hull), divided by ½ ρ V² S.",
      "Friction is the larger part of the resistance of most ships at moderate speed (60 to 85 %), and it is the part CFD gets right "
      "only when the mesh next to the wall is sized properly.",
      "Compare it with the ITTC-57 line at the same Reynolds number: a hull's C_F is usually 2 to 10 % above the line. A C_F far "
      "below or above that points to a wrong y+ or too few prism layers.",
      related=["gl_ittc57", "gl_yplus", "gl_form_factor", "gl_re"]),
    T("gl_cp_pressure", "C_P — pressure resistance coefficient", ["CP", "pressure", "residuary"],
      "The part of the resistance that comes from pressure pushing on the hull surface, divided by ½ ρ V² S. It contains the wave "
      "resistance and the viscous pressure (form) resistance.",
      "It is the part that depends on the shape of the hull and on the Froude number, so it is what a designer changes by fairing the "
      "lines.",
      "At low Froude number it is a small fraction of C_T (10 to 25 %); at Fn 0.3 and above it can exceed the friction. It needs "
      "more iterations than C_F to settle, because it depends on the wave pattern.",
      related=["gl_cw", "gl_cr", "gl_wave_resistance"]),
    T("gl_cr", "C_R — residuary resistance coefficient", ["CR", "residual resistance", "Froude"],
      "What is left of C_T after an estimate of the friction is taken away: C_R = C_T − C_F. The program shows it with the CFD's own "
      "C_F; towing tanks take the friction from the ITTC-57 line instead.",
      "Froude's method of scaling a model test to the ship keeps C_R the same at equal Froude number, while the friction is "
      "recomputed for the ship's Reynolds number.",
      "Check which friction was subtracted before comparing two C_R values: the difference between the CFD's C_F and the ITTC line "
      "moves C_R by several per cent of C_T.",
      related=["gl_ct", "gl_cf", "gl_ittc57", "gl_ittc78"]),
    T("gl_cw", "C_W — wave resistance coefficient", ["CW", "wave making"],
      "The part of the resistance spent on making the wave pattern, as a coefficient. The program gives an estimate: "
      "C_W ≈ C_T − (1 + k) C_F, with C_T from the CFD, C_F from the ITTC-57 line and the form factor (1 + k) from Holtrop-Mennen.",
      "It is the part that can be cut most by changing the hull form (entrance angle, bulb, length).",
      "It is zero at very low speed and grows quickly above Fn 0.25. It has humps and hollows as the bow and stern wave systems "
      "reinforce or cancel. Treat the value as an estimate: it inherits the uncertainty of the form factor.",
      related=["gl_form_factor", "gl_wave_resistance", "gl_fn"]),
    T("gl_form_factor", "(1 + k) — form factor", ["k", "form", "viscous pressure"],
      "The ratio of the viscous resistance of the hull to the friction of a flat plate of the same length and area. A fuller hull "
      "has a larger k because the flow speeds up around it and the boundary layer thickens at the stern.",
      "It separates the viscous part of the resistance, which scales with the Reynolds number, from the wave part, which scales with "
      "the Froude number.",
      "Slender hulls: 1.05 to 1.15. Cargo ships: 1.15 to 1.30. Full tankers: up to 1.4. The program shows the Holtrop-Mennen "
      "estimate; it is a regression and can be off by 0.05 for unusual forms.",
      related=["gl_holtrop", "gl_cw", "gl_ittc78"]),
    T("gl_ittc57", "ITTC-57 friction line", ["ITTC 1957", "correlation line", "Schoenherr"],
      "The standard formula for the friction coefficient of a smooth surface: C_F = 0.075 / (log₁₀ Re − 2)². It was agreed by the "
      "International Towing Tank Conference in 1957.",
      "Every towing tank uses it to split a measured resistance into friction and the rest, so it is the common yardstick for the "
      "friction a CFD run computes.",
      "At Re 4·10⁶ it gives 0.0035; at Re 10⁹ it gives 0.0015. The CFD's C_F should be a few per cent above it.",
      related=["gl_cf", "gl_re"]),
    T("gl_holtrop", "Holtrop-Mennen method", ["empirical", "regression", "baseline", "Holtrop"],
      "A set of formulas fitted to hundreds of model tests that estimate the resistance of a ship from its main dimensions and form "
      "coefficients. The program evaluates it for every hull as a baseline.",
      "It gives a number to compare the CFD against when there is no experiment, in a fraction of a second.",
      "Expect agreement with the CFD within about 10 % for conventional displacement ships inside its range (0.55 < C_P < 0.85, "
      "3.9 < L/B < 15, Fn below about 0.4). The Wigley hull and very slender or very full forms are outside it. With a transom or a "
      "bulb found on the hull, their terms are included.",
      "Results page, rows 'Holtrop C_T' and 'Holtrop R_T'; the resistance curve.",
      related=["gl_form_factor", "gl_transom", "gl_bulbous_bow"]),
    T("gl_wave_resistance", "Wave-making resistance", ["waves", "Kelvin"],
      "The energy a ship spends on the waves it leaves behind. The bow pushes water up, the stern lets it fall, and both start wave "
      "trains that travel with the ship.",
      "At higher speeds it is the largest part of the resistance, and it limits the practical speed of a displacement hull to a "
      "Froude number of about 0.4.",
      "Look at the wave pattern view: a clean pattern inside the Kelvin wedge with a few crests along the hull is normal. Steep, "
      "breaking bow waves mean high wave resistance.",
      related=["gl_kelvin_wedge", "gl_wavelength", "gl_cw"]),
    T("gl_kelvin_wedge", "Kelvin wedge", ["19.47", "wake angle", "wave pattern"],
      "In deep water the waves of a ship stay inside a wedge of half angle 19.47° behind the bow, whatever the speed. Inside it are "
      "transverse waves (crests across the track) and diverging waves (crests fanning outwards).",
      "The fine mesh region has to cover the wedge near the hull, or the waves are smeared before they leave the hull.",
      "The wave pattern view draws the wedge from the stem. Waves outside it are numerical reflections or shallow-water effects.",
      related=["gl_wave_resistance", "gl_boi"]),
    T("gl_wavelength", "Transverse wavelength", ["lambda", "wave length"],
      "The distance between two crests of the waves that travel with the ship: λ = 2π V² / g. It depends only on the speed.",
      "The mesh at the free surface must resolve it: the program aims at about 33 cells per wavelength at the speed the mesh is sized for "
      "(the highest speed of the run), and makes the domain at least 1.5 wavelengths long behind the hull.",
      "At Fn 0.15 the wavelength is 14 % of the ship length; at Fn 0.27 it is 46 %; at Fn 0.40 it equals the ship length.",
      related=["gl_fn", "gl_boi", "gl_kelvin_wedge"]),
    T("gl_effective_power", "P_E — effective power", ["PE", "power", "towing power"],
      "The power needed to tow the hull at speed V: P_E = R_T · V.",
      "It is the starting point of the powering calculation: divide it by the propulsive efficiency (0.5 to 0.75) to get the power "
      "the engine must deliver to the propeller.",
      "Because R_T grows faster than V², the power grows faster than V³: a 10 % higher speed costs a third more power or more.",
      related=["gl_still_water", "gl_open_water_efficiency", "gl_hull_efficiency"]),
    # ------------------------------------------------------------------ numbers
    T("gl_fn", "Fn — Froude number", ["Froude", "speed-length"],
      "The speed made dimensionless with gravity and the waterline length: Fn = V / √(g L).",
      "Two geometrically similar hulls at the same Froude number make the same wave pattern, so it is the number that sets the wave "
      "resistance and the one a model test keeps equal to the ship's.",
      "Below 0.15: almost no waves. 0.15 to 0.25: cargo ships. 0.25 to 0.35: fast ships, waves matter. Above 0.4: the hull starts to "
      "climb its own bow wave and a displacement hull becomes inefficient.",
      "Waterline page, card 'Speed'.",
      related=["gl_wavelength", "gl_re", "gl_wave_resistance"]),
    T("gl_re", "Re — Reynolds number", ["Reynolds", "viscosity", "scale"],
      "The ratio of inertia to viscous forces: Re = V L / ν, with ν the kinematic viscosity of water (about 10⁻⁶ m²/s).",
      "It sets the friction coefficient and the thickness of the boundary layer, and it is what differs between a model and the "
      "ship: a model runs at Re 10⁶ to 10⁷, a ship at 10⁸ to 10⁹.",
      "The program uses it to size the first cell at the wall (y+) and to choose between model-scale and full-scale settings.",
      related=["gl_cf", "gl_yplus", "gl_model_full_scale"]),
    T("gl_model_full_scale", "Model scale and full scale", ["scale effect", "ship", "extrapolation"],
      "A model test or a model-scale CFD run uses a small copy of the ship at the same Froude number. The Reynolds number is then "
      "far lower than the ship's, so friction is relatively larger.",
      "Results at model scale cannot be multiplied up directly: the friction has to be recomputed for the ship.",
      "The program detects the scale from the length and the Reynolds number. Above a Reynolds number of 10⁷ it raises the target y+ (wall "
      "functions, up to 300 at 10⁹) and lets the prism layer count grow so the layers still reach the surface mesh size.",
      related=["gl_ittc78", "gl_re", "gl_yplus"]),
    T("gl_ittc78", "ITTC-78 extrapolation", ["model to ship", "performance prediction"],
      "The standard procedure for turning model resistance into ship resistance: keep the wave part, recompute the friction with the "
      "ITTC-57 line at the ship's Reynolds number using the form factor, and add allowances for roughness and air.",
      "It is how a towing tank reports the power of the real ship.",
      "The program applies it to the CFD result when post.ittc78_extrapolation is switched on in the configuration, with the scale "
      "factor and the roughness given there.",
      related=["gl_form_factor", "gl_correlation_allowance", "gl_model_full_scale"]),
    T("gl_correlation_allowance", "C_A — correlation allowance", ["CA", "roughness allowance"],
      "A small addition to the ship's resistance coefficient that covers hull roughness and the differences between model "
      "prediction and trials experience.",
      "Without it the predicted ship power is a few per cent too low.",
      "Typical values are 0.0002 to 0.0005. Holtrop-Mennen includes its own C_A unless it is switched off in the configuration.",
      related=["gl_ittc78", "gl_holtrop"]),
    # ------------------------------------------------------------------ hull form
    T("gl_displacement", "Displacement", ["mass", "volume", "tonnes"],
      "The mass of water the floating hull pushes aside, which equals the mass of the ship (Archimedes). The displaced volume is the "
      "volume of the hull below the waterline.",
      "It fixes the waterline: a heavier ship floats deeper. Resistance per tonne of displacement is a common measure of efficiency.",
      "You can set the waterline by the draught or by the displacement; the other follows from the hull shape.",
      "Waterline page, card 'Waterline'.",
      related=["gl_cb", "gl_wetted_surface"]),
    T("gl_cb", "C_B — block coefficient", ["CB", "fullness"],
      "The displaced volume divided by the box L × B × T around the underwater hull.",
      "It is the single number that says how full a hull is, and most empirical methods start from it.",
      "Fast, fine ships: 0.40 to 0.55. Cargo and container ships: 0.60 to 0.70. Tankers and bulk carriers: 0.80 to 0.87. The Wigley "
      "test hull has 0.444.",
      related=["gl_cp_prismatic", "gl_cm", "gl_cwp"]),
    T("gl_cp_prismatic", "C_P — prismatic coefficient", ["prismatic", "longitudinal"],
      "The displaced volume divided by the midship section area times the length. It says how the volume is spread along the "
      "length: low means concentrated amidships with fine ends.",
      "It governs the wave resistance: the best value depends on the Froude number.",
      "Typical values are 0.55 to 0.65 for fast ships and 0.75 to 0.85 for slow full ships. Do not confuse it with the pressure "
      "resistance coefficient, which is also written C_P.",
      related=["gl_cb", "gl_cm"]),
    T("gl_cm", "C_M — midship section coefficient", ["CM", "midship"],
      "The area of the midship section below the waterline divided by B × T.",
      "With C_B it fixes the prismatic coefficient: C_P = C_B / C_M.",
      "Cargo ships with a flat bottom and a small bilge radius have 0.97 to 0.99; yachts and the Wigley hull about 0.67.",
      related=["gl_cb", "gl_cp_prismatic"]),
    T("gl_cwp", "C_WP — waterplane coefficient", ["waterplane", "CWP"],
      "The area of the waterplane (the cut of the hull at the waterline) divided by L × B.",
      "A large waterplane gives stability and a stiff response to added weight.",
      "Typical values are 0.65 to 0.90. It enters the metacentric radius BM and the tonnes per centimetre immersion.",
      related=["gl_bm", "gl_cb"]),
    T("gl_wetted_surface", "Wetted surface S", ["WSA", "area"],
      "The area of the hull surface below the still waterline.",
      "It is the reference area of all resistance coefficients, and friction is proportional to it.",
      "The program integrates it from the hull mesh at rest. The actual wetted area under way differs by a per cent or so because "
      "of the waves along the hull; the results show both.",
      related=["gl_ct", "gl_cf"]),
    T("gl_lcb", "LCB — longitudinal centre of buoyancy", ["centre of buoyancy", "LCB"],
      "The fore-and-aft position of the centroid of the displaced volume, given in metres from midship, positive forward.",
      "The ship floats level only if its centre of gravity is above it. Its position also affects the wave resistance.",
      "It usually lies within 3 % of the length from midship: aft for fast ships, forward for full slow ships.",
      related=["gl_kb", "gl_lcf", "gl_sinkage_trim"]),
    T("gl_lcf", "LCF — centre of flotation", ["flotation", "waterplane centroid"],
      "The centroid of the waterplane area. The ship trims (pitches) about an axis through it.",
      "Adding a weight at the LCF sinks the ship without trimming it; the sinkage and trim estimate of the free hull is computed "
      "about it.",
      "It is given in metres from midship, positive forward, and usually lies a little aft of midship.",
      related=["gl_lcb", "gl_mct", "gl_sinkage_trim"]),
    T("gl_kb", "KB — centre of buoyancy above the keel", ["VCB", "vertical centre of buoyancy"],
      "The height of the centre of buoyancy above the keel.",
      "It is the first term of the metacentric height: KM = KB + BM.",
      "For ordinary hull forms it is 0.52 to 0.58 of the draught.",
      related=["gl_bm", "gl_gm"]),
    T("gl_bm", "BM — metacentric radius", ["BMT", "BML", "metacentre"],
      "The second moment of the waterplane area divided by the displaced volume: transverse (BM_T) about the centreline, "
      "longitudinal (BM_L) about the transverse axis through the LCF.",
      "It measures how far the centre of buoyancy moves sideways when the ship heels, which is what rights the ship.",
      "BM_T grows with the square of the beam. BM_L is of the order of the ship length, which is why ships are very stiff in trim.",
      related=["gl_kb", "gl_gm", "gl_cwp"]),
    T("gl_gm", "GM — metacentric height", ["stability", "GMT", "GML", "KG", "KM"],
      "The height of the metacentre M above the centre of gravity G: GM = KB + BM − KG. It is the measure of initial stability.",
      "A positive GM_T means the ship returns upright after a small heel; a negative one means it capsizes or lolls. GM_L governs "
      "trim.",
      "Seagoing ships have GM_T between 0.15 m and a few metres. For a model in a tank it only needs to be positive. The program "
      "needs the height of the centre of gravity (KG) to compute it.",
      "Waterline page, card 'Centre of gravity and stability'.",
      related=["gl_gz", "gl_bm", "gl_kb", "gl_kn"]),
    T("gl_gz", "GZ — righting arm", ["righting lever", "stability curve"],
      "The horizontal distance between the lines of action of weight and buoyancy when the ship is heeled by an angle φ. The "
      "righting moment is displacement × g × GZ.",
      "The curve of GZ against heel shows how much heel a ship survives: its maximum, the angle where it returns to zero (vanishing "
      "stability) and the area under it are the standard stability criteria.",
      "Near upright GZ ≈ GM · sin φ. The curve should rise, peak beyond 25 to 30° and stay positive to 50° or more. The angle at "
      "which the deck edge goes under marks the end of the steep rise.",
      related=["gl_gm", "gl_kn"]),
    T("gl_kn", "KN — cross curve of stability", ["cross curve"],
      "The righting arm measured from the keel instead of from the centre of gravity: KN = GZ + KG · sin φ. It depends only on the "
      "hull shape and the displacement.",
      "It is what can be computed when the height of the centre of gravity is not known.",
      "When KG is not given the program shows KN and labels it so. KN has no angle of vanishing stability; subtract KG · sin φ to "
      "get GZ for a given loading.",
      related=["gl_gz", "gl_gm"]),
    T("gl_mct", "MCT 1 cm — moment to change trim", ["trimming moment", "MCT"],
      "The moment about the transverse axis that changes the trim by one centimetre over the length: displacement × GM_L / (100 L).",
      "It turns a moment (a shifted weight, or the hydrodynamic moment of the flow) into a trim.",
      "The trim estimate of the free hull in the results uses the same stiffness, written as ρ g ∇ GM_L.",
      related=["gl_lcf", "gl_sinkage_trim", "gl_gm"]),
    T("gl_sinkage_trim", "Dynamic sinkage and trim", ["squat", "running attitude", "free model"],
      "Under way the pressure field of the flow pulls the hull down (sinkage) and rotates it (trim) compared with its position at "
      "rest.",
      "A free model in a tank takes this attitude; a CFD run with a fixed hull does not, which changes the resistance by a few per "
      "cent at higher Froude numbers.",
      "The program holds the hull fixed and estimates the sinkage and trim it would take from the computed vertical force and pitch "
      "moment. Typical sinkage is 0.1 to 0.3 % of the length at Fn 0.25 to 0.3. If the estimate is large, set that trim and "
      "displacement and run again.",
      "Results page, rows 'Sinkage est.' and 'Trim est.'; card 'Centre of gravity, stability and moments'.",
      related=["gl_lcf", "gl_mct"]),
    T("gl_transom", "Transom stern", ["flat stern", "transom", "immersed transom"],
      "A stern that ends in a flat face across the ship instead of coming to a point. Part of the face may be under water at rest "
      "(an immersed transom).",
      "At low speed the water follows the hull and swirls behind the immersed transom, which costs resistance. At high speed the "
      "flow breaks away cleanly at the lower edge and the transom runs dry.",
      "The transom Froude number Fn_T = V / √(g · immersion) tells which: below about 2.5 the transom is wet, above about 4.5 it is "
      "dry. A wet transom makes the drag oscillate. The program finds the transom, refines the mesh behind it and reports its force "
      "separately.",
      "Geometry page, card 'What the program found on this hull'.",
      related=["gl_holtrop", "gl_boi"]),
    T("gl_bulbous_bow", "Bulbous bow", ["bulb"],
      "A rounded body below the waterline ahead of the stem. Its own wave partly cancels the bow wave of the hull.",
      "It lowers the wave resistance at the design speed, by 5 to 15 % for suitable ships.",
      "The program detects a bulb from the immersed section area at the forward end of the waterline and includes it in the "
      "Holtrop-Mennen estimate and in the mesh sizing.",
      related=["gl_holtrop", "gl_wave_resistance"]),
    # ------------------------------------------------------------------ propulsion
    T("gl_wake_fraction", "w — wake fraction", ["Taylor wake", "wake"],
      "How much slower the water flows into the propeller than the ship moves: w = 1 − V_A / V, with V_A the mean inflow speed at "
      "the propeller.",
      "The propeller works in this slower water. A high wake recovers energy from the hull's boundary layer and raises the hull "
      "efficiency, but an uneven wake causes vibration and cavitation.",
      "Single-screw full ships: 0.30 to 0.45. Fine single-screw ships: 0.20 to 0.30. Twin-screw ships: 0.05 to 0.20. Model values "
      "are higher than ship values because the model's boundary layer is relatively thicker.",
      related=["gl_nominal_wake", "gl_hull_efficiency", "gl_advance_ratio"]),
    T("gl_axial_vorticity", "ω_x — axial vorticity", ["vorticity", "bilge vortex", "secondary flow", "swirl"],
      "How fast the water spins about an axis along the ship, ω_x = ∂w/∂y − ∂v/∂z, shown as ω_x L / V. Water that turns round the "
      "bilge from the bottom to the side rolls up into a pair of vortices that trail behind the hull.",
      "Bilge vortices carry energy away (part of the viscous resistance) and make the inflow to the propeller uneven.",
      "In the section views: patches of red and blue of equal size either side of the centre line are a vortex pair. Strong "
      "patches near the bilge that grow towards the stern mark a bilge vortex; values within a cell or two of the free surface "
      "are left out.",
      where="Results page, 'Results on the geometry': Axial vorticity in the transverse sections.",
      related=["res_flow", "gl_nominal_wake"]),
    T("gl_bl_thickness", "δ99 — boundary-layer thickness", ["boundary layer", "delta", "thickness", "velocity profile"],
      "The distance from the hull at which the water has regained 99 % of the speed it has just outside the boundary layer.",
      "The boundary layer is where friction acts; its growth along the hull sets the frictional resistance and the wake.",
      "The view compares δ99 with a flat plate of the same length (0.37 x Re_x^-0.2). Near the bow it is thinner than the plate, "
      "aft it is usually thicker because the hull narrows and the pressure rises. The profile points are the mesh cells along the "
      "normal, as Fluent stored them.",
      where="Results page, 'Results on the geometry': Boundary layer on the side.",
      related=["res_flow", "gl_cf"]),
    T("gl_wake_harmonics", "Wake harmonics", ["harmonics", "circumferential", "propeller inflow", "blade frequency"],
      "The axial velocity around a circle in the propeller disk split into waves of 1, 2, 3 ... cycles per turn; the amplitude of "
      "each is a harmonic of the wake.",
      "A blade passing through an uneven wake sees its load change every turn. The harmonics near the blade number drive the "
      "vibration and pressure pulses of the propeller.",
      "Given at 0.7 R in the caption of the propeller-disk view, as fractions of V. Small high-order harmonics mean a smooth inflow. "
      "This is the nominal wake (no propeller working).",
      where="Results page, 'Results on the geometry': Flow into the propeller disk.",
      related=["res_flow", "gl_nominal_wake"]),
    T("gl_nominal_wake", "w_n — nominal wake", ["nominal", "propeller plane", "wake survey"],
      "The wake fraction measured on the propeller plane without a propeller working. The program computes it: the area mean of "
      "1 − u/V over the propeller disk between the hub and the tip.",
      "It is the first information a propeller designer asks for, with its distribution over the radius and around the "
      "circumference.",
      "The effective wake with the propeller running is a little lower, because the propeller draws the flow in. Parts of the disk "
      "inside the hull or above the free surface are left out of the mean, and the program says how much was left out.",
      "Results page, card 'Nominal wake'; Domain & BOI page, card 'Propeller plane'.",
      related=["gl_wake_fraction"]),
    T("gl_thrust_deduction", "t — thrust deduction", ["thrust deduction fraction"],
      "A working propeller lowers the pressure on the stern, which adds resistance. The thrust must therefore exceed the towed "
      "resistance: T = R_T / (1 − t).",
      "It is one of the two factors of the hull efficiency.",
      "Typical values are 0.15 to 0.25 for single-screw ships and 0.05 to 0.15 for twin-screw ships. This program does not compute "
      "it: it needs a self-propulsion test or calculation.",
      related=["gl_hull_efficiency", "gl_kt"]),
    T("gl_kt", "K_T — thrust coefficient", ["KT", "thrust", "propeller"],
      "The propeller thrust made dimensionless: K_T = T / (ρ n² D⁴), with n the revolutions per second and D the diameter.",
      "With K_Q and J it describes a propeller completely in open water, independent of size and speed.",
      "It falls almost linearly as the advance ratio J rises, from 0.3 to 0.5 at J = 0 to zero near J = pitch ratio. It comes from "
      "an open-water test or a propeller calculation, not from this program; this program supplies the resistance and the wake that "
      "the propeller must be matched to.",
      related=["gl_kq", "gl_advance_ratio", "gl_open_water_efficiency"]),
    T("gl_kq", "K_Q — torque coefficient", ["KQ", "torque", "10KQ"],
      "The propeller torque made dimensionless: K_Q = Q / (ρ n² D⁵). It is usually plotted as 10 K_Q so that it fits on the same "
      "axis as K_T.",
      "It gives the power the propeller absorbs: P_D = 2π n Q.",
      "Typical 10 K_Q values are 0.15 to 0.5 over the working range. Like K_T it is a property of the propeller.",
      related=["gl_kt", "gl_open_water_efficiency"]),
    T("gl_advance_ratio", "J — advance ratio", ["advance coefficient"],
      "The distance the propeller advances through the water per revolution, in diameters: J = V_A / (n D), with "
      "V_A = V (1 − w).",
      "It is the working point of the propeller: K_T, K_Q and the efficiency are all read at the J where the thrust matches the "
      "requirement.",
      "Ship propellers work at J between 0.4 and 0.9. The wake fraction from this program is what turns the ship speed into V_A.",
      related=["gl_kt", "gl_wake_fraction"]),
    T("gl_open_water_efficiency", "η₀ — open-water efficiency", ["eta0", "propeller efficiency"],
      "The efficiency of the propeller alone in uniform flow: η₀ = (J / 2π) · K_T / K_Q.",
      "It is the largest loss in the powering chain.",
      "Good propellers reach 0.60 to 0.75 at their design point. Heavily loaded propellers (large thrust on a small diameter) are "
      "lower.",
      related=["gl_kt", "gl_kq", "gl_hull_efficiency"]),
    T("gl_hull_efficiency", "η_H — hull efficiency", ["etaH"],
      "The ratio of effective power to thrust power: η_H = (1 − t) / (1 − w).",
      "It collects the interaction between hull and propeller. It can exceed 1 because the propeller recovers energy from the wake.",
      "Single-screw ships: 1.0 to 1.25. Twin-screw ships: 0.95 to 1.05. The delivered power is P_D = P_E / (η_H η₀ η_R).",
      related=["gl_wake_fraction", "gl_thrust_deduction", "gl_relative_rotative", "gl_effective_power"]),
    T("gl_relative_rotative", "η_R — relative rotative efficiency", ["etaR"],
      "The ratio of the propeller's efficiency behind the ship to its efficiency in open water at the same thrust.",
      "It accounts for the uneven inflow behind the hull.",
      "It is close to 1: 0.98 to 1.05.",
      related=["gl_hull_efficiency"]),
    # ------------------------------------------------------------------ CFD
    T("gl_mesh", "Mesh and cells", ["grid", "cell count", "poly-hexcore"],
      "CFD divides the water and air around the hull into small cells and solves the flow equations in each. The mesh here is made "
      "by Fluent Meshing: thin prism layers on the hull and at the free surface, polyhedra near surfaces and hexahedra in the bulk.",
      "The answer can be no better than the mesh: too coarse and the waves and the boundary layer are smeared; too fine and the run "
      "takes days.",
      "A model-scale half-hull run typically uses 1 to 3 million cells. Check the minimum orthogonal quality (above 0.1) and judge "
      "the mesh by a refinement study.",
      related=["gl_prism_layers", "gl_boi", "gl_gci"]),
    T("gl_prism_layers", "Prism layers", ["inflation", "boundary layer mesh"],
      "Thin flat cells stacked on a surface, each a little thicker than the one below. They follow the surface and resolve the "
      "steep change of velocity next to it.",
      "The boundary layer on the hull carries all the friction, and the free surface is a sharp jump between water and air: both "
      "need cells much thinner than they are wide.",
      "On the hull the first layer height is set by the target y+; the stack should cover the boundary layer and end close to the "
      "surface mesh size (last layer 0.3 to 1 of the face size). At the free surface the band of layers should cover the wave "
      "height.",
      related=["gl_yplus", "gl_mesh", "gl_free_surface"]),
    T("gl_yplus", "y+ — wall distance of the first cell", ["yplus", "wall", "first cell"],
      "The height of the first cell at the wall measured in viscous units: y+ = y · u_τ / ν, with u_τ the friction velocity. It "
      "tells where in the boundary layer the first cell centre sits.",
      "The turbulence model treats the wall differently depending on it, and the computed friction is only right when y+ is in the "
      "range the wall treatment expects.",
      "Two ranges work: y+ around 1 or below (the flow is resolved down to the wall; needs many layers), or 30 to 300 (wall "
      "functions bridge the gap). Between 5 and 30 lies the buffer layer, which is best avoided. The program targets 50 at model "
      "scale and up to 300 at full scale, and reports how much of the wetted hull falls inside the band.",
      "Mesh page, card for the hull prism layers; Results page, card 'Wall y+'.",
      related=["gl_wall_functions", "gl_prism_layers", "gl_cf"]),
    T("gl_wall_functions", "Wall functions", ["log law", "wall treatment"],
      "Formulas that supply the velocity profile between the wall and the first cell from the known shape of a turbulent boundary "
      "layer (the logarithmic law), so that the mesh need not resolve it.",
      "They cut the number of cells near the wall by a large factor, which makes full-scale runs affordable.",
      "They are accurate for attached flow at y+ between 30 and a few hundred, and less so where the flow separates, such as behind "
      "a wet transom.",
      related=["gl_yplus", "gl_kw_sst"]),
    T("gl_kw_sst", "k-ω SST turbulence model", ["turbulence", "RANS", "SST"],
      "The flow around a ship is turbulent. The program solves the Reynolds-averaged equations, which describe the mean flow, with "
      "the k-ω SST model supplying the effect of the turbulence through two extra equations (k: turbulent energy; ω: its rate of "
      "dissipation).",
      "It is the standard model for ship hydrodynamics because it predicts boundary layers under adverse pressure, as at a stern, "
      "better than the k-ε models.",
      "Their residuals (k and omega) appear in the residual chart. Other models can be chosen in the advanced settings; leave the "
      "default unless you have a reason.",
      "Solve page, 'Advanced Fluent settings'.",
      related=["gl_residual", "gl_wall_functions"]),
    T("gl_vof", "VOF — volume of fluid", ["volume fraction", "two-phase", "open channel"],
      "The method that tracks the water surface. Every cell stores the fraction of its volume filled with water: 1 in water, 0 in "
      "air, in between at the surface.",
      "It lets the solver compute the waves as part of the solution, including steep and breaking ones.",
      "The free surface is where the fraction is 0.5. A sharp surface is one or two cells thick; a smeared one means the mesh at "
      "the surface is too coarse. The residual of this equation is called vf-water.",
      related=["gl_free_surface", "gl_prism_layers"]),
    T("gl_free_surface", "Free surface", ["water surface", "interface", "waves"],
      "The boundary between water and air. At rest it is the plane z = 0 of the CFD frame; under way it carries the waves.",
      "Its shape decides the wave resistance and the wetted area.",
      "The results show its elevation as the wave pattern, the wave cuts and the profile along the hull.",
      related=["gl_vof", "gl_cfd_frame", "gl_wave_resistance"]),
    T("gl_residual", "Residuals", ["convergence", "scaled residual", "continuity"],
      "For each equation (mass, three momentum components, k, ω, volume fraction) the residual measures how far the current "
      "solution is from satisfying it, summed over all cells and scaled. Fluent prints them every iteration.",
      "Falling residuals show that the iteration is converging to a solution of the discrete equations.",
      "They should fall by two to three orders of magnitude and then level off. The usual target is 10⁻³. With a free surface the "
      "continuity residual often stalls just above it while the forces are already steady, which is why the program also checks the "
      "drag directly.",
      "Solve page, progress card and residual chart.",
      related=["gl_iteration", "gl_pseudo_transient"]),
    T("gl_iteration", "Iterations", ["iterate", "steps"],
      "The solver starts from a guess and improves it step by step. Each step is an iteration.",
      "A resistance run needs thousands of them, because the wave pattern takes time to form and settle.",
      "The demo case needs about 2000 to 3000. The run can be set to stop by itself once the convergence checks hold.",
      related=["gl_residual", "gl_pseudo_transient"]),
    T("gl_pseudo_transient", "Pseudo-transient solution", ["time scale factor", "steady", "coupled"],
      "A way to reach a steady solution by marching through an artificial time. The time-scale factor sets the size of the step.",
      "A larger step converges in fewer iterations but can become unstable; a smaller one is safer and slower.",
      "The default factor is 0.1. Halve it if the solve diverges. The drag often oscillates with a period of a few hundred "
      "iterations: that is the wave system sloshing in pseudo time, and its mean is the answer.",
      "Solve page.",
      related=["gl_iteration", "gl_residual"]),
    T("gl_boi", "BOI — body of influence", ["refinement box", "local sizing"],
      "A box or other simple shape placed in the domain inside which the mesh is made finer. It is not a physical body.",
      "It puts small cells where the flow needs them (around the hull, in the waves, behind a transom, at the propeller) without "
      "refining the whole domain.",
      "The program creates the wave-zone box itself and, for a transom stern, one behind the transom and one around the propeller "
      "disk. You can add your own.",
      "Domain & BOI page.",
      related=["gl_mesh", "gl_kelvin_wedge", "gl_wavelength"]),
    T("gl_gci", "GCI — grid convergence index", ["mesh study", "Richardson", "refinement", "uncertainty"],
      "An estimate of the error that the mesh leaves in a result, obtained by solving on three meshes (coarse, medium, fine) and "
      "extrapolating to zero cell size by Richardson's method.",
      "It is the accepted way to state the numerical uncertainty of a CFD result.",
      "A GCI of 1 to 3 % on C_T on the fine mesh is good. The observed order p should be between 1 and 2; values far outside or "
      "results that do not change monotonically mean the meshes are not in the asymptotic range, and the estimate is unreliable.",
      "Mesh page, refinement study; Results page, refinement table.",
      related=["gl_mesh"]),
    T("gl_half_domain", "Half and full domain", ["symmetry", "midplane"],
      "A ship moving straight ahead and upright has a flow that is the same on both sides, so only one side needs to be computed, "
      "with a symmetry plane on the centreline.",
      "It halves the number of cells and the run time.",
      "Use the full domain only when the flow is not symmetric: with heel, with a drift angle, or for an asymmetric hull. Forces of "
      "a half domain are doubled automatically.",
      "Domain & BOI page.",
      related=["gl_mesh"]),
    T("gl_cfd_frame", "CFD frame of reference", ["coordinates", "axes", "origin"],
      "The coordinate system of the computation: x along the ship pointing aft (the bow is at −x and the water flows in +x), y to "
      "starboard, z up, with the origin at midship on the still waterline.",
      "Every position in the results, the BOIs and the propeller plane is given in it.",
      "The hull file may use any axes and origin; you tell the program which axis points from stern to bow and which points up, and "
      "it moves the hull into this frame.",
      "Geometry page, card 'Orientation and units'.",
      related=["gl_free_surface"]),
]
