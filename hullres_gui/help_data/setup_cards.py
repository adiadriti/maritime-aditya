"""Card '?' help items for Setup pages: Geometry, Waterline, Domain & BOI, and Boundaries."""

from __future__ import annotations

SETUP_CARD_TOPIC: dict[str, str] = {
    'HULL FILE': 'geo_file',
    'ORIENTATION AND UNITS': 'geo_orientation',
    'DIMENSIONS (AS LOADED)': 'geo_dims',
    'WHAT THE PROGRAM FOUND ON THIS HULL': 'geo_found',
    'WATERLINE': 'wl_draft',
    'SPEED': 'wl_speed',
    'HYDROSTATICS AT THIS WATERLINE': 'wl_hydro_table',
    'CENTRE OF GRAVITY AND STABILITY': 'wl_cg',
    'SYMMETRY: HALF OR FULL HULL BODY': 'dom_symmetry',
    'DOMAIN EXTENTS': 'dom_extents',
    'BODIES OF INFLUENCE': 'dom_boi',
    'SELECTED BOI': 'dom_boi',
    'PROPELLER PLANE (NOMINAL WAKE)': 'dom_propeller',
    'SELECTED FACE': 'bnd_types',
    'ALL FACES': 'bnd_groups',
}

SETUP_ITEMS: dict[str, list[tuple[str, str, str]]] = {
    'HULL FILE': [
        ('OPEN HULL…', '',
         'Opens a file dialog to choose the hull geometry: a STEP solid (preferred, because its faces stay separate and can be '
         'picked and named) or a closed STL surface. The file may hold the whole hull or one half cut on the centre plane.'),
        ('RELOAD', '',
         'Reads the same file again. Use it after the file was exported again from the CAD system; a change of the axes or the unit'
         ' factors on this page reloads the hull by itself.'),
        ('File', '', 'The full path of the hull file that is loaded.'),
        ('Loaded', '',
         'What was read from the file: the kind of geometry, the number of faces that can be picked in the 3-D view, and any notes '
         "from the reader. 'no hull loaded' means nothing has been opened yet."),
    ],
    'ORIENTATION AND UNITS': [
        ('Stern → bow axis', '',
         'The axis of the hull file that points from the stern (the back end) to the bow (the front end), for example +x. The '
         'program turns the hull so that the bow faces the incoming water, which is the −x direction of the computation. A hull '
         'that points the wrong way gives a wrong resistance without any error message.'),
        ('Up axis', '',
         'The axis of the hull file that points upwards, from the keel (bottom) to the deck. After loading, the vertical axis of '
         'the program is z, positive up.'),
        ('Mesh units → m', '',
         'The factor that converts the lengths of a surface-mesh file (STL, OBJ) to metres. Such files carry no unit: use 1 for a '
         'hull drawn in metres and 0.001 for a hull drawn in millimetres.'),
        ('CAD units factor', 'CAD = computer-aided design',
         'The same conversion factor for a CAD file (STEP, IGES). These files state their own unit, so keep 1.0 unless the file '
         'declares a wrong unit.'),
        ('TURN HULL AROUND (BOW ↔ STERN)', '',
         'Swaps bow and stern by reversing the stern-to-bow axis. Use it when the 3-D view shows the blunt or flat end facing the '
         'inflow. It does the same as picking the opposite end face as the inflow on the Boundaries page.'),
    ],
    'DIMENSIONS (AS LOADED)': [
        ('Length overall [m]', '',
         'The extreme length of the hull from its foremost to its aftermost point, in metres, after orientation and unit scaling. '
         'Compare it with the drawing: a value 1000 times too large or too small means a wrong unit factor.'),
        ('Beam overall [m]', '',
         'The greatest width (beam) of the hull, in metres. For a half-hull file it is the width of the complete, mirrored hull.'),
        ('Height keel→deck [m]', '',
         'The height of the hull from its lowest point (the keel) to its highest point (normally the deck), in metres. The '
         'waterline must lie between the two.'),
        ('Input', '',
         'Whether the file was recognised as a full hull or as a half hull, and for a half hull on which side of the centre plane '
         'it lies. Either kind works with a half or a full flow domain.'),
        ('Watertight (full)', '',
         'Whether the surface of the complete hull is closed, with no gaps and no open deck. It must read True: the displaced '
         'volume and the flow domain can only be formed from a closed body. If it reads False, close the surface in the CAD system '
         'and export again.'),
        ('Triangles (full)', '',
         'The number of triangles that describe the surface of the complete hull for the hydrostatics and the 3-D view. It says how'
         ' finely the shape was read; it is not the size of the CFD mesh.'),
    ],
    'WHAT THE PROGRAM FOUND ON THIS HULL': [
        ('Stern', '',
         'The type of stern found: pointed (the waterline closes to a point) or transom (the hull ends in a flat face across the '
         'ship). A transom that reaches below the water gets a refinement box behind it, and the pressure force on it is shown '
         'separately in the view of the resistance along the hull. If the type is the opposite of what you expect, the hull '
         'probably points the wrong way.'),
        ('Waterline length L_WL / overall', 'Length on the waterline / length overall',
         'The length of the hull where it cuts the still water surface, and the extreme length of the whole hull. L_WL is the '
         'reference length L used in the Froude and Reynolds numbers and in all domain and mesh sizes.'),
        ('Beam B / draught T (midship, deepest)', 'Beam (breadth) / draught (depth below the water)',
         'The width of the hull at the waterline, then the draught: the depth of the hull below the water at midship (half-way '
         'along the waterline) and at its deepest point. The two draughts differ when the keel is not level or the hull is trimmed.'),
        ('Transom', '',
         'For a transom stern: how deep the flat stern face reaches below the still water (its immersion), its width and its area '
         "under water, or 'dry at rest' when it lies above the waterline. Fn_T is the transom Froude number V / √(g × immersion): "
         'below about 2.5 the transom stays wet with swirling water behind it, above about 4.5 the flow breaks away cleanly and the'
         ' transom runs dry.'),
        ('Bulbous bow', '',
         'Whether a bulb was found: a rounded body below the waterline ahead of the stem, whose own wave partly cancels the bow '
         'wave. When present, the row gives its cross-section area at the forward end of the waterline (the forward perpendicular, '
         'FP) and how far its tip reaches ahead of it.'),
        ('Flat bottom', '',
         'The share of the wetted hull surface that faces straight down, in per cent. Cargo ships have a large flat bottom, yachts '
         'and the Wigley test hull have none. It is information for the mesh and for the views of the results.'),
        ('Parallel middle body', '',
         'The stretch of the length over which the cross-section does not change, given as x positions in metres (x = 0 at midship,'
         ' bow at −x) and as a share of the length. Full cargo ships have one; fine, fast hulls have none.'),
        ('Scale', '',
         'Whether the hull is treated as a model or as a full-scale ship (full scale when the Reynolds number exceeds 10⁸ or the '
         'waterline is longer than 30 m), with the Reynolds number Re, the Froude number Fn and the length of the waves that travel'
         ' with the ship. Above a Reynolds number of 10⁷ the program raises the target y+ (up to 300 at 10⁹) and lets the number of'
         ' wall layers grow.'),
        ('Propeller disk', '',
         'Where the disk for the wake measurement sits: x in metres behind midship, z in metres relative to the still water '
         '(negative is below), its diameter D, and whether the program placed it from the stern (auto) or it comes from the '
         'propeller settings on the Domain & BOI page. No propeller is modelled.'),
    ],
    'WATERLINE': [
        ('Waterline z (model)', '',
         'The height of the still water surface in the vertical coordinate of the hull as loaded (the origin of the file, after the'
         " orientation and the unit factor of the Geometry page), in metres. 'Model' here means the hull as loaded, not a scale "
         'model. It changes together with the draught and the displacement: set any one of the three.'),
        ('Draft from keel', 'Draught (T)',
         'The depth of the lowest point of the hull below the water surface, in metres. It is the usual way to say how deep a ship '
         'floats and is easy to read off a drawing.'),
        ('Displacement', '',
         'The mass of the ship in tonnes, which equals the mass of the water it pushes aside (Archimedes). Type a value and the '
         'program finds the draught at which the hull displaces that mass, using the water density of the project.'),
        ('Static trim (bow down +)', '',
         'A fixed fore-and-aft tilt of the hull in degrees, positive when the bow is lower than the stern. The hull is held at this'
         ' attitude during the run, and the program keeps the displacement when you change it. Leave it at 0 unless you know the '
         'trim at which the ship floats.'),
        ('Slide', '',
         'A slider that moves the water surface between the keel (left end) and the top of the hull (right end). It does the same '
         'as dragging the water plane in the 3-D view.'),
        ('Length between perpendiculars Lpp', 'L_PP, length between aft and forward perpendiculars',
         "The horizontal distance between the aft and forward perpendiculars, in metres. Leave it at 'LWL (auto)' to use the "
         "waterline length at the mean draught; set an explicit value when entering AP and FP draughts from a ship's booklet."),
    ],
    'SPEED': [
        ('Speed', '',
         'The speed of the ship through the water. The box beside it chooses the unit: m/s (metres per second), kn (knots; 1 knot ='
         " 0.5144 m/s) or Fn (the Froude number, a speed made independent of the ship's size). Entering Fn lets a set-up carry over"
         ' to a hull of another length.'),
        ('Fn / Re / ITTC Cf', 'Froude number / Reynolds number / frictional resistance coefficient of the ITTC-57 line (ITTC = International Towing Tank Conference)',
         'Fn = V / √(g·L) sets the wave pattern: below 0.15 almost no waves, above 0.3 waves dominate. Re = V·L / ν sets the '
         'friction: about 10⁶ to 10⁷ for a model, 10⁸ to 10⁹ for a ship. Cf = 0.075 / (log₁₀ Re − 2)² is the standard friction '
         'coefficient of a smooth surface at that Re, used as a yardstick for the friction the CFD computes.'),
        ('Speed given for', '',
         'Whether a speed in m/s or knots is entered at model scale or for the full-scale ship (when hull.scale_ratio > 1). At ship'
         ' scale, the computation runs at the Froude-scaled model speed V_ship / √λ without altering the ship speed entered.'),
    ],
    'HYDROSTATICS AT THIS WATERLINE': [
        ('LWL [m]', 'Length on the waterline',
         'The length of the hull where it cuts the still water surface, in metres. It is the reference length L of the Froude and '
         'Reynolds numbers and of all domain and mesh sizes.'),
        ('BWL [m]', 'Beam on the waterline', 'The greatest width of the hull at the water surface, in metres.'),
        ('T [m]', 'Draught', 'The depth of the lowest point of the hull below the water surface, in metres.'),
        ('LOA [m]', 'Length overall',
         'The extreme length of the whole hull, including the parts above the water, in metres. It is equal to or longer than LWL.'),
        ('Freeboard [m]', '',
         'The height of the top of the hull (the deck) above the water surface, in metres. It must be clearly larger than the bow '
         'wave, or the computed water runs over the deck; the set-up checks compare the two.'),
        ('Volume [m³]', 'Displaced volume',
         'The volume of the hull below the water surface, in cubic metres. Multiplied by the water density it gives the '
         'displacement.'),
        ('Displacement [t]', '',
         'The mass of the water pushed aside by the hull, in tonnes, which equals the mass of the floating ship. Compare it with '
         "the ship's documents: it should agree within a per cent."),
        ('WSA [m²]', 'Wetted surface area',
         'The area of the hull surface below the still water, in square metres. Friction is proportional to it, and it is the '
         'reference area S of every resistance coefficient: C = R / (½ρV²S).'),
        ('AWP [m²]', 'Area of the waterplane',
         'The area of the cut through the hull at the water surface, in square metres. A large waterplane makes the ship stable and'
         ' means that more weight is needed to sink it by a centimetre.'),
        ('AM [m²]', 'Area of the midship section',
         'The area of the cross-section of the hull below the water at midship (half-way along the waterline), in square metres.'),
        ('LCB [m fwd]', 'Longitudinal centre of buoyancy, metres forward of midship',
         'The fore-and-aft position of the centre of the displaced volume, where the upward push of the water acts. Positive values'
         ' are forward of midship, negative aft. The ship floats level only when its centre of gravity is at the same position; LCB'
         ' usually lies within 3 % of the length from midship.'),
        ('LCB [% LWL]', 'Longitudinal centre of buoyancy as a percentage of the waterline length',
         'The same position divided by the waterline length, positive forward of midship. This is the form used by empirical '
         'methods such as Holtrop-Mennen.'),
        ('KB [m]', 'Height of the centre of buoyancy (B) above the keel (K)',
         'How high the centre of the displaced volume lies above the lowest point of the hull, in metres. It is the first part of '
         'the stability heights: KM = KB + BM. For ordinary hulls it is 0.52 to 0.58 of the draught.'),
        ('LCF [m]', 'Longitudinal centre of flotation',
         'The fore-and-aft position of the centre of the waterplane area, in metres from midship, positive forward. The ship '
         'pitches (trims) about an axis through this point; a weight added here sinks the ship without tilting it.'),
        ('BMT [m]', 'Transverse metacentric radius: distance from the centre of buoyancy B to the transverse metacentre M',
         'When the ship heels a little to one side, the centre of buoyancy moves sideways; the vertical line through it then '
         'crosses the centre line at a point called the metacentre M. BMT is the height of M above B, in metres. It grows with the '
         'square of the beam, so wide ships are stiff.'),
        ('BML [m]', 'Longitudinal metacentric radius: distance from B to the longitudinal metacentre',
         'The same quantity for a fore-and-aft tilt (trim) instead of a sideways heel. It is of the order of the ship length, which'
         ' is why ships resist trimming far more strongly than heeling.'),
        ('KMT [m]', 'Height of the transverse metacentre above the keel',
         'KB + BMT, in metres. The ship is stable upright when its centre of gravity lies below this height: the margin is the '
         'metacentric height GM_T = KMT − KG.'),
        ('KML [m]', 'Height of the longitudinal metacentre above the keel',
         'KB + BML, in metres. With the height of the centre of gravity it gives GM_L = KML − KG, the stiffness of the ship against'
         ' trim.'),
        ('TPC [t/cm]', 'Tonnes per centimetre immersion',
         'The mass in tonnes that must be added to sink the ship one centimetre deeper. It equals the water density (in tonnes per '
         'cubic metre) times the waterplane area divided by 100.'),
        ('MCT1cm [t·m/cm]', 'Moment to change trim by one centimetre',
         'The moment, in tonne-metres, that changes the difference between the draughts at bow and stern by one centimetre. It '
         'turns a shifted weight or the moment of the flow into a trim. In this table it is computed with BML, because the height '
         'of the centre of gravity is not used here.'),
        ('CB', 'Block coefficient',
         'The displaced volume divided by the box L × B × T around the underwater hull. It says how full the hull is: 0.40 to 0.55 '
         'for fast fine ships, 0.60 to 0.70 for cargo and container ships, 0.80 to 0.87 for tankers.'),
        ('CP', 'Prismatic coefficient',
         'The displaced volume divided by the midship section area times the length. A low value means the volume is concentrated '
         'amidships with fine ends: 0.55 to 0.65 for fast ships, 0.75 to 0.85 for slow full ships. Not to be confused with the '
         'pressure resistance coefficient C_P on the Results page.'),
        ('CM', 'Midship section coefficient',
         'The midship section area divided by B × T. Cargo ships with a flat bottom reach 0.97 to 0.99; yachts and the Wigley test '
         'hull about 0.67.'),
        ('CWP', 'Waterplane coefficient', 'The waterplane area divided by L × B. Typical values are 0.65 to 0.90.'),
        ('Speed [m/s]', '', "The speed of the ship through the water in metres per second, as set on the card 'Speed'."),
        ('Speed [kn]', 'Speed in knots',
         'The same speed in knots, the usual unit at sea: 1 knot = 1 nautical mile per hour = 0.5144 m/s.'),
        ('Fn', 'Froude number',
         'The speed made dimensionless with gravity and the waterline length: Fn = V / √(g·L). Two hulls of the same shape at the '
         'same Fn make the same wave pattern. Below 0.15 there are almost no waves; cargo ships sail at 0.15 to 0.25; above 0.4 a '
         'displacement hull becomes inefficient.'),
        ('Re', 'Reynolds number',
         'The ratio of inertia to viscous forces in the flow: Re = V·L / ν, with ν the kinematic viscosity of water (about 10⁻⁶ '
         'm²/s). It sets the friction and the thickness of the boundary layer: a model runs at 10⁶ to 10⁷, a ship at 10⁸ to 10⁹.'),
        ('ITTC-57 Cf', 'Frictional resistance coefficient from the 1957 friction line of the International Towing Tank Conference',
         'The standard friction coefficient of a smooth surface at this Reynolds number: Cf = 0.075 / (log₁₀ Re − 2)². It is about '
         '0.0035 at Re 4·10⁶ and 0.0015 at Re 10⁹. The friction coefficient computed by the CFD should be a few per cent above it.'),
    ],
    'CENTRE OF GRAVITY AND STABILITY': [
        ('LCG from midship (+ fwd)', 'Longitudinal centre of gravity',
         'The fore-and-aft position of the point where the weight of the ship acts, in metres from midship (the middle of the '
         'waterline length), positive towards the bow. The ship floats level only when LCG equals LCB; otherwise it trims. The '
         'resistance run does not need it, but the trim at rest and the moments in the results do.'),
        ('at the LCB (floats level)', 'LCB = longitudinal centre of buoyancy',
         'Ticked: the centre of gravity is taken directly above the centre of buoyancy, so the hull floats exactly as it is '
         'modelled. Leave it ticked when you do not know LCG.'),
        ('KG above the keel', 'Height of the centre of gravity (G) above the keel (K)',
         'How high the centre of gravity lies above the lowest point of the hull, in metres; also called VCG, the vertical centre '
         'of gravity. It is needed for the metacentric heights GM and for the heel at rest. A low KG makes the ship more stable.'),
        ('not known', '',
         "Ticked: KG is not given. GM_T and GM_L then read 'needs KG', the moments are taken about a point on the still waterline "
         'instead of the centre of gravity, and the stability curve shows KN instead of GZ.'),
        ('TCG (+ starboard)', 'Transverse centre of gravity',
         'The distance of the centre of gravity from the centre plane of the ship, in metres, positive to starboard (the right-hand'
         ' side looking forward). Zero for a ship loaded evenly; a non-zero value makes the ship heel at rest.'),
        ('Tow / thrust height above keel', '',
         'The height above the keel, in metres, at which the force that pulls or pushes the ship acts: the tow point of a model or '
         'the propeller shaft of a ship. A force applied above or below the centre of gravity tilts the ship, so this height enters'
         ' the trimming moment and the trim estimate of the free hull.'),
        ('at the CG', 'CG = centre of gravity',
         'Ticked: the tow or thrust force is taken to act at the height of the centre of gravity, so it adds no trimming moment. '
         'When KG is not known the force acts on the still waterline.'),
        ('KB [m]', 'Height of the centre of buoyancy (B) above the keel (K)',
         'How high the centre of the displaced volume lies above the lowest point of the hull, in metres. For ordinary hulls it is '
         '0.52 to 0.58 of the draught.'),
        ('KM_T [m]', 'Height of the transverse metacentre above the keel',
         'When the ship heels a little, the centre of buoyancy moves sideways; the vertical line through it crosses the centre line'
         ' at the metacentre M. KM_T = KB + BM_T is the height of that point above the keel, in metres. The ship is stable upright '
         'as long as its centre of gravity lies below it.'),
        ('KM_L [m]', 'Height of the longitudinal metacentre above the keel',
         'The same height for a fore-and-aft tilt (trim) instead of a sideways heel: KM_L = KB + BM_L, in metres. It is of the '
         'order of the ship length, far larger than KM_T.'),
        ('GM_T [m]', 'Transverse metacentric height: metacentre M above the centre of gravity G',
         'GM_T = KM_T − KG, in metres: the measure of how strongly the ship rights itself after a small heel. Positive means '
         'stable, negative means the ship would capsize or lie over; seagoing ships have 0.15 m to a few metres, and for a tank '
         "model it only has to be positive. Shows 'needs KG' when KG is not given."),
        ('GM_L [m]', 'Longitudinal metacentric height',
         'GM_L = KM_L − KG, in metres: the stiffness of the ship against trim. It is always large and positive. The trim estimates '
         'use it; without a KG the program uses BM_L in its place.'),
        ('MCT1cm [t·m/cm]', 'Moment to change trim by one centimetre',
         'The moment, in tonne-metres, that changes the difference between the draughts at bow and stern by one centimetre: '
         'displacement × GM_L / (100 × L). Here it is computed with GM_L when KG is given, otherwise with BM_L.'),
        ('Trim at rest [deg, bow down +]', '',
         'The further tilt, in degrees, that the hull would take at rest because the centre of gravity is not above the centre of '
         "buoyancy: positive (bow down) when LCG is forward of LCB. It is 0 with 'at the LCB' ticked. When it is not zero the "
         'warning below the table says which trim and displacement to set so that the run models the floating ship.'),
        ('Heel at rest [deg, stbd down +]', 'stbd = starboard',
         'The sideways tilt, in degrees, that the hull takes at rest when the centre of gravity is off the centre plane (TCG not '
         'zero); positive when the starboard side goes down. It needs KG; without it the row shows a dash.'),
        ('Moment centre, CFD frame [m]', 'CFD = computational fluid dynamics',
         'The point (x, y, z, in metres) about which the pitch moment is recorded during the solve and reported in the results: the'
         ' centre of gravity, or the LCG on the still waterline when KG is not given. In the frame of the computation x = 0 is '
         'midship and positive x points aft, y is positive to starboard and z = 0 is the still water, so a centre of gravity '
         'forward of midship has a negative x.'),
    ],
    'SYMMETRY: HALF OR FULL HULL BODY': [
        ('Automatic — half for a symmetric upright hull, full otherwise', '',
         'Chooses a half domain with a symmetry midplane at y = 0 whenever the hull is symmetric, upright (zero heel), straight '
         'ahead (zero drift) and has no working propeller disk; switches automatically to a full domain otherwise.'),
        ('Half body — symmetry midplane at y = 0 (standard run, half the cells)', '',
         'Only the starboard half of the hull and of the water is computed, with a mirror (symmetry) plane on the centre line at y '
         '= 0. A ship going straight and upright has the same flow on both sides, so this is exact and needs half the cells and '
         'half the time. The forces are doubled automatically in the results.'),
        ('Full body — both sides meshed (heel, drift, asymmetric hull)', '',
         'Both sides of the hull are computed. Choose it only when the flow is not the same on both sides: with a heel angle, a '
         'drift angle or a hull that is not symmetric. It costs twice the cells.'),
        ('Heel (stbd down +) / drift (bow to stbd +)', 'stbd = starboard',
         'Two fixed angles in degrees, available with the full body only; both are 0 for an ordinary resistance run. Heel is the '
         "sideways tilt of the hull, positive when the starboard side goes down. Drift is the angle between the ship's centre line "
         'and its direction of travel, positive when the bow is turned to starboard.'),
    ],
    'DOMAIN EXTENTS': [
        ('Domain preset', '',
         'Selects standard domain-size ratios: the Ansys workshop ratios (0.5 L ahead, 1 L behind, 1.5 L half-width, 5 T deep, 1 T '
         'air), the larger ITTC recommended towing-tank domain (1.5 L ahead, 3 L behind, 2 L half-width, 8 T deep, 1.5 T air), or '
         'custom ratios.'),
        ('Upstream of bow [×L]', 'Distance ahead of the bow, in multiples of the waterline length L',
         'How far the inflow face of the flow domain lies ahead of the bow. The default is 0.5 L. Too short a distance lets the '
         'inflow face disturb the bow wave.'),
        ('Downstream of stern [×L]', 'Distance behind the stern, in multiples of the waterline length L',
         'How far the outflow face lies behind the stern. The default is 1 L, and the program lengthens it to at least 1.5 '
         'wavelengths at the highest speed, so that the stern waves leave without being reflected back.'),
        ('Half width [×L]', 'Distance from the centre plane to the side face, in multiples of the waterline length L',
         "How far the side face of the domain lies from the ship's centre line (on each side for a full domain). The default is 1.5"
         ' L. A side face too close reflects the waves back onto the hull.'),
        ('Depth below WL [×T]', 'Depth of the water below the waterline (WL), in multiples of the draught T',
         'How far the bottom of the domain lies below the still water. The default is 5 T, and the program deepens it to at least '
         'half a wavelength at the highest speed. A bottom too shallow slows the waves (shallow-water effect).'),
        ('Air above WL [×T]', 'Height of the air above the waterline (WL), in multiples of the draught T',
         'How far the top of the domain lies above the still water. The default is 1 T; the program raises it so that the top is '
         'clear of the deck and of the bow wave.'),
        ('Extents (CFD frame)', 'CFD = computational fluid dynamics',
         'The resulting positions of the domain faces in metres, after the automatic enlargements: x from the inflow (negative, '
         'ahead of the bow) to the outflow, y from the centre plane to the side, z from the bottom to the top. x = 0 is midship and'
         ' z = 0 is the still water.'),
    ],
    'BODIES OF INFLUENCE': [
        ('+ BOX', '',
         'Adds a box-shaped body of influence (BOI): a region, not a physical body, inside which the mesh is made finer. Use it to '
         'put small cells where the flow needs them.'),
        ('+ CYLINDER', '', 'Adds a cylinder-shaped region of finer mesh, for example around a bow or a propeller position.'),
        ('+ KELVIN WEDGE', '',
         'Adds a wedge-shaped region of finer mesh that follows the wave pattern. In deep water the waves of a ship stay inside a '
         'wedge of half angle 19.47° behind the bow, whatever the speed; it is named after Lord Kelvin.'),
        ('DUPLICATE', '', 'Makes a copy of the selected body of influence, which you can then move or resize.'),
        ('REMOVE', '', 'Deletes the selected body of influence from the list. It does not touch the hull or the domain.'),
        ('RESET TO DEFAULT', '',
         'Discards your bodies of influence and edits and restores the default: the box around the hull and its near wake that the '
         'program derives from the hull, the waterline and the speed.'),
        ('Move/rotate the selected box with the 3-D gizmo (not the resize box)', '',
         'Ticked: the selected box shows a gizmo in the 3-D view, a set of arrows to move it and rings to rotate it. Unticked: the '
         'box shows handles to resize it. A gizmo is simply an on-screen handle for moving an object.'),
    ],
    'SELECTED BOI': [
        ('Name', '',
         'The name of the selected body of influence (BOI, a region of finer mesh). It becomes the name of the region in the '
         "geometry and in Fluent Meshing; the program replaces spaces by underscores and puts 'boi_' in front when it is missing."),
        ('enabled (meshed)', '',
         'Ticked: the region is used when the mesh is made. Unticked: it stays in the list but has no effect on the mesh.'),
        ('Target cell size', '',
         'The edge length of the cells inside the region, in millimetres. Halving it gives about eight times as many cells in the '
         'region. For the wave zone the program aims at about 33 cells per wavelength.'),
        ('Growth rate', '',
         'How quickly the cells grow from one to the next outside the fine region: 1.2 means each cell is up to 20 % larger than '
         'its neighbour. Lower values give a smoother but larger mesh.'),
        ('Shape', '', 'The shape of the selected region: box, cylinder or wedge. It decides which of the rows below apply.'),
        ('Centre x / y / z', '',
         'The position of the centre of a box or cylinder, in metres in the frame of the computation: x positive aft from midship '
         '(the bow is at −x), y positive to starboard from the centre line, z positive up from the still water.'),
        ('Size x / y / z', '', 'The length, width and height of a box, in metres.'),
        ('Yaw about z', '', 'The rotation of a box or wedge about the vertical axis, in degrees. 0 keeps it aligned with the ship.'),
        ('Radius / height / axis', '',
         'For a cylinder: its radius and its height (length along its axis) in metres, and the direction of its axis (x along the '
         'ship, y across, z vertical).'),
        ('Apex x / y', '', 'For a wedge: the position of its tip in metres, normally at the bow or the stern on the centre line.'),
        ('Half angle / length', '',
         'For a wedge: half of its opening angle in degrees (19.47° is the Kelvin angle of ship waves) and how far it extends '
         'downstream from the tip, in metres.'),
        ('z bottom / top', '',
         'For a wedge: its lower and upper limits in metres relative to the still water (z = 0, negative below). It should enclose '
         'the wave heights.'),
        ('Volume / est. cells', 'est. = estimated',
         'The volume of the region in cubic metres and a rough count of the cells it will hold (volume divided by the cube of the '
         'cell size); for a half domain about half of that. Use it to see what a finer region costs before meshing.'),
    ],
    'PROPELLER PLANE (NOMINAL WAKE)': [
        ('extract the nominal wake 1 − u/V on a propeller disk (post stage)', '',
         'Ticked: after the run the program measures the flow speed on a disk where the propeller would be. u is the water speed '
         'along the ship at a point of the disk and V the ship speed, so 1 − u/V says how much the hull has slowed the water. '
         "'Nominal' means without a working propeller; none is modelled."),
        ('x behind midship / x/L from the bow', '',
         'The fore-and-aft position of the disk, given two ways that follow each other: in metres aft of midship (positive towards '
         'the stern), and as a fraction of the waterline length measured from the bow (0 = bow, 1 = stern end of the waterline).'),
        ('Propellers', '',
         'One propeller on the centre line (a single screw), or two mirrored about it (twin screws), turning opposite ways (outward'
         ' by default: the starboard one right-handed). With two, the editor below is the starboard disk and the port disk is its '
         'mirror image, drawn in the 3-D view and named under the editor. The automatic placement puts a twin pair under the hull; '
         'a fine stern with no room under it gets the pair behind it, and the set-up checks say so.'),
        ('Centre y (starboard; 0 single screw) / z (below WL −)', 'WL = waterline',
         'The position of the disk centre in metres: y sideways from the centre line (0 for a single propeller; for twin screws the'
         " starboard shaft's distance out, the port one at −y) and z vertically from the still water, negative below it. The top of"
         ' the disk must stay under water.'),
        ('Diameter / hub ratio', '',
         'The diameter of the propeller disk in metres, and the hub diameter divided by the propeller diameter (typically 0.15 to '
         '0.2). The hub is the central boss that carries the blades; its area is left out of the average.'),
        ('Polar grid radial × circumferential', '',
         'The number of rings and of angular sectors into which the disk is divided for the averaging. The default 12 × 72 gives '
         'sectors of 5°; more points give a smoother picture but not a different mean.'),
        ('SHOW IN THE 3-D VIEW', '',
         'Zooms the 3-D view on the propeller plane and shows its name and diameter beside the amber disk. The disk is drawn while '
         "this page is open and, coloured by the wake, on the Results page; the other pages leave it out of the picture. 'Fit' or "
         "'Fit hull' in the action bar brings the whole hull back and removes the name."),
        ('RESET TO AUTO', '',
         'Clears manual x, z and diameter coordinates and returns the propeller disk to automatic stern-clearance placement.'),
    ],
    'SELECTED FACE': [
        ('Fluent type', '',
         'The boundary condition of the selected domain face, which tells the solver what happens there. pressure-inlet: water and '
         'air enter at the ship speed with the still water level; pressure-outlet: they leave; symmetry: a frictionless plane with '
         'no flow through it; wall: a solid surface that the water sticks to. The defaults suit open water; the inflow must stay a '
         'pressure-inlet (the set-up checks fail any other type there).'),
        ('MAKE THIS END FACE THE INFLOW', '',
         'Makes the selected end face of the domain the face the water enters through. Because the inflow is always the face the '
         'bow looks at, picking the far end face turns the hull around instead of rebuilding the domain.'),
        ('Hull face group', '',
         'A name for a set of hull faces, such as transom, deck, bulb or skeg; you can also type your own. Each group becomes its '
         'own wall zone in Fluent, so its force can be reported separately. Possible with a STEP hull, whose faces are separate.'),
        ('APPLY', '', 'Puts the selected hull face into the group named in the box beside it.'),
    ],
    'ALL FACES': [
        ('Face', '',
         'The name of each face: the six outer faces of the domain with their position (x_min is the inflow end, x_max the outflow '
         'end, and so on), the free surface, and the faces of the hull. Click a row to highlight the face in the 3-D view.'),
        ('Role / group', '',
         'For a domain face its role (inflow, outflow, midplane, side, bottom, top, or the interface between water and air); for a '
         "hull face the group it belongs to ('ship' unless you assigned another)."),
        ('Type', '',
         'The Fluent boundary type of the face: pressure-inlet, pressure-outlet, symmetry, wall, or internal for the still-water '
         'plane inside the domain.'),
        ('Area [m²]', '', 'The area of the face in square metres.'),
        ('CLEAR HULL GROUPS', '',
         "Removes all hull face groups, so that every hull face belongs to the single wall zone 'ship' again."),
        ('RESET TYPES', '',
         'Returns every boundary type to its default: inflow pressure-inlet, outflow pressure-outlet, hull wall, and side, top, '
         'bottom and centre plane symmetry.'),
        ('Found from the shape', '',
         'What the program read from the place and the direction of each hull face when the hull was loaded: hull surface, transom '
         '(flat, looking aft, at the stern), deck (looking up, at the top) or the centre plane of a half hull. If you gave the face'
         ' another group, the cell says so.'),
        ('AUTO-ASSIGN HULL FACES', '',
         'Assigns every hull face again from its place and direction: the transom and the deck become groups of their own, the rest'
         " stays in 'ship'. It replaces the groups that are there."),
    ],
}
