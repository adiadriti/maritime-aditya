

def test_the_wave_profile_of_each_side_of_a_full_domain():
    """0.19.0 (a pending item of the 0.6.0 mapping): in a full domain the two sides' wave profiles are kept apart, and how
    far they differ is said; a half model (one side) gives nothing."""
    import numpy as np

    from hullres.post_pyfluent import wave_profiles_by_side

    L = 4.0
    x = np.linspace(-2.0, 2.0, 400)
    z = 0.01 * np.sin(3 * x)
    stbd = np.column_stack([x, np.full_like(x, 0.2), z])
    port = np.column_stack([x, np.full_like(x, -0.2), z + 0.002 * (x > 1.0)])     # the port side 2 mm higher aft of x = 1
    r = wave_profiles_by_side(np.vstack([stbd, port]), L)
    assert set(r["profiles"]) == {"starboard", "port"}
    assert abs(r["max_abs_difference_m"] - 0.002) < 2e-4 and r["at_x_m"] > 1.0 and r["rms_difference_m"] < 0.002
    assert wave_profiles_by_side(stbd, L) == {}
