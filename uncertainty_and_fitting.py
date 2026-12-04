"""uncertainty_and_fitting.py - worked example (v1.1).
v1.1 changes after audit:
  * code now runs only under `if __name__ == "__main__"` (importing it no
    longer runs the example);
  * (a) samples RAW measurements (masses, distances, PERIODS) and derives the
    inertias inside the loop. v1.0 sampled I1O, I2P independently of M and a,
    ignoring correlations and overstating the f_fast uncertainty about 3x;
  * (b) quotes a bootstrap uncertainty, because curve_fit's covariance assumes
    uncorrelated noise and understated the true scatter about 2x.
ALL VALUES ARE ILLUSTRATIVE, NOT MEASUREMENTS."""
import numpy as np
from double_pendulum import simulate
from experiment_tools import (ApparatusMeasurements, Measured, monte_carlo,
                              params_from_measurements, fit_modes, two_modes)

if __name__ == "__main__":
    # --- (a) raw measurements -> parameters -> predicted frequencies
    m = ApparatusMeasurements(
        M1=Measured(0.300, 0.001), M2=Measured(0.200, 0.001),       # kg
        d1=Measured(0.300, 0.001), a1=Measured(0.170, 0.003),       # m
        a2=Measured(0.130, 0.003),                                  # m
        T2=Measured(0.8350, 0.002),                                 # s, arm 2 about P
        T_locked=Measured(1.2076, 0.002),                           # s, arms locked straight
        amp2=np.radians(5), amp_locked=np.radians(5))
    p = params_from_measurements(m)
    print(f"I1O = {p.I1O:.5f} kg m^2, I2P = {p.I2P:.5f} kg m^2")
    mc = monte_carlo(m, n=5000)
    for k in ("I1O", "I2P", "f_slow", "f_fast"):
        print(f"{k:7s} = {mc[k][0]:.5g} +/- {mc[k][1]:.2g}")

    # --- (b) fit two modes to a small-angle record theta1(t)
    rng = np.random.default_rng(42)
    t, y = simulate(p, np.radians([3, 0, 0, 0]), 30, fps=60)     # stand-in "data"
    theta1 = y[0] + rng.normal(0, np.radians(0.3), t.size)        # replace with tracked theta1
    r = fit_modes(t, theta1, (mc["f_slow"][0], mc["f_fast"][0]))
    for i, name in enumerate(("slow", "fast")):
        print(f"f_{name} = {r['f'][i]:.4f} +/- {r['u_f'][i]:.4f} Hz "
              f"(covariance-only: {r['u_f_cov'][i]:.4f})")
    print("rms residual = %.2f deg" % np.degrees(r["residuals"].std()))
