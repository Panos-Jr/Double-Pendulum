"""diagnose_example_dataset.py - reproduces the evidence that example_trial
does NOT follow the model stated in its README / task brief.

The data are regressed on the terms of the equations of motion
(experiment_tools.eom_consistency); the velocity-squared (centripetal) terms
come out with the OPPOSITE sign to the model. A model with those two signs
reversed, integrated with fixed-step RK4 at the frame interval, then follows
the data for about 2 s, before chaotic divergence takes over. This is
consistent with a sign error in the generator; it is NOT proof, and the
generator was not reproduced exactly. Diagnosis only - the analysis
pipeline keeps the physically correct model."""
import numpy as np
import double_pendulum as dp
import experiment_tools as et
from analyse_trial import PARAMETER_SETS

p = PARAMETER_SETS["example_generation"]["params"]
tr = {k: et.load_tracker_track(f"data/example_trial_{k}.csv") for k in "OPB"}
t = tr["P"]["t"]
th1, th2 = dp.angles_from_tracks(tr["O"]["x"], tr["O"]["y"], tr["P"]["x"], tr["P"]["y"],
                                 tr["B"]["x"], tr["B"]["y"])
J1, J2, K, G1, G2 = dp.model_constants(p)


def accel(y, sign):
    """Model accelerations; sign=+1 is the correct model, -1 reverses the
    velocity-squared terms. Pivot damping omitted (see the regression)."""
    a, b, w1, w2 = y
    s, c = np.sin(a - b), np.cos(a - b)
    r1 = -sign * K * s * w2**2 - G1 * np.sin(a)
    r2 = sign * K * s * w1**2 - G2 * np.sin(b)
    det = J1 * J2 - (K * c)**2
    return np.array([(J2 * r1 - K * c * r2) / det, (J1 * r2 - K * c * r1) / det])


def rk4(sign, h=1 / 60):
    y = np.radians([42.0, -24.0, 0, 0])
    out = [y]
    f = lambda y: np.r_[y[2:], accel(y, sign)]
    for _ in range(len(t) - 1):
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y)
    return np.array(out).T


print("Regression of the data on the model's terms (fitted vs model):")
for name, d in et.eom_consistency(t, th1, th2, p).items():
    print(f"  {name} R^2 = {d['R2']:.3f}")
    for lab, f, m in d["terms"]:
        print(f"    {lab:22s} {f:9.4f} {m:9.4f}")
print("\nRMS angle difference (theta1 / theta2, deg) from the documented start:")
for label, sign in (("correct model", +1), ("velocity terms reversed", -1)):
    Y = rk4(sign)
    r1, r2 = dp.wrap(th1 - Y[0]), dp.wrap(th2 - Y[1])
    row = "  ".join(f"0-{T:g} s: {np.degrees(np.sqrt(np.mean(r1[t <= T]**2))):6.2f}/"
                    f"{np.degrees(np.sqrt(np.mean(r2[t <= T]**2))):6.2f}" for T in (0.5, 1, 2, 5))
    print(f"  {label:24s} {row}")
