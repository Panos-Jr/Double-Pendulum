"""generate_dataset.py - reproducible SIMULATED illustrative double-pendulum dataset.

Writes Tracker-style CSV files data/example_trial_O.csv, _P.csv, _B.csv
(columns t, x, y in s and m; origin at the upper pivot; x right, y up)
plus data/generator_truth.csv (the noise-free simulated state, which a real
experiment would NOT have; used only for verification).

The data are SIMULATED. They are not measurements of any apparatus.

Run from the project directory:  python illustrative_dataset/generate_dataset.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import double_pendulum as dp                                    # noqa: E402

SEED = 20261204
G = 9.81

# ---------------- apparatus description (inputs from the brief) ----------------
M1, M2 = 0.497, 0.499            # kg, estimated assembly masses
D1 = 0.243                       # m, upper pivot to middle pivot
A2 = 0.094                       # m, lower-arm centre-of-mass distance (estimated)
T2_SMALL = 0.774                 # s, corrected small-amplitude period of the lower arm
OVERHANG = 0.030                 # m, arm material beyond each pivot hole (see README)

# ---------------- "true" apparatus used to generate the data ----------------
# Not known to the analyst. Each departure from the analysis models is physical:
HARDWARE_P = 0.040               # kg of axle/bearing hardware at P carried by the upper arm
B1_VISC, B2_VISC = 1.0e-3, 7.0e-4  # N m s, viscous pivot friction (lower arm Q ~ 80)
TAU1_DRY, TAU2_DRY = 4.0e-4, 2.0e-4  # N m, dry (Coulomb) bearing friction
EPS_DRY = 0.02                   # rad/s, smoothing of the dry-friction sign change
RHO_AIR, CD = 1.2, 1.2           # kg/m^3, drag coefficient of a bar broadside to the flow
W1, W2 = 0.025, 0.020            # m, arm widths facing the flow

# ---------------- release and recording ----------------
THETA0_DEG = (42.0, -24.0)       # release angles (moderate, as in the earlier example)
OMEGA0_SD = 0.02                 # rad/s, residual finger motion at release
HOLD_S, MOTION_S, FPS = 1.0, 24.0, 60.0
NOISE_M = 0.4e-3                 # m, per-coordinate tracking noise (~0.7 px at 0.55 mm/px)
JITTER_S = 0.25e-3               # s, frame-timestamp jitter
DROP_FRACTION = 0.003            # fraction of frames missing from the recording
GAPS_B, GAPS_P = (2, 3, 4), (2,)  # lengths (frames) of tracking gaps at the fastest moments
MARKER_B_OFFSET = (1.5e-3, 1.0e-3)  # m, B sticker misplacement: along arm, perpendicular


def true_params():
    """Rigid-body parameters of the simulated apparatus."""
    i2p = M2 * G * A2 * T2_SMALL**2 / (4 * np.pi**2)          # from the measured period
    l1 = D1 + 2 * OVERHANG
    m_chan = M1 - HARDWARE_P
    a1 = (m_chan * D1 / 2 + HARDWARE_P * D1) / M1
    i1o = m_chan * (l1**2 / 12 + (D1 / 2)**2) + HARDWARE_P * D1**2
    return dp.RigidParams(M1=M1, M2=M2, d1=D1, a1=a1, a2=A2, I1O=i1o, I2P=i2p,
                          g=G, b1=B1_VISC, b2=B2_VISC)


def drag_coefficients():
    """k (N m s^2) in the drag torque -k w|w| for a bar of width w rotating about
    a pivot with material from -e to L-e: k = 1/2 rho Cd w ((L-e)^4 + e^4)/4."""
    l1 = D1 + 2 * OVERHANG
    l2 = 2 * np.sqrt(3 * (true_params().I2P / M2 - A2**2))      # bar length matching the period
    e2 = (l2 - 2 * A2) / 2
    k1 = 0.5 * RHO_AIR * CD * W1 * ((l1 - OVERHANG)**4 + OVERHANG**4) / 4
    k2 = 0.5 * RHO_AIR * CD * W2 * ((l2 - e2)**4 + e2**4) / 4
    return k1, k2


def rhs_apparatus(t, y, p, tau1, tau2, k1, k2):
    """Rigid-body equations of double_pendulum.rhs (same M, C, G, same signs)
    with extra non-conservative torques: dry friction at both pivots and
    quadratic air drag. The drag on arm 2 uses its absolute angular velocity,
    neglecting the translation of P (an approximation, documented)."""
    th1, th2, w1, w2 = y
    J1, J2, K, G1, G2 = dp.model_constants(p)
    s, c = np.sin(th1 - th2), np.cos(th1 - th2)
    C = np.array([K * s * w2**2, -K * s * w1**2])
    Gv = np.array([G1 * np.sin(th1), G2 * np.sin(th2)])
    f_p = p.b2 * (w2 - w1) + tau2 * np.tanh((w2 - w1) / EPS_DRY)    # torque at P on arm 2 (opposing)
    Q = np.array([-p.b1 * w1 - tau1 * np.tanh(w1 / EPS_DRY) + f_p - k1 * w1 * abs(w1),
                  -f_p - k2 * w2 * abs(w2)])
    det = J1 * J2 - (K * c)**2
    r1, r2 = Q - C - Gv
    return [w1, w2, (J2 * r1 - K * c * r2) / det, (J1 * r2 - K * c * r1) / det]


def simulate_truth(p, y0, t_eval, tau=(TAU1_DRY, TAU2_DRY), k=None):
    k = drag_coefficients() if k is None else k
    sol = solve_ivp(rhs_apparatus, (0, t_eval[-1] + 1e-9), y0, args=(p, *tau, *k),
                    t_eval=t_eval, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def main():
    rng = np.random.default_rng(SEED)
    p = true_params()
    n = int(round((HOLD_S + MOTION_S) * FPS)) + 1
    frame = np.arange(n)
    t_frame = frame / FPS + rng.normal(0, JITTER_S, n)
    t_frame[0] = 0.0
    y0 = np.r_[np.radians(THETA0_DEG), rng.normal(0, OMEGA0_SD, 2)]

    # true state at every captured frame (held still, then released at HOLD_S)
    state = np.zeros((4, n))
    held = t_frame < HOLD_S
    state[:, held] = np.c_[[*y0[:2], 0.0, 0.0]]
    moving = ~held
    state[:, moving] = simulate_truth(p, y0, t_frame[moving] - HOLD_S)

    th1, th2 = state[0], state[1]
    xP, yP = D1 * np.sin(th1), -D1 * np.cos(th1)
    along, perp = MARKER_B_OFFSET                     # sticker not exactly at the COM
    rB = A2 + along
    xB = xP + rB * np.sin(th2) + perp * np.cos(th2)
    yB = yP - rB * np.cos(th2) + perp * np.sin(th2)
    tracks = {"O": [np.zeros(n), np.zeros(n)], "P": [xP, yP], "B": [xB, yB]}
    for k in tracks:
        tracks[k] = [v + rng.normal(0, NOISE_M, n) for v in tracks[k]]

    # tracking gaps where marker speed (motion blur) is largest, well separated
    def gaps(x, y, lengths):
        speed = np.hypot(np.gradient(x, t_frame), np.gradient(y, t_frame))
        speed[~moving] = 0
        chosen = []
        for i in np.argsort(speed)[::-1]:
            if all(abs(i - j) > 3 * FPS for j in chosen):
                chosen.append(i)
            if len(chosen) == len(lengths):
                break
        for i, L in zip(chosen, lengths):
            x[i:i + L] = np.nan
            y[i:i + L] = np.nan
        return [(round(float(t_frame[i]), 3), int(L)) for i, L in zip(chosen, lengths)]
    gaps_B = gaps(*tracks["B"], GAPS_B)
    gaps_P = gaps(*tracks["P"], GAPS_P)

    # dropped frames: missing from the recording altogether (same frames for all tracks)
    keep = np.ones(n, bool)
    drop = rng.choice(np.arange(1, n), int(round(DROP_FRACTION * n)), replace=False)
    keep[drop] = False

    out = HERE / "data"
    out.mkdir(exist_ok=True)
    label = {"O": "upper pivot O", "P": "middle pivot P", "B": "lower-arm centre-of-mass marker B"}
    for k, (x, y) in tracks.items():
        with open(out / f"example_trial_{k}.csv", "w") as f:
            f.write(f"SIMULATED illustrative data (not measured): {label[k]}\n")
            f.write("t,x,y\n")
            for ti, xi, yi in zip(t_frame[keep], x[keep], y[keep]):
                cell = lambda v: "NaN" if not np.isfinite(v) else f"{v:.6f}"
                f.write(f"{ti:.6f},{cell(xi)},{cell(yi)}\n")
    np.savetxt(out / "generator_truth.csv", np.column_stack([t_frame, *state])[keep],
               delimiter=",", fmt="%.10g",
               header="SIMULATED generator truth (unavailable in a real experiment): noise-free state at "
                      "each recorded frame; t=0 is the start of the clip, release at "
                      f"t={HOLD_S} s\nt_s,theta1_rad,theta2_rad,omega1_rad_s,omega2_rad_s")
    k1, k2 = drag_coefficients()
    meta = dict(seed=SEED, fps=FPS, hold_s=HOLD_S, motion_s=MOTION_S, frames_generated=n,
                frames_written=int(keep.sum()), dropped_frames=sorted(int(i) for i in drop),
                gaps_B=gaps_B, gaps_P=gaps_P, release_state=[float(v) for v in y0],
                true_params={k: float(v) for k, v in p.__dict__.items()},
                dry_friction=[TAU1_DRY, TAU2_DRY], drag_k=[k1, k2], noise_m=NOISE_M,
                jitter_s=JITTER_S, marker_B_offset_m=list(MARKER_B_OFFSET))
    (out / "generation_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {keep.sum()} frames ({n - keep.sum()} dropped) to {out}")
    print(f"release state: theta = {np.degrees(y0[:2]).round(2)} deg, omega = {y0[2:].round(4)} rad/s")
    print(f"tracking gaps B {gaps_B}, P {gaps_P}")


if __name__ == "__main__":
    main()
