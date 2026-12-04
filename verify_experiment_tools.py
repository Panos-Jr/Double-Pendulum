"""verify_experiment_tools.py - tests experiment_tools.py on SYNTHETIC data
with known answers. Run: python verify_experiment_tools.py (all PASS)."""
import os, tempfile, numpy as np
from double_pendulum import RigidParams, simulate, normal_modes, angles_from_tracks, smooth_derivatives
import experiment_tools as et

def check(name, ok): print(f"{'PASS' if ok else 'FAIL'}  {name}")
rng = np.random.default_rng(7)
rig = RigidParams(0.30, 0.20, 0.30, 0.17, 0.13, 0.0115, 0.0045)      # ILLUSTRATIVE

# 1. Loader reads a Tracker-style export (name line, header, blank cells)
fn = os.path.join(tempfile.mkdtemp(), "trackB.csv")
with open(fn, "w") as f:
    f.write("mass B\nt,x,y\n0.000,0.10,-0.40\n0.008,,\n0.017,0.11,-0.41\n")
d = et.load_tracker_track(fn)
check("load_tracker_track: header found, blank -> NaN",
      list(d) == ["t", "x", "y"] and np.isnan(d["x"][1]) and d["y"][2] == -0.41)

# 2. Dropped frames: detected, and resampling restores correct velocities
tv = np.cumsum(rng.choice([1, 1, 1, 2], size=900) / 120.0); tv -= tv[0]
_, y = simulate(rig, np.radians([30, 0, 0, 0]), tv[-1] + 1e-9, t_eval=tv)
rep = et.check_timing(tv, verbose=False)
tu, th = et.resample_uniform(tv, y[0], fps=120)
_, true = simulate(rig, np.radians([30, 0, 0, 0]), tu[-1] + 1e-9, t_eval=tu)
_, om, _ = smooth_derivatives(th, 1 / 120, 15, 3)
err = np.sqrt(np.mean((om - true[2])[20:-20]**2))
check(f"dropped frames detected ({rep['dropped_frames']}) and resampled omega rms error {err:.3f} rad/s",
      rep["dropped_frames"] > 100 and err < 0.05)

# 3. Pixel calibration: tilted camera, scale and plumb line recovered
ang = np.radians(4); sc = 800.0                                # 800 px per metre, 4 deg tilt
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
O = np.array([640.0, 200.0])
def to_px(x, y):                                               # physical (y up) -> pixel (y down)
    v = R @ np.array([x, -y]) * sc
    return O[0] + v[0], O[1] + v[1]
f, _ = et.pixel_calibration(to_px(-0.2, -0.5), to_px(0.3, -0.5), 0.5,
                            to_px(0, 0), to_px(0, -0.6), to_px(0, 0))
xp, yp = to_px(0.12, -0.27)
x, yy = f(xp, yp)
check(f"pixel_calibration round-trip ({x:.4f}, {yy:.4f}) m", abs(x - 0.12) < 1e-9 and abs(yy + 0.27) < 1e-9)

# 4. Release detection and initial state
t = np.arange(0, 3, 1 / 120)
t_rel = 0.5
th1 = np.full(t.size, np.radians(20.0)); th2 = np.full(t.size, np.radians(-10.0))
_, ys = simulate(rig, np.radians([20, -10, 0, 0]), 3, t_eval=t[t >= t_rel] - t_rel)
th1[t >= t_rel], th2[t >= t_rel] = ys[0], ys[1]
th1 += rng.normal(0, np.radians(0.1), t.size); th2 += rng.normal(0, np.radians(0.1), t.size)
i0 = et.find_release(t, th1, th2, threshold_deg=0.4)
y0, u0 = et.initial_state(t, th1, th2, i0)
check(f"release at {t[i0]:.3f} s (true 0.5), theta1(0) = {np.degrees(y0[0]):.2f} deg (true 20)",
      abs(t[i0] - t_rel) < 0.05 and abs(np.degrees(y0[0]) - 20) < 0.5)

# 5. Parameters from raw measurements recover the inertias (synthetic periods)
k = rig.g / (4 * np.pi**2)
T2 = np.sqrt(rig.I2P / (rig.M2 * rig.a2 * k))
Mt = rig.M1 + rig.M2; at = (rig.M1 * rig.a1 + rig.M2 * (rig.d1 + rig.a2)) / Mt
IL = rig.I1O + (rig.I2P - rig.M2 * rig.a2**2) + rig.M2 * (rig.d1 + rig.a2)**2
TL = np.sqrt(IL / (Mt * at * k))
m = et.ApparatusMeasurements(M1=et.Measured(0.30, 0.001), M2=et.Measured(0.20, 0.001),
        d1=et.Measured(0.300, 0.001), a1=et.Measured(0.170, 0.003), a2=et.Measured(0.130, 0.003),
        T2=et.Measured(T2, 0.002), T_locked=et.Measured(TL, 0.002))
p = et.params_from_measurements(m)
check(f"locked-pair method recovers I1O={p.I1O:.5f} (true 0.01150), I2P={p.I2P:.5f} (true 0.00450)",
      abs(p.I1O - rig.I1O) < 1e-9 and abs(p.I2P - rig.I2P) < 1e-9)
mc = et.monte_carlo(m, n=3000)
check(f"Monte Carlo: f_fast = {mc['f_fast'][0]:.3f} +/- {mc['f_fast'][1]:.3f} Hz (finite, positive)",
      0 < mc["f_fast"][1] < 0.1)

# 6. Mode fitting with correlated noise: quoted u_f should cover the true scatter
t = np.arange(0, 30, 1 / 60)
_, y = simulate(rig, np.radians([2, 0, 0, 0]), 30, t_eval=t)
w, _ = normal_modes(rig)
fits, us = [], []
for _ in range(25):
    noise = np.convolve(rng.normal(0, np.radians(0.3), t.size + 20), np.ones(21) / np.sqrt(21), "valid")
    r = et.fit_modes(t, y[0] + noise, w / (2 * np.pi), n_boot=30)
    fits.append(r["f"][1]); us.append(r["u_f"][1])
ratio = np.mean(us) / np.std(fits)
check(f"fit_modes: f_fast {np.mean(fits):.4f} Hz (true {w[1]/2/np.pi:.4f}); quoted u / true scatter = {ratio:.2f}",
      abs(np.mean(fits) - w[1] / 2 / np.pi) < 0.002 and 0.6 < ratio < 2.0)

# 7. Damping: viscous and dry decays are told apart and b recovered
I, M, a = rig.I2P, rig.M2, rig.a2
wn = np.sqrt(M * rig.g * a / I); t = np.arange(0, 60, 1 / 60)
b_true = 2e-4; gam = b_true / (2 * I)
th_v = np.radians(10) * np.exp(-gam * t) * np.cos(wn * t) + rng.normal(0, np.radians(0.05), t.size)
rv = et.decay_analysis(t, th_v, I, M, a)
tau = 2e-4; drop = 4 * tau / (M * rig.g * a) / (2 * np.pi / wn)   # rad per second
th_d = np.clip(np.radians(10) - drop * t, 0, None) * np.cos(wn * t) + rng.normal(0, np.radians(0.05), t.size)
rd = et.decay_analysis(t[t < 25], th_d[t < 25], I, M, a)
check(f"decay: viscous b = {rv['b']:.2e} (true 2.0e-04, '{rv['better']}'); dry tau = {rd['tau_dry']:.2e} (true 2.0e-04, '{rd['better']}')",
      rv["better"] == "viscous" and abs(rv["b"] / b_true - 1) < 0.1 and rd["better"] == "dry" and abs(rd["tau_dry"] / tau - 1) < 0.1)

# 8. Trajectory comparison: perfect data -> no horizon; 0.5 deg start error at 120 deg -> finite
t = np.arange(0, 8, 1 / 120)
_, y = simulate(rig, np.radians([120, 0, 0, 0]), 8, t_eval=t)
c0 = et.compare_trajectory(t, y[0], y[1], rig, np.radians([120, 0, 0, 0]))
c1 = et.compare_trajectory(t, y[0], y[1], rig, np.radians([120.5, 0, 0, 0]))
check(f"compare_trajectory: exact start t_p={c0['t_p']}, 0.5 deg off t_p={c1['t_p']:.2f} s",
      np.isinf(c0["t_p"]) and 0.5 < c1["t_p"] < 8)

# 9. Energy bias: for a pendulum held still, all computed kinetic energy is
#    noise bias, so its mean must equal the predicted bias 1/2 (J1+J2) sigma_w^2
t = np.arange(0, 30, 1 / 120); s = np.radians(0.3)
e = et.energy_from_tracks(t, np.radians(5) + rng.normal(0, s, t.size),
                          np.radians(-3) + rng.normal(0, s, t.size), rig, sigma_theta=s)
raw_T = e["T"] + e["bias"]
check(f"kinetic-energy noise bias predicted {e['bias']:.2e} J, observed {np.mean(raw_T):.2e} J",
      abs(np.mean(raw_T) / e["bias"] - 1) < 0.15)

# 10. Method B (torque-scale): synthetic readings reproduce the model constants
from double_pendulum import model_constants
J1, J2, K, G1, G2 = model_constants(rig)
r1, r2 = 0.25, 0.22                                     # scale contact distances (m)
ms1, ms2 = G1 / (rig.g * r1), G2 / (rig.g * r2)
k = 1 / (4 * np.pi**2)
T2 = np.sqrt(J2 / (G2 * k)); TL = np.sqrt((J1 + J2 + 2 * K) / ((G1 + G2) * k))
C = et.constants_from_scale_values(ms1, r1, ms2, r2, rig.d1, T2, TL, rig.g)
pB = et.params_from_constants(*C, rig.d1, rig.g)
check("Method B recovers J1, J2, K, G1, G2 and gives identical dynamics",
      np.allclose(C, (J1, J2, K, G1, G2), rtol=1e-10) and np.allclose(model_constants(pB), (J1, J2, K, G1, G2), rtol=1e-5))

# ---- v1.2 additions -------------------------------------------------------
# 11. merge_tracks matches the NEAREST sample (times differing by rounding)
tt = np.arange(0, 1, 1 / 60)
A = dict(t=tt, x=np.ones_like(tt), y=np.ones_like(tt)); Bj = dict(t=tt - 1e-6, x=np.ones_like(tt), y=np.ones_like(tt))
mt = et.merge_tracks(A, A, Bj)
check(f"merge_tracks: rounding-level time offsets -> {np.isnan(mt[5]).sum()} missing, {mt[0].size} frames",
      np.isnan(mt[5]).sum() == 0 and mt[0].size == tt.size)

# 12. arm_length_noise recovers the coordinate noise of a moving arm
t = np.arange(0, 10, 1 / 60); _, y = simulate(rig, np.radians([40, -20, 0, 0]), 10, t_eval=t)
xP, yP = rig.d1 * np.sin(y[0]), -rig.d1 * np.cos(y[0])
nz = et.arm_length_noise(0, 0, xP + rng.normal(0, 7e-4, t.size), yP + rng.normal(0, 7e-4, t.size))
check(f"arm_length_noise: sd {nz['sd']*1e3:.3f} mm (true 0.700) while moving", abs(nz["sd"] / 7e-4 - 1) < 0.08)

# 13. release_case distinguishes a still start from a start at release
th1s = np.r_[np.full(120, y[0][0]), y[0]] + rng.normal(0, 1e-3, t.size + 120)
th2s = np.r_[np.full(120, y[1][0]), y[1]] + rng.normal(0, 1e-3, t.size + 120)
ts = np.arange(th1s.size) / 60
c1 = et.release_case(ts, th1s, th2s, 1e-3)
c2 = et.release_case(t, y[0] + rng.normal(0, 1e-3, t.size), y[1] + rng.normal(0, 1e-3, t.size), 1e-3)
check(f"release_case: still start -> {c1[0]} at t = {ts[c1[1]]:.3f} s (true 2.000); moving start -> {c2[0]}",
      c1[0] == "stationary" and abs(ts[c1[1]] - 2.0) < 0.05 and c2 == ("at_start", 0))

# 14. eom_consistency: correct-model data -> positive centripetal coefficients
pd = RigidParams(**{**rig.__dict__, "b1": 1e-3, "b2": 5e-4})
t = np.arange(0, 20, 1 / 60); _, y = simulate(pd, np.radians([120, -30, 0, 0]), 20, t_eval=t)
eo = et.eom_consistency(t, y[0] + rng.normal(0, 3e-3, t.size), y[1] + rng.normal(0, 6e-3, t.size), pd)
signs_ok = all(np.sign(f) == np.sign(mv) for d in eo.values() for lab, f, mv in d["terms"][:3])
check(f"eom_consistency: correct-model data give matching signs (R^2 {eo['eq1']['R2']:.3f}, {eo['eq2']['R2']:.3f})",
      signs_ok and eo["eq1"]["R2"] > 0.95)

# 15. fit_damping recovers known viscous coefficients from a trajectory
t = np.arange(0, 12, 1 / 60); _, y = simulate(pd, np.radians([60, -20, 0, 0]), 12, t_eval=t)
fd = et.fit_damping(t, y[0] + rng.normal(0, 3e-3, t.size), y[1] + rng.normal(0, 6e-3, t.size), pd,
                    np.radians([60, -20, 0, 0]))
check(f"fit_damping: b1 = {fd['b'][0]:.2e} (true 1.0e-03), b2 = {fd['b'][1]:.2e} (true 5.0e-04)",
      abs(fd["b"][0] / 1e-3 - 1) < 0.05 and abs(fd["b"][1] / 5e-4 - 1) < 0.05)
