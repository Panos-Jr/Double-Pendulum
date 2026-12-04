"""analyse_illustrative.py - experimental-style analysis of the SIMULATED
illustrative dataset (data/example_trial_*.csv): figures, numerical results
and a summary. Reuses analyse_trial.py and experiment_tools.py.

Run from the project directory:  python illustrative_dataset/analyse_illustrative.py

The analysis never reads data/generator_truth.csv; verify_illustrative.py does.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import double_pendulum as dp                                        # noqa: E402
import experiment_tools as et                                       # noqa: E402
import analyse_trial as at                                          # noqa: E402

DATA, FIGS, RES = HERE / "data", HERE / "figures", HERE / "results"
CAL_WINDOW_S = 8.0           # models are fitted on [0, 8] s and tested on (8, end]
STILL_S = 1.0
SMALL_ANGLE_DEG = 10.0
STAMP = "SIMULATED illustrative data - not measurements"
G = 9.81

# a-priori parameter estimates (same values as analyse_trial 'apparatus_estimate')
M1, M2, D1, A2, T2_SMALL = 0.497, 0.499, 0.243, 0.094, 0.774
A1_GEOM = D1 / 2
L1_GEOM = D1 + 2 * 0.030
I1O_GEOM = M1 * (L1_GEOM**2 / 12 + A1_GEOM**2)
I2P_PERIOD = M2 * G * A2 * T2_SMALL**2 / (4 * np.pi**2)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True,
                     "grid.color": "0.9", "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.3, "legend.frameon": False, "savefig.dpi": 300})
C_DATA, C_IDEAL, C_PRIOR, C_CAL = "0.25", "#d1495b", "#edae49", "#00798c"
W, H1, H2 = 8.0, 3.6, 6.4


def save(fig, name):
    fig.text(0.995, 0.005, STAMP, ha="right", va="bottom", fontsize=7, color="0.45")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIGS / name)
    plt.close(fig)


def write_csv(name, header, rows, note=STAMP):
    with open(RES / name, "w", newline="") as f:
        f.write(f"# {note}\n")
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------------ models
def rigid(a1=A1_GEOM, k1=None, b1=0.0, b2=0.0, I1O=None):
    """Rigid-body parameters; upper arm given by a1 and its radius of gyration
    about its own centre of mass, k1 (I1O = M1 (a1^2 + k1^2))."""
    if I1O is None:
        I1O = M1 * (a1**2 + k1**2)
    return dp.RigidParams(M1=M1, M2=M2, d1=D1, a1=a1, a2=A2, I1O=I1O, I2P=I2P_PERIOD,
                          g=G, b1=b1, b2=b2)


def ideal(b1=0.0, b2=0.0):
    return dp.ideal_to_rigid(dp.IdealParams(m1=M1, m2=M2, L1=D1, L2=A2, b1=b1, b2=b2))


def predict(p, y_true0, t, offsets):
    """Model angles as the camera would record them: dynamics from the true
    initial state, plus constant measurement offsets (marker placement)."""
    _, ys = dp.simulate(p, y_true0, t[-1] + 1e-9, t_eval=t)
    return ys[0] + offsets[0], ys[1] + offsets[1], ys


def fit(kind, t, a1, a2, theta_hold):
    """Least-squares fit on the calibration window. Free: b1, b2, two constant
    angle offsets (marker placement / axis alignment) and, for the calibrated
    model, the upper-arm a1 and k1. omega(0) = 0 (held release)."""
    m = (t <= CAL_WINDOW_S) & np.isfinite(a1) & np.isfinite(a2)
    tt, d1, d2 = t[m], a1[m], a2[m]
    k1_geom = np.sqrt(I1O_GEOM / M1 - A1_GEOM**2)
    names = ["b1", "b2", "off1", "off2"] + (["a1", "k1"] if kind == "calibrated" else [])
    x0 = [1.0, 1.0, 0.0, 0.0] + ([A1_GEOM, k1_geom] if kind == "calibrated" else [])
    lo = [0, 0, -0.05, -0.05] + ([0.05, 0.0] if kind == "calibrated" else [])
    hi = [20, 20, 0.05, 0.05] + ([0.20, 0.20] if kind == "calibrated" else [])
    scale = np.array([1e-3, 1e-3, 1, 1] + ([1, 1] if kind == "calibrated" else []))

    def build(x):
        b1, b2 = x[0] * 1e-3, x[1] * 1e-3
        if kind == "ideal":
            return ideal(b1, b2)
        if kind == "prior":
            return rigid(I1O=I1O_GEOM, b1=b1, b2=b2)
        return rigid(a1=x[4], k1=x[5], b1=b1, b2=b2)

    def resid(x):
        y0 = np.array([theta_hold[0] - x[2], theta_hold[1] - x[3], 0.0, 0.0])
        q1, q2, _ = predict(build(x), y0, tt, x[2:4])
        return np.r_[dp.wrap(d1 - q1), dp.wrap(d2 - q2)]

    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac")
    r = sol.fun
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * (r @ r) / max(1, r.size - len(x0))
    se = np.sqrt(np.diag(cov))
    x = sol.x
    vals = dict(zip(names, x * scale))
    errs = dict(zip(names, se * scale))
    p = build(x)
    y0 = np.array([theta_hold[0] - x[2], theta_hold[1] - x[3], 0.0, 0.0])
    return dict(kind=kind, p=p, y0=y0, offsets=x[2:4], values=vals, se=errs, success=sol.success)


def rmse(r, mask):
    return float(np.degrees(np.sqrt(np.nanmean(r[mask]**2))))


def main():
    for d in (FIGS, RES):
        d.mkdir(exist_ok=True)
    print(f"{STAMP}\n")

    # ---- load, inspect, angles (shared pipeline code) --------------------------
    (t, xO, yO, xP, yP, xB, yB), _, same, issues = at.load("example_trial", DATA)
    info = at.inspect(t, xO, yO, xP, yP, xB, yB, same, issues, None)
    uniform = info["dropped"] == 0 and info["jitter"] < 0.05 / info["fps"]
    tu, th1, th2, ainfo = at.angles(t, xO, yO, xP, yP, xB, yB, info["fps"], uniform)
    sig1, sig2 = info["arm1"]["angle_noise"], info["arm2"]["angle_noise"]
    case, i0 = et.release_case(tu, th1, th2, max(sig1, sig2), STILL_S)
    if case != "stationary":
        raise SystemExit("expected a held start in the illustrative dataset")
    t_rel, y_hold, u_hold = et.release_from_hold(tu, th1, th2, i0, n_hold=int(STILL_S * info["fps"]) // 2)
    i0 = int(np.searchsorted(tu, t_rel))
    t_a, a1, a2 = tu[i0:] - t_rel, th1[i0:], th2[i0:]
    sm = at.smooth(t_a, a1, a2, sig1, sig2)
    cal, val = t_a <= CAL_WINDOW_S, t_a > CAL_WINDOW_S
    dur = t_a[-1]

    metrics = []            # (quantity, value, unit, note)

    def met(q, v, u, note=""):
        metrics.append((q, f"{v:.6g}" if isinstance(v, (float, np.floating, int)) else v, u, note))

    met("recording duration", info["duration"], "s", "whole clip")
    met("analysed duration after release", dur, "s")
    met("mean sampling frequency", info["fps"], "Hz")
    met("dropped frames", info["dropped"], "frames")
    met("timing jitter (rms)", info["jitter"] * 1e3, "ms")
    met("gap samples left after resampling", ainfo["nan_after"], "samples", "gaps > 3 frames, kept as gaps")
    met("angle noise theta1", np.degrees(sig1), "deg", "from |OP| scatter")
    met("angle noise theta2", np.degrees(sig2), "deg", "from |PB| scatter")
    met("release time in clip", t_rel, "s", "fitted, sub-frame")
    for i, (q, u) in enumerate((("theta1(0)", "deg"), ("theta2(0)", "deg"))):
        met(q, np.degrees(y_hold[i]), u, f"held angle, u = {np.degrees(u_hold[i]):.3f} deg")
    met("omega1(0)", 0.0, "rad/s", f"held release; u = {u_hold[2]:.3f} rad/s")
    met("omega2(0)", 0.0, "rad/s", f"held release; u = {u_hold[3]:.3f} rad/s")
    for k, (a, s_w, s_a) in enumerate(((a1, sm["w1"], sm["a1"]), (a2, sm["w2"], sm["a2"])), start=1):
        met(f"theta{k} range", f"{np.degrees(np.nanmin(a)):.1f} to {np.degrees(np.nanmax(a)):.1f}", "deg")
        met(f"max |omega{k}|", np.nanmax(np.abs(s_w)), "rad/s", "Savitzky-Golay")
        met(f"max |alpha{k}|", np.nanmax(np.abs(s_a)), "rad/s^2",
            f"noise ~{sm['noise'][f'a{k}']:.1f} rad/s^2")

    # ---- small-angle check -------------------------------------------------
    small = (np.abs(dp.wrap(a1)) < np.radians(SMALL_ANGLE_DEG)) & (np.abs(dp.wrap(a2)) < np.radians(SMALL_ANGLE_DEG))
    peak1, peak2 = np.nanmax(np.abs(a1)), np.nanmax(np.abs(a2))
    sin_err = lambda th: 100 * (1 - np.sin(th) / th)
    met("fraction of time with both |theta| < 10 deg", 100 * np.mean(small), "%")
    met("sin(theta)/theta error at max theta1", sin_err(peak1), "%", f"at {np.degrees(peak1):.0f} deg")
    met("sin(theta)/theta error at max theta2", sin_err(peak2), "%", f"at {np.degrees(peak2):.0f} deg")

    # ---- model fits (calibration window) and predictions --------------------------
    fits = {k: fit(k, t_a, a1, a2, y_hold[:2]) for k in ("ideal", "prior", "calibrated")}
    label = {"ideal": "ideal point-mass", "prior": "rigid body, a-priori estimates",
             "calibrated": "rigid body, calibrated upper arm"}
    colour = {"ideal": C_IDEAL, "prior": C_PRIOR, "calibrated": C_CAL}
    pred, comp_rows, par_rows = {}, [], []
    for k, f in fits.items():
        q1, q2, ys = predict(f["p"], f["y0"], t_a, f["offsets"])
        r1, r2 = dp.wrap(a1 - q1), dp.wrap(a2 - q2)
        pred[k] = dict(q1=q1, q2=q2, ys=ys, r1=r1, r2=r2)
        bad = np.flatnonzero(np.maximum(np.abs(r1), np.abs(r2)) > np.radians(10))
        tp = t_a[bad[0]] if bad.size else np.inf
        for win, m in (("calibration 0-8 s (fitted)", cal), ("validation 8 s-end (predicted)", val),
                       ("whole record", np.ones_like(cal))):
            comb = float(np.degrees(np.sqrt(np.nanmean(r1[m]**2 + r2[m]**2))))
            comp_rows.append([label[k], win, f"{rmse(r1, m):.3f}", f"{rmse(r2, m):.3f}", f"{comb:.3f}"])
        comp_rows.append([label[k], "first |residual| > 10 deg (s)", "", "", f"{tp:.3f}"])
        for name, v in f["values"].items():
            unit = {"b1": "N m s", "b2": "N m s", "off1": "deg", "off2": "deg", "a1": "m", "k1": "m"}[name]
            conv = np.degrees if name.startswith("off") else (lambda z: z)
            par_rows.append([label[k], name, f"{conv(v):.5g}", f"{conv(f['se'][name]):.2g}", unit])
        if k == "calibrated":
            par_rows.append([label[k], "I1O (derived)", f"{f['p'].I1O:.5g}", "", "kg m^2"])
    write_csv("model_comparison.csv", ["model", "window", "RMSE_theta1_deg", "RMSE_theta2_deg",
                                       "combined_RMSE_deg"], comp_rows)
    write_csv("fitted_parameters.csv", ["model", "parameter", "value", "standard_error_white_noise",
                                        "unit"], par_rows,
              note=STAMP + "; standard errors assume white noise and are lower bounds")
    pc = fits["calibrated"]

    # ---- residual distribution (calibrated model, validation window) ----------------
    rv = np.r_[pred["calibrated"]["r1"][val], pred["calibrated"]["r2"][val]]
    rv = rv[np.isfinite(rv)]
    r1v = pred["calibrated"]["r1"][val]
    r1v = r1v[np.isfinite(r1v)]
    lag1 = np.corrcoef(r1v[:-1], r1v[1:])[0, 1]
    met("calibrated model validation residual mean (both angles)", np.degrees(np.mean(rv)), "deg")
    met("calibrated model validation residual sd (both angles)", np.degrees(np.std(rv, ddof=1)), "deg")
    met("validation residual 5th-95th percentile", f"{np.degrees(np.percentile(rv, 5)):.2f} to "
        f"{np.degrees(np.percentile(rv, 95)):.2f}", "deg")
    met("validation residual lag-1 autocorrelation (theta1)", lag1, "",
        "near 1 = systematic model error, near 0 = noise")

    # ---- energy -------------------------------------------------------------
    p = pc["p"]
    J1, J2, K, G1, G2 = dp.model_constants(p)
    base = G1 + G2
    T_m, V_m, E_m = dp.energies(pc and pred["calibrated"]["ys"], p)
    p0 = dp.RigidParams(**{**p.__dict__, "b1": 0.0, "b2": 0.0})
    _, ys0 = dp.simulate(p0, pc["y0"], t_a[-1] + 1e-9, t_eval=t_a)
    E_0 = dp.energies(ys0, p0)[2]
    q1c, q2c = a1 - pc["offsets"][0], a2 - pc["offsets"][1]      # data corrected for fitted offsets
    E_d = np.full(t_a.size, np.nan)
    for sl in sm["segs"]:
        E_d[sl] = et.energy_from_tracks(t_a[sl], q1c[sl], q2c[sl], p, window=sm["window"],
                                        sigma_theta=max(sig1, sig2))["E"]
    n1 = int(round(info["fps"]))
    ok_e = np.isfinite(E_d)
    E_ds = np.convolve(E_d[ok_e] + base, np.ones(n1) / n1, "valid")     # 1 s running mean, no padding
    t_ds = np.convolve(t_a[ok_e], np.ones(n1) / n1, "valid")            # centre time of each window
    met("total energy, first second (data estimate, calibrated constants)", E_ds[0], "J",
        f"1 s mean centred at {t_ds[0]:.2f} s")
    met("total energy, last second (data estimate)", E_ds[-1], "J", f"1 s mean centred at {t_ds[-1]:.2f} s")
    met("energy dissipated (data estimate)", E_ds[0] - E_ds[-1], "J")
    met("mean dissipated power", (E_ds[0] - E_ds[-1]) / (t_ds[-1] - t_ds[0]), "W")
    met("energy at release (calibrated model)", E_m[0] + base, "J")
    met("energy at end (calibrated model, viscous only)", E_m[-1] + base, "J")
    met("energy drift, calibrated model with b = 0", np.max(np.abs(E_0 - E_0[0])), "J", "numerical error")
    # energy decay: exponential vs linear
    tt_e, ee = t_ds, E_ds
    ce = np.polyfit(tt_e, np.log(ee), 1)
    r2_exp = 1 - np.var(np.log(ee) - np.polyval(ce, tt_e)) / np.var(np.log(ee))
    first = tt_e < 6
    ce1 = np.polyfit(tt_e[first], np.log(ee[first]), 1)
    ce2 = np.polyfit(tt_e[~first], np.log(ee[~first]), 1)
    met("energy decay time constant, whole record (exp fit)", -1 / ce[0], "s", f"R^2 = {r2_exp:.3f}")
    met("energy decay time constant, 0-6 s", -1 / ce1[0], "s", "faster early: amplitude-dependent loss")
    met("energy decay time constant, 6 s-end", -1 / ce2[0], "s")

    # ---- envelopes --------------------------------------------------------------
    envs = [at.envelopes(t_a, sm["s1"], "theta1"), at.envelopes(t_a, sm["s2"], "theta2")]
    for e in envs:
        met(f"{e['name']} envelope", f"exp. decay rate {e['gamma']:.4f} 1/s (R^2 {e['r2']:.2f})" if e["accepted"]
            else "no exponential fit", "", e.get("reason", ""))

    # ---- sensitivity -------------------------------------------------------------
    rng = np.random.default_rng(1)
    runs = np.array([predict(p, rng.normal(pc["y0"], u_hold), t_a, pc["offsets"])[:2] for _ in range(40)])
    spread = np.degrees(runs.std(axis=0))                              # 2 x len(t)
    for T in (2, 5, 10, 20):
        i = np.searchsorted(t_a, T)
        met(f"model spread from initial-state uncertainty at {T} s", f"{spread[0, i]:.2f} / {spread[1, i]:.2f}",
            "deg (theta1/theta2)", "40 runs")
    sens_rows, sens = [], {}
    for ic in ((42, -24), (60, -30), (80, 0)):
        yA = np.r_[np.radians(ic), 0, 0]
        _, ya = dp.simulate(p, yA, t_a[-1] + 1e-9, t_eval=t_a)
        _, yb = dp.simulate(p, yA + np.radians([0.3, 0, 0, 0]), t_a[-1] + 1e-9, t_eval=t_a)
        D = np.degrees(dp.separation(ya, yb))
        sens[ic] = D
        sens_rows.append([f"{ic[0]}/{ic[1]}"] + [f"{D[np.searchsorted(t_a, T)]:.2f}" for T in (1, 2, 5, 10, 20)]
                         + [f"{D.max():.2f}"])
    write_csv("sensitivity.csv", ["release_deg", "D_1s_deg", "D_2s_deg", "D_5s_deg", "D_10s_deg", "D_20s_deg",
                                  "D_max_deg"], sens_rows,
              note=STAMP + "; separation of two calibrated-model runs started 0.3 deg apart in theta1")

    # ---- numerical integration error ----------------------------------------------
    ref = dp.simulate(p, pc["y0"], t_a[-1] + 1e-9, t_eval=t_a, rtol=1e-12, atol=1e-14)[1]
    num_rows = []
    for rt in (1e-4, 1e-6, 1e-8, 1e-10):
        y_rt = dp.simulate(p, pc["y0"], t_a[-1] + 1e-9, t_eval=t_a, rtol=rt, atol=rt * 1e-2)[1]
        num_rows.append([f"{rt:.0e}", f"{np.degrees(np.max(np.abs(y_rt[:2] - ref[:2]))):.3e}"])
    write_csv("numerical_error.csv", ["rtol", "max_angle_difference_vs_rtol1e-12_deg"], num_rows)
    met("numerical error at rtol = 1e-10 (used)", float(num_rows[-1][1]), "deg", "max over record")
    val_cal = next(r for r in comp_rows if r[0] == label["calibrated"] and r[1].startswith("validation"))
    met("calibrated model error (validation RMSE, combined)", float(val_cal[4]), "deg", "physical model error")

    # ---- processed data and residuals ------------------------------------------------
    write_csv("processed_data.csv", ["t_s", "theta1_rad", "theta2_rad", "theta1_smooth_rad", "theta2_smooth_rad",
                                     "omega1_rad_s", "omega2_rad_s", "alpha1_rad_s2", "alpha2_rad_s2"],
              np.column_stack([t_a, a1, a2, sm["s1"], sm["s2"], sm["w1"], sm["w2"], sm["a1"], sm["a2"]]).round(8))
    cols = [t_a, a1, a2]
    head = ["t_s", "theta1_data_rad", "theta2_data_rad"]
    for k in fits:
        cols += [pred[k]["q1"], pred[k]["q2"], pred[k]["r1"], pred[k]["r2"]]
        head += [f"theta1_{k}_rad", f"theta2_{k}_rad", f"resid1_{k}_rad", f"resid2_{k}_rad"]
    write_csv("trajectory_comparison.csv", head, np.column_stack(cols).round(8))
    write_csv("summary_metrics.csv", ["quantity", "value", "unit", "note"], metrics)

    # ================================ FIGURES =======================================
    deg = np.degrees
    mark = dict(ls="none", marker=".", ms=2.5, color=C_DATA)

    def shade(ax):
        ax.axvspan(0, CAL_WINDOW_S, color="0.95", zorder=0)

    for k, (a, lab) in enumerate(((a1, r"$\theta_1$ (upper arm)"), (a2, r"$\theta_2$ (lower arm)")), start=1):
        fig, ax = plt.subplots(figsize=(W, H1))
        ax.plot(t_a, deg(a), color=C_DATA, lw=1)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set(xlabel="time since release (s)", ylabel="angle (deg)", xlim=(0, dur),
               title=f"{lab}: angular displacement")
        save(fig, f"{k:02d}_theta{k}_vs_time.png")

    fig, ax = plt.subplots(figsize=(W, H1))
    ax.plot(t_a, deg(a1), label=r"$\theta_1$ upper arm", color="#30638e")
    ax.plot(t_a, deg(a2), label=r"$\theta_2$ lower arm", color="#d1495b", lw=1)
    ax.set(xlabel="time since release (s)", ylabel="angle (deg)", xlim=(0, dur),
           title="Both arms: coupled motion with changing relative phase")
    ax.legend(ncol=2, loc="upper right")
    save(fig, "03_both_angles.png")

    fig, ax = plt.subplots(figsize=(W, H1))
    ax.plot(t_a, sm["w1"], label=r"$\omega_1$", color="#30638e")
    ax.plot(t_a, sm["w2"], label=r"$\omega_2$", color="#d1495b", lw=1)
    ax.set(xlabel="time since release (s)", ylabel="angular velocity (rad/s)", xlim=(0, dur),
           title=f"Angular velocities (Savitzky-Golay, {sm['window']} frames)")
    ax.legend(ncol=2, loc="upper right")
    save(fig, "04_angular_velocities.png")

    fig, ax = plt.subplots(figsize=(W, H1))
    ax.plot(t_a, sm["a1"], label=r"$\alpha_1$", color="#30638e")
    ax.plot(t_a, sm["a2"], label=r"$\alpha_2$", color="#d1495b", lw=1)
    ax.set(xlabel="time since release (s)", ylabel=r"angular acceleration (rad/s$^2$)", xlim=(0, dur),
           title=f"Angular accelerations (noise ~{sm['noise']['a1']:.0f} / {sm['noise']['a2']:.0f} rad/s$^2$, "
                 f"signal/noise {sm['snr_acc']:.0f})")
    ax.legend(ncol=2, loc="upper right")
    save(fig, "05_angular_accelerations.png")

    fig, ax = plt.subplots(figsize=(W, H1))
    ax.plot(t_a, T_m, color="#30638e", lw=1, label="kinetic T")
    ax.plot(t_a, V_m + base, color="#edae49", lw=1, label="potential V")
    ax.plot(t_a, E_m + base, color="k", lw=1.8, label="total E = T + V")
    ax.set(xlabel="time since release (s)", ylabel="energy above rest (J)", xlim=(0, dur),
           title="Energy evolution (calibrated rigid-body model)")
    ax.legend(ncol=3, loc="upper right")
    save(fig, "06_energy_evolution.png")

    fig, ax = plt.subplots(figsize=(W, H1))
    ax.plot(t_a, E_0 + base, "k--", lw=1.2, label="model, no damping (b = 0)")
    ax.plot(t_a, E_m + base, color=C_CAL, lw=1.8, label="model, fitted viscous damping")
    ax.plot(t_ds, E_ds, color=C_DATA, lw=1.2, label="from tracked angles (1 s mean, estimate)")
    ax.set(xlabel="time since release (s)", ylabel="energy above rest (J)", xlim=(0, dur),
           ylim=(0, 1.15 * (E_0[0] + base)), title="Energy with and without damping")
    ax.legend(loc="upper right")
    save(fig, "07_energy_damping_comparison.png")

    fig, axs = plt.subplots(2, 1, figsize=(W, H2), sharex=True)
    for ax, a, q, lab in ((axs[0], a1, pred["calibrated"]["q1"], r"$\theta_1$"),
                          (axs[1], a2, pred["calibrated"]["q2"], r"$\theta_2$")):
        shade(ax)
        ax.plot(t_a, deg(a), **mark, label="illustrative trajectory (tracked)")
        ax.plot(t_a, deg(q), color=C_CAL, lw=1.1, label="model prediction")
        ax.set(ylabel=f"{lab} (deg)", xlim=(0, dur))
    axs[0].set_title("Calibrated rigid-body model vs illustrative trajectory (grey band: fitted window)")
    axs[0].legend(ncol=2, loc="upper right")
    axs[1].set_xlabel("time since release (s)")
    save(fig, "08_model_vs_trajectory.png")

    fig, axs = plt.subplots(1, 2, figsize=(W, H1), gridspec_kw=dict(width_ratios=[2.2, 1]))
    shade(axs[0])
    axs[0].plot(t_a, deg(pred["calibrated"]["r1"]), lw=0.8, color="#30638e", label=r"$\theta_1$")
    axs[0].plot(t_a, deg(pred["calibrated"]["r2"]), lw=0.8, color="#d1495b", label=r"$\theta_2$")
    axs[0].set(xlabel="time since release (s)", ylabel="data - model (deg)", xlim=(0, dur),
               title="Residuals (calibrated model)")
    axs[0].legend(ncol=2, loc="upper right")
    lim = np.ceil(np.degrees(np.nanmax(np.abs(rv))))
    bins = np.linspace(-lim, lim, 41)
    axs[1].hist(deg(r1v), bins=bins, color="#30638e", alpha=0.6, label=r"$\theta_1$")
    r2v = pred["calibrated"]["r2"][val]
    axs[1].hist(deg(r2v[np.isfinite(r2v)]), bins=bins, color="#d1495b", alpha=0.6, label=r"$\theta_2$")
    axs[1].set(xlabel="residual (deg)", ylabel="samples", title="Validation residuals")
    axs[1].legend()
    save(fig, "09_residuals.png")

    fig, axs = plt.subplots(1, 2, figsize=(W, H1))
    for e, c in zip(envs, ("#30638e", "#d1495b")):
        axs[0].plot(e["t"], deg(e["A"]), "o", ms=3, color=c, label=f"{e['name']} peaks")
    axs[0].set(xlabel="time since release (s)", ylabel="peak |angle| (deg)", xlim=(0, dur), ylim=(0, None),
               title="Swing-amplitude peaks")
    axs[0].legend()
    axs[1].semilogy(t_ds, E_ds, color=C_DATA, lw=1.2, label="data estimate (1 s mean)")
    axs[1].semilogy(tt_e[first], np.exp(np.polyval(ce1, tt_e[first])), color=C_CAL, lw=1.5,
                    label=f"exp. fit 0-6 s, tau = {-1/ce1[0]:.1f} s")
    axs[1].semilogy(tt_e[~first], np.exp(np.polyval(ce2, tt_e[~first])), color=C_IDEAL, lw=1.5,
                    label=f"exp. fit 6 s-end, tau = {-1/ce2[0]:.1f} s")
    axs[1].set(xlabel="time since release (s)", ylabel="energy above rest (J, log scale)", xlim=(0, dur),
               title="Energy decay")
    axs[1].yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 0.2, 0.3, 0.5]))
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[1].legend(fontsize=8)
    save(fig, "10_amplitude_decay_damping.png")

    fig, axs = plt.subplots(1, 3, figsize=(W, H1), gridspec_kw=dict(width_ratios=[1, 1, 0.05]))
    for ax, a, w, lab in ((axs[0], sm["s1"], sm["w1"], "1"), (axs[1], sm["s2"], sm["w2"], "2")):
        sc = ax.scatter(deg(dp.wrap(a)), w, c=t_a, s=1.5, cmap="viridis", rasterized=True)
        ax.set(xlabel=fr"$\theta_{lab}$ (deg)", ylabel=fr"$\omega_{lab}$ (rad/s)",
               title=f"Phase space, arm {lab}")
    fig.colorbar(sc, cax=axs[2], label="time since release (s)")
    save(fig, "11_phase_space.png")

    fig, axs = plt.subplots(2, 1, figsize=(W, H2), sharex=True)
    zoom = t_a <= 10
    for ax, a, key, lab in ((axs[0], a1, "q1", r"$\theta_1$"), (axs[1], a2, "q2", r"$\theta_2$")):
        shade(ax)
        ax.plot(t_a[zoom], deg(a[zoom]), **mark, label="illustrative trajectory")
        for k in ("ideal", "prior", "calibrated"):
            ax.plot(t_a[zoom], deg(pred[k][key][zoom]), color=colour[k], lw=1.1, label=label[k])
        ax.set(ylabel=f"{lab} (deg)", xlim=(0, 10))
    axs[0].set_title("Ideal point-mass vs rigid-body predictions (first 10 s)")
    axs[0].legend(ncol=2, fontsize=8, loc="upper right")
    axs[1].set_xlabel("time since release (s)")
    save(fig, "12_ideal_vs_rigid.png")

    fig, axs = plt.subplots(1, 2, figsize=(W, H1))
    for ic, c in zip(sens, ("#30638e", "#edae49", "#d1495b")):
        axs[0].semilogy(t_a, np.maximum(sens[ic], 1e-3), color=c, lw=1, label=fr"release {ic[0]}$^\circ$/{ic[1]}$^\circ$")
    axs[0].set(xlabel="time since release (s)", ylabel="separation D (deg)", xlim=(0, dur),
               title="Two runs 0.3 deg apart (model)")
    axs[0].legend(fontsize=8)
    axs[1].plot(t_a, spread[0], color="#30638e", label=r"$\theta_1$")
    axs[1].plot(t_a, spread[1], color="#d1495b", label=r"$\theta_2$")
    axs[1].set(xlabel="time since release (s)", ylabel="sd across 40 runs (deg)", xlim=(0, dur),
               title="Spread from initial-state uncertainty")
    axs[1].legend()
    save(fig, "13_sensitivity.png")

    # ---- console summary ------------------------------------------------------------
    print("model comparison (RMSE theta1 / theta2 / combined, deg):")
    for row in comp_rows:
        print("  " + " | ".join(row))
    print("\nfitted parameters (value, SE):")
    for row in par_rows:
        print("  " + " | ".join(row))
    print(f"\nwrote {len(list(FIGS.glob('*.png')))} figures to {FIGS} and CSV results to {RES}")


if __name__ == "__main__":
    main()
