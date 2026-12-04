"""
experiment_tools.py
===================
Bridges recorded video to the existing double_pendulum.py toolkit.
Nothing here re-implements the model; it prepares data for it and compares.

Sections
  1. Loading tracked data (Tracker CSV exports) and checking frame timing
  2. Pixel -> physical coordinates (only needed if you track in raw pixels)
  3. Tracking-noise and angle-uncertainty estimates
  4. Release detection and initial state
  5. Apparatus parameters from raw measurements + Monte Carlo propagation
     (Method A: components and COM; Method B: torque-scale, no disassembly)
  6. Normal-mode fitting with honest uncertainties, and agreement tests
  7. Damping: amplitude-decay analysis (viscous vs dry friction)
  8. Trajectory comparison: residuals, prediction horizon, uncertainty band
  9. Energy from tracked angles
 10. Out-of-plane check from the side camera

Conventions are those of double_pendulum.py: absolute angles from the
downward vertical, anticlockwise positive, y axis UP, SI units, radians.

ALL NUMBERS IN EXAMPLES/TESTS ARE ILLUSTRATIVE OR SYNTHETIC, NOT MEASUREMENTS.
"""

from dataclasses import dataclass, field
import csv
import io
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from double_pendulum import (RigidParams, simulate, normal_modes, wrap,
                             angles_from_tracks, smooth_derivatives,
                             model_constants, G_ACCEL)


# ---------------------------------------------------------------------------
# 1. LOADING AND TIMING
# ---------------------------------------------------------------------------
def load_tracker_track(path):
    """Load ONE track exported from Tracker as a delimited text file
    (File > Export > Data, or copy the data table). Tracker usually writes a
    line with the track name, then a header such as 't,x,y'. This reader
    finds the header automatically, accepts comma/tab/semicolon delimiters,
    and returns a dict of float arrays keyed by column name (e.g. 't','x','y').
    Blank cells (untracked frames) become NaN."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        text = fh.read()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    delim = max([",", "\t", ";"], key=lambda d: lines[min(2, len(lines) - 1)].count(d))

    def numeric(row):
        vals = [c for c in row if c.strip() != ""]
        try:
            [float(c) for c in vals]
            return len(vals) > 0
        except ValueError:
            return False

    rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
    first_data = next(i for i, r in enumerate(rows) if numeric(r))
    if first_data == 0:
        raise ValueError("no header row found; export with column names")
    header = [h.strip() for h in rows[first_data - 1]]
    data = {h: [] for h in header}
    for n, r in enumerate(rows[first_data:], start=first_data + 1):
        r = r + [""] * (len(header) - len(r))
        for h, c in zip(header, r):
            try:
                data[h].append(float(c) if c.strip() != "" else np.nan)
            except ValueError:
                raise ValueError(f"{path}: non-numeric value {c!r} in column '{h}', "
                                 f"data row {n}") from None
    return {h: np.array(v) for h, v in data.items()}


def merge_tracks(tO, tP, tB, tol=None):
    """Align three tracks (dicts with 't','x','y') on common frame times.
    Returns t, xO, yO, xP, yP, xB, yB with NaN where a track is missing."""
    tracks = []
    for name, tr in zip("OPB", (tO, tP, tB)):
        ok = np.isfinite(tr["t"])
        tt, order = tr["t"][ok], np.argsort(tr["t"][ok], kind="stable")
        if np.any(np.diff(tt) <= 0):
            print(f"warning: track {name} times not strictly increasing; sorted before merging")
        tracks.append({k: tr[k][ok][order] for k in ("t", "x", "y")})
    t = np.unique(np.concatenate([tr["t"] for tr in tracks]))
    if tol is None:                                     # quarter of the frame interval
        tol = 0.25 * min(np.median(np.diff(tr["t"])) for tr in tracks)
    # [v1.2] merge only times shared by the tracks to within tol, and match
    # each to its NEAREST sample (v1.1 only looked at the later neighbour, so
    # tracks whose times differed by rounding were merged as all-missing)
    keep = [t[0]]
    for ti in t[1:]:
        if ti - keep[-1] > tol:
            keep.append(ti)
    t = np.array(keep)
    out = [t]
    for tr in tracks:
        hi = np.clip(np.searchsorted(tr["t"], t), 1, len(tr["t"]) - 1)
        lo = hi - 1
        idx = np.where(np.abs(tr["t"][lo] - t) <= np.abs(tr["t"][hi] - t), lo, hi)
        close = np.abs(tr["t"][idx] - t) <= tol
        for k in ("x", "y"):
            v = np.full(t.size, np.nan)
            v[close] = tr[k][idx[close]]
            out.append(v)
    return tuple(out)


def check_timing(t, verbose=True):
    """Report frame-timing problems. Smartphones often record at a VARIABLE
    frame rate and drop frames, which breaks any method assuming constant dt."""
    dt = np.diff(t)
    med = np.median(dt)
    dropped = int(np.sum(np.round(dt / med) - 1))
    jitter = np.std(dt / med - np.round(dt / med)) * med
    rep = dict(fps=1 / med, n_frames=len(t), dropped_frames=dropped,
               timing_jitter_s=jitter, uniform=(dropped == 0 and jitter < 0.05 * med))
    if verbose:
        print(f"nominal fps {rep['fps']:.2f}, frames {len(t)}, dropped {dropped}, "
              f"jitter {jitter*1e3:.2f} ms -> {'OK' if rep['uniform'] else 'RESAMPLE before smoothing'}")
    return rep


def resample_uniform(t, *series, fps=None, max_gap_frames=3):
    """Interpolate series onto an equally spaced time grid (needed by
    smooth_derivatives). Gaps longer than max_gap_frames stay NaN rather
    than being invented. Angles should be UNWRAPPED before resampling."""
    t = np.asarray(t, float)
    med = np.median(np.diff(t))
    fps = fps or 1 / med
    tu = np.arange(t[0], t[-1] + 1e-12, 1 / fps)
    out = []
    for s in series:
        s = np.asarray(s, float)
        ok = np.isfinite(s)
        v = np.interp(tu, t[ok], s[ok])
        # blank out regions inside long gaps
        tg = t[ok]
        gap = np.diff(tg) > (max_gap_frames + 0.5) * med
        for a, b in zip(tg[:-1][gap], tg[1:][gap]):
            v[(tu > a) & (tu < b)] = np.nan
        out.append(v)
    return (tu, *out)


# ---------------------------------------------------------------------------
# 2. PIXELS -> PHYSICAL COORDINATES  (Tracker does this for you)
# ---------------------------------------------------------------------------
def pixel_calibration(ruler_px_a, ruler_px_b, ruler_length_m,
                      plumb_px_top, plumb_px_bottom, origin_px):
    """Build a function converting image pixels (x right, y DOWN) to metres
    with origin at the pivot O, y UP along the plumb line.
    ruler_px_a/b: pixel coords of the two ends of a rule of known length,
    held in the plane of the pendulum. plumb_px_top/bottom: two points on the
    plumb line (defines true vertical, removing camera tilt)."""
    a, b = np.asarray(ruler_px_a, float), np.asarray(ruler_px_b, float)
    scale = ruler_length_m / np.hypot(*(b - a))            # m per pixel
    top, bot = np.asarray(plumb_px_top, float), np.asarray(plumb_px_bottom, float)
    down = (bot - top) / np.hypot(*(bot - top))            # 'down' in pixel frame
    o = np.asarray(origin_px, float)

    right = np.array([down[1], -down[0]])                  # 'down' rotated by -90 deg

    def to_metres(xp, yp):
        dx, dy = np.asarray(xp) - o[0], np.asarray(yp) - o[1]
        x = (dx * right[0] + dy * right[1]) * scale
        y = -(dx * down[0] + dy * down[1]) * scale             # y UP
        return x, y
    return to_metres, scale


# ---------------------------------------------------------------------------
# 3. TRACKING NOISE
# ---------------------------------------------------------------------------
def marker_noise(x, y):
    """Position scatter of a marker that should be stationary (e.g. pivot O
    over a few seconds): returns the rms scatter per coordinate, in the
    units of x, y. Use it as delta_s in angle_uncertainty."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.sqrt(0.5 * (np.var(x[ok], ddof=1) + np.var(y[ok], ddof=1))))


def angle_uncertainty(delta_s, separation):
    """Random angle uncertainty (rad) from two markers each uncertain by
    delta_s per coordinate, a distance `separation` apart (same units)."""
    return np.sqrt(2) * delta_s / separation


def arm_length_noise(xa, ya, xb, yb):
    """[v1.2] Tracking noise from a rigid-length constraint. The distance
    between two markers on the same rigid arm is constant, so its scatter is
    noise: for isotropic noise much smaller than the arm, the sd of the length
    equals the per-coordinate sd of the RELATIVE position of the two markers,
    and the angle noise of that arm is sd/length (rad). Works while the
    pendulum moves, so it needs no stationary segment. Arm flex or
    out-of-plane motion would inflate it (conservative)."""
    L = np.hypot(np.asarray(xb) - xa, np.asarray(yb) - ya)
    L = L[np.isfinite(L)]
    sd = np.std(L, ddof=1)
    return dict(length=np.mean(L), sd=sd, angle_noise=sd / np.mean(L))


# ---------------------------------------------------------------------------
# 4. RELEASE AND INITIAL STATE
# ---------------------------------------------------------------------------
def find_release(t, theta1, theta2, still_frames=10, threshold_deg=0.3):
    """Index of the release: the first frame after which either angle has
    moved more than `threshold_deg` (set it at ~3x the angle noise) from its
    mean over the preceding `still_frames` frames (the held position)."""
    th = np.vstack([theta1, theta2])
    thr = np.radians(threshold_deg)
    for i in range(still_frames, th.shape[1]):
        ref = np.nanmean(th[:, i - still_frames:i], axis=1)
        if np.any(np.abs(th[:, i] - ref) > thr):
            return i - 1
    raise ValueError("no release found; lower threshold_deg or check data")


def release_case(t, theta1, theta2, noise_rad, still_seconds=1.0, k=5.0):
    """[v1.2] Decide how the recording starts. Returns ('stationary', i0)
    if the first `still_seconds` are still (both angles stay within k x noise
    of their starting mean) and a release follows; otherwise ('at_start', 0),
    i.e. the clip begins at the release."""
    first = t < t[0] + still_seconds
    if first.sum() >= 5:
        spread = max(np.nanmax(np.abs(th[first] - np.nanmean(th[first]))) for th in (theta1, theta2))
        if spread <= k * max(noise_rad, 1e-6):
            n = int(first.sum())
            i0 = find_release(t, theta1, theta2, still_frames=n,
                              threshold_deg=np.degrees(k * max(noise_rad, 1e-6)))
            return "stationary", i0
    return "at_start", 0


def initial_state(t, theta1, theta2, i0, n_fit=8):
    """Fit a quadratic to the n_fit frames from release index i0 for each
    angle. Returns y0 = [th1, th2, w1, w2] at t[i0] and its 1-sigma
    uncertainties from the fit covariance (statistical only)."""
    y0, u = np.zeros(4), np.zeros(4)
    tt = t[i0:i0 + n_fit] - t[i0]
    for k, th in enumerate((theta1, theta2)):
        c, cov = np.polyfit(tt, th[i0:i0 + n_fit], 2, cov=True)
        y0[k], y0[k + 2] = c[2], c[1]
        u[k], u[k + 2] = np.sqrt(cov[2, 2]), np.sqrt(cov[1, 1])
    return y0, u


# ---------------------------------------------------------------------------
# 5. PARAMETERS FROM RAW MEASUREMENTS
# ---------------------------------------------------------------------------
@dataclass
class Measured:
    """A measured value and its standard uncertainty (same units)."""
    value: float
    u: float = 0.0


@dataclass
class ApparatusMeasurements:
    """Raw apparatus measurements (SI units). Fill from the worksheet.
    Inertias are DERIVED from periods so that correlations are kept.
      T2      : small-angle period of assembly 2 about P (arm 1 clamped)
      T1      : small-angle period of assembly 1 alone about O (if arm 2 is
                removable), OR
      T_locked: period of the whole pendulum with arm 2 locked straight
                in line with arm 1 (if arm 2 is not removable)
      amp1, amp2, amp_locked: release amplitudes (rad) of those period tests,
                used for the finite-amplitude correction T0 = T/(1+amp^2/16)."""
    M1: Measured
    M2: Measured
    d1: Measured
    a1: Measured
    a2: Measured
    T2: Measured
    T1: Measured = None
    T_locked: Measured = None
    amp1: float = 0.0
    amp2: float = 0.0
    amp_locked: float = 0.0
    g: Measured = field(default_factory=lambda: Measured(G_ACCEL, 0.0))
    b1: float = 0.0
    b2: float = 0.0


def _period_correct(T, amp):
    return T / (1 + amp**2 / 16)


def params_from_values(M1, M2, d1, a1, a2, T2, g, T1=None, T_locked=None,
                       amp1=0.0, amp2=0.0, amp_locked=0.0, b1=0.0, b2=0.0):
    """Turn raw measurement VALUES into RigidParams (compound-pendulum method)."""
    k = g / (4 * np.pi**2)
    I2P = M2 * a2 * k * _period_correct(T2, amp2)**2
    if T1 is not None:
        I1O = M1 * a1 * k * _period_correct(T1, amp1)**2
    elif T_locked is not None:
        Mt = M1 + M2
        at = (M1 * a1 + M2 * (d1 + a2)) / Mt
        IL = Mt * at * k * _period_correct(T_locked, amp_locked)**2
        I1O = IL - (I2P - M2 * a2**2) - M2 * (d1 + a2)**2
    else:
        raise ValueError("need T1 or T_locked")
    return RigidParams(M1=M1, M2=M2, d1=d1, a1=a1, a2=a2, I1O=I1O, I2P=I2P,
                       g=g, b1=b1, b2=b2)


def params_from_measurements(m: ApparatusMeasurements):
    """Best-estimate RigidParams from the central values."""
    v = lambda q: None if q is None else q.value
    return params_from_values(v(m.M1), v(m.M2), v(m.d1), v(m.a1), v(m.a2),
                              v(m.T2), v(m.g), v(m.T1), v(m.T_locked),
                              m.amp1, m.amp2, m.amp_locked, m.b1, m.b2)


def monte_carlo(m: ApparatusMeasurements, n=5000, seed=0):
    """Propagate RAW measurement uncertainties into the derived parameters
    and the predicted normal-mode frequencies. Sampling the raw quantities
    (not I itself) keeps the correlations between I, M and a, which partly
    cancel in the frequencies. Returns dict name -> (mean, sd, samples)."""
    rng = np.random.default_rng(seed)
    draw = lambda q: None if q is None else rng.normal(q.value, q.u, n)
    D = {k: draw(getattr(m, k)) for k in ("M1", "M2", "d1", "a1", "a2", "T2", "T1", "T_locked", "g")}
    out = {k: [] for k in ("I1O", "I2P", "f_slow", "f_fast", "ratio_slow", "ratio_fast")}
    bad = 0
    for i in range(n):
        try:
            p = params_from_values(*(D[k][i] for k in ("M1", "M2", "d1", "a1", "a2", "T2", "g")),
                                   T1=None if D["T1"] is None else D["T1"][i],
                                   T_locked=None if D["T_locked"] is None else D["T_locked"][i],
                                   amp1=m.amp1, amp2=m.amp2, amp_locked=m.amp_locked)
        except ValueError:
            bad += 1          # a draw that gives an impossible body
            continue
        w, v = normal_modes(p)
        for key, val in zip(out, (p.I1O, p.I2P, w[0] / (2 * np.pi), w[1] / (2 * np.pi), v[1, 0], v[1, 1])):
            out[key].append(val)
    if bad > 0.01 * n:
        print(f"warning: {bad} of {n} draws were physically impossible; check uncertainties")
    return {k: (np.mean(v), np.std(v, ddof=1), np.array(v)) for k, v in out.items()}


# --- Method B: torque-scale method (no disassembly, no COM balancing) -----
@dataclass
class TorqueScaleMeasurements:
    """The dynamics depend only on J1, J2, K, G1, G2 (model_constants).
    These can be measured directly without taking the pendulum apart:
      ms1, r1 : scale reading (kg, tared) and distance from O to the contact
                point, with arm 1 held HORIZONTAL on the scale and arm 2
                hanging freely (still) from P.   G1 = ms1 g r1
      ms2, r2 : same for arm 2 held horizontal (arm 1 clamped vertical),
                distance measured from P.         G2 = ms2 g r2
      T2      : small-angle period of arm 2 about P, arm 1 clamped.
      T_locked: small-angle period with arm 2 locked straight in line.
      d1      : pivot separation."""
    ms1: Measured
    r1: Measured
    ms2: Measured
    r2: Measured
    d1: Measured
    T2: Measured
    T_locked: Measured
    amp2: float = 0.0
    amp_locked: float = 0.0
    g: Measured = field(default_factory=lambda: Measured(G_ACCEL, 0.0))
    M2_hint: float = None      # weighed or estimated mass of assembly 2, optional


def constants_from_scale_values(ms1, r1, ms2, r2, d1, T2, T_locked, g,
                                amp2=0.0, amp_locked=0.0):
    """Returns (J1, J2, K, G1, G2).  Uses: J2 = G2 T2^2/4pi^2 (compound
    pendulum about P); K = M2 d1 a2 = G2 d1 / g; and for the locked pendulum
    I_locked = J1 + J2 + 2K with gravity torque scale G1 + G2."""
    G1, G2 = ms1 * g * r1, ms2 * g * r2
    c = 1 / (4 * np.pi**2)
    J2 = G2 * c * _period_correct(T2, amp2)**2
    K = G2 * d1 / g
    J1 = (G1 + G2) * c * _period_correct(T_locked, amp_locked)**2 - J2 - 2 * K
    return J1, J2, K, G1, G2


def params_from_constants(J1, J2, K, G1, G2, d1, g=G_ACCEL, M2_hint=None):
    """Build a RigidParams that reproduces the five constants EXACTLY (so the
    simulated motion is identical). Individual masses and COM positions are
    not determined by the dynamics; the split chosen here is one physically
    allowed choice (use M2_hint if you weighed assembly 2)."""
    m2a2 = G2 / g                                   # = M2 a2
    lo = m2a2**2 / J2                               # from I2P >= M2 a2^2
    hi = min(J1 / d1**2, G1 / (g * d1))             # I1O > 0 and M1 a1 > 0
    if not lo < hi:
        raise ValueError("constants are mutually inconsistent; check measurements")
    M2 = M2_hint if (M2_hint is not None and lo <= M2_hint < hi) else np.sqrt(lo * hi) if lo > 0 else 0.5 * hi
    a2 = m2a2 / M2
    I1O = J1 - M2 * d1**2
    X = G1 / g - M2 * d1                            # = M1 a1
    M1 = X**2 / I1O * 1.000001                      # makes I1O >= M1 a1^2
    a1 = X / M1
    return RigidParams(M1=M1, M2=M2, d1=d1, a1=a1, a2=a2, I1O=I1O, I2P=J2, g=g)


def monte_carlo_scale(m: TorqueScaleMeasurements, n=5000, seed=0):
    """Monte Carlo for Method B: returns dict name -> (mean, sd, samples) for
    J1, J2, K, G1, G2, f_slow, f_fast."""
    rng = np.random.default_rng(seed)
    keys = ("ms1", "r1", "ms2", "r2", "d1", "T2", "T_locked", "g")
    D = {k: rng.normal(getattr(m, k).value, getattr(m, k).u, n) for k in keys}
    names = ("J1", "J2", "K", "G1", "G2", "f_slow", "f_fast")
    out = {k: [] for k in names}
    for i in range(n):
        C = constants_from_scale_values(*(D[k][i] for k in keys), amp2=m.amp2, amp_locked=m.amp_locked)
        try:
            p = params_from_constants(*C, D["d1"][i], D["g"][i])
        except ValueError:
            continue
        w, _ = normal_modes(p)
        for k, v in zip(names, (*C, w[0] / (2 * np.pi), w[1] / (2 * np.pi))):
            out[k].append(v)
    return {k: (np.mean(v), np.std(v, ddof=1), np.array(v)) for k, v in out.items()}


# ---------------------------------------------------------------------------
# 6. NORMAL-MODE FITTING
# ---------------------------------------------------------------------------
def two_modes(t, A1, f1, g1, p1, A2, f2, g2, p2, c):
    """Sum of two exponentially decaying sinusoids plus an offset."""
    return (A1 * np.exp(-g1 * t) * np.cos(2 * np.pi * f1 * t + p1)
            + A2 * np.exp(-g2 * t) * np.cos(2 * np.pi * f2 * t + p2) + c)


def _phase_surrogate(res, rng, smooth_bins=15):
    """Random series with the same power spectrum as res (Fourier phases
    randomised): keeps the noise colour, destroys any particular pattern."""
    F = np.fft.rfft(res - res.mean())
    # The fit removes the noise that happens to sit AT the mode frequencies,
    # leaving 'holes' in the residual spectrum exactly where noise matters.
    # Smoothing the power over neighbouring bins fills them in.
    P = np.convolve(np.abs(F)**2, np.ones(smooth_bins) / smooth_bins, mode="same")
    ph = rng.uniform(0, 2 * np.pi, F.size)
    ph[0] = 0.0
    return np.fft.irfft(np.sqrt(P) * np.exp(1j * ph), n=res.size)


def fit_modes(t, theta, f_guess, n_boot=30, seed=0):
    """Fit two decaying modes to theta(t) (t = 0 at release, small angles).
    f_guess = (f_slow, f_fast) from normal_modes() or an FFT.
    Uncertainties:
      'u_f_cov' : from the fit covariance; assumes independent (white) noise,
                  which video tracking is NOT, so it is usually too small.
      'u_f'     : spectrum-preserving bootstrap - the residuals are turned into
                  n_boot surrogate noise series with the same spectrum, added
                  to the best fit and refitted. Quote this one.
    Returns dict with f, gamma (amplitude decay rates, 1/s), A, u_f, residuals."""
    t, theta = np.asarray(t, float), np.asarray(theta, float)
    ok = np.isfinite(theta)
    t, theta = t[ok], theta[ok]
    A = [2 * abs(np.mean(theta * np.exp(-2j * np.pi * f * t))) for f in f_guess]
    p0 = [A[0], f_guess[0], 0.01, 0.0, A[1], f_guess[1], 0.01, 0.0, 0.0]
    popt, pcov = curve_fit(two_modes, t, theta, p0=p0, maxfev=50000)
    best = two_modes(t, *popt)
    res = theta - best
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        try:
            pb, _ = curve_fit(two_modes, t, best + _phase_surrogate(res, rng), p0=popt, maxfev=20000)
            boot.append(sorted([pb[1], pb[5]]))
        except RuntimeError:
            pass
    u_cov = np.sqrt(np.diag(pcov))
    order = np.argsort([popt[1], popt[5]])
    return dict(f=np.array([popt[1], popt[5]])[order],
                gamma=np.array([popt[2], popt[6]])[order],
                A=np.abs(np.array([popt[0], popt[4]]))[order],
                u_f_cov=np.array([u_cov[1], u_cov[5]])[order],
                u_f=np.std(boot, axis=0, ddof=1) if len(boot) > 2 else np.full(2, np.nan),  # n_boot=0 -> NaN
                residuals=res, t=t, popt=popt)


def z_score(meas, u_meas, pred, u_pred):
    """Agreement test: |difference| in units of the combined uncertainty."""
    return abs(meas - pred) / np.hypot(u_meas, u_pred)


def combine_trials(values, u_values):
    """Combine repeat trials: weighted mean, and the larger of the
    propagated uncertainty and the standard error of the scatter."""
    v, u = np.asarray(values, float), np.asarray(u_values, float)
    w = 1 / u**2
    mean = np.sum(w * v) / np.sum(w)
    u_prop = 1 / np.sqrt(np.sum(w))
    u_scatter = np.std(v, ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0
    return mean, max(u_prop, u_scatter)


# ---------------------------------------------------------------------------
# 7. DAMPING FROM AMPLITUDE DECAY (single pivot free-decay tests)
# ---------------------------------------------------------------------------
def decay_analysis(t, theta, I_pivot, M, a, g=G_ACCEL, min_prom_deg=0.2):
    """Free decay of ONE body swinging about ONE pivot (Part II tests).
    Finds successive peak amplitudes and fits both
      viscous:  A = A0 exp(-gamma t),  b   = 2 I gamma          (N m s)
      dry:      A = A0 - s t,          tau = s * pi * M g a / (2 omega)  (N m)
    (dry friction removes 4 tau/(M g a) of amplitude per period).
    Returns both fits and their rms residuals; the smaller residual indicates
    the better description. Small angles assumed (A < ~15 deg)."""
    th = np.asarray(theta, float) - np.nanmedian(theta)
    pk, _ = find_peaks(th, prominence=np.radians(min_prom_deg))
    tp, A = t[pk], th[pk]
    if len(A) < 5:
        raise ValueError("fewer than 5 peaks found; record longer")
    # viscous
    cv = np.polyfit(tp, np.log(A), 1)
    gamma = -cv[0]
    res_v = A - np.exp(np.polyval(cv, tp))
    # dry
    cd = np.polyfit(tp, A, 1)
    slope = -cd[0]
    res_d = A - np.polyval(cd, tp)
    omega = 2 * np.pi / np.median(np.diff(tp))
    tau_c = slope * np.pi * M * g * a / (2 * omega)
    return dict(t_peaks=tp, amplitudes=A, gamma=gamma, b=2 * I_pivot * gamma,
                rms_viscous=np.sqrt(np.mean(res_v**2)), tau_dry=tau_c,
                rms_dry=np.sqrt(np.mean(res_d**2)),
                better="viscous" if np.mean(res_v**2) < np.mean(res_d**2) else "dry")


# ---------------------------------------------------------------------------
# 8. TRAJECTORY COMPARISON
# ---------------------------------------------------------------------------
def compare_trajectory(t, theta1, theta2, p: RigidParams, y0, tol_deg=20.0):
    """Simulate from the measured initial state at the MEASURED times
    (t = 0 at release) and compute wrapped residuals and the prediction
    horizon t_p (first time either residual exceeds tol_deg)."""
    t = np.asarray(t, float)
    ok = np.isfinite(theta1) & np.isfinite(theta2)
    ts, ys = simulate(p, y0, t[ok][-1] + 1e-9, t_eval=t[ok])
    r1 = wrap(np.asarray(theta1)[ok] - ys[0])
    r2 = wrap(np.asarray(theta2)[ok] - ys[1])
    bad = np.where((np.abs(r1) > np.radians(tol_deg)) | (np.abs(r2) > np.radians(tol_deg)))[0]
    t_p = ts[bad[0]] if bad.size else np.inf
    return dict(t=ts, model=ys, r1=r1, r2=r2, t_p=t_p)


def ensemble_band(p: RigidParams, y0, u_y0, t, n=50, seed=1, tol_deg=20.0,
                  theta_meas=None):
    """Simulate n starts drawn from N(y0, u_y0). Returns the 5th/50th/95th
    percentiles of theta1, theta2 at times t, and (if theta_meas=(th1, th2)
    is given) the distribution of prediction horizons."""
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n):
        yy = rng.normal(y0, u_y0)
        runs.append(simulate(p, yy, t[-1] + 1e-9, t_eval=t)[1][:2])
    runs = np.array(runs)                                 # n x 2 x len(t)
    band = np.percentile(runs, [5, 50, 95], axis=0)
    out = dict(t=t, band=band)
    if theta_meas is not None:
        tps = []
        for r in runs:
            d = np.maximum(np.abs(wrap(theta_meas[0] - r[0])), np.abs(wrap(theta_meas[1] - r[1])))
            idx = np.where(d > np.radians(tol_deg))[0]
            tps.append(t[idx[0]] if idx.size else np.inf)
        out["t_p"] = np.array(tps)
    return out


# ---------------------------------------------------------------------------
# 9. ENERGY FROM TRACKED ANGLES
# ---------------------------------------------------------------------------
def energy_from_tracks(t, theta1, theta2, p: RigidParams, window=15, poly=3,
                       sigma_theta=None):
    """Mechanical energy from tracked angles (uniformly sampled, no NaN).
    If sigma_theta (rad, per-frame angle noise) is given, the upward bias of
    the kinetic energy from velocity noise is estimated and subtracted."""
    dt = np.median(np.diff(t))
    th1, w1, _ = smooth_derivatives(theta1, dt, window, poly)
    th2, w2, _ = smooth_derivatives(theta2, dt, window, poly)
    J1, J2, K, G1, G2 = model_constants(p)
    T = 0.5 * J1 * w1**2 + 0.5 * J2 * w2**2 + K * np.cos(th1 - th2) * w1 * w2
    V = -G1 * np.cos(th1) - G2 * np.cos(th2)
    bias = 0.0
    if sigma_theta is not None:
        # variance of a Savitzky-Golay derivative = sigma^2 * sum(coeffs^2)
        from scipy.signal import savgol_coeffs
        c = savgol_coeffs(window, poly, deriv=1, delta=dt, use="dot")
        s_w = sigma_theta * np.sqrt(np.sum(c**2))
        bias = 0.5 * (J1 + J2) * s_w**2
    return dict(t=t, T=T - bias, V=V, E=T + V - bias, w1=w1, w2=w2, bias=bias)


# ---------------------------------------------------------------------------
# 10. OUT-OF-PLANE CHECK (side camera)
# ---------------------------------------------------------------------------
def out_of_plane(z_side, L_marker, z_rest=None):
    """From the SIDE phone, track the arm-2 marker's horizontal position z
    (perpendicular to the swing plane). Returns the peak out-of-plane
    displacement and the equivalent tilt angle (deg) of the arm, using its
    distance L_marker from the pivot. Rule of thumb: < 1 deg is negligible."""
    z = np.asarray(z_side, float)
    z0 = np.nanmedian(z) if z_rest is None else z_rest
    dz = np.nanmax(np.abs(z - z0))
    return dict(max_displacement=dz, tilt_deg=np.degrees(np.arcsin(min(1.0, dz / L_marker))))


# ---------------------------------------------------------------------------
# 11. EQUATION-OF-MOTION CONSISTENCY  [v1.2]
# ---------------------------------------------------------------------------
def eom_consistency(t, theta1, theta2, p: RigidParams, window=11, poly=4, trim=10):
    """Regress smoothed angular accelerations on the terms of the model's
    equations, each equation divided by its own inertia (J1 or J2):
      a1 = -(K/J1) cos(D) a2 - (K/J1) sin(D) w2^2 - (G1/J1) sin(th1) + damping
      a2 = -(K/J2) cos(D) a1 + (K/J2) sin(D) w1^2 - (G2/J2) sin(th2) + damping
    and compare the fitted coefficients with the values implied by p.
    A large mismatch, especially a SIGN change, means the data do not obey
    the model's equations (not merely different initial conditions).
    Needs uniformly sampled, NaN-free angles with good signal-to-noise."""
    dt = np.median(np.diff(t))
    q1, w1, a1 = smooth_derivatives(theta1, dt, window, poly)
    q2, w2, a2 = smooth_derivatives(theta2, dt, window, poly)
    D = q1 - q2
    m = slice(trim, -trim)
    J1, J2, K, G1, G2 = model_constants(p)
    rows = []
    specs = (("eq1", a1, [np.cos(D) * a2, np.sin(D) * w2**2, np.sin(q1), w1, w2 - w1],
              ["K/J1 (cos D a2)", "K/J1 (sin D w2^2)", "G1/J1 (sin th1)", "b1/J1 (w1)", "-b2/J1 (w2-w1)"],
              [K / J1, K / J1, G1 / J1, p.b1 / J1, -p.b2 / J1]),
             ("eq2", a2, [np.cos(D) * a1, -np.sin(D) * w1**2, np.sin(q2), w2 - w1],
              ["K/J2 (cos D a1)", "K/J2 (-sin D w1^2)", "G2/J2 (sin th2)", "b2/J2 (w2-w1)"],
              [K / J2, K / J2, G2 / J2, p.b2 / J2]))
    out = {}
    for name, a, cols, labels, model in specs:
        X = np.vstack(cols).T[m]
        y = -a[m]
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ coef
        out[name] = dict(R2=1 - r.var() / y.var(),
                         terms=[(lab, c, mv) for lab, c, mv in zip(labels, coef, model)])
    return out


def fit_damping(t, theta1, theta2, p: RigidParams, y0, t_max=None):
    """[v1.2] Least-squares estimate of the viscous pivot coefficients b1, b2
    (and a refined initial state) by fitting the damped model to measured
    angles over [0, t_max]. Only meaningful where the model with these
    inertial parameters already tracks the data (check the residuals first):
    otherwise the fitted b values absorb unrelated model error.
    Returns b, their standard errors (from the Jacobian, assuming white
    noise), the correlation between b1 and b2, and the rms residual."""
    from scipy.optimize import least_squares
    t = np.asarray(t, float)
    m = np.isfinite(theta1) & np.isfinite(theta2)
    if t_max is not None:
        m &= t <= t_max
    tt, d1, d2 = t[m], np.asarray(theta1)[m], np.asarray(theta2)[m]
    scale = np.array([1e-3, 1e-3])                     # N m s, typical size

    def resid(x):
        q = RigidParams(**{**p.__dict__, "b1": x[0] * scale[0], "b2": x[1] * scale[1]})
        _, ys = simulate(q, x[2:], tt[-1] + 1e-9, t_eval=tt)
        return np.r_[wrap(d1 - ys[0]), wrap(d2 - ys[1])]

    x0 = np.r_[p.b1 / scale[0], p.b2 / scale[1], y0]
    lb = np.r_[0.0, 0.0, np.full(4, -np.inf)]
    fit = least_squares(resid, x0, bounds=(lb, np.inf), x_scale="jac")
    r = fit.fun
    dof = max(1, r.size - fit.x.size)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * (r @ r) / dof
    se = np.sqrt(np.diag(cov))
    corr = cov[0, 1] / (se[0] * se[1]) if se[0] > 0 and se[1] > 0 else np.nan
    return dict(b=fit.x[:2] * scale, u_b=se[:2] * scale, corr_b1_b2=corr,
                y0=fit.x[2:], rms=np.sqrt(np.mean(r**2)), success=fit.success)


def release_from_hold(t, theta1, theta2, i_detect, n_hold, n_fit=5):
    """[v1.2] Release instant and initial state when the clip shows the arms
    HELD STILL before release. The held angles (mean of the n_hold frames
    before detection) give theta(0); at the release instant the arms are at
    rest, so omega(0) = 0, and just after it each angle moves as
    theta_hold + c (t - t_r)^2. Fitting that form to the n_fit frames after
    detection (common t_r for both arms) locates the release to a fraction of
    a frame - detection itself lags by the frames needed to exceed the
    threshold. Returns t_r, y0, u_y0 (u of omega set by the fit residual)."""
    from scipy.optimize import least_squares
    hold = slice(max(0, i_detect - n_hold), i_detect)
    h1, h2 = np.nanmean(theta1[hold]), np.nanmean(theta2[hold])
    u1 = np.nanstd(theta1[hold], ddof=1) / np.sqrt(hold.stop - hold.start)
    u2 = np.nanstd(theta2[hold], ddof=1) / np.sqrt(hold.stop - hold.start)
    sl = slice(i_detect - 1, i_detect + n_fit)
    tt, d1, d2 = t[sl], theta1[sl] - h1, theta2[sl] - h2

    def resid(x):
        tr, c1, c2 = x
        dtt = np.clip(tt - tr, 0, None)
        return np.r_[d1 - c1 * dtt**2, d2 - c2 * dtt**2]
    dt = np.median(np.diff(t))
    x0 = [t[i_detect] - dt, 0.0, 0.0]
    fit = least_squares(resid, x0, bounds=([t[i_detect] - 4 * dt, -np.inf, -np.inf],
                                           [t[i_detect], np.inf, np.inf]))
    tr = fit.x[0]
    # omega(0) = 0 is limited by what the fit window could detect: a velocity
    # that moves the angle by one noise sd over the n_fit frames
    span = n_fit * dt
    sd1 = np.nanstd(theta1[hold], ddof=1)
    sd2 = np.nanstd(theta2[hold], ddof=1)
    return tr, np.array([h1, h2, 0.0, 0.0]), np.array([u1, u2, sd1 / span, sd2 / span])
