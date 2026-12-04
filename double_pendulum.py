"""
double_pendulum.py
==================
Simulation and analysis toolkit for a planar double pendulum.

Two models are implemented, both using the SAME coordinates:
  theta1, theta2 = ABSOLUTE angles of arm 1 and arm 2, measured from the
  downward vertical, positive anticlockwise (as seen by the camera).

1. Ideal model     : massless rods, point masses m1, m2 at distances L1, L2.
2. Rigid-arm model : each arm + its attached masses is a rigid body described
                     by its mass, centre-of-mass distance and moment of inertia.

Both are written in the matrix form   M(theta) theta'' + C(theta, theta') + G(theta) = Q
where Q holds optional (non-conservative) pivot-friction torques.

The ideal model is just a special case of the rigid-arm model, so the code
converts ideal parameters into rigid-arm parameters and uses one solver.

ALL NUMERICAL VALUES IN THE __main__ DEMO ARE ILLUSTRATIVE, NOT MEASUREMENTS.

Version 1.1 (audit fixes, marked [v1.1]): parameter validation, simulation at
arbitrary times, NaN-safe angle unwrapping, input checks on smoothing,
energy-drift normalisation, normal-mode normalisation edge case.

Requires: numpy, scipy, matplotlib  (pip install numpy scipy matplotlib)
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

G_ACCEL = 9.81  # m s^-2; replace with your local value if known


# ---------------------------------------------------------------------------
# 1. PARAMETERS
# ---------------------------------------------------------------------------
@dataclass
class IdealParams:
    """Point masses on massless rods."""
    m1: float  # kg
    m2: float  # kg
    L1: float  # m, pivot O to mass 1 (also O to pivot P)
    L2: float  # m, pivot P to mass 2
    g: float = G_ACCEL
    b1: float = 0.0  # N m s, viscous friction at upper pivot O
    b2: float = 0.0  # N m s, viscous friction at middle pivot P


@dataclass
class RigidParams:
    """Two rigid assemblies.

    Assembly 1 = arm 1 + everything rigidly fixed to it (its movable masses,
                 the axle/bearing half of pivot P that belongs to arm 1).
    Assembly 2 = arm 2 + everything rigidly fixed to it.
    """
    M1: float   # kg, total mass of assembly 1
    M2: float   # kg, total mass of assembly 2
    d1: float   # m, distance between pivot O and pivot P
    a1: float   # m, distance O -> centre of mass of assembly 1
    a2: float   # m, distance P -> centre of mass of assembly 2
    I1O: float  # kg m^2, moment of inertia of assembly 1 about O
    I2P: float  # kg m^2, moment of inertia of assembly 2 about P
    g: float = G_ACCEL
    b1: float = 0.0
    b2: float = 0.0

    def __post_init__(self):
        """[v1.1] Reject physically impossible parameter sets."""
        for name in ("M1", "M2", "d1", "I1O", "I2P", "g"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive (got {getattr(self, name)})")
        if self.b1 < 0 or self.b2 < 0:
            raise ValueError("friction coefficients b1, b2 cannot be negative")
        # A body's inertia about a pivot can never be less than M a^2.
        if self.I1O < self.M1 * self.a1**2 * (1 - 1e-9):
            raise ValueError(f"I1O={self.I1O:.3e} < M1*a1^2={self.M1*self.a1**2:.3e}: impossible")
        if self.I2P < self.M2 * self.a2**2 * (1 - 1e-9):
            raise ValueError(f"I2P={self.I2P:.3e} < M2*a2^2={self.M2*self.a2**2:.3e}: impossible")


def ideal_to_rigid(p: IdealParams) -> RigidParams:
    """An ideal double pendulum IS a rigid-arm one with a1 = d1 = L1, a2 = L2,
    I1O = m1 L1^2 and I2P = m2 L2^2."""
    return RigidParams(M1=p.m1, M2=p.m2, d1=p.L1, a1=p.L1, a2=p.L2,
                       I1O=p.m1 * p.L1**2, I2P=p.m2 * p.L2**2,
                       g=p.g, b1=p.b1, b2=p.b2)


def model_constants(p: RigidParams):
    """The five combinations of parameters that the dynamics actually depend on."""
    J1 = p.I1O + p.M2 * p.d1**2          # effective inertia of arm 1 about O
    J2 = p.I2P                            # inertia of arm 2 about P
    K = p.M2 * p.d1 * p.a2                # coupling strength
    G1 = (p.M1 * p.a1 + p.M2 * p.d1) * p.g  # gravity torque scale, arm 1
    G2 = p.M2 * p.a2 * p.g                # gravity torque scale, arm 2
    return J1, J2, K, G1, G2


# ---------------------------------------------------------------------------
# 2. EQUATIONS OF MOTION
# ---------------------------------------------------------------------------
def mass_matrix(th1, th2, p):
    J1, J2, K, _, _ = model_constants(p)
    c = np.cos(th1 - th2)
    return np.array([[J1, K * c], [K * c, J2]])


def rhs(t, y, p: RigidParams):
    """Right-hand side of the FIRST-ORDER system y' = f(t, y).
    y = [theta1, theta2, omega1, omega2]."""
    th1, th2, w1, w2 = y
    J1, J2, K, G1, G2 = model_constants(p)
    s, c = np.sin(th1 - th2), np.cos(th1 - th2)

    # Velocity-dependent (centripetal-type) terms C and gravity terms G
    C = np.array([K * s * w2**2, -K * s * w1**2])
    Gv = np.array([G1 * np.sin(th1), G2 * np.sin(th2)])
    # Pivot friction: O resists w1; P resists the RELATIVE rate (w2 - w1)
    Q = np.array([-p.b1 * w1 + p.b2 * (w2 - w1), -p.b2 * (w2 - w1)])

    # Solve M * [a1, a2] = Q - C - G  (2x2 linear system, done explicitly)
    det = J1 * J2 - (K * c)**2           # > 0 always (see Part V)
    r1, r2 = Q - C - Gv
    a1 = (J2 * r1 - K * c * r2) / det
    a2 = (J1 * r2 - K * c * r1) / det
    return [w1, w2, a1, a2]


# ---------------------------------------------------------------------------
# 3. ENERGY
# ---------------------------------------------------------------------------
def energies(sol_y, p: RigidParams):
    """Return (T, V, E) arrays. Zero of V: both centres of mass level with O."""
    th1, th2, w1, w2 = sol_y
    J1, J2, K, G1, G2 = model_constants(p)
    T = 0.5 * J1 * w1**2 + 0.5 * J2 * w2**2 + K * np.cos(th1 - th2) * w1 * w2
    V = -G1 * np.cos(th1) - G2 * np.cos(th2)
    return T, V, T + V


def arm_energies(sol_y, p: RigidParams):
    """Split energy into 'arm 1' and 'arm 2' parts. The coupling term K c w1 w2
    belongs to neither arm alone; it is returned separately."""
    th1, th2, w1, w2 = sol_y
    J1, J2, K, G1, G2 = model_constants(p)
    E1 = 0.5 * J1 * w1**2 - G1 * np.cos(th1)
    E2 = 0.5 * J2 * w2**2 - G2 * np.cos(th2)
    Ec = K * np.cos(th1 - th2) * w1 * w2
    return E1, E2, Ec


# ---------------------------------------------------------------------------
# 4. SOLVER
# ---------------------------------------------------------------------------
def simulate(p: RigidParams, y0, t_end, fps=240, rtol=1e-10, atol=1e-12,
             method="DOP853", max_step=np.inf, t_eval=None):
    """Integrate from y0 = [th1, th2, w1, w2] (rad, rad/s) for t in [0, t_end].
    Output is sampled at `fps` points per second (match your camera), or at
    the times in `t_eval` if given [v1.1] (e.g. measured video timestamps,
    shifted so the release is t = 0; must be increasing and within [0, t_end])."""
    if len(y0) != 4:
        raise ValueError("y0 must be [theta1, theta2, omega1, omega2]")
    if t_eval is None:
        t_eval = np.arange(0.0, t_end, 1.0 / fps)
    else:
        t_eval = np.asarray(t_eval, float)
        if np.any(np.diff(t_eval) <= 0) or t_eval[0] < 0 or t_eval[-1] > t_end:
            raise ValueError("t_eval must be increasing and lie within [0, t_end]")
    sol = solve_ivp(rhs, (0.0, t_end), y0, args=(p,), method=method,
                    t_eval=t_eval, rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y


def normal_modes(p: RigidParams):
    """Small-angle normal modes: linearise about theta = 0.
    M0 theta'' + Kg theta = 0  ->  omega^2 are eigenvalues of M0^-1 Kg."""
    J1, J2, K, G1, G2 = model_constants(p)
    M0 = np.array([[J1, K], [K, J2]])
    Kg = np.diag([G1, G2])
    w2, vecs = np.linalg.eig(np.linalg.solve(M0, Kg))
    order = np.argsort(w2.real)
    omegas = np.sqrt(w2.real[order])
    vecs = vecs[:, order].real
    # [v1.1] normalise so theta1 amplitude = 1; if a mode has no theta1
    # component (only possible when K = 0), normalise by its largest entry
    scale = np.where(np.abs(vecs[0]) > 1e-12, vecs[0], vecs[np.argmax(np.abs(vecs), axis=0), [0, 1]])
    vecs = vecs / scale
    return omegas, vecs            # rad/s, columns = mode shapes (th1, th2)


# ---------------------------------------------------------------------------
# 5. ANGLE UTILITIES (used for both simulation and experiment)
# ---------------------------------------------------------------------------
def wrap(a):
    """Map angles to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def separation(ya, yb):
    """Angular separation D(t) between two runs, wrap-safe."""
    d1 = wrap(ya[0] - yb[0])
    d2 = wrap(ya[1] - yb[1])
    return np.sqrt(d1**2 + d2**2)


def angles_from_tracks(xO, yO, xP, yP, xB, yB):
    """Absolute angles from tracked points (Tracker convention: y UP).
    O = upper pivot, P = middle pivot, B = a marker on arm 2 (e.g. its tip).
    Returns UNWRAPPED theta1, theta2 in rad (continuous through full turns)."""
    th1 = np.arctan2(xP - xO, -(yP - yO))
    th2 = np.arctan2(xB - xP, -(yB - yP))
    return _unwrap_nan(th1), _unwrap_nan(th2)


def _unwrap_nan(a):
    """[v1.1] np.unwrap turns every value after a NaN into NaN. Unwrap the
    valid samples only and leave gaps as NaN. NOTE: if an arm turns more than
    180 deg during a gap, a 360 deg jump cannot be detected; keep gaps short."""
    a = np.asarray(a, float).copy()
    ok = np.isfinite(a)
    if ok.sum() > 1:
        a[ok] = np.unwrap(a[ok])
    return a


def smooth_derivatives(theta, dt, window=11, poly=3):
    """Savitzky-Golay fit of a local polynomial: returns smoothed theta,
    omega and alpha. `window` must be odd; widen it if the data are noisy,
    narrow it if fast features are being flattened.
    [v1.1] Requires EQUALLY SPACED samples with no NaN: check and resample
    first (experiment_tools.resample_uniform)."""
    theta = np.asarray(theta, float)
    if window % 2 == 0 or window <= poly:
        raise ValueError("window must be odd and larger than poly")
    if not np.all(np.isfinite(theta)):
        raise ValueError("theta contains NaN: fill or resample before smoothing")
    th = savgol_filter(theta, window, poly)
    om = savgol_filter(theta, window, poly, deriv=1, delta=dt)
    al = savgol_filter(theta, window, poly, deriv=2, delta=dt)
    return th, om, al


# ---------------------------------------------------------------------------
# 6. CHAOS DIAGNOSTICS
# ---------------------------------------------------------------------------
def largest_lyapunov(p: RigidParams, y0, t_total=60.0, d0=1e-8, tau=0.05,
                     t_transient=5.0):
    """Benettin-style estimate of the largest Lyapunov exponent (1/s).
    A reference and a shadow trajectory are advanced together; every `tau`
    seconds the separation is measured, its log-growth accumulated, and the
    shadow is pulled back to distance d0 along the same direction.
    Use only for the CONSERVATIVE model (b1 = b2 = 0)."""
    def step(y, dt):
        s = solve_ivp(rhs, (0, dt), y, args=(p,), method="DOP853",
                      rtol=1e-11, atol=1e-13)
        return s.y[:, -1]

    y = np.array(y0, float)
    for _ in range(int(t_transient / tau)):      # let it settle onto its orbit
        y = step(y, tau)
    rng = np.random.default_rng(0)
    v = rng.normal(size=4); v *= d0 / np.linalg.norm(v)
    z = y + v
    log_sum, times, running = 0.0, [], []
    n = int(t_total / tau)
    for k in range(1, n + 1):
        y, z = step(y, tau), step(z, tau)
        diff = z - y
        diff[:2] = wrap(diff[:2])
        d = np.linalg.norm(diff)
        log_sum += np.log(d / d0)
        z = y + diff * (d0 / d)
        times.append(k * tau); running.append(log_sum / (k * tau))
    return running[-1], np.array(times), np.array(running)


# ---------------------------------------------------------------------------
# 7. PLOTTING AND ANIMATION
# ---------------------------------------------------------------------------
def plot_angles(t, y, title="", ax=None, label=""):
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    ax.plot(t, np.degrees(y[0]), label=fr"$\theta_1$ {label}")
    ax.plot(t, np.degrees(y[1]), label=fr"$\theta_2$ {label}")
    ax.set_xlabel("time t (s)"); ax.set_ylabel("angle (deg)")
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    return ax


def plot_velocities(t, y, title=""):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(t, y[2], label=r"$\omega_1$"); ax.plot(t, y[3], label=r"$\omega_2$")
    ax.set_xlabel("time t (s)"); ax.set_ylabel(r"angular velocity (rad s$^{-1}$)")
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    return ax


def plot_energy(t, y, p, title=""):
    T, V, E = energies(y, p)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a.plot(t, T, label="kinetic T"); a.plot(t, V - V.min(), label="potential V (shifted)")
    a.plot(t, E - V.min(), "k", label="total E (shifted)")
    a.set_ylabel("energy (J)"); a.legend(); a.grid(alpha=0.3); a.set_title(title)
    # [v1.1] E0 can be ~0 (it depends on the arbitrary zero of V), so scale
    # the drift by G1+G2, the energy needed to lift both arms through 1 rad-ish
    _, _, _, G1, G2 = model_constants(p)
    b.plot(t, (E - E[0]) / (G1 + G2), "k")
    b.set_ylabel(r"$(E-E_0)/(G_1+G_2)$"); b.set_xlabel("time t (s)"); b.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_phase(y, title=""):
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for i, ax in enumerate(axs):
        ax.plot(np.degrees(wrap(y[i])), y[i + 2], ",", alpha=0.6)
        ax.set_xlabel(fr"$\theta_{i+1}$ (deg, wrapped)")
        ax.set_ylabel(fr"$\omega_{i+1}$ (rad/s)"); ax.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout()
    return fig


def positions(y, p: RigidParams, tip2=None):
    """Cartesian points for drawing: O, P, and the end of arm 2.
    tip2 = drawn length of arm 2 (defaults to 2*a2 for a rough picture)."""
    th1, th2 = y[0], y[1]
    tip2 = 2 * p.a2 if tip2 is None else tip2
    xP, yP = p.d1 * np.sin(th1), -p.d1 * np.cos(th1)
    xB, yB = xP + tip2 * np.sin(th2), yP - tip2 * np.cos(th2)
    return xP, yP, xB, yB


def animate(t, y, p: RigidParams, filename=None, skip=4, trail=150):
    """Animate the motion. skip = draw every n-th sample. Saving as .gif
    needs pillow (pip install pillow); .mp4 needs ffmpeg."""
    xP, yP, xB, yB = positions(y, p)
    R = 1.1 * (p.d1 + 2 * p.a2)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    line, = ax.plot([], [], "o-", lw=2, color="k")
    path, = ax.plot([], [], "-", lw=0.8, color="tab:red", alpha=0.6)
    txt = ax.text(0.02, 0.95, "", transform=ax.transAxes)

    def update(k):
        i = k * skip
        line.set_data([0, xP[i], xB[i]], [0, yP[i], yB[i]])
        j = max(0, i - trail)
        path.set_data(xB[j:i + 1], yB[j:i + 1])
        txt.set_text(f"t = {t[i]:.2f} s")
        return line, path, txt

    anim = FuncAnimation(fig, update, frames=len(t) // skip, interval=1000 * skip * (t[1] - t[0]), blit=True)
    if filename:
        anim.save(filename, fps=max(1, round(1 / (skip * (t[1] - t[0])))))
    return anim


# ---------------------------------------------------------------------------
# 8. INERTIA HELPERS (Part II)
# ---------------------------------------------------------------------------
def rod_inertia_about_point(m, length, s):
    """Uniform thin rod of mass m and length `length`, about an axis
    perpendicular to it at distance s from the rod's CENTRE."""
    return m * length**2 / 12 + m * s**2


def inertia_from_period(M, a, T, g=G_ACCEL):
    """Compound-pendulum method: small-oscillation period T of a rigid body
    of mass M swinging about a pivot a distance a from its centre of mass
    gives I_pivot = M g a T^2 / (4 pi^2)."""
    return M * g * a * T**2 / (4 * np.pi**2)


# ---------------------------------------------------------------------------
# 9. DEMO  (illustrative values only)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ILLUSTRATIVE parameters, NOT measured: aluminium-bar-like arms
    ideal = IdealParams(m1=0.30, m2=0.20, L1=0.30, L2=0.25)
    rigid = RigidParams(M1=0.30, M2=0.20, d1=0.30, a1=0.17, a2=0.13,
                        I1O=0.0115, I2P=0.0045)

    for name, p in [("ideal", ideal_to_rigid(ideal)), ("rigid-arm", rigid)]:
        w, v = normal_modes(p)
        print(f"{name:10s} normal-mode frequencies: "
              f"{w[0]/(2*np.pi):.3f} Hz, {w[1]/(2*np.pi):.3f} Hz; "
              f"shapes th2/th1 = {v[1,0]:+.2f}, {v[1,1]:+.2f}")

    y0 = np.radians([120.0, 0.0, 0.0, 0.0])  # th1, th2 in deg -> rad; w = 0
    t, y = simulate(rigid, y0, t_end=20)
    T, V, E = energies(y, rigid)
    _, _, _, G1, G2 = model_constants(rigid)
    print("max energy drift / (G1+G2):", np.max(np.abs(E - E[0])) / (G1 + G2))
    lam, _, _ = largest_lyapunov(rigid, y0, t_total=40)
    print(f"largest Lyapunov exponent estimate: {lam:.2f} s^-1")

    plot_angles(t, y, "Rigid-arm model, theta1(0)=120 deg (illustrative)")
    plot_energy(t, y, rigid, "Energy check")
    plot_phase(y, "Phase portraits")
    anim = animate(t, y, rigid)   # keep a reference or it will not play
    plt.show()
