"""Generate the illustrative figures for the guide (simulation only, no measured data)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from double_pendulum import *

C1, C2, C3, GREY, INK = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#888", "lines.linewidth": 1.6, "figure.dpi": 150,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})
NOTE = "ILLUSTRATIVE SIMULATION - not experimental data"
def stamp(fig): fig.text(0.99, 0.005, NOTE, ha="right", va="bottom", fontsize=7.5, color=GREY)

ideal = ideal_to_rigid(IdealParams(m1=0.30, m2=0.20, L1=0.30, L2=0.25))
rigid = RigidParams(M1=0.30, M2=0.20, d1=0.30, a1=0.17, a2=0.13, I1O=0.0115, I2P=0.0045)

# Fig 1: ideal vs rigid, same initial conditions, small and large
fig, axs = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
for ax, ang, ttl in [(axs[0], 10, "Small start (theta1 = 10 deg): both models oscillate regularly, at different frequencies"),
                     (axs[1], 120, "Large start (theta1 = 120 deg): the two models drift visibly apart within ~1 s")]:
    for p, c, n in [(ideal, GREY, "ideal point-mass model"), (rigid, C1, "rigid-arm model")]:
        t, y = simulate(p, np.radians([ang, 0, 0, 0]), 8)
        ax.plot(t, np.degrees(y[0]), color=c, label=n)
    ax.set_title(ttl, fontsize=10); ax.set_ylabel(r"$\theta_1$ (deg)")
axs[0].legend(loc="upper right", frameon=False, fontsize=9); axs[1].set_xlabel("time t (s)")
fig.tight_layout(); stamp(fig); fig.savefig("figs/fig1_ideal_vs_rigid.png"); plt.close(fig)

# Fig 2: energy check: tight vs loose tolerance vs damping
fig, ax = plt.subplots(figsize=(8, 3.6))
y0 = np.radians([120, -30, 0, 0])
t, y = simulate(rigid, y0, 30); E = energies(y, rigid)[2]
ax.plot(t, (E - E[0]) * 1e3, color=C1, label="DOP853, rtol=1e-10 (drift ~1e-8 of total)")
t, y = simulate(rigid, y0, 30, rtol=1e-4, atol=1e-6, method="RK45"); E = energies(y, rigid)[2]
ax.plot(t, (E - E[0]) * 1e3, color=C2, label="RK45, rtol=1e-4 (numerical error)")
pd = RigidParams(**{**rigid.__dict__, "b1": 2e-4, "b2": 1e-4})
t, y = simulate(pd, y0, 30); E = energies(y, pd)[2]
ax.plot(t, (E - E[0]) * 1e3, color=C3, label="with pivot friction b1=2e-4, b2=1e-4 N m s")
ax.set_xlabel("time t (s)"); ax.set_ylabel("E(t) - E(0) (mJ)")
ax.set_title("Physical friction loses energy steadily; loose tolerances leak it erratically")
ax.legend(frameon=False, fontsize=9); fig.tight_layout(); stamp(fig); fig.savefig("figs/fig2_energy.png"); plt.close(fig)

# Fig 3: phase portraits small vs large
fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
for ax, ang, c, ttl in [(axs[0], 10, C1, "theta1(0)=10 deg: orderly band of quasi-periodic loops"),
                        (axs[1], 120, C2, "theta1(0)=120 deg: tangled, space-filling")]:
    t, y = simulate(rigid, np.radians([ang, 0, 0, 0]), 60, fps=200)
    th = np.degrees(wrap(y[1])); om = y[3].copy()
    jump = np.abs(np.diff(th)) > 180; th = th.astype(float); th[1:][jump] = np.nan  # break line at +-180 wrap
    ax.plot(th, om, lw=0.4, color=c)
    ax.set_xlabel(r"$\theta_2$ (deg, wrapped to $\pm180$)"); ax.set_ylabel(r"$\omega_2$ (rad/s)"); ax.set_title(ttl, fontsize=10)
fig.tight_layout(); stamp(fig); fig.savefig("figs/fig3_phase.png"); plt.close(fig)

# Fig 4: divergence for 0.5 deg difference
fig, ax = plt.subplots(figsize=(8, 3.8))
for ang, c in [(10, C1), (120, C2)]:
    a = simulate(rigid, np.radians([ang, 0, 0, 0]), 20)
    b = simulate(rigid, np.radians([ang + 0.5, 0, 0, 0]), 20)
    ax.semilogy(a[0], np.degrees(separation(a[1], b[1])), color=c, label=f"theta1(0) = {ang} deg vs {ang+0.5} deg")
ax.axhline(np.degrees(np.sqrt(2) * np.pi), color=GREY, ls="--", lw=1)
ax.text(0.2, np.degrees(np.sqrt(2) * np.pi) * 1.15, "maximum possible D (both angles opposite)", color=GREY, fontsize=8.5)
ax.set_xlabel("time t (s)"); ax.set_ylabel("separation D(t) (deg, log scale)")
ax.set_title("A 0.5 deg release difference stays small at low energy but saturates within ~2 s at high energy")
ax.legend(frameon=False, fontsize=9, loc="lower right"); fig.tight_layout(); stamp(fig); fig.savefig("figs/fig4_divergence.png"); plt.close(fig)

# Fig 5: Lyapunov running estimate
fig, ax = plt.subplots(figsize=(8, 3.4))
for ang, c in [(10, C1), (120, C2)]:
    lam, ts, run = largest_lyapunov(rigid, np.radians([ang, 0, 0, 0]), t_total=60)
    ax.plot(ts, run, color=c, label=f"theta1(0) = {ang} deg: lambda -> {lam:.2f} s^-1")
ax.set_xlabel("averaging time (s)"); ax.set_ylabel(r"running estimate of $\lambda_{max}$ (s$^{-1}$)")
ax.set_title("Lyapunov estimate settles positive for the large start, decays toward 0 for the small one")
ax.legend(frameon=False, fontsize=9); fig.tight_layout(); stamp(fig); fig.savefig("figs/fig5_lyapunov.png"); plt.close(fig)

# Fig 6: energy exchange between arms (small angle, arm 1 released alone)
t, y = simulate(rigid, np.radians([15, 0, 0, 0]), 20)
E1, E2, Ec = arm_energies(y, rigid)
J1, J2, K, G1, G2 = model_constants(rigid)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(t, (E1 + G1) * 1e3, color=C1, label="arm 1 energy")
ax.plot(t, (E2 + G2) * 1e3, color=C2, label="arm 2 energy")
ax.plot(t, Ec * 1e3, color=GREY, lw=1, label="coupling term K cos(th1-th2) w1 w2")
ax.set_xlabel("time t (s)"); ax.set_ylabel("energy above rest (mJ)")
ax.set_title("Released from arm 1 only, energy flows back and forth between the arms")
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); fig.tight_layout(); stamp(fig); fig.savefig("figs/fig6_energy_exchange.png"); plt.close(fig)

# Fig 7: noise amplification demo
rng = np.random.default_rng(3)
t, y = simulate(rigid, np.radians([30, 0, 0, 0]), 4, fps=120)
dt = t[1] - t[0]
noisy = y[0] + rng.normal(0, np.radians(0.3), size=t.size)
w_fd = np.gradient(noisy, dt)
_, w_sg, _ = smooth_derivatives(noisy, dt, window=15, poly=3)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(t, w_fd, color=GREY, lw=0.9, label="finite difference of noisy angle")
ax.plot(t, y[2], color=INK, lw=2.4, label="true omega1")
ax.plot(t, w_sg, color=C1, lw=1.4, ls="--", label="Savitzky-Golay (15 points, cubic)")
ax.set_xlabel("time t (s)"); ax.set_ylabel(r"$\omega_1$ (rad/s)")
ax.set_title("0.3 deg tracking noise at 120 fps becomes ~0.5 rad/s noise in a raw derivative")
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); fig.tight_layout(); stamp(fig); fig.savefig("figs/fig7_noise.png"); plt.close(fig)
print("raw fd noise std", np.std(w_fd - y[2]), "sg std", np.std(w_sg - y[2]))
for p, n in [(ideal, "ideal"), (rigid, "rigid")]:
    w, v = normal_modes(p); print(n, w / 2 / np.pi, v[1])
