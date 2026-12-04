"""verify_double_pendulum.py - automatic checks of the simulation code.
Run:  python verify_double_pendulum.py   (all lines should say PASS)"""
import numpy as np
from scipy.signal import find_peaks
from double_pendulum import *

def check(name, ok): print(f"{'PASS' if ok else 'FAIL'}  {name}")

# 1. Ideal model agrees with an independently written textbook form
def textbook(y, m1, m2, L1, L2, g=G_ACCEL):
    t1, t2, w1, w2 = y; d = t1 - t2; den = 2*m1 + m2 - m2*np.cos(2*d)
    a1 = (-g*(2*m1+m2)*np.sin(t1) - m2*g*np.sin(t1-2*t2)
          - 2*np.sin(d)*m2*(w2**2*L2 + w1**2*L1*np.cos(d))) / (L1*den)
    a2 = (2*np.sin(d)*(w1**2*L1*(m1+m2) + g*(m1+m2)*np.cos(t1)
          + w2**2*L2*m2*np.cos(d))) / (L2*den)
    return np.array([a1, a2])
ip = IdealParams(0.3, 0.2, 0.3, 0.25); p = ideal_to_rigid(ip)
states = np.random.default_rng(1).uniform(-6, 6, (1000, 4))
err = max(np.max(np.abs(np.array(rhs(0, s, p))[2:] - textbook(s, 0.3, 0.2, 0.3, 0.25))) for s in states)
check(f"ideal EOM matches textbook form (max diff {err:.1e})", err < 1e-9)

# 2. Energy conserved without friction (chaotic run, 30 s)
rig = RigidParams(0.30, 0.20, 0.30, 0.17, 0.13, 0.0115, 0.0045)
t, y = simulate(rig, np.radians([120, -30, 0, 0]), 30)
E = energies(y, rig)[2]; drift = np.max(np.abs(E - E[0])) / np.ptp(energies(y, rig)[0])
check(f"energy drift / kinetic-energy range = {drift:.1e}", drift < 1e-6)

# 3. Energy never increases with friction
pd = RigidParams(**{**rig.__dict__, "b1": 2e-4, "b2": 1e-4})
t, y = simulate(pd, np.radians([90, 0, 0, 0]), 20)
check("damped energy never increases", np.all(np.diff(energies(y, pd)[2]) < 1e-12))

# 4. m2 -> 0 recovers the simple pendulum (5 deg: exact period 0.05% above small-angle)
sp = ideal_to_rigid(IdealParams(0.3, 1e-9, 0.3, 0.25))
t, y = simulate(sp, np.radians([5, 0, 0, 0]), 20, fps=1000)
T = np.mean(np.diff(t[find_peaks(y[0])[0]])); T0 = 2*np.pi*np.sqrt(0.3/G_ACCEL)
check(f"simple-pendulum limit: T = {T:.4f} s vs {T0:.4f} s", abs(T/T0 - 1) < 1e-3)

# 5. Normal-mode formula agrees with the simulated spectrum
for prm, name in [(p, "ideal"), (rig, "rigid")]:
    w, _ = normal_modes(prm)
    t, y = simulate(prm, [0.02, 0, 0, 0], 200, fps=200)
    f = np.fft.rfftfreq(len(t), t[1]); S = np.abs(np.fft.rfft(y[0]))
    peaks = f[find_peaks(S, height=0.05*S.max())[0]]
    check(f"{name}: modes {np.round(w/2/np.pi,3)} Hz, FFT peaks {peaks} Hz",
          np.allclose(np.sort(peaks)[:2], w/2/np.pi, atol=0.01))

# 6. Angle extraction from tracked points round-trips, including full turns
t, y = simulate(rig, np.radians([150, 0, 0, 0]), 10, fps=240)
xP, yP = 0.3*np.sin(y[0]), -0.3*np.cos(y[0])
xB, yB = xP + 0.2*np.sin(y[1]), yP - 0.2*np.cos(y[1])
th1, th2 = angles_from_tracks(0, 0, xP, yP, xB, yB)
check("angles_from_tracks round-trip", np.allclose(th1, y[0]) and np.allclose(th2, y[1]))
