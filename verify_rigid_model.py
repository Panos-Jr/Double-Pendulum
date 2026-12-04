"""verify_rigid_model.py - independent checks of the RIGID-ARM model and
damping terms, which verify_double_pendulum.py does not test directly.
Run:  python verify_rigid_model.py   (all lines should say PASS; needs sympy)"""
import numpy as np
from double_pendulum import RigidParams, rhs, simulate, model_constants, energies

def check(name, ok): print(f"{'PASS' if ok else 'FAIL'}  {name}")

rig = RigidParams(0.30, 0.20, 0.30, 0.17, 0.13, 0.0115, 0.0045)   # ILLUSTRATIVE

# 1. Symbolic: build T and V from the geometry with sympy, apply Euler-Lagrange,
#    and compare with rhs() at random states. Independent of the hand derivation.
try:
    import sympy as sp
    t = sp.symbols("t")
    M1, M2, d1, a1, a2, I1O, I2P, g = sp.symbols("M1 M2 d1 a1 a2 I1O I2P g", positive=True)
    th1, th2 = sp.Function("th1")(t), sp.Function("th2")(t)
    xc2 = d1*sp.sin(th1) + a2*sp.sin(th2); yc2 = -d1*sp.cos(th1) - a2*sp.cos(th2)
    I2c = I2P - M2*a2**2                                   # parallel-axis theorem
    T = (sp.Rational(1, 2)*I1O*th1.diff(t)**2
         + sp.Rational(1, 2)*M2*(xc2.diff(t)**2 + yc2.diff(t)**2)
         + sp.Rational(1, 2)*I2c*th2.diff(t)**2)
    V = M1*g*(-a1*sp.cos(th1)) + M2*g*yc2
    L = T - V
    eqs = [sp.diff(L.diff(q.diff(t)), t) - L.diff(q) for q in (th1, th2)]
    acc = sp.solve(eqs, [th1.diff(t, 2), th2.diff(t, 2)], dict=True)[0]
    w1, w2, q1, q2 = sp.symbols("w1 w2 q1 q2")
    sub = {th1.diff(t): w1, th2.diff(t): w2}
    f = sp.lambdify((q1, q2, w1, w2, M1, M2, d1, a1, a2, I1O, I2P, g),
                    [acc[th1.diff(t, 2)].subs(sub).subs({th1: q1, th2: q2}),
                     acc[th2.diff(t, 2)].subs(sub).subs({th1: q1, th2: q2})], "numpy")
    states = np.random.default_rng(3).uniform(-6, 6, (300, 4))
    pv = (rig.M1, rig.M2, rig.d1, rig.a1, rig.a2, rig.I1O, rig.I2P, rig.g)
    err = max(np.max(np.abs(np.array(rhs(0, s, rig))[2:] - np.array(f(*s, *pv)))) for s in states)
    check(f"rigid EOM = sympy Euler-Lagrange from geometry (max diff {err:.1e})", err < 1e-9)
except ImportError:
    print("SKIP  sympy not installed (pip install sympy)")

# 2. Newtonian check: d(L_O)/dt equals the gravitational torque about O
#    (angular-momentum theorem for the whole system; no Lagrangian used).
J1, J2, K, G1, G2 = model_constants(rig)
tt, y = simulate(rig, np.radians([120, -30, 0, 0]), 5, fps=2000)
th1, th2, w1, w2 = y
LO = J1*w1 + J2*w2 + K*(w1 + w2)*np.cos(th1 - th2)
torque = -G1*np.sin(th1) - G2*np.sin(th2)
dLdt = np.gradient(LO, tt)
rel = np.max(np.abs(dLdt - torque)[5:-5]) / np.max(np.abs(torque))
check(f"dL_O/dt = gravity torque about O (max rel. diff {rel:.1e})", rel < 1e-4)

# 3. Newtonian check for arm 2 about the ACCELERATING pivot P:
#    I2P*alpha2 = torque_gravity_about_P - M2 (r_PC x a_P)
a = np.array([rhs(0, s, rig) for s in y.T]).T          # accelerations
aPx = rig.d1*(a[2]*np.cos(th1) - w1**2*np.sin(th1))
aPy = rig.d1*(a[2]*np.sin(th1) + w1**2*np.cos(th1))
rx, ry = rig.a2*np.sin(th2), -rig.a2*np.cos(th2)
lhs = rig.I2P*a[3]
rhs2 = -G2*np.sin(th2) - rig.M2*(rx*aPy - ry*aPx)
check(f"arm-2 torque balance about moving pivot (max diff {np.max(np.abs(lhs-rhs2)):.1e} N m)",
      np.max(np.abs(lhs - rhs2)) < 1e-10)

# 4. Damping: dE/dt must equal -b1 w1^2 - b2 (w2-w1)^2 exactly
pd = RigidParams(**{**rig.__dict__, "b1": 3e-4, "b2": 2e-4})
tt, y = simulate(pd, np.radians([90, 20, 0, 0]), 4, fps=4000)
E = energies(y, pd)[2]
pred = -pd.b1*y[2]**2 - pd.b2*(y[3]-y[2])**2
rel = np.max(np.abs(np.gradient(E, tt) - pred)[5:-5]) / np.max(np.abs(pred))
check(f"dE/dt = -b1 w1^2 - b2 (w2-w1)^2 (max rel. diff {rel:.1e})", rel < 1e-3)
