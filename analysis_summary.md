# Analysis summary: illustrative double pendulum (SIMULATED data)

**Research question:** how accurately can an idealised model predict the motion of a real double pendulum, and where does it break down? These data are simulated (see README), so the answers describe the modelling method and the model's behaviour, not the physical apparatus.

## Result in one line

The ideal point-mass model fails within 0.2 s, mispredicting by 32° on data it was not fitted to. A rigid-body model built from the a-priori estimates predicts that unseen 16 s to 3.7°. Calibrating the one unknown, the upper arm's centre of mass and inertia, brings it to 0.72°. That is about twice the tracking-noise floor of 0.38°; the remainder is unmodelled dry friction and air drag.

## Data (`results/summary_metrics.csv`)

- 25.0 s clip at 59.95 Hz mean. 5 dropped frames; timing jitter 0.35 ms rms.
- 11 untracked samples. Gaps of up to 3 frames were interpolated; the one 4-frame gap was kept as a gap.
- Release fitted at t = 1.0019 s of the clip, from the held still segment.
- Initial state: θ1(0) = 42.02 ± 0.02°, θ2(0) = −23.37 ± 0.06°, ω(0) = 0 within ±0.022 and ±0.067 rad/s. The θ2 value includes a +0.6° bias from B-marker placement, which the calibrated fit recovers (0.56°).
- Angle noise, from the scatter of the arm lengths: 0.14° (θ1) and 0.35° (θ2).
- Ranges: θ1 from −35.3° to 41.4°; θ2 from −85.1° to 76.0°.
- Largest |ω|: 5.8 rad/s (arm 1) and 14.6 rad/s (arm 2). Largest |α|: 50 and 99 rad/s², against derivative noise of 1.9 and 4.8 rad/s².

## Model comparison (`results/model_comparison.csv`)

Each model's damping and two constant angle offsets were fitted on 0–8 s only. The table gives RMSE on 8–24 s, which no model saw.

| Model | θ1 (deg) | θ2 (deg) | Combined (deg) | First \|residual\| > 10° |
|---|---|---|---|---|
| Ideal point-mass | 19.6 | 25.7 | 32.3 | 0.20 s |
| Rigid body, a-priori estimates | 1.46 | 3.41 | 3.71 | never |
| Rigid body, calibrated upper arm | 0.36 | 0.62 | 0.72 | never |
| Tracking noise alone | 0.14 | 0.35 | 0.38 | — |

- **Ideal point-mass model:** it puts all of each arm's mass at one point, which gets the inertias badly wrong. With point masses, J1 = 0.0588 kg m², against 0.0421 for the calibrated rigid model; J2 = 0.0044, against 0.0070. Its frequencies are therefore wrong and its phase drifts at once (figure 12). Its fitted b2 = 0.020 N m s is 28 times the generator's viscous value: the fit uses "damping" to hide the model error, so it is not a friction estimate.
- **Rigid model with a-priori estimates:** the remaining 3.7° comes almost entirely from the upper-arm estimate. The geometric model gives a1 = 0.1215 m and I1O = 0.01114 kg m²; the hidden values are 0.1313 m and 0.01260 kg m².
- **Calibrated rigid model:** fitting a1 and the upper arm's radius of gyration from the motion gives a1 = 0.1317 m and I1O = 0.01262 kg m², within 0.3% of the hidden values. Its residuals (figure 9) average −0.03° with sd 0.51°, and the 5th–95th percentile range is −0.83° to +0.87°. But the lag-1 autocorrelation is 0.92: the residuals are smooth and systematic, not noise. Real dry friction and drag remain in them.

## Damping and energy (figures 6, 7, 10)

- **Energy from tracked angles** (calibrated constants, 1 s means): 0.468 J → 0.127 J. That is 0.341 J dissipated, a mean of 15 mW.
- **The decay is not exponential.** The decay time is 7.4 s over 0–6 s and 35 s after 6 s. Losses grow with speed: viscous friction scales as ω², drag as |ω|³ and dry friction as |ω|. A single exponential fits poorly (R² = 0.85).
- **Swing-amplitude peaks are not exponential either** (log-linear R² ≈ 0). Energy keeps moving between the arms, so neither arm's amplitude measures the damping. Figure 10 shows the peaks for information only.
- **Fitted viscous coefficients** (calibrated model): b1 = 1.44 × 10⁻³ and b2 = 7.4 × 10⁻⁴ N m s. These are **effective** values. They absorb the dry friction and drag, which is why b1 exceeds the generator's viscous 1.0 × 10⁻³. The fit standard errors are lower bounds because the residuals are correlated.
- **Without damping the model's energy is constant** (drift 7 × 10⁻¹⁰ J), so it cannot match any real pendulum. With fitted viscous damping it tracks the energy closely (figure 7).

## Small-angle approximation and normal modes

**Normal modes were not calculated.** Normal-mode theory replaces sin θ by θ, takes cos(θ1 − θ2) ≈ 1 and drops the ω² coupling terms. Here sin θ/θ is already 8.5% wrong at the largest θ1 (41°) and 33% wrong at the largest θ2 (85°). Both arms are below 10° only 15.6% of the time. Fitting two fixed frequencies would give misleading values: a large-amplitude pendulum is slower than its small-angle prediction, and its frequencies change as it decays. A separate small-angle trial is the right test of the modes.

## Sensitivity to initial conditions (figure 13, `results/sensitivity.csv`)

- **At this release (42°/−24°), sensitivity is weak.** Two model runs started 0.3° apart separate to at most 3.1°, then reconverge as damping removes energy. The measured initial-state uncertainty spreads the predictions by at most 0.4°, well below the model error.
- **Sensitivity rises steeply with amplitude.** The largest separation is 19.9° for a 60°/−30° release and 104° for 80°/0°, where arm 2 can go over the top. That is where long-term prediction fails even with a perfect model.
- **Separation does not keep growing.** Damping pushes the motion back towards the regular, low-energy regime, so separations shrink again later in every case.

## Numerical error vs physical model error (`results/numerical_error.csv`)

| Integrator tolerance (rtol) | Largest angle error vs rtol = 10⁻¹² |
|---|---|
| 10⁻⁴ | 0.051° |
| 10⁻⁶ | 0.0018° |
| 10⁻⁸ | 1.5 × 10⁻⁶ ° |
| 10⁻¹⁰ (used) | 1.4 × 10⁻⁸ ° |

At the tolerance used, numerical error is about 5 × 10⁷ times smaller than the 0.72° physical model error. Every discrepancy above is therefore physics, not numerics. Only very loose tolerances (10⁻⁴) approach the tracking-noise level.

## Where the idealised model breaks down

1. **Mass distribution.** Point masses misrepresent the inertia of real arms. This is the largest single error.
2. **Unknown parameters.** An uncertain upper-arm centre of mass costs several degrees. It can be calibrated from the motion, or measured directly (Method B of the lab guide needs no centre-of-mass measurement).
3. **Friction model.** Viscous friction alone leaves systematic residuals, because real losses depend on speed in other ways.
4. **Amplitude.** Above roughly 60°, sensitivity to the starting state limits prediction regardless of model quality.
5. **Measurement systematics.** Marker placement biases angles by tenths of a degree, comparable to the remaining model error.

## Figures (`figures/`, 300 dpi)

| # | File | Content |
|---|---|---|
| 1 | `01_theta1_vs_time.png` | Upper-arm angle |
| 2 | `02_theta2_vs_time.png` | Lower-arm angle (the break near 8.2 s is the 4-frame tracking gap) |
| 3 | `03_both_angles.png` | Both arms |
| 4 | `04_angular_velocities.png` | ω1, ω2 |
| 5 | `05_angular_accelerations.png` | α1, α2 (signal/noise 7) |
| 6 | `06_energy_evolution.png` | T, V, E (calibrated model) |
| 7 | `07_energy_damping_comparison.png` | Energy with and without damping, and from the data |
| 8 | `08_model_vs_trajectory.png` | Calibrated model vs trajectory, fitted window shaded |
| 9 | `09_residuals.png` | Residuals over time and their distribution |
| 10 | `10_amplitude_decay_damping.png` | Amplitude peaks and energy decay |
| 11 | `11_phase_space.png` | Phase space of both arms, coloured by time |
| 12 | `12_ideal_vs_rigid.png` | Ideal vs rigid predictions, first 10 s |
| 13 | `13_sensitivity.png` | Divergence of nearby starts, and spread from initial-state uncertainty |
