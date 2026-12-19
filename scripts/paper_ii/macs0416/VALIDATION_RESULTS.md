# MACS J0416: published-model validation and bounded recovery

All changes are workspace scripts on `feature/pyautolens-ii-case-studies`.
No library source was changed. Results use all 237 positions in 88 families.

## Published model

Reconstructed the reference predictions from the authors' rounded `chires.dat`
using north/west offsets `(y + dy, x - dx)`. The residual x convention differs
from the workspace's coordinate direction. A shared source centre for each family
was estimated from these predictions, then image positions were independently
refined with library deflections and Jacobians at fixed published mass parameters.

- Reproduced RMS: 0.42976542 arcsec.
- RMS from rounded published residual magnitudes: 0.42971338 arcsec.
- Median / maximum absolute per-image residual-magnitude difference:
  0.002761 / 0.008799 arcsec.
- All 237 local lens-equation roots converged below 1e-7 arcsec in the source plane.
- Repeated associations occur in 14.1, 202.2 and 211 and are also present in the
  rounded reference predictions; no unexpected duplicate associations were found.

This is a conditional reproduction of the released mass model's predictions,
using reference-derived source centres. It is not an independent parameter fit,
a posterior comparison, or proof that every possible image has been found.
The default global solver misses some close images. Its complete audit is retained
separately; local refinement is a workspace workaround for known images only.
The unchanged global solver gave 5.0173 arcsec RMS with duplicate nearest matches
in nine families (including three already present in the reference). This is a
failed global-solver configuration, not a failure to reproduce the released mass
model locally. Do not launch the full image-plane sampler with this configuration.

## Bounded Nautilus recovery

Used the library's Jacobian-weighted, analytically marginalized source-plane
objective, four diffuse-halo dispersions with ±5% uniform priors, 50 live points,
random seed 416 and a 1,000-call cap. Other mass parameters remain fixed.

- Calls: 1000; convergence: **not reached** (budget stop).
- Seed / best sampled log likelihood: -388.075301 / -386.859376.
- Published dispersions (km/s): [615.056716, 466.554196, 308.963881, 707.090254].
- Best sampled dispersions (km/s): [613.4389980451625, 463.02173426249414, 313.4933906441545, 709.8418043253447].
- Best sample's local image-position RMS: 0.43871382 arcsec,
  essentially unchanged from 0.43863615 arcsec at the published mass seed when
  using the library's solved source centres. No image-RMS improvement is claimed.
- All 237 best-sample local roots converged; repeated associations in 202.2 and
  211 remain, with no additional duplicates relative to the literature cases.

The workspace cache uses the exact sigma-squared dependence of deflections for
this fixed-shape, single-mass-plane problem. It matched all 88 seed likelihoods
and six perturbed family likelihoods against the standard library to ~1e-9.
The 19.69-second sampling leg excludes setup/validation and
is **not** a general cluster-fit, gradient, GPU or full-model timing benchmark.
Every evaluated sample and the Nautilus checkpoint are preserved locally.

## Next scientific step

Improve image-solver completeness through workspace configuration/local refinement
before a full image-plane search. Retain per-family residual inspection: similar
aggregate RMS can hide differing residuals. Expand free halo/member-scaling
parameters and budgets only after fixing the comparison objective and priors.
No full posterior or automated recovery from broad initial conditions is claimed.
