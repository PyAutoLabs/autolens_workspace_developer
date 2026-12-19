# MACS J0416: two cluster likelihoods

This case study starts from the real Bergamini et al. (2023, A&A 674, A79)
cluster model and spectroscopy: **237 images of 88 source families**, with
**222 dPIE mass components**. The expanded published best model includes four
diffuse dark-matter halos, two individually modelled galaxies, four gas components
and 212 further member components. All are retained.

Sources: [paper](https://doi.org/10.1051/0004-6361/202244834),
[authors' model release](https://www.fe.infn.it/astro/lensing/M0416_Bergamini22/),
[CDS catalogue](https://doi.org/10.26093/cds/vizier.36740079).
The original release files and download URLs/SHA256 hashes are retained under
`dataset/paper_ii/macs0416/`; observations and generated products are git-ignored.

## Run from the developer workspace root

Activate the task environment first and use its installed PyAutoLens interpreter.

```bash
python scripts/paper_ii/macs0416/prepare.py --download
python scripts/paper_ii/macs0416/preview.py
python scripts/paper_ii/macs0416/fit.py --plane source
python scripts/paper_ii/macs0416/fit.py --plane image --families 1 12.1 --tag image_smoke
# A bounded diagnostic search, once the seed check is satisfactory:
python scripts/paper_ii/macs0416/fit.py --plane source --families 1 --run --calls 200 --tag diagnostic
python scripts/paper_ii/macs0416/fit.py --plane image --families 1 --run --calls 200 --tag diagnostic
```

Add `--diagnostics` to record chi-squared and predicted positions as well (extra evaluations).
Without `--run`, fit.py evaluates the published seed and writes a check receipt.
Without `--families`, it uses all 88 families. Source and image objectives are
alternative fits to the same data: never sum them. Outputs are separated by plane
and run tag. Use distinct tags for distinct experiments. The initial pilot varies
only four diffuse-halo velocity dispersions within ±5% of the published values.
Everything else is fixed; this is not the full published parameter space or a
posterior-convergence demonstration. Fixed expanded member masses avoid guessing
how to translate the original shared luminosity-scaling priors.

## Conventions and likelihood choices

- Reference RA/Dec comes from best.par. Coordinates are `(north, west)` in arcsec,
  using Lenstool's linear tangent offsets; no east/west angle flip is applied.
- Native dPIEMass parameters match profil 81: fiducial velocity dispersion in km/s,
  mass ellipticity, angle counter-clockwise from positive west, angular core/cut
  radii. H0=70 and Om0=0.3 are used in both profiles and ray tracing.
- Profiles normalize at the furthest source plane, z=6.629. All source planes
  remain in the shared model even when checking a subset, preserving ray-tracing
  normalization. Each family retains its measured redshift.
- Decimal image IDs denote separate source knots. Original position errors are
  retained (0.3734 or 0.7467 arcsec); they are not replaced with the 0.2 value in
  bestopt.par. Error interpretation must be checked against Lenstool before a
  numerical likelihood-parity claim.
- Source mode uses `FitPositionsSourceSolved`: Jacobian weighting and analytic
  source-centre marginalization. Its likelihood contains more than chi-squared.
- Image mode uses `FitPositionsImagePairRepeatSolved` with an explicit
  `unmatched_model_policy='ignore'`: each observed image contributes its nearest
  predicted-image residual. Repeated associations are allowed. Unobserved model
  images are not penalized because knot-detection completeness is unknown.
  The solved source centre is a source-plane solution, not a separately optimized
  image-plane centre. This is not exactly the original Lenstool objective.
- The solver covers the published field (west -50 to 60, north -80 to 40 arcsec),
  with initial 1-arcsec pixels, 0.01-arcsec refinement and magnification threshold
  0.1. Grid/refinement/magnification completeness must be tested before inference.

## What remains before a paper result

Compare predicted positions/residuals with chires.dat across the catalogue;
check solver completeness, positional-error interpretation and knot correlations.
Restore the scientifically motivated free halo and member-scaling parameters;
then run both full-catalogue searches with matching priors and convergence checks.
`--jax` selects the available JAX likelihood path but is not a gradient validation
or GPU performance result. Validate derivatives against finite differences before
adding a gradient search, and compare its recovery against Nautilus. The desired
under-hour GPU fit is a hypothesis, not an established result.

The catalogue preview is a constraint map, not the eventual HFF imaging figure.

## Published-model validation and bounded recovery

`validate_published.py` exercises the original global point solver on all 88
families, saving a resumable receipt per family. It exposes close-pair failures;
its aggregate RMS must not be mistaken for a validated reconstruction.

`audit_reference.py` audits the reference-file residual convention. Published
predictions are reconstructed as `(y_observed + dy, x_observed - dx)` in this
workspace's north/west frame. `refine_images.py` estimates a shared source centre
per family from those rounded predictions, then uses library deflections and
Jacobians to solve the lens equation locally. This checks the imported published
mass model and known image branches; it does not establish global completeness.
Repeated associations already present in the released residuals are distinguished
from unexpected duplicate solutions. The same script separately evaluates the
library's analytically solved source centres, so the difference in objectives
remains visible.

```bash
python scripts/paper_ii/macs0416/validate_published.py
python scripts/paper_ii/macs0416/audit_reference.py
python scripts/paper_ii/macs0416/refine_images.py
python scripts/paper_ii/macs0416/recovery.py --run --calls 1000 \
  --validation output/paper_ii/macs0416/validation/local_refinement_v1/literature_centres.json
python scripts/paper_ii/macs0416/refine_images.py \
  --recovery output/paper_ii/macs0416/recovery/bounded_recovery_v1/summary.json
```

`recovery.py` runs Nautilus directly, following this developer workspace's minimal
sampler examples. It uses all 237 constraints with the source-plane marginalized
likelihood, 50 live points, four ±5% uniform dispersion priors, seed 416 and a
1,000-call budget. The fixed-shape, single-mass-plane case permits an exact
sigma-squared deflection/Jacobian basis cache. This is checked against all 88
standard-library seed likelihoods and six perturbed family likelihoods before
sampling. It is a restricted recovery diagnostic, not a general likelihood/GPU
speed benchmark. All sampled evaluations and the sampler checkpoint are retained.
A capped run is not evidence of posterior convergence or recovery from broad priors.

## Matched image-plane pilot and parameter-dependent coverage

The image pilot is `image_recovery.py`, confined to this developer checkout.
It preserves the source run's 237 images, errors, redshifts, four free dispersions,
±5% uniform priors, 50 live points and seed 416. The batch size is reduced from
50 to 10 to bound expensive image-evaluation batches. Both use analytically solved
source centres; image mode scores observed-only nearest-image residuals with
repeated associations allowed. It does not introduce free source-centre parameters.
Compare image-position RMS and fitted parameters, not raw log likelihood/evidence
between the different objectives and their normalization/marginalization terms.

`image_engine.py` vectorizes the unchanged library dPIE deflections over mass
components with JAX, on CPU in this environment. It uses direct lens-equation
refinement with finite-difference Jacobians; there is no interpolated mass map or
replacement source-plane score. The moving-coordinate deflections match the
standard seed calculations to ~1e-12. The final image objective is checked against
the existing library image-pair class supplied identical solved positions.

`varying_coverage.py` probes the seed, four weighted posterior draws and four
uniform full-prior draws. Small starting sets missed branches on wide-prior draws.
`expanded_coverage.py` checks nested 25/49 starts. Independent standard triangle
solver checks use `solver_sweep.py --probe ...` on families 1, 14.1 and 16.2 for
one posterior and one prior draw. These finite tests support a bounded pilot,
not a proof of coverage everywhere in the prior or completeness of extra images.

```bash
python scripts/paper_ii/macs0416/image_recovery.py \
  --calls 1000 --timeout 1800 --tag matched_image_v2
```

The sampler uses 25 starts per observed position. Every tenth evaluation and each
new best sample are audited with 49 starts. A >0.02-arcsec per-image residual
change or >0.05 log-likelihood change stops the run and writes
`coverage_failure.json`; this must be investigated before restarting. Evaluation
records are flushed to `evaluations.jsonl`, the sampler writes `nautilus.hdf5`,
and a normal capped/completed exit writes `summary.json`. The timeout is checked
between sampler batches, so a final batch may overrun it. Use a new tag to preserve
an existing run. No background monitoring or scheduled automation is installed.

The first live trial (`matched_image_v1`) is explicitly invalidated: local starts
found no images for two families on a wide-prior sample. Version 2 uses the
unchanged full-field PointSolver (0.5-arcsec initial grid) as a fallback for any
family with no local roots, then refines those candidates and verifies the lens
equation. If the global search also fails, the run stops for investigation.
The problematic sample was checked with this fallback; counter-images were found
for both 202.1 and 210.4. No arbitrary missing-image score from v1 is reused.
