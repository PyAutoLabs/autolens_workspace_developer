# SPT0418−47: one lens, two views

Initial setup for PyAutoLens II. No real joint fit has been run. The model is a
parametric pilot, not the final SLaM case study or a validated scientific result.

## Run from the developer workspace root

Use the activated PyAutoLabs environment (Python with the current stack, astropy and JAX).

```bash
python scripts/paper_ii/jwst_alma/acquire.py --download-jwst
python scripts/paper_ii/jwst_alma/fit.py --config scripts/paper_ii/jwst_alma/config.template.json --search nautilus
```

The template intentionally stops with a list of missing preparation checks. Copy it
and fill it only after preparing/reviewing the inputs. `--search prodigy` selects a
bounded gradient MAP pilot and additionally requires a passed gradient check. The
Nautilus pilot is capped at 2,000 evaluations; neither cap is a convergence claim.
Raw data and output are ignored by git. Acquisition receipts retain URLs and SHA256.

## Verified archive leads

- JWST programme 1355, TEMPLATES. Public exploratory F444W Grizli v4 science/weight
  mosaics: https://s3.amazonaws.com/grizli-v2/JwstMosaics/v4/index.html
  These are an early reduction, not an endorsed final paper dataset. Audit calibration
  and prefer a suitably validated current reduction for publication.
- Published joint JWST/ALMA observations and programme identifiers:
  https://www.nature.com/articles/s41586-023-05998-6
- ALMA archive query on 2026-11-12 confirms three public Band 7 observing groups:
  `2016.1.01374.S`: `uid://A001/X894/X2f`, `uid://A001/X894/X2d`;
  `2016.1.01499.S`: `uid://A001/X87a/X837`.
  Different phase centres must be reconciled before combining the observations.
- https://archive.stsci.edu/hlsp/templates lists ancillary continuum images.
  Those images are useful for visualisation but do not replace visibility fitting.
- JWST modelling context: https://doi.org/10.1093/mnras/staf491

## Next preparation steps

1. Inspect the downloaded mosaic; choose the lens centre, sky frame and cutout.
   Verify the units, weight-map definition, correlated-noise correction and background.
   Obtain/construct a validated band- and reduction-matched PSF. Never invent one just
   to start a real fit. The companion needs explicit modelling or documented masking.
2. Retrieve the calibrated ALMA measurement sets or restore them using the archive
   calibration scripts and their CASA version. The local environment lacks CASA.
   Record flags, line-free channels, averaging, phase-centre shifts and Stokes-I
   combination; propagate weights correctly. Export N×2 real/imaginary visibility
   and noise arrays, N×2 uv coordinates in wavelengths, and a primary-beam image.
   Verify signs, units and flux against a dirty-image reconstruction.
3. Prepare the JWST image/noise/PSF and ALMA arrays in a common sky frame. Fill the
   configuration with verified redshifts and data-unit-appropriate intensity priors.
   The other model priors in `model.py` are provisional and need review too.
4. Check the combined likelihood and autodifferentiated gradients against finite
   differences. Validate the relative astrometric offset and primary-beam treatment.
   DFT is for a small correctness pilot; its memory cost precludes blindly loading
   millions of visibilities. Choose justified averaging and/or validate the scalable
   transformer before production. Do not silently subsample a scientific dataset.
5. Run the two bounded pilots. Then adapt the current inline SLaM template from
   `autolens_workspace/scripts/guides/modeling/slam_start_here.py`: source light,
   pixelised source, lens light and mass refinement, with separate source emission
   in the joint graph. This chaining is planned, not implemented in this pilot.
6. Compare final same-prior fits, distinguish MAP from posterior inference, and
   produce data/model/residual and source-reconstruction panels.

## Checks performed

The pilot model constructs against the current local stack: mass and shear objects
are shared across factors, source objects are independent. The preparation gate is
expected to reject the untouched template. No claim of numerical or gradient parity
is made before observational inputs are prepared.


## Validation update — 2026-11-12

A current MAST F444W i2d product is downloaded: `jw01355-o016_t001_nircam_clear-f444w_i2d.fits`,
processed with JWST 3.0.0 / `jwst_1584.pmap` on 2026-10-13. This is distinct from the
initial Grizli mosaic: 0.063008 arcsec/pixel, MJy/sr, a rotated native WCS. Do not reuse
Grizli pixel scale, orientation or PSF assumptions with it.

`ERR**2` matches VAR_POISSON + VAR_RNOISE + VAR_FLAT to maximum fractional difference
1.92e-7. Blank-sky normalised MAD is 0.682 and adjacent-pixel correlations are 0.323/0.340.
This validates the variance bookkeeping, not an independent-pixel noise likelihood.
A covariance/noise-sensitivity treatment is still required; do not rescale ERR down to
force unit scatter. Reference: https://jwst-pipeline.readthedocs.io/en/stable/jwst/data_products/science_products.html

Four Gaia candidates were used for leave-one-out PSF checks. A shifted stack leaves
5.6–7.8% integrated absolute residuals within 12 pixels of held-out stars. Photutils
3.1.1 ePSF reconstruction (oversampling 2) leaves 9.0–16.4%. Neither candidate passes
as a validated PSF. Both are diagnostic outputs, not scientific fit inputs. Next use
exposure-level DQ/saturation checks and a field-/epoch-specific optical PSF, propagated
through the actual resampling, with independent star validation.

Reproduce inventory and validation from this workspace root:

```bash
python scripts/paper_ii/jwst_alma/archive_inventory.py
python scripts/paper_ii/jwst_alma/acquire.py --mast-f444w
python scripts/paper_ii/jwst_alma/validate_jwst.py --gaia dataset/paper_ii/spt0418/archive/gaia_stars.csv --output output/paper_ii/jwst_validation
# Optional comparison requires photutils==3.1.1:
python scripts/paper_ii/jwst_alma/validate_jwst.py --gaia dataset/paper_ii/spt0418/archive/gaia_stars.csv --epsf --output output/paper_ii/jwst_validation_epsf
```

All three ALMA datalink inventories were inspected. No directly downloadable calibrated
MS or UVFITS was listed. X2f requires CASA 4.7.0-1, X837 CASA 4.7.2 according to their
READMEs. X2d raw archives alone total about 321 GB, exceeding local free disk space.
X2f raw archives total 25.1 GB; X837 has a 12.1 GB raw archive, before extraction and
calibration working space. Neither compatible CASA nor a container runtime is installed.
No raw visibility data have been mislabelled as calibrated; no restoration has run.

The supported alternative is CalMS staging (one ticket per project), which can supply
calibrated data from the Cycle 4 holdings. No ticket has been sent:
https://almascience.eso.org/alma-data/the-european-arc-calms-service
The exact request is in CALMS_REQUEST.md. A user-supplied calibrated MS/UVFITS path or
staged download link would allow preparation to continue directly.


### Follow-up PSF checks

Both contributing `_cal.fits` exposures are now downloaded with SHA256 receipts.
Exposure-level DQ revealed DO_NOT_USE/SATURATED core pixels in Gaia source
4788837716987276928, despite its valid-looking mosaic. It is now rejected automatically.
The remaining three stars leave **5.9–9.4%** integrated absolute hold-out residuals
(reduced chi-squared 7.9–21.7 under the diagonal pipeline ERR). Earlier four-star
results above are superseded and retained only as investigation history.

STPSF 2.3.1 is installed in an isolated session environment; reference data and the
closest measured OPD, `O2022081401-NRCA3_FP1-1.fits`, are downloaded. An NRCB5 F444W
optical candidate at the lens location has been generated. This is a **detector-plane
candidate only**: applying the true dithers/mosaic resampling and checking independent
stars remain necessary before it becomes the adopted PSF. `optical_psf.py` reproduces
that candidate when STPSF and its data are available. Nothing sets `reviewed.psf=true`.

The observational joint pilot has **not launched**. It remains blocked by a validated
PSF/noise likelihood and the absent calibrated ALMA visibilities. No empirical candidate,
raw ALMA data, or FITS continuum image is silently substituted to bypass those checks.
