# MACS J0416: varying-parameter coverage and matched image-plane pilot

All source changes are in the autolens_workspace_developer task worktree on
feature/pyautolens-ii-case-studies. No public workspace or library source changes.

## Coverage evidence

Checked the published seed, four weighted source-posterior draws and four uniform
full-prior draws, each using all 237 constraints. Small starting sets missed roots
on wide-prior draws. Expanded 25/49-start checks on all four prior draws and one
posterior draw agreed within 0.000013 arcsec in per-image residuals and 0.00015 in
log likelihood. The other posterior draws were stable under five/nine starts.

Independent standard-library triangle searches checked families 1, 14.1 and 16.2
at one posterior and one prior draw, using six-arcsec patches at 0.1-arcsec initial
spacing. Their predicted branches agree with the refined roots within 0.004 arcsec.
The image-plane objective matches the existing observed-only image-pair class to
about 3e-14 when supplied identical positions. Library dPIE deflections are
vectorized with JAX, on CPU here; they match the original seed fields to ~1e-12.

These are finite coverage checks, not a proof of global/whole-prior completeness.
Local roots are sought near observed images, and extra unobserved images are not
penalized. Source centres remain analytically source-plane solved, just as in the
library's solved image-pair class; this is not a free-source-centre image fit.

## Live trial uncovered a missing-counter-image case

The first trial, matched_image_v1, was interrupted and marked INVALIDATED.json.
On its first wide-prior sample, local starting grids found no roots for 202.1 and
210.4. A standard full-field solver check found counter-images for both families.
Version 2 therefore invokes the full-field PointSolver for local no-image cases,
refines its candidates and verifies the lens equation before scoring them. Failure
of that fallback stops the run for investigation. No v1 likelihoods are reused.

## Matched pilot

Handoff status: version 2 is actively sampling. Its first evaluated sample
completed with the full-field fallback and passed the 25/49-start audit.
No converged image-plane posterior or final source/image comparison is claimed.
The recorded status is a snapshot; consult the live log and result files below.

Run: output/paper_ii/macs0416/recovery/matched_image_v2/
Same 237 positions, errors, redshifts, four free dispersions, ±5% uniform priors,
50 live points and random seed 416 as the source-plane pilot. Batch size is 10
rather than 50 to bound expensive batches. Target effective sample size is 1,000;
the cap is 1,000 likelihood evaluations or 1,800 sampling seconds, checked between
batches. This is a bounded pilot, not a promised converged image-plane posterior.

Every tenth evaluation and new best sample is checked with 49 starts against the
25-start result. Differences >0.02 arcsec or >0.05 log likelihood stop the run and
write coverage_failure.json. Final capped/completed results go to summary.json;
evaluations.jsonl is flushed during sampling, and Nautilus checkpoints to HDF5.
A fallback failure also stops execution and is recorded in the process log.

Compare common image-position RMS and parameter posteriors. Do not compare raw
source/image log likelihoods or evidence: their objectives and normalization /
source-marginalization terms differ. No GPU or general cluster timing claim is made.

## Paths

Developer scripts:
/home/jammy/Code/PyAutoLabs/.worktrees/pyautolens-ii-case-studies/autolens_workspace_developer/scripts/paper_ii/macs0416/

Live evaluations:
/home/jammy/Code/PyAutoLabs/.worktrees/pyautolens-ii-case-studies/autolens_workspace_developer/output/paper_ii/macs0416/recovery/matched_image_v2/evaluations.jsonl

Process log:
/home/jammy/Code/PyAutoLabs/.worktrees/pyautolens-ii-case-studies/.session/macs0416/matched_image_v2.log

This folder is a review copy; the live run files above remain authoritative.
