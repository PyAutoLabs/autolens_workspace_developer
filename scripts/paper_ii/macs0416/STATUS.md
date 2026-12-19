# MACS J0416 — 2026-11-12

Latest: matched image-plane pilot `matched_image_v2` is sampling after varied-parameter
coverage tests, standard triangle comparisons and likelihood parity checks. The
first live evaluation passed its runtime audit, including full-field fallback.
See [IMAGE_RECOVERY_STATUS.md](IMAGE_RECOVERY_STATUS.md). The prior v1 trial is
invalidated and must not be used. Source-plane continuation results remain in
[CONTINUATION_RESULTS.md](CONTINUATION_RESULTS.md). No library/public workspace edits.


## Initial setup (before recovery)

Implemented in the existing developer worktree, branch feature/pyautolens-ii-case-studies:
/home/jammy/Code/PyAutoLabs/.worktrees/pyautolens-ii-case-studies/autolens_workspace_developer/scripts/paper_ii/macs0416/

- Imported 237 images, 88 source families and all 222 published dPIE components.
- CDS and authors' catalogue IDs/redshifts agree; maximum positional difference 0.00244 arcsec.
- All 88 source-plane fixed-seed likelihoods finite.
- Image-plane fixed-seed checks passed for families 1 and 12.1.
- All 88 factors share precisely four free pilot parameters.
- Syntax and whitespace checks passed.
- For family 12.1, observed-only image chi-squared is 0.03237. The default extra-image penalty instead gave 2754.13, because a third predicted counterpart is not catalogued. The explicit observed-only policy avoids assuming catalogue completeness.

No posterior search, gradient validation or GPU benchmark has been run. Image-plane validation covers only two families; full-catalogue residual parity, solver completeness and broader scientific priors remain outstanding. Scripts are local and uncommitted.

Open catalogue.png for the constraint map, README.md for setup details, and the JSON files for numerical receipts. These are setup checks, not final paper results. JWST/ALMA work awaits the colleague's data.

## Dataset-only visualization review

User requested no modelling. Added plot_dataset.py: unchanged native cluster
subplot, observed catalogue overview and eleven family-atlas pages. No model,
tracer, solver or likelihood is constructed. The native 88-entry legend
overwhelms the figure; colours repeat every eight sources, labels use source
indices rather than catalogue IDs, and member markers obscure the constraints.
Library fixes are not included. No Hubble imaging is present, so image overlays
and WCS registration remain unassessed. Review gallery:
/mnt/c/Users/Jammy/Workspace/Science/scratch/pyautolens_ii_macs0416_dataset_review_2026-11-12/index.html
