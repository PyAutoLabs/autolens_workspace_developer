# Calibrated SPT0418−47 data requests — prepared, not sent

Submit separate tickets through https://help.almascience.org/ in
**Archive and Data Retrieval (EU) → Data request**.
Instructions: https://almascience.eso.org/alma-data/the-european-arc-calms-service

## Ticket 1

Subject: CalMS request: SPT0418−47, 2016.1.01374.S

Please stage the calibrated measurement sets for public ALMA project
2016.1.01374.S, target SPT-0418, for these MOUSs:

- uid://A001/X894/X2f
- uid://A001/X894/X2d

We intend to fit continuum visibilities jointly with JWST imaging. Please include
the calibrated visibilities before continuum subtraction, their flags and weights,
and the calibration/continuum-selection provenance. If available, please also
include the self-calibrated continuum products and their associated scripts,
identifying them separately from the standard calibration and line-only products.
Please retain phase-centre and spectral-window metadata so the observations can be
combined correctly. We would welcome the standard uv-coverage diagnostics.

## Ticket 2

Subject: CalMS request: SPT0418−47, 2016.1.01499.S

Please stage the calibrated measurement set for public ALMA project
2016.1.01499.S, target SPT0418-47, MOUS uid://A001/X87a/X837.

We intend to fit continuum visibilities jointly with JWST imaging. Please include
the calibrated visibilities before continuum subtraction, flags, weights and
calibration provenance, plus continuum channel selections if available. The delivery
README notes possible atmospheric features in channels selected as continuum;
please include the relevant selection/calibration scripts. Please retain phase-centre
and spectral-window metadata and include the standard uv-coverage diagnostics.

## Alternative: local restoration

X2f README specifies CASA 4.7.0-1; X837 specifies CASA 4.7.2. Their raw archive volumes
are about 25.1 GB and 12.1 GB respectively, plus auxiliary products, extraction and
calibration working space. Neither version is installed locally. X2d raw data alone
are about 321 GB, exceeding the approximately 94 GiB initially available locally.
No calibrated data have been obtained and no staging request has been submitted.
