"""
Validate the SPT0418 JWST pilot inputs
====================================

Audit a current MAST i2d product, retaining its native WCS. Compare empirical
PSFs built from Gaia point-source candidates with independent stars. Diagnostic
outputs do not automatically mark the joint fit ready.

__Contents__

- **Noise:** Check ERR against the sum of the three variance extensions.
- **Stars:** Extract Gaia candidates and reject invalid footprints.
- **PSF:** Align and normalise stellar stamps; perform leave-one-out comparisons.
- **Evidence:** Save checks, cutouts and plots without claiming a completed fit.
"""
import argparse
import csv
import json
from pathlib import Path
import warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import shift, binary_dilation
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsf", action="store_true", help="Use photutils oversampled ePSF reconstruction")
    parser.add_argument("--gaia", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = Path("dataset/paper_ii/spt0418/raw/jw01355-o016_t001_nircam_clear-f444w_i2d.fits")
    with fits.open(path) as h:
        data = h["SCI"].data.astype(float)
        error = h["ERR"].data.astype(float)
        variance = sum(h[name].data.astype(float) for name in ("VAR_POISSON", "VAR_RNOISE", "VAR_FLAT"))
        wcs = WCS(h["SCI"].header)
        metadata = {k: h[0].header.get(k) for k in ("CAL_VER", "CRDS_CTX", "DATE", "EFFEXPTM")}
        pixel_area_sr = abs(np.linalg.det(wcs.pixel_scale_matrix)) * (np.pi / 180)**2
        header = h['SCI'].header.copy()
    """__Noise__ — test total variance, blank-sky scatter and adjacent-pixel covariance."""
    valid = np.isfinite(data) & np.isfinite(error) & (error > 0) & (variance > 0)
    rel = np.abs(error[valid]**2 - variance[valid]) / variance[valid]
    _, background, _ = sigma_clipped_stats(data[valid], sigma=3, maxiters=5)
    significance = np.zeros_like(data)
    significance[valid] = (data[valid] - background) / error[valid]
    source_mask = binary_dilation(significance > 3, iterations=12)
    sky = valid & ~source_mask
    sky[:50] = False; sky[-50:] = False; sky[:, :50] = False; sky[:, -50:] = False
    z = significance[sky]
    scale = float(1.4826 * np.median(np.abs(z - np.median(z))))
    corr = {}
    for axis in (0, 1):
        pair = sky & np.roll(sky, 1, axis=axis)
        corr[str(axis)] = float(np.corrcoef(significance[pair], np.roll(significance, 1, axis=axis)[pair])[0, 1])
    report = {"input": str(path), "metadata": metadata, "units": "MJy/sr",
              "pixel_scale_arcsec": float(np.sqrt(pixel_area_sr) * 180 / np.pi * 3600),
              "native_wcs_matrix_deg": wcs.pixel_scale_matrix.tolist(),
              "err_squared_relative_difference_max": float(rel.max()),
              "blank_sky_pixels": int(sky.sum()), "background_mjy_sr": float(background),
              "blank_sky_normalized_mad": scale, "adjacent_pixel_correlation": corr,
              "fit_ready": False}
    """__Stars__ — exclude bright candidates and poor Gaia astrometry; retain IDs."""
    candidates = []
    rejected = []
    exposure_quality = []
    for exposure in sorted(path.parent.glob("*_cal.fits")):
        with fits.open(exposure) as h:
            exposure_quality.append((exposure.name, WCS(h['SCI'].header), h['DQ'].data.copy()))
    if len(exposure_quality) != 2:
        raise RuntimeError("Both calibrated exposures are required for DQ/saturation checks")
    half = 25
    yy, xx = np.indices((2*half+1, 2*half+1)); radius = np.hypot(yy-half, xx-half)
    for row in csv.DictReader(args.gaia.open()):
        if not row['ruwe'] or float(row['ruwe']) > 1.4 or float(row['phot_g_mean_mag']) < 19:
            continue
        x, y = wcs.world_to_pixel_values(float(row['ra']), float(row['dec']))
        x, y = int(round(float(x))), int(round(float(y)))
        if min(x, y, data.shape[1]-x, data.shape[0]-y) < half+8:
            continue
        # Refine on the peak inside a 7x7 box to allow proper motion / astrometry differences.
        patch=data[y-3:y+4,x-3:x+4]
        dy,dx=np.unravel_index(np.nanargmax(patch),patch.shape);x+=dx-3;y+=dy-3
        ra, dec = wcs.pixel_to_world_values(x, y)
        quality_failures = []
        for name, ewcs, dq in exposure_quality:
            ex, ey = ewcs.world_to_pixel_values(ra, dec)
            ex, ey = int(round(float(ex))), int(round(float(ey)))
            if min(ex, ey, dq.shape[1]-ex, dq.shape[0]-ey) < 5:
                quality_failures.append(name + ': edge')
            elif np.any(dq[ey-4:ey+5, ex-4:ex+5] & 3):
                quality_failures.append(name + ': DO_NOT_USE or SATURATED in core')
        if quality_failures:
            rejected.append({'gaia_source_id': row['source_id'], 'reasons': quality_failures})
            continue
        stamp=data[y-half:y+half+1,x-half:x+half+1].copy()
        noise=error[y-half:y+half+1,x-half:x+half+1].copy()
        if not np.all(np.isfinite(stamp)) or not np.all(noise>0):continue
        stamp -= np.median(stamp[radius>20])
        core=np.where(radius<4,np.maximum(stamp,0),0)
        cy,cx=(float((core*grid).sum()/core.sum()) for grid in (yy,xx))
        aligned=shift(stamp,(half-cy,half-cx),order=3,mode='constant',cval=0)
        flux=aligned[radius<20].sum()
        if flux<=0:continue
        candidates.append({'id':row['source_id'],'stamp':stamp,'noise':noise,
                           'aligned':aligned/flux,'x':int(x),'y':int(y)})
    """__PSF__ — hold out each star; compare position-adjusted model to unshifted data."""
    if len(candidates)<3:raise RuntimeError('Fewer than three valid independent PSF candidates')
    stats=[];fig,axes=plt.subplots(len(candidates),3,figsize=(9,3*len(candidates)))
    for i,c in enumerate(candidates):
        psf=np.mean([r['aligned'] for j,r in enumerate(candidates) if j!=i],axis=0)
        psf/=psf.sum()
        use=radius<12
        if args.epsf:
            from photutils.psf import EPSFBuilder, EPSFStar, EPSFStars
            training = EPSFStars([EPSFStar(r['stamp'], weights=1/r['noise'],
                                  id_label=r['id']) for j,r in enumerate(candidates) if j != i])
            epsf, _ = EPSFBuilder(oversampling=2, maxiters=5, refinement_iters=2,
                                  progress_bar=False)(training)
            def model(v):
                return epsf.evaluate(xx, yy, v[0], half+v[2], half+v[1]) + v[3]
        else:
            def model(v):
                return v[0]*shift(psf,(v[1],v[2]),order=3,mode='constant')+v[3]
        def residual(v):return ((model(v)-c['stamp'])/c['noise'])[use]
        start=[c['stamp'][radius<20].sum(),0,0,0]
        fit=least_squares(residual,start,bounds=([0,-2,-2,-np.inf],[np.inf,2,2,np.inf]))
        prediction=model(fit.x);difference=c['stamp']-prediction
        frac=float(np.sum(np.abs(difference[use]))/np.sum(np.abs(c['stamp'][use])))
        stats.append({'gaia_source_id':c['id'],'x':c['x'],'y':c['y'],
                      'holdout_absolute_flux_residual_fraction':frac,
                      'holdout_reduced_chi_squared':float(np.sum(fit.fun**2)/(use.sum()-4))})
        for ax,img,title in zip(axes[i],(c['stamp'],prediction,difference),('Star','Other stars predict','Residual')):
            ax.imshow(img[half-12:half+13,half-12:half+13],origin='lower',cmap='magma');ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
        axes[i,0].set_ylabel(c['id'],fontsize=7)
    fig.tight_layout();fig.savefig(args.output/'psf_holdout.png',dpi=140);plt.close(fig)
    psf=np.mean([c['aligned'] for c in candidates],axis=0);psf/=psf.sum()
    if args.epsf:
        training = EPSFStars([EPSFStar(c['stamp'], weights=1/c['noise'], id_label=c['id']) for c in candidates])
        epsf, _ = EPSFBuilder(oversampling=2, maxiters=5, refinement_iters=2, progress_bar=False)(training)
        psf = epsf.evaluate(xx, yy, 1.0, half, half)
        psf /= psf.sum()
    # Preserve signed sky residuals for diagnosis; do not silently clip/endorse this PSF.
    ph=fits.Header();ph['PIXSCALE']=report['pixel_scale_arcsec'];ph['STATUS']='CANDIDATE'
    fits.writeto(args.output/'psf_candidate.fits',psf,ph,overwrite=True)
    report['rejected_candidates'] = rejected
    report['psf_method'] = 'photutils_ePSF_holdout' if args.epsf else 'shifted_stack'
    report['psf_holdout']=stats
    report['psf_negative_flux_fraction']=float(-psf[psf<0].sum())
    report['remaining']=['Validate an optical PSF propagated through both exposures and resampling',
        'Account for resampling covariance; diagonal ERR is not full covariance',
        'Select companion treatment and mask', 'Reconcile native rotated WCS with ALMA coordinates']
    (args.output/'jwst_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
