"""
Build an observation-epoch optical PSF candidate
==============================================

Use STPSF with the actual NIRCam detector and the closest measured wavefront.
This is a detector-plane candidate, not a validated mosaic-convolution kernel.

__Contents__

- **Instrument:** Select NRCB5/F444W and the lens position in the first exposure.
- **Wavefront:** Retrieve the measurement closest to the observing epoch.
- **Output:** Save both oversampled and detector-sampled products for subsequent resampling.
"""
from pathlib import Path
import json
from astropy.io import fits
from astropy.wcs import WCS
import stpsf


def main():
    """__Instrument__ — derive the provisional lens locator in the actual detector frame."""
    root=Path('dataset/paper_ii/spt0418')
    path=root/'raw/jw01355016001_02105_00001_nrcblong_cal.fits'
    with fits.open(path) as h:
        wcs=WCS(h['SCI'].header)
        x,y=wcs.world_to_pixel_values(64.665329,-47.864633)
        epoch=h[0].header['DATE-OBS']+'T'+h[0].header['TIME-OBS']
    instrument=stpsf.NIRCam();instrument.filter='F444W';instrument.detector='NRCB5'
    instrument.detector_position=(int(round(float(x))),int(round(float(y))))
    """__Wavefront__ — the selected OPD filename is preserved in the FITS headers."""
    instrument.load_wss_opd_by_date(epoch,choice='closest')
    """__Output__ — propagate through both exposures and resampling before fitting."""
    output=root/'optical_psf';output.mkdir(exist_ok=True)
    psf=instrument.calc_psf(fov_pixels=51,oversample=4,nlambda=5)
    psf.writeto(output/'lens_detector_psf.fits',overwrite=True)
    (output/'status.json').write_text(json.dumps({'stpsf_version':stpsf.__version__,
        'epoch':epoch,'detector_position':instrument.detector_position,'fit_ready':False,
        'remaining':['Generate position-specific PSFs for the second exposure and validation stars',
                     'Propagate through actual dither and mosaic resampling',
                     'Check wavelength quadrature and independent-star residuals']},indent=2)+'\n')
    print(output.resolve())


if __name__=='__main__':
    main()
