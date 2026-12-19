"""
Inspect the real SPT0418 F444W mosaic
===================================

Make a WCS-preserving 20-arcsecond cutout for inspection, not for fitting.

__Contents__

- **Cutout:** Use an ALMA phase centre as a locator, not a fitted lens centre.
- **Preview:** Show observations without implying a model fit.
"""
import argparse
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D
from astropy.coordinates import SkyCoord
from astropy import units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    """__Cutout__ — retain celestial coordinates and original pixel values."""
    path = Path("dataset/paper_ii/spt0418/raw/spt0418-grizli-v4.0-f444w-clear_drc_sci.fits.gz")
    with fits.open(path) as hdus:
        cutout = Cutout2D(hdus[0].data, SkyCoord(64.663625, -47.86391667, unit="deg"),
                          20 * u.arcsec, wcs=WCS(hdus[0].header), mode="strict")
        header = cutout.wcs.to_header()
        header["BUNIT"] = hdus[0].header["BUNIT"]
        fits.writeto(args.output / "f444w_inspection.fits", cutout.data, header, overwrite=True)
    """__Preview__ — no reconstruction is implied."""
    valid = cutout.data[np.isfinite(cutout.data)]
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection=cutout.wcs)
    ax.imshow(cutout.data, origin="lower", cmap="magma",
              norm=AsinhNorm(linear_width=max(float(np.std(valid)), 1e-8),
                             vmin=np.percentile(valid, 5), vmax=np.percentile(valid, 99.8)))
    ax.set_title("SPT0418−47 · JWST F444W\nGrizli v4 exploratory mosaic — not a model fit")
    ax.set_xlabel("Right ascension"); ax.set_ylabel("Declination")
    fig.savefig(args.output / "f444w_inspection.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print((args.output / "f444w_inspection.png").resolve())


if __name__ == "__main__":
    main()
