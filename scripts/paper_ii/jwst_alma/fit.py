"""
Joint JWST and ALMA pilot fit
============================

Run a bounded Nautilus or gradient MAP pilot from explicitly prepared observations.
The same model and priors are used for both searches. This is not yet a SLaM pipeline.

__Contents__

- **Preparation gate:** Require reviewed data and model configuration.
- **Likelihoods:** Combine imaging and visibility factors with shared lens mass.
- **Search:** Select Nautilus or MultiStartProdigy with a small pilot budget.

References: autolens_workspace:scripts/multi_dataset/features/imaging_and_interferometer/modeling.py;
autolens_workspace:scripts/guides/modeling/searches.py.
"""
import argparse
import json
from pathlib import Path


def main():
    """__Preparation gate__ — missing science inputs must not become simulated data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--search", choices=("nautilus", "prodigy"), required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    required = ("psf", "noise", "units", "sky_frame", "visibilities", "primary_beam",
                "mask_and_companion", "redshifts", "priors")
    missing = [key for key in required if not config.get("reviewed", {}).get(key)]
    if missing:
        raise SystemExit("Preparation incomplete: " + ", ".join(missing))
    if args.search == "prodigy" and not config.get("gradient_check_passed", False):
        raise SystemExit("Validate joint-likelihood gradients before the Prodigy pilot.")

    from autolens import jax_wrapper  # Configure JAX before the modelling imports.
    import autofit as af
    import autolens as al
    from model import models_from

    """__Likelihoods__ — prepared data share a centred, north/east sky frame."""
    root = Path(config["prepared_directory"])
    imaging = al.Imaging.from_fits(
        data_path=root / "jwst/data.fits", noise_map_path=root / "jwst/noise_map.fits",
        psf_path=root / "jwst/psf.fits", pixel_scales=config["pixel_scale_arcsec"])
    mask = al.Mask2D.circular(shape_native=imaging.shape_native,
        pixel_scales=imaging.pixel_scales, radius=config["mask_radius_arcsec"])
    imaging = imaging.apply_mask(mask=mask)
    real_mask = al.Mask2D.circular(shape_native=tuple(config["alma_shape"]),
        pixel_scales=config["alma_pixel_scale_arcsec"], radius=config["mask_radius_arcsec"])
    # DFT is a correctness-first pilot. Validate a scalable transform before large runs.
    interferometer = al.Interferometer.from_fits(
        data_path=root / "alma/data.fits", noise_map_path=root / "alma/noise_map.fits",
        uv_wavelengths_path=root / "alma/uv_wavelengths.fits", real_space_mask=real_mask,
        transformer_class=al.TransformerDFT,
        primary_beam_path=root / "alma/primary_beam.fits")
    models = models_from(config["lens_redshift"], config["source_redshift"])
    for model, label in zip(models, ("jwst", "alma")):
        low, high = config["source_intensity_prior"][label]
        model.galaxies.source.bulge.intensity = af.LogUniformPrior(lower_limit=low, upper_limit=high)
    low, high = config["lens_intensity_prior"]
    models[0].galaxies.lens.bulge.intensity = af.LogUniformPrior(lower_limit=low, upper_limit=high)
    analyses = [al.AnalysisImaging(dataset=imaging, use_jax=True),
                al.AnalysisInterferometer(dataset=interferometer, use_jax=True)]
    graph = af.FactorGraphModel(*[af.AnalysisFactor(prior_model=m, analysis=a)
        for m, a in zip(models, analyses)], use_jax=True)
    """__Search__ — capped pilots do not establish posterior convergence."""
    common = dict(path_prefix="paper_ii/spt0418", name=args.search + "_pilot",
                  unique_tag=config["run_tag"])
    if args.search == "nautilus":
        search = af.Nautilus(**common, n_live=50, n_batch=1, n_like_max=2000)
    else:
        search = af.MultiStartProdigy(**common, n_starts=4, batch_size=1, n_steps=100)
    search.fit(model=graph.global_prior_model, analysis=graph)


if __name__ == "__main__":
    main()
