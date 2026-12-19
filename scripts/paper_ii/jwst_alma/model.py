"""
Joint SPT0418 pilot model
========================

Compose independent near-infrared and dust emission around a shared lens mass.
This parametric model is a starting pilot, not the final SLaM reconstruction.

__Contents__

- **Mass:** Shared isothermal lens and external shear.
- **Emission:** Independent Sersic sources; lens light in JWST only.
- **Alignment:** Fit a relative ALMA offset in the prepared common sky frame.

API reference: autolens_workspace:scripts/multi_dataset/features/imaging_and_interferometer/modeling.py.
"""
import autofit as af
import autolens as al


def models_from(lens_redshift, source_redshift):
    """__Mass__ — one set of prior objects constrains both datasets."""
    mass = af.Model(al.mp.Isothermal)
    mass.centre.centre_0 = af.UniformPrior(lower_limit=-0.2, upper_limit=0.2)
    mass.centre.centre_1 = af.UniformPrior(lower_limit=-0.2, upper_limit=0.2)
    mass.einstein_radius = af.UniformPrior(lower_limit=0.7, upper_limit=1.5)
    field = af.Model(al.MassField, redshift=lens_redshift, shear=al.mp.ExternalShear)
    models = []
    for label in ("jwst", "alma"):
        """__Emission__ — each band has distinct light priors, including morphology."""
        source_light = af.Model(al.lp.Sersic)
        source_light.centre.centre_0 = af.UniformPrior(lower_limit=-0.5, upper_limit=0.5)
        source_light.centre.centre_1 = af.UniformPrior(lower_limit=-0.5, upper_limit=0.5)
        source_light.effective_radius = af.LogUniformPrior(lower_limit=0.01, upper_limit=0.5)
        # Intensity units depend on preparation; override these priors before real fitting.
        lens = af.Model(al.Galaxy, redshift=lens_redshift, mass=mass)
        if label == "jwst":
            lens.bulge = af.Model(al.lp.Sersic)
        source = af.Model(al.Galaxy, redshift=source_redshift, bulge=source_light)
        model = af.Collection(galaxies=af.Collection(lens=lens, source=source), fields=field)
        """__Alignment__ — offsets are angular (arcseconds), not image pixels."""
        if label == "alma":
            offset = af.Model(al.DatasetModel)
            offset.background_sky_level = 0.0
            offset.grid_rotation_angle = 0.0
            offset.grid_offset.grid_offset_0 = af.UniformPrior(lower_limit=-0.3, upper_limit=0.3)
            offset.grid_offset.grid_offset_1 = af.UniformPrior(lower_limit=-0.3, upper_limit=0.3)
            model.dataset_model = offset
        models.append(model)
    return models
