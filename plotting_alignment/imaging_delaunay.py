"""
Func Grad: Light Parametric Operated
====================================

This script test if JAX can successfully compute the gradient of the log likelihood of an `Imaging` dataset with a
model which uses operated light profiles.

 __Operated Fitting__

It is common for galaxies to have point-source emission, for example bright emission right at their centre due to
an active galactic nuclei or very compact knot of star formation.

This point-source emission is subject to blurring during data accquisiton due to the telescope optics, and therefore
is not seen as a single pixel of light but spread over multiple pixels as a convolution with the telescope
Point Spread Function (PSF).

It is difficult to model this compact point source emission using a point-source light profile (or an extremely
compact Gaussian / Sersic profile). This is because when the model-image of a compact point source of light is
convolved with the PSF, the solution to this convolution is extremely sensitive to which pixel (and sub-pixel) the
compact model emission lands in.

Operated light profiles offer an alternative approach, whereby the light profile is assumed to have already been
convolved with the PSF. This operated light profile is then fitted directly to the point-source emission, which as
discussed above shows the PSF features.
"""

from autolens import jax_wrapper  # noqa: F401 — must be first

# %matplotlib inline
# from pyprojroot import here
# workspace_path = str(here())
# %cd $workspace_path
# print(f"Working Directory has been set to `{workspace_path}`")

from pathlib import Path
import numpy as np
import jax
from jax import grad

import autofit as af
import autolens as al
from autolens import conf


sub_size = 4
psf_shape_2d = (21, 21)

"""
__Dataset__

Load and plot the galaxy dataset `operated` via .fits files, which we will fit with 
the model.

The simulated data comes at five resolution corresponding to five telescopes:

vro: pixel_scale = 0.2", fastest run times.
euclid: pixel_scale = 0.1", fast run times
hst: pixel_scale = 0.05", normal run times, represents the type of data we do most our fitting on currently.
hst_up: pixel_scale = 0.03", slow run times.
ao: pixel_scale = 0.01", very slow :(
"""
dataset_type = "plotting_alignment"

dataset_name = "mass_centre_source_right"
dataset_name = "mass_centre_source_up_more"
# dataset_name = "mass_centre_source_down"
# dataset_name = "mass_centre_source_up_right"

# dataset_name = "mass_right_source_right"
# dataset_name = "mass_right_source_up"
# dataset_name = "mass_right_source_up_right"

# dataset_name = "mass_centre_source_x2"

pixel_scale = 0.05

"""
Load the dataset for this instrument / resolution.
"""
dataset_path = Path("dataset", "imaging", dataset_type, dataset_name)

dataset = al.Imaging.from_fits(
    data_path=Path(dataset_path) / "data.fits",
    psf_path=Path(dataset_path) / "psf.fits",
    noise_map_path=Path(dataset_path) / "noise_map.fits",
    pixel_scales=pixel_scale,
    over_sample_size_lp=sub_size,
    over_sample_size_pixelization=sub_size,
)


"""
__Mask__

The model-fit requires a 2D mask defining the regions of the image we fit the model to the data, which we define
and use to set up the `Imaging` object that the model fits.
"""
mask_radius = 3.5

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=dataset.grid,
    sub_size_list=[4, 2, 2],
    radial_list=[0.3, 0.6],
    centre_list=[(0.0, 0.0)],
)

dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)


"""
__Image Mesh__

The vertices of the Delaunay mesh are computed in the image-plane before the fit, by overlaying a uniform grid over the
mask. They are passed to the analysis via the `AdaptImages` object below, which pairs them with the source galaxy.

A ring of `edge_pixels_total` vertices is added at the edge of the mask, and the reconstructed source is forced to 
values of zero there, a technique tests have shown is required to give accurate lens models.
"""
edge_pixels_total = 30

image_mesh = al.image_mesh.Overlay(shape=(40, 40), edge_pixels=edge_pixels_total)
# image_mesh = al.image_mesh.Hilbert(pixels=1000, weight_power=1.7)  # Also needs `adapt_data` and an edge ring.

image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(mask=dataset.mask)

"""
__Model__

We compose our model using `Model` objects, which represent the galaxies we fit to our data. In this 
example we fit a model where:

 - The galaxy's bulge is a parametric `Sersic` bulge [7 parameters]. 
 - The galaxy's point source emission is a parametric operated `Gaussian` centred on the bulge [4 parameters].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=11.
"""
# # Lens:

mass = af.Model(al.mp.Isothermal)

centre = (0.0, 0.0)

if (
    dataset_name == "mass_right_source_right"
    or dataset_name == "mass_right_source_up"
    or dataset_name == "mass_right_source_up_right"
):
    centre = (0.0, 0.3)

mass.centre.centre_0 = af.UniformPrior(
    lower_limit=centre[0] - 0.3, upper_limit=centre[0] + 0.3
)
mass.centre.centre_1 = af.UniformPrior(
    lower_limit=centre[1] - 0.3, upper_limit=centre[1] + 0.3
)
mass.einstein_radius = af.UniformPrior(lower_limit=1.5, upper_limit=1.7)
mass.ell_comps.ell_comps_0 = af.UniformPrior(
    lower_limit=0.11111111111111108, upper_limit=0.1111111111111111
)
mass.ell_comps.ell_comps_1 = af.UniformPrior(lower_limit=-0.01, upper_limit=0.01)

shear = af.Model(al.mp.ExternalShear)
shear.gamma_1 = af.UniformPrior(lower_limit=-0.001, upper_limit=0.001)
shear.gamma_2 = af.UniformPrior(lower_limit=-0.001, upper_limit=0.001)

lens = af.Model(
    al.Galaxy,
    redshift=0.5,
    mass=mass,
)
field = af.Model(al.MassField, redshift=0.5, shear=shear)

# Source:

mesh = al.mesh.Delaunay(
    pixels=image_plane_mesh_grid.shape[0] - edge_pixels_total,
    zeroed_pixels=edge_pixels_total,
)
# regularization = al.reg.Constant(coefficient=1.0)

# regularization = al.reg.GaussianKernel(coefficient=1.0, scale=1.0)

regularization = al.reg.Adapt()

pixelization = al.Pixelization(mesh=mesh, regularization=regularization)

source = af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization)

# Overall Lens Model:

model = af.Collection(galaxies=af.Collection(lens=lens, source=source), fields=field)

galaxy_name_image_dict = {
    "('galaxies', 'lens')": dataset.data,
    "('galaxies', 'source')": dataset.data,
}

"""
The `info` attribute shows the model in a readable format.
"""
print(model.info)

"""
__Analysis__

The `AnalysisImaging` object defines the `log_likelihood_function` which will be used to determine if JAX
can compute its gradient.
"""
import jax.numpy as jnp

analysis = al.AnalysisImaging(
    dataset=dataset,
    #    positions_likelihood_list=[al.PositionsLH(threshold=0.4, positions=positions)],
    adapt_images=al.AdaptImages(
        galaxy_name_image_dict=galaxy_name_image_dict,
        galaxy_name_image_plane_mesh_grid_dict={
            "('galaxies', 'source')": image_plane_mesh_grid
        },
    ),
    settings=al.Settings(use_edge_zeroed_pixels=True),
    raise_inversion_positions_likelihood_exception=False,
)

"""
Output an image of the fit, so that we can inspect that it fits the data as expected.
"""
import autolens.plot as aplt
import os

file_path = Path(al.__version__)

instance = model.instance_from_prior_medians()

fit = analysis.fit_from(instance)

print(f"Figure of Merit = {fit.figure_of_merit}")


aplt.plot_array(
    array=fit.model_images_of_planes_list[1],
    output_path=file_path,
    output_filename=f"{dataset_name}_source_delaunay",
    output_format="png",
)
aplt.plot_array(
    array=fit.model_images_of_planes_list[1],
    output_path=file_path,
    output_filename=f"{dataset_name}_source_zoom_delaunay",
    output_format="png",
)
