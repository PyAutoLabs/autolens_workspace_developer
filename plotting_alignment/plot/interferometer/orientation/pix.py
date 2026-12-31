"""
Plots: FitInterferometer
===============================

This example illustrates how to plot an `FitInterferometer` object using an `FitInterferometer`.

__Start Here Notebook__

If any code in this script is unclear, refer to the `plot/start_here.ipynb` notebook.
"""

# %matplotlib inline
# from pyprojroot import here
# workspace_path = str(here())
# %cd $workspace_path
# print(f"Working Directory has been set to `{workspace_path}`")

import numpy as np
import autolens as al
import autolens.plot as aplt
from pathlib import Path

"""
__Dataset__

First, lets load example interferometer of of a strong lens as an `Interferometer` object.
"""
dataset_type = "interferometer"
dataset_name = "orientation"
dataset_path = Path("dataset") / dataset_type / dataset_name

real_space_mask = al.Mask2D.circular(
    shape_native=(800, 800), pixel_scales=0.05, radius=4.0, centre=(0.5, 0.5)
)

dataset = al.Interferometer.from_fits(
    data_path=Path(dataset_path) / "data.fits",
    noise_map_path=Path(dataset_path) / "noise_map.fits",
    uv_wavelengths_path=Path(dataset_path) / "uv_wavelengths.fits",
    real_space_mask=real_space_mask,
    transformer_class=al.TransformerNUFFT,
)

"""
__Fit__

We now mask the data and fit it with a `Tracer` to create a `FitInterferometer` object.
"""
lens_galaxy = al.Galaxy(
    redshift=0.5,
    mass=al.mp.Isothermal(
        centre=(0.5, 0.5),
        einstein_radius=1.6,
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
    ),
)
field = al.MassField(redshift=0.5, shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05))

# The vertices of the Delaunay mesh, with a ring at the edge of the mask where the source is forced to zero.

edge_pixels_total = 30

image_mesh = al.image_mesh.Overlay(shape=(40, 40), edge_pixels=edge_pixels_total)

image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(mask=real_space_mask)

source_galaxy = al.Galaxy(
    redshift=1.0,
    pixelization=al.Pixelization(
        regularization=al.reg.Constant(coefficient=10.0),
        mesh=al.mesh.Delaunay(
            pixels=image_plane_mesh_grid.shape[0] - edge_pixels_total,
            zeroed_pixels=edge_pixels_total,
        ),
    ),
)

tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy], fields=[field])

adapt_images = al.AdaptImages(
    galaxy_image_plane_mesh_grid_dict={source_galaxy: image_plane_mesh_grid}
)

fit = al.FitInterferometer(dataset=dataset, tracer=tracer, adapt_images=adapt_images)

"""
__Output__
"""
output_path = Path("plot") / "interferometer" / "orientation" / "plots" / "pix_delaunay"

"""
__Figures__

We now pass the FitInterferometer to an `FitInterferometer` and call various `figure_*` methods
to plot different attributes.
"""
aplt.subplot_fit_interferometer(
    fit=fit, output_path=output_path, output_format="png"
)
