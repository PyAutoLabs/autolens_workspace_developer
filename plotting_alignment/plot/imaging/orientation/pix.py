"""
Plots: FitImaging
========================

This example illustrates how to plot an `FitImaging` object using an `FitImaging`.

__Start Here Notebook__

If any code in this script is unclear, refer to the `plot/start_here.ipynb` notebook.
"""

# %matplotlib inline
# from pyprojroot import here
# workspace_path = str(here())
# %cd $workspace_path
# print(f"Working Directory has been set to `{workspace_path}`")

import autolens as al
import autolens.plot as aplt
from pathlib import Path

"""
__Dataset__

First, lets load example imaging of of a strong lens as an `Imaging` object.
"""
dataset_type = "imaging"
dataset_name = "orientation"
dataset_path = Path("dataset") / dataset_type / dataset_name

dataset = al.Imaging.from_fits(
    data_path=Path(dataset_path) / "data.fits",
    psf_path=Path(dataset_path) / "psf.fits",
    noise_map_path=Path(dataset_path) / "noise_map.fits",
    pixel_scales=0.1,
)

"""
__Fit__

We now mask the data and fit it with a `Tracer` to create a `FitImaging` object.
"""
mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=4.0,
    centre=(0.5, 0.5),
)

dataset = dataset.apply_mask(mask=mask)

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

image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(mask=dataset.mask)

source_galaxy = al.Galaxy(
    redshift=1.0,
    pixelization=al.Pixelization(
        regularization=al.reg.Constant(coefficient=1.0),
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

fit = al.FitImaging(dataset=dataset, tracer=tracer, adapt_images=adapt_images)

"""
__Output__
"""
output_path = Path("plot") / "imaging" / "orientation" / "plots" / "pix_delaunay"

"""
__Figures__

We now pass the FitImaging to an `FitImaging` and call various `figure_*` methods to plot different attributes.
"""
aplt.subplot_fit_imaging(fit=fit, output_path=output_path, output_format="png")
aplt.subplot_fit_imaging(fit=fit, output_path=output_path, output_format="png")
