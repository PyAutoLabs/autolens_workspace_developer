"""
Joint Inversion: Cost of the Coupled Solve
==========================================

How long the linear algebra of a joint inversion takes when a `ColourDifference` couples the source reconstructions of
several wavelength bands (the `coupled_dense` route of PyAutoArray#774), against the same bands solved independently.

The coupled system has (bands x source pixels) parameters and is solved as one dense matrix, so its cost grows with the
cube of the number of bands. The time measured here is of the reconstruction and the three evidence terms, given the
curvature matrix, data vector and regularization matrix of every band. Computing those costs the same with and without
a coupling, so it is left out.

The curvature matrix and data vector are those of one lensed source seen through one PSF. Every band has its own noise.

    python joint_inversion/coupled_solve_timing.py --bands 2 4 --pixels 300 600 --backend numpy jax

Large cases (e.g. 9 bands of 1250 pixels) are meant for a cluster node or GPU: a double-precision matrix of 11250
parameters is 1 GB and several are held at once. Results are appended to `joint_inversion/results/<label>.json`.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

import autoarray as aa
import autolens as al

parser = argparse.ArgumentParser()
parser.add_argument("--bands", type=int, nargs="+", default=[2, 4])
parser.add_argument("--pixels", type=int, nargs="+", default=[300, 600])
parser.add_argument("--backend", nargs="+", default=["numpy", "jax"])
parser.add_argument("--coefficients", type=float, nargs="+", default=[1.0, 100.0])
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--label", default="laptop")
args = parser.parse_args()

PIXEL_SCALE = 0.1
SHAPE_NATIVE = (100, 100)
MASK_RADIUS = 3.5
SETTINGS = aa.Settings(use_positive_only_solver=True, use_edge_zeroed_pixels=True)
TERMS = (
    "regularization_term",
    "log_det_curvature_reg_matrix_term",
    "log_det_regularization_matrix_term",
)


def dataset_list_from(bands):
    """One lens and source in every band, brighter in each than the last, with independent noise."""
    grid = al.Grid2D.uniform(
        shape_native=SHAPE_NATIVE, pixel_scales=PIXEL_SCALE, over_sample_size=2
    )
    psf = al.Convolver.from_gaussian(
        shape_native=(11, 11), sigma=0.1, pixel_scales=PIXEL_SCALE, normalize=True
    )
    source = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(
            centre=(0.08, 0.12), intensity=1.0, effective_radius=0.2, sersic_index=1.0
        ),
    )
    image = (
        al.SimulatorImaging(
            exposure_time=1000.0, psf=psf, add_poisson_noise_to_data=False
        )
        .via_tracer_from(tracer=al.Tracer(galaxies=[LENS, source]), grid=grid)
        .data.native.array
    )
    image = np.array(image)
    noise = image.max() / 50.0
    mask = al.Mask2D.circular(
        shape_native=SHAPE_NATIVE, pixel_scales=PIXEL_SCALE, radius=MASK_RADIUS
    )

    return [
        al.Imaging(
            data=al.Array2D.no_mask(
                (1.0 + 0.2 * band)
                * (image + np.random.default_rng(band).normal(0.0, noise, image.shape)),
                pixel_scales=PIXEL_SCALE,
            ),
            noise_map=al.Array2D.full(
                (1.0 + 0.2 * band) * noise, SHAPE_NATIVE, PIXEL_SCALE
            ),
            psf=psf,
        ).apply_mask(mask=mask)
        for band in range(bands)
    ]


LENS = al.Galaxy(
    redshift=0.5,
    mass=al.mp.Isothermal(
        centre=(0.05, -0.03), ell_comps=(0.1, 0.05), einstein_radius=1.2
    ),
)


def inversion_list_from(dataset_list, pixels):
    """
    The inversion of every band, on one traced mesh of about `pixels` vertices, 30 of which are a ring at the edge held
    at zero. The matrices are computed here, before anything is timed.
    """
    side = int(round(np.sqrt((pixels - 30) * 4.0 / np.pi)))
    mask = dataset_list[0].mask
    mesh_grid = al.image_mesh.append_with_circle_edge_points(
        image_plane_mesh_grid=al.image_mesh.Overlay(
            shape=(side, side)
        ).image_plane_mesh_grid_from(mask=mask),
        centre=(0.0, 0.0),
        radius=MASK_RADIUS + PIXEL_SCALE / 2.0,
        n_points=30,
    )

    def traced(grid):
        return grid - LENS.mass.deflections_yx_2d_from(grid=grid)

    mesh_grid = al.Grid2DIrregular(np.asarray(traced(mesh_grid).array))
    inversion_list = []

    for dataset in dataset_list:
        grid = dataset.grids.pixelization
        interpolator = al.mesh.Delaunay(
            pixels=len(mesh_grid) - 30, zeroed_pixels=30
        ).interpolator_from(
            source_plane_data_grid=grid.grid_2d_via_deflection_grid_from(
                deflection_grid=LENS.mass.deflections_yx_2d_from(grid=grid)
            ),
            source_plane_mesh_grid=mesh_grid,
            relocate_mesh_grid=False,
        )
        inversion = aa.Inversion(
            dataset=dataset,
            linear_obj_list=[
                aa.Mapper(
                    interpolator=interpolator,
                    regularization=al.reg.ConstantSplit(coefficient=1.0),
                )
            ],
            settings=SETTINGS,
        )
        inversion.curvature_matrix, inversion.data_vector
        inversion.regularization_matrix
        inversion_list.append(inversion)

    return inversion_list


def plan_from(bands, coupled):
    return aa.JointSolvePlan(
        key_list_list=[[band] for band in range(bands)],
        representative_index_dict={band: band for band in range(bands)},
        coupling_list=[aa.JointCoupling(list(range(bands)))] if coupled else None,
    )


def solve(inversion_list, plan, coefficient, xp):
    """The figure of merit without the chi-squared's data term, and the reconstruction, of new objects every call."""
    cross = (
        [
            al.reg.ColourDifference(
                coefficient, [1.0 + 0.2 * band for band in range(len(inversion_list))]
            )
        ]
        if coefficient is not None
        else None
    )
    joint = aa.JointInversion(
        inversion_list, plan, cross_regularization_list=cross, xp=xp
    )
    return joint.reconstruction, [getattr(joint, term) for term in TERMS]


def timed(func):
    start = time.perf_counter()
    result = func()
    return time.perf_counter() - start, result


def time_backend(backend, inversion_list, plan, coefficient):
    """The median time of a call, of the first call (which compiles for JAX), and the result."""
    if backend == "numpy":
        call = lambda: solve(inversion_list, plan, coefficient, np)
    else:
        import jax
        import jax.numpy as jnp

        # The coefficient is traced, so that nothing which depends on it is computed when compiling. The matrices are
        # arguments for the same reason.
        matrices = [
            tuple(jnp.asarray(getattr(inversion, name)) for name in MATRIX_NAMES)
            for inversion in inversion_list
        ]

        @jax.jit
        def jitted(matrices, coefficient):
            stub_list = [
                _Matrices(inversion, *arrays)
                for inversion, arrays in zip(inversion_list, matrices)
            ]
            return solve(
                stub_list, plan, coefficient if plan.coupling_list else None, jnp
            )

        def call():
            return jax.block_until_ready(jitted(matrices, coefficient or 0.0))

    first, result = timed(call)
    times = [timed(call)[0] for _ in range(args.repeats)]

    return float(np.median(times)), first, result


MATRIX_NAMES = ("curvature_matrix", "data_vector", "regularization_matrix")


class _Matrices:
    """An inversion with its matrices replaced, so that they can be arguments of a jitted function."""

    def __init__(self, inversion, *arrays):
        self._inversion = inversion
        self.__dict__.update(zip(MATRIX_NAMES, arrays))

    def __getattr__(self, name):
        return getattr(self._inversion, name)


results = []

for pixels in args.pixels:
    inversion_list_all = inversion_list_from(dataset_list_from(max(args.bands)), pixels)

    for bands in args.bands:
        inversion_list = inversion_list_all[:bands]
        params = sum(int(inversion.total_params) for inversion in inversion_list)

        for coefficient in [None, *args.coefficients]:
            plan = plan_from(bands, coupled=coefficient is not None)
            log_terms = {}

            for backend in args.backend:
                median, first, (reconstruction, terms) = time_backend(
                    backend, inversion_list, plan, coefficient
                )
                terms = [float(term) for term in terms]
                log_terms[backend] = terms
                row = {
                    "bands": bands,
                    "pixels": params // bands,
                    "params": params,
                    "colour_coefficient": coefficient,
                    "route": plan.route_list[0].name,
                    "backend": backend,
                    "seconds": median,
                    "seconds_first_call": first,
                    "zeros": int(np.sum(np.asarray(reconstruction) == 0.0)),
                    "terms": terms,
                }
                results.append(row)
                print(
                    f"{bands} bands x {params // bands} pixels, "
                    f"{'independent' if coefficient is None else f'colour {coefficient:g}':>12}, {backend:>5}: "
                    f"{median:7.3f} s (first call {first:.2f} s)",
                    flush=True,
                )

            if len(log_terms) == 2:
                np.testing.assert_allclose(*log_terms.values(), rtol=1.0e-6)

path = Path(__file__).parent / "results" / f"{args.label}.json"
path.parent.mkdir(exist_ok=True)
path.write_text(
    json.dumps({"machine": platform.processor(), "rows": results}, indent=2)
)
print(f"Written to {path}")
