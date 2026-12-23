"""
Joint Inversion: Mesh Adapted to One Band or to Every Band
==========================================================

A joint fit to several wavebands (`al.AnalysisImagingJoint`) reconstructs every band's source on one mesh. By default
the mesh adapts to the source in the reference band. `ResultImagingJoint.adapt_images_list_from(combine_bands=True)`
(PyAutoGalaxy#911) adapts it to the source in every band. This script compares the two at the true lens model, to decide
which should be the default.

__Data__

HST F814W (0.05", the reference) and WFC3/IR F160W (0.13", shifted and rolled), with the instrument settings, lens and
noise of the `multi_dataset/delaunay_joint_colour/hst_f160w` cell of autolens_profiling. Two sources:

- `profiling`: the source of that cell. In F160W it is a smaller, brighter copy of itself in F814W.
- `red_clump`: a source whose F160W image is dominated by a compact clump which F814W does not have.

__Arms__

- `reference`: the mesh adapts to F814W and the regularization of each band to its own image. This is the default.
- `control`: as `reference`, but the mesh is drawn from another noise realization of F814W. Its difference from
  `reference` is the scatter which redrawing a mesh gives, against which the others are judged.
- `combined`: the mesh adapts to both bands and the regularization of each band to its own image.
- `combined_reg`: as `combined`, and the regularization of each band also adapts to both bands.

__Method__

An earlier joint fit, on a uniform mesh, gives the images which the meshes and regularizations adapt to, as in a
pipeline. In every arm the three parameters of each band's `AdaptSplit` are then optimized, so arms are compared at the
highest evidence each can reach. The bands are independent, so each is optimized alone. While they are, the curvature
matrix and data vector do not change and are kept; the evidence at the optimum is checked against a `FitImagingJoint`
which computes everything.

`--coupled` compares `reference` and `combined` with a `ColourDifference` between the bands, whose coefficient and flux
scale are optimized with the `AdaptSplit` parameters of the independent fits. It is slower.

    python joint_inversion/combined_mesh_comparison.py --seeds 1 2 3 4 5 6 7 8 --processes 4
    python joint_inversion/combined_mesh_comparison.py --seeds 1 2 3 --processes 4 --coupled --label coupled
    python joint_inversion/combined_mesh_comparison.py --summary main coupled

Results are written to `joint_inversion/results/combined_mesh_<label>.json`.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import itertools
import json
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

import autoarray as aa
import autofit as af
import autolens as al

RESULTS_PATH = Path(__file__).resolve().parent / "results"

SOURCE_KEY = "('galaxies', 'source')"
MASK_RADIUS = 3.5
EDGE_PIXELS = 30

BANDS = ("F814W", "F160W")
BAND_SETTINGS = {
    "F814W": dict(pixel_scale=0.05, psf_shape=(21, 21), psf_sigma=0.05, sky=0.1, lens=2.0),
    "F160W": dict(pixel_scale=0.13, psf_shape=(11, 11), psf_sigma=0.08, sky=0.2, lens=5.0),
}
DATASET_MODELS = (
    al.DatasetModel(),
    al.DatasetModel(grid_offset=(0.03, 0.05), grid_rotation_angle=0.2),
)

# A pixel is on light seen in a band if the true image has at least this S/N there.
SNR_SEEN = 3.0


def _light(intensity, effective_radius, centre=(0.0, 0.0)):
    return al.lp.SersicCore(
        centre=centre,
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        intensity=intensity,
        effective_radius=effective_radius,
        sersic_index=1.0,
    )


SOURCES = {
    "profiling": (
        dict(bulge=_light(4.0, 0.1)),
        dict(bulge=_light(8.0, 0.08)),
    ),
    "red_clump": (
        dict(bulge=_light(4.0, 0.1)),
        dict(bulge=_light(1.0, 0.1), clump=_light(8.0, 0.05, centre=(0.25, 0.30))),
    ),
}

MASS = al.mp.Isothermal(
    centre=(0.0, 0.0),
    einstein_radius=1.6,
    ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
)
FIELD = al.MassField(
    redshift=0.5, shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05)
)


def _lens_light(cls, **kwargs):
    return cls(
        centre=(0.0, 0.0),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
        effective_radius=0.6,
        sersic_index=3.0,
        **kwargs,
    )


def _over_sample_size(grid):
    return al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=grid,
        sub_size_list=[32, 8, 2],
        radial_list=[0.3, 0.6],
        centre_list=[(0.0, 0.0)],
    )


# ===================================================================
# Data
# ===================================================================


def dataset_from(source, index, seed):
    """One band's masked imaging of the lens, with the shift and roll of its `DATASET_MODELS`."""
    settings = BAND_SETTINGS[BANDS[index]]
    pixel_scale = settings["pixel_scale"]

    side = int(np.ceil(2 * MASK_RADIUS / pixel_scale))
    side += 1 - side % 2

    grid = al.Grid2D.uniform(shape_native=(side, side), pixel_scales=pixel_scale)
    grid = grid.apply_over_sampling(over_sample_size=_over_sample_size(grid))

    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                bulge=_lens_light(al.lp.Sersic, intensity=settings["lens"]),
                mass=MASS,
            ),
            al.Galaxy(redshift=1.0, **SOURCES[source][index]),
        ],
        fields=[FIELD],
    )

    dataset = al.SimulatorImaging(
        exposure_time=300.0,
        psf=al.Convolver.from_gaussian(
            shape_native=settings["psf_shape"],
            sigma=settings["psf_sigma"],
            pixel_scales=pixel_scale,
        ),
        background_sky_level=settings["sky"],
        add_poisson_noise_to_data=True,
        noise_seed=seed,
    ).via_tracer_from(
        tracer=tracer, grid=DATASET_MODELS[index].transformed_grid_from(grid=grid)
    )

    dataset = dataset.apply_mask(
        mask=al.Mask2D.circular(
            shape_native=dataset.shape_native,
            pixel_scales=pixel_scale,
            radius=MASK_RADIUS,
        )
    )

    dataset = dataset.apply_over_sampling(
        over_sample_size_lp=_over_sample_size(dataset.grids.lp),
        over_sample_size_pixelization=4,
    )

    # Datasets do not build this by themselves in a worker process, where fits would be about 15 times slower.
    return dataset.apply_sparse_operator_cpu()


def true_source_snr_from(source, dataset_list, index, dataset_index):
    """
    The S/N of the true source of band `index`, on the grid of dataset `dataset_index`, in units where its peak is the
    peak S/N it has in its own data.
    """

    def image_from(on_index):
        tracer = al.Tracer(
            galaxies=[
                al.Galaxy(redshift=0.5, mass=MASS),
                al.Galaxy(redshift=1.0, **SOURCES[source][index]),
            ],
            fields=[FIELD],
        )
        fit = al.FitImaging(
            dataset=dataset_list[on_index],
            tracer=tracer,
            dataset_model=DATASET_MODELS[on_index],
        )
        return np.asarray(fit.blurred_image.array)

    peak_snr = np.max(image_from(index) / np.asarray(dataset_list[index].noise_map.array))
    image = image_from(dataset_index)

    return image * peak_snr / np.max(image)


# ===================================================================
# Fits
# ===================================================================


def model_from(mesh_pixels, regularization_list, colour=None):
    """The joint model at the true lens, with every value fixed."""
    model = af.Collection(
        datasets=af.Collection(
            *[
                af.Collection(
                    galaxies=af.Collection(
                        lens=al.Galaxy(
                            redshift=0.5,
                            bulge=_lens_light(al.lp_linear.Sersic),
                            mass=MASS,
                        ),
                        source=al.Galaxy(
                            redshift=1.0,
                            pixelization=al.Pixelization(
                                mesh=al.mesh.Delaunay(
                                    pixels=mesh_pixels, zeroed_pixels=EDGE_PIXELS
                                ),
                                regularization=regularization,
                            ),
                        ),
                    ),
                    fields=FIELD,
                    dataset_model=dataset_model,
                )
                for regularization, dataset_model in zip(regularization_list, DATASET_MODELS)
            ]
        )
    )

    if colour is not None:
        model.cross_regularization = af.Collection(source=colour)

    return model


def analysis_from(dataset_list, adapt_images_list):
    return al.AnalysisImagingJoint(
        dataset_list=dataset_list,
        band_list=list(BANDS),
        adapt_images_list=adapt_images_list,
        use_jax=False,
        raise_inversion_positions_likelihood_exception=False,
    )


def joint_fit_from(dataset_list, adapt_images_list, regularization_list, colour=None):
    mesh_grid = adapt_images_list[0].galaxy_name_image_plane_mesh_grid_dict[SOURCE_KEY]

    model = model_from(
        mesh_pixels=mesh_grid.shape[0] - EDGE_PIXELS,
        regularization_list=regularization_list,
        colour=colour,
    )

    return analysis_from(dataset_list, adapt_images_list).fit_from(
        instance=model.instance_from_prior_medians()
    )


class BandEvidence:
    def __init__(self, joint_fit, index):
        """
        The log evidence of one band of a joint fit of independent bands, as a function of its regularization. What
        does not depend on the regularization is computed once.
        """
        self.fit = joint_fit._fit_imaging_from(
            index=index, preloads=joint_fit.reference_preloads
        )
        self.inversion = self.fit.tracer_to_inversion.inversion
        self.kept = {
            name: getattr(self.inversion, name)
            for name in ("curvature_matrix", "data_vector")
        }

    def __call__(self, regularization):
        for linear_obj in self.inversion.linear_obj_list:
            if isinstance(linear_obj, al.Mapper):
                linear_obj.regularization = regularization

        inversion = type(self.inversion)(
            dataset=self.inversion.dataset,
            linear_obj_list=self.inversion.linear_obj_list,
            settings=self.inversion.settings,
        )
        inversion.linear_obj_galaxy_dict = self.inversion.linear_obj_galaxy_dict

        for name, value in self.kept.items():
            inversion.__dict__[name] = value.copy()

        return float(
            al.FitImaging(
                dataset=self.fit.dataset,
                tracer=self.fit.tracer,
                dataset_model=self.fit.dataset_model,
                inversion=inversion,
            ).log_evidence
        )


# The regularization is searched in log10(inner_coefficient), log10(outer_coefficient * signal_scale) and
# log10(signal_scale). For a small signal scale the weights depend on the outer coefficient and signal scale mainly
# through their product, so in the parameters themselves the evidence has a long, narrow ridge.
GRID = tuple(itertools.product((-2.0, -0.5, 1.0), (-0.5, 0.25, 1.0), (-2.5, -1.5, -0.5)))
BOUNDS = ((-4.0, 3.0), (-2.0, 3.0), (-3.0, 0.2))
STEPS = (0.7, 0.3, 0.5)


def adapt_split_from(vector):
    return al.reg.AdaptSplit(
        inner_coefficient=10.0 ** vector[0],
        outer_coefficient=10.0 ** (vector[1] - vector[2]),
        signal_scale=10.0 ** vector[2],
    )


def refined_from(evidence_from, start, steps, bounds, max_evaluations):
    """The highest value of a function near a start, and where it is."""
    start = np.asarray(start, dtype=float)
    simplex = np.vstack([start] + [start + step for step in np.diag(steps)])

    result = minimize(
        lambda vector: -evidence_from(vector),
        x0=start,
        method="Nelder-Mead",
        bounds=bounds,
        options=dict(
            initial_simplex=np.clip(simplex, *np.asarray(bounds).T),
            maxfev=max_evaluations,
            xatol=0.005,
            fatol=0.05,
        ),
    )
    return float(-result.fun), [float(value) for value in result.x]


def optimized_from(evidence_from):
    """
    The highest evidence over the regularization of one band: the best two points of a grid are refined, and the
    better of them once more from a fresh simplex. This takes about 200 evaluations and agreed with 5 starts of 120 to
    0.1 in log evidence, and was never below a differential evolution of 1100 evaluations.
    """
    value_list = [evidence_from(vector) for vector in GRID]
    best = max(
        refined_from(evidence_from, GRID[i], STEPS, BOUNDS, 60)
        for i in np.argsort(value_list)[::-1][:2]
    )
    return max(best, refined_from(evidence_from, best[1], (-0.5, -0.1, 0.3), BOUNDS, 60))


# ===================================================================
# Arms
# ===================================================================


def earlier_result_from(dataset_list):
    """
    The result of an earlier joint fit, on a uniform mesh with one constant coefficient per band, which is the best of
    a few values.
    """
    mesh_grid = al.image_mesh.Overlay(
        shape=(22, 22), edge_pixels=EDGE_PIXELS
    ).image_plane_mesh_grid_from(mask=dataset_list[0].mask)

    adapt_images_list = [
        al.AdaptImages(galaxy_name_image_plane_mesh_grid_dict={SOURCE_KEY: mesh_grid}),
        None,
    ]

    fit = joint_fit_from(dataset_list, adapt_images_list, [al.reg.ConstantSplit(1.0)] * 2)

    regularization_list = []

    for index in range(len(BANDS)):
        evidence = BandEvidence(joint_fit=fit, index=index)
        regularization_list.append(
            max(
                [al.reg.ConstantSplit(c) for c in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)],
                key=evidence,
            )
        )

    model = model_from(mesh_grid.shape[0] - EDGE_PIXELS, regularization_list)

    return al.ResultImagingJoint(
        samples_summary=SimpleNamespace(instance=model.instance_from_prior_medians()),
        paths=None,
        analysis=analysis_from(dataset_list, adapt_images_list),
    )


def combined_regularization_images_from(result):
    """
    For every band, the soft S/N map of the maximum over bands, on its own grid: its own S/N map, and the other band's
    model image scaled to the peak S/N it has in its own band.
    """
    fit = result.max_log_likelihood_fit

    def source_image(dataset_fit):
        (image,) = [
            np.asarray(image.array)
            for galaxy, image in dataset_fit.galaxy_model_image_dict.items()
            if galaxy.redshift == 1.0
        ]
        return image

    image_list = []

    for index, own_fit in enumerate(fit.fit_list):
        other = 1 - index
        other_fit = fit.fit_list[other]

        image = source_image(fit.fit_on_dataset_from(index=other, dataset_index=index))
        peak_snr = np.max(source_image(other_fit) / np.asarray(other_fit.noise_map.array))

        (snr_map,) = [
            np.asarray((subtracted / own_fit.noise_map).array)
            for galaxy, subtracted in own_fit.subtracted_images_of_galaxies_dict.items()
            if galaxy.redshift == 1.0
        ]

        combined = al.Array2D(
            values=np.maximum(np.clip(snr_map, 0.0, None), image * peak_snr / np.max(image)),
            mask=own_fit.dataset.mask,
        )
        image_list.append(al.soft_snr_maps_from({SOURCE_KEY: combined}))

    return image_list


def adapt_images_of_arms_from(source, dataset_list, seed, pixels):
    image_mesh = {"source": al.image_mesh.HilbertSNR(pixels=pixels, edge_pixels=EDGE_PIXELS)}

    result = earlier_result_from(dataset_list)
    other_noise = earlier_result_from(
        [dataset_from(source, 0, seed=1000 + 10 * seed), dataset_list[1]]
    )

    reference = result.adapt_images_list_from(image_mesh)
    combined = result.adapt_images_list_from(image_mesh, combine_bands=True)
    control = other_noise.adapt_images_list_from(image_mesh)

    def with_images(image_dict_list, mesh_from):
        return [
            al.AdaptImages(
                galaxy_name_image_dict=image_dict,
                galaxy_name_image_plane_mesh_grid_dict=mesh.galaxy_name_image_plane_mesh_grid_dict,
            )
            for image_dict, mesh in zip(image_dict_list, mesh_from)
        ]

    own_images = [adapt_images.galaxy_name_image_dict for adapt_images in reference]

    return {
        "reference": reference,
        "control": with_images(own_images, control),
        "combined": combined,
        "combined_reg": with_images(combined_regularization_images_from(result), combined),
    }


def arm_from(source, dataset_list, adapt_images_list):
    """Optimize the regularization of every band on this arm's mesh, and measure the fit."""
    fit = joint_fit_from(dataset_list, adapt_images_list, [adapt_split_from(GRID[0])] * 2)

    evidence_list, vector_list = [], []

    for index in range(len(BANDS)):
        band_evidence = BandEvidence(joint_fit=fit, index=index)
        evidence, vector = optimized_from(
            lambda vector: band_evidence(adapt_split_from(vector))
        )
        evidence_list.append(evidence)
        vector_list.append(vector)

    # A fit which computes everything has the same evidence, up to rounding. It reached 0.09 in the fits of the
    # README, because on some meshes the condition number of the curvature matrix is above 1e13.
    fit = joint_fit_from(
        dataset_list, adapt_images_list, [adapt_split_from(vector) for vector in vector_list]
    )
    difference = abs(float(fit.log_evidence) - sum(evidence_list))
    if difference > 0.5:
        raise RuntimeError(f"The evidence of the kept matrices is wrong by {difference}.")

    seen = [
        [
            true_source_snr_from(source, dataset_list, index, dataset_index) > SNR_SEEN
            for index in range(len(BANDS))
        ]
        for dataset_index in range(len(BANDS))
    ]

    def reduced_chi_squared(index, pixels):
        chi_squared_map = np.asarray(fit.fit_list[index].chi_squared_map.array)
        return float(np.mean(chi_squared_map[pixels])) if np.any(pixels) else None

    mesh_grid = np.asarray(
        adapt_images_list[0].galaxy_name_image_plane_mesh_grid_dict[SOURCE_KEY].array
    )[:-EDGE_PIXELS]
    data_grid = np.asarray(aa.Grid2D.from_mask(mask=dataset_list[0].mask).array)
    nearest = np.argmin(np.sum((mesh_grid[:, None] - data_grid[None]) ** 2, axis=2), axis=1)

    only = [seen[0][0] & ~seen[0][1], seen[0][1] & ~seen[0][0]]

    return dict(
        log_evidence=evidence_list,
        regularization=vector_list,
        evidence_check=difference,
        # Over the pixels of each band which see its source, and those of them the other band does not see.
        chi_squared_source=[reduced_chi_squared(i, seen[i][i]) for i in range(2)],
        chi_squared_only_this_band=[
            reduced_chi_squared(i, seen[i][i] & ~seen[i][1 - i]) for i in range(2)
        ],
        image_pixels_only_this_band=[int(np.sum(pixels)) for pixels in only],
        mesh_points_only_this_band=[int(np.sum(pixels[nearest])) for pixels in only],
    )


def coupled_from(dataset_list, adapt_images_list, vector_list, flux_scale):
    """The highest evidence with a `ColourDifference`, over its coefficient and flux scale."""

    def evidence_from(vector):
        return float(
            joint_fit_from(
                dataset_list,
                adapt_images_list,
                [adapt_split_from(v) for v in vector_list],
                colour=al.reg.ColourDifference(
                    coefficient=10.0 ** vector[0],
                    flux_scale_list=[1.0, 10.0 ** vector[1]],
                ),
            ).log_evidence
        )

    start = max(
        ((c, np.log10(flux_scale)) for c in (-3.0, -1.0, 1.0, 3.0)), key=evidence_from
    )
    evidence, vector = refined_from(
        evidence_from, start, (0.7, 0.1), ((-5.0, 5.0), (-2.0, 2.0)), 30
    )

    return dict(log_evidence=evidence, coefficient=10.0 ** vector[0], flux_scale=10.0 ** vector[1])


def run(source, seed, pixels, coupled):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")

    start = time.time()

    dataset_list = [dataset_from(source, index, seed=10 * seed + index) for index in range(2)]
    adapt_images_of_arms = adapt_images_of_arms_from(source, dataset_list, seed, pixels)

    # The regularization vectors in the results are those of `adapt_split_from`.
    record = dict(source=source, seed=seed, pixels=pixels, arms={})

    for name, adapt_images_list in adapt_images_of_arms.items():
        if coupled and name not in ("reference", "combined"):
            continue

        record["arms"][name] = arm = arm_from(source, dataset_list, adapt_images_list)

        if coupled:
            bulges = [light["bulge"].intensity for light in SOURCES[source]]
            arm["coupled"] = coupled_from(
                dataset_list, adapt_images_list, arm["regularization"], bulges[1] / bulges[0]
            )

    record["seconds"] = round(time.time() - start, 1)

    return record


# ===================================================================
# Output
# ===================================================================


def summary_from(record_list):
    """A Markdown table of every arm, as the median over seeds and, in brackets, the range."""

    def cell(values, digits=0):
        values = [value for value in values if value is not None]
        if not values:
            return "-"
        median, low, high = (f"{v:.{digits}f}" for v in (np.median(values), min(values), max(values)))
        return f"{median} ({low} to {high})"

    lines = [
        "| Source | Mesh pixels | Arm | d ln Z F814W | d ln Z F160W | chi2/pixel F814W | chi2/pixel F160W "
        "| Mesh points on light only in F160W |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for source, pixels in sorted({(r["source"], r["pixels"]) for r in record_list}):
        records = [r for r in record_list if (r["source"], r["pixels"]) == (source, pixels)]
        # Runs with `--coupled` repeat two arms of the others, so they are used only if there are no others.
        records = [r for r in records if "coupled" not in r["arms"]["reference"]] or records

        for name in records[0]["arms"]:
            arms = [r["arms"][name] for r in records]
            difference = [
                [
                    arm["log_evidence"][i] - r["arms"]["reference"]["log_evidence"][i]
                    for arm, r in zip(arms, records)
                ]
                for i in range(2)
            ]
            lines.append(
                f"| {source} | {pixels} | {name} | {cell(difference[0])} | {cell(difference[1])} "
                f"| {cell([a['chi_squared_source'][0] for a in arms], 2)} "
                f"| {cell([a['chi_squared_source'][1] for a in arms], 2)} "
                f"| {cell([a['mesh_points_only_this_band'][1] for a in arms])} |"
            )

    for r in record_list:
        if "coupled" in r["arms"]["reference"]:
            reference, combined = (r["arms"][name] for name in ("reference", "combined"))
            lines.append(
                f"\n{r['source']}, seed {r['seed']}, {r['pixels']} pixels, with a colour regularization: d ln Z "
                f"{combined['coupled']['log_evidence'] - reference['coupled']['log_evidence']:.0f} "
                f"(without: {sum(combined['log_evidence']) - sum(reference['log_evidence']):.0f}). The colour "
                f"regularization adds {reference['coupled']['log_evidence'] - sum(reference['log_evidence']):.0f} on "
                f"the reference mesh and {combined['coupled']['log_evidence'] - sum(combined['log_evidence']):.0f} on "
                f"the combined mesh."
            )

    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--pixels", type=int, nargs="+", default=[500])
    parser.add_argument("--coupled", action="store_true")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--label", default="main")
    parser.add_argument("--summary", nargs="+", help="print the table of these labels and stop")
    args = parser.parse_args()

    if args.summary:
        records = []
        for label in args.summary:
            records += json.loads((RESULTS_PATH / f"combined_mesh_{label}.json").read_text())
        print(summary_from(records))
        raise SystemExit

    jobs = [
        (source, seed, pixels, args.coupled)
        for pixels in args.pixels
        for seed in args.seeds
        for source in args.sources
    ]
    records = []

    with ProcessPoolExecutor(args.processes) as executor:
        for future in as_completed([executor.submit(run, *job) for job in jobs]):
            records.append(future.result())
            records.sort(key=lambda r: (r["pixels"], r["source"], r["seed"]))
            (RESULTS_PATH / f"combined_mesh_{args.label}.json").write_text(
                json.dumps(records, indent=1) + "\n"
            )
            print(f"{len(records)} of {len(jobs)} done", flush=True)

    print(summary_from(records))
