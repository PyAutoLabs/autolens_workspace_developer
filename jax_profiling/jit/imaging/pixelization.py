"""
JAX Profiling: Pixelization Imaging Likelihood (Step-by-Step)
=============================================================

Profiles each step of the JAX likelihood function for an imaging dataset where
the source galaxy is reconstructed using a rectangular pixelization with
constant regularization.

Rather than timing the whole likelihood as a single JIT-compiled block (which
hides internal bottlenecks), this script JIT-compiles and times each step of
the pipeline individually:

1. Ray-trace grids through the lens
2. Blurred image of lens light (non-linear profiles)
3. Profile-subtracted image (lens light subtraction)
4. Border relocation of traced grid
5. Overlay grid (source pixel centres)
6. Interpolation weights and mapper construction
7. Mapping matrix
8. Blurred mapping matrix (PSF convolution)
9. Data vector (D)
10. Curvature matrix (F)
11. Regularization matrix (H)
12. Regularized reconstruction: s = (F + H)^{-1} D
13. Map reconstruction to image + log evidence

Caveat: XLA may fuse operations differently when compiled as one program vs
separate pieces, so per-step timings are approximate. They are still useful
for identifying which step dominates.

All JAX timings use `block_until_ready()` to force synchronous measurement.
"""

from autolens import jax_wrapper  # noqa: F401 — must be first

import numpy as np
import jax
import jax.numpy as jnp
import time
import subprocess
import sys
from pathlib import Path
from contextlib import contextmanager

import autofit as af
import autolens as al
import autoarray as aa
from autofit.jax import register_model as _register_model_pytrees

# ---------------------------------------------------------------------------
# Instrument configuration
# ---------------------------------------------------------------------------

INSTRUMENTS = {
    "euclid": {"pixel_scale": 0.1},
    "hst": {"pixel_scale": 0.05},
    "jwst": {"pixel_scale": 0.03},
    "ao": {"pixel_scale": 0.01},
}

instrument = "hst"  # <-- change this to profile a different instrument


# ---------------------------------------------------------------------------
# Profiling helpers
# ---------------------------------------------------------------------------


class Timer:
    """Accumulates named timing measurements and prints a summary."""

    def __init__(self):
        self.records: list[tuple[str, float]] = []

    @contextmanager
    def section(self, label: str):
        """Context manager that records wall-clock time for *label*."""
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.records.append((label, elapsed))
        print(f"  [{label}] {elapsed:.4f} s")

    def summary(self):
        print("\n" + "=" * 70)
        print("PROFILING SUMMARY")
        print("=" * 70)
        max_label = max(len(r[0]) for r in self.records)
        total = 0.0
        for label, elapsed in self.records:
            print(f"  {label:<{max_label}}  {elapsed:>10.4f} s")
            total += elapsed
        print("-" * 70)
        print(f"  {'TOTAL':<{max_label}}  {total:>10.4f} s")
        print("=" * 70)


def block(x):
    """Call block_until_ready if available (JAX arrays)."""
    if hasattr(x, "block_until_ready"):
        x.block_until_ready()
    return x


def jit_profile(func, label, *args, n_repeats=10):
    """JIT-compile *func*, time first call and steady-state average.

    Returns the compiled function and its result.
    """
    jitted = jax.jit(func)

    with timer.section(f"{label}_lower"):
        lowered = jitted.lower(*args)

    with timer.section(f"{label}_compile"):
        compiled = lowered.compile()

    with timer.section(f"{label}_first_call"):
        result = compiled(*args)
        block(result)

    with timer.section(f"{label}_steady_x{n_repeats}"):
        for _ in range(n_repeats):
            result = compiled(*args)
            block(result)

    per_call = timer.records[-1][1] / n_repeats
    print(f"    -> per-call avg: {per_call:.6f} s")
    return compiled, result


timer = Timer()
likelihood_steps = []  # (label, per_call_seconds) for the final summary

# ===================================================================
# PART A — Setup (not JIT-compiled)
# ===================================================================

# ---------------------------------------------------------------------------
# 1. Dataset
# ---------------------------------------------------------------------------

print(f"\n--- Dataset loading & masking [{instrument}] ---")

_script_dir = Path(__file__).resolve().parent
_workspace_root = _script_dir.parents[2]
pixel_scale = INSTRUMENTS[instrument]["pixel_scale"]
dataset_path = Path("jax_profiling") / "dataset" / "imaging" / instrument

if al.util.dataset.should_simulate(str(dataset_path)):
    print(f"  Simulating {instrument} dataset...")
    subprocess.run(
        [
            sys.executable,
            str(_workspace_root / "jax_profiling" / "dataset_setup" / "imaging.py"),
            "--instrument",
            instrument,
        ],
        cwd=str(_workspace_root),
        check=True,
    )

with timer.section("dataset_load"):
    dataset = al.Imaging.from_fits(
        data_path=dataset_path / "data.fits",
        psf_path=dataset_path / "psf.fits",
        noise_map_path=dataset_path / "noise_map.fits",
        pixel_scales=pixel_scale,
    )

with timer.section("mask_and_oversample"):
    mask_radius = 3.5

    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
    )

    dataset = dataset.apply_mask(mask=mask)
    dataset = dataset.apply_over_sampling(
        over_sample_size_lp=4,
        over_sample_size_pixelization=1,
    )

    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset.grid,
        sub_size_list=[4, 2, 2],
        radial_list=[0.3, 0.6],
        centre_list=[(0.0, 0.0)],
    )

    dataset = dataset.apply_over_sampling(
        over_sample_size_lp=over_sample_size,
        over_sample_size_pixelization=1,
    )

# ---------------------------------------------------------------------------
# 2. Model construction
# ---------------------------------------------------------------------------

print("\n--- Model construction ---")

mesh_pixels_yx = 35  # 35x35 = 1225, science fiducial near 1250 source pixels
mesh_shape = (mesh_pixels_yx, mesh_pixels_yx)

with timer.section("model_build"):
    # GaussianPrior(mean=truth, sigma=small) centres prior-median at the
    # simulator truth while keeping params free so gradient diagnostics
    # have dimensionality.
    # Lens light: MGE-60 (full production-fiducial) — replaces single Sersic.
    # The 60 linear Gaussians enter the inversion's mapping matrix
    # alongside the source-pixel columns.
    lens_bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=60,
        centre_prior_is_uniform=True,
    )

    mass = af.Model(al.mp.Isothermal)
    mass.centre.centre_0 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.centre.centre_1 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.einstein_radius = af.GaussianPrior(mean=1.6, sigma=0.05)
    _lens_mass_ell = al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0)
    mass.ell_comps.ell_comps_0 = af.GaussianPrior(mean=_lens_mass_ell[0], sigma=0.01)
    mass.ell_comps.ell_comps_1 = af.GaussianPrior(mean=_lens_mass_ell[1], sigma=0.01)

    shear = af.Model(al.mp.ExternalShear)
    shear.gamma_1 = af.GaussianPrior(mean=0.05, sigma=0.005)
    shear.gamma_2 = af.GaussianPrior(mean=0.05, sigma=0.005)

    lens = af.Model(al.Galaxy, redshift=0.5, bulge=lens_bulge, mass=mass)
    field = af.Model(al.MassField, redshift=0.5, shear=shear)

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularBilinearAdaptDensity(shape=mesh_shape),
        regularization=al.reg.Constant(coefficient=1.0),
    )

    source = af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization)

    model = af.Collection(galaxies=af.Collection(lens=lens, source=source), fields=field)

print(f"  Total free parameters: {model.total_free_parameters}")
print(f"  Mesh shape: {mesh_shape}")
print(f"  Source pixels: {mesh_pixels_yx * mesh_pixels_yx}")

# ---------------------------------------------------------------------------
# 3. Instantiate concrete objects from prior medians
# ---------------------------------------------------------------------------

print("\n--- Instantiate concrete model ---")

with timer.section("instance_from_vector"):
    param_vector = model.physical_values_from_prior_medians
    instance = model.instance_from_vector(vector=param_vector)

with timer.section("register_pytrees"):
    _register_model_pytrees(model)

params_tree = jax.tree_util.tree_map(jnp.asarray, instance)
tracer = al.Tracer(galaxies=list(instance.galaxies), fields=[instance.fields])

print(f"  Tracer planes: {tracer.total_planes}")

# ---------------------------------------------------------------------------
# Key configuration that dictates run time
# ---------------------------------------------------------------------------

n_image_pixels = dataset.data.shape[0]
n_over_sampled_pixels = dataset.grids.lp.over_sampled.shape[0]
n_source_pixels = mesh_pixels_yx * mesh_pixels_yx

print("\n--- Configuration (determines run time) ---")
print(f"  Instrument:              {instrument}")
print(f"  Pixel scale:             {pixel_scale} arcsec/pixel")
print(f"  Mask radius:             {mask_radius} arcsec")
print(f"  Image pixels (masked):   {n_image_pixels}")
print(f"  Over-sampled pixels:     {n_over_sampled_pixels}")
print(f"  Mesh shape:              {mesh_shape}")
print(f"  Source pixels:           {n_source_pixels}")

# ---------------------------------------------------------------------------
# 4. Full-pipeline reference (FitImaging) — eager baseline
# ---------------------------------------------------------------------------

print("\n--- Full FitImaging (eager baseline) ---")

with timer.section("fit_imaging_eager"):
    fit = al.FitImaging(
        dataset=dataset,
        tracer=tracer,
        settings=al.Settings(use_border_relocator=True),
        xp=np,
    )
    log_evidence_ref = fit.figure_of_merit
    log_likelihood_ref = fit.log_likelihood

print(f"  figure_of_merit (log_evidence) = {log_evidence_ref}")
print(f"  log_likelihood                 = {log_likelihood_ref}")


# ===================================================================
# PART B — Per-step JIT profiling
# ===================================================================

print("\n" + "=" * 70)
print("PER-STEP JIT PROFILING")
print("=" * 70)

# Extract raw arrays from autoarray types via .array so they can cross
# JIT boundaries.  See CLAUDE.md for rationale.

grid_lp_raw = jnp.array(dataset.grids.lp.array)
grid_pix_raw = jnp.array(dataset.grids.pixelization.array)
grid_blurring_raw = jnp.array(dataset.grids.blurring.array)
data_array = jnp.array(dataset.data.array)
noise_map_array = jnp.array(dataset.noise_map.array)

# Keep autoarray objects for eager calls that need them.
grid_lp = dataset.grids.lp
grid_blurring = dataset.grids.blurring

# ---------------------------------------------------------------------------
# Step 1: Ray-trace grids
# ---------------------------------------------------------------------------

print("\n--- Step 1: Ray-trace grids ---")

with timer.section("ray_trace_eager"):
    traced_grids = tracer.traced_grid_2d_list_from(
        grid=dataset.grids.pixelization, xp=jnp
    )
    for tg in traced_grids:
        block(tg)

print(f"  Number of planes traced: {len(traced_grids)}")


def ray_trace_raw(grid_raw):
    """Wraps ray-tracing so inputs/outputs are raw arrays."""
    grid = aa.Grid2DIrregular(values=grid_raw, xp=jnp)
    traced = tracer.traced_grid_2d_list_from(grid=grid, xp=jnp)
    return jnp.stack([tg.array for tg in traced])


_, traced_grids_raw = jit_profile(ray_trace_raw, "ray_trace_jit", grid_pix_raw)
likelihood_steps.append(("Ray-trace grids", timer.records[-1][1] / 10))

print(f"  traced_grids shape: {traced_grids_raw.shape}")

# ---------------------------------------------------------------------------
# Step 2: Blurred image of non-linear light profiles (lens light)
# ---------------------------------------------------------------------------

print("\n--- Step 2: Blurred image (lens light profiles) ---")


# Sub-step 2a: Compute raw lens light images (JIT-profiled)
def lens_image_raw(grid_raw, blurring_grid_raw):
    """Compute lens light images on masked + blurring grids (no PSF)."""
    grid = aa.Grid2DIrregular(values=grid_raw, xp=jnp)
    blurring_grid = aa.Grid2DIrregular(values=blurring_grid_raw, xp=jnp)
    image = tracer.image_2d_from(grid=grid, xp=jnp)
    blurring_image = tracer.image_2d_from(grid=blurring_grid, xp=jnp)
    return image.array, blurring_image.array


with timer.section("lens_image_eager"):
    img_eager, blur_img_eager = lens_image_raw(grid_lp_raw, grid_blurring_raw)
    block(img_eager)
    block(blur_img_eager)

_, (img_jit, blur_img_jit) = jit_profile(
    lens_image_raw, "lens_image_jit", grid_lp_raw, grid_blurring_raw
)
likelihood_steps.append(("Lens light images (pre-PSF)", timer.records[-1][1] / 10))

# Sub-step 2b: PSF convolution (eager — requires autoarray mask objects)
with timer.section("blurred_image_eager"):
    blurred_image = tracer.blurred_image_2d_from(
        grid=grid_lp,
        psf=dataset.psf,
        blurring_grid=grid_blurring,
        xp=jnp,
    )
    block(blurred_image)

print(f"  blurred_image shape: {blurred_image.array.shape}")


def blurred_image_from_params(params_tree):
    """Compute blurred image directly from a pytree ModelInstance — fully JIT-traceable."""
    t = al.Tracer(galaxies=list(params_tree.galaxies), fields=[params_tree.fields])
    result = t.blurred_image_2d_from(
        grid=grid_lp,
        psf=dataset.psf,
        blurring_grid=grid_blurring,
        xp=jnp,
    )
    return result.array


_, blurred_img_jit = jit_profile(
    blurred_image_from_params, "blurred_image_jit", params_tree
)
likelihood_steps.append(("Blurred image (PSF convolution)", timer.records[-1][1] / 10))

# ---------------------------------------------------------------------------
# Step 3: Profile-subtracted image (lens light subtraction)
# ---------------------------------------------------------------------------

print("\n--- Step 3: Profile-subtracted image ---")


def profile_subtract(data, blurred_image):
    return data - blurred_image


with timer.section("profile_subtract_eager"):
    blurred_img_jnp = jnp.array(blurred_image.array)
    profile_subtracted = profile_subtract(data_array, blurred_img_jnp)
    block(profile_subtracted)

_, profile_subtracted = jit_profile(
    profile_subtract, "profile_subtract_jit", data_array, blurred_img_jnp
)
likelihood_steps.append(("Profile-subtracted image", timer.records[-1][1] / 10))

print(f"  profile_subtracted shape: {profile_subtracted.shape}")

# ---------------------------------------------------------------------------
# Step 4: Border relocation of traced grid
# ---------------------------------------------------------------------------

print("\n--- Step 4: Border relocation ---")

from autoarray.inversion.inversion import constant_mode
from autoarray.inversion.mesh.border_relocator import BorderRelocator

with timer.section("border_relocator_setup"):
    border_relocator = BorderRelocator(mask=dataset.mask, sub_size=1)

# The source plane grid is the last entry (index -1) of the traced grids list.
traced_source_grid = tracer.traced_grid_2d_list_from(
    grid=dataset.grids.pixelization, xp=jnp
)[-1]

with timer.section("border_relocation_eager"):
    relocated_grid = border_relocator.relocated_grid_from(grid=traced_source_grid)
    block(relocated_grid)

print(f"  relocated_grid shape: {relocated_grid.array.shape}")

# For JIT profiling, extract the relocation logic as a raw-array function
relocated_grid_raw = jnp.array(relocated_grid.array)

# ---------------------------------------------------------------------------
# Step 5: Overlay grid (source pixel centres)
# ---------------------------------------------------------------------------

print("\n--- Step 5: Overlay grid (source pixel centres) ---")

# `overlay_grid_from` is the shared lattice-over-extent helper, not a transform:
# RectangularBilinearAdaptDensity subclasses RectangularRTUAdaptDensity and
# inherits it, so it lives in (and is imported from) the RTU module for both.
from autoarray.inversion.mesh.mesh.rectangular_rtu_adapt_density import overlay_grid_from

with timer.section("overlay_grid_eager"):
    mesh_grid = overlay_grid_from(
        shape_native=mesh_shape,
        grid=al.Grid2DIrregular(relocated_grid),
        xp=jnp,
    )
    block(mesh_grid)


def overlay_grid_raw_fn(relocated_grid_raw):
    grid = al.Grid2DIrregular(values=relocated_grid_raw, xp=jnp)
    return overlay_grid_from(shape_native=mesh_shape, grid=grid, xp=jnp)


_, mesh_grid_raw = jit_profile(
    overlay_grid_raw_fn, "overlay_grid_jit", relocated_grid_raw
)
likelihood_steps.append(
    ("Overlay grid (source pixel centres)", timer.records[-1][1] / 10)
)

print(f"  mesh_grid shape: {mesh_grid_raw.shape}")

# ---------------------------------------------------------------------------
# Step 6: Interpolation + Mapper construction
# ---------------------------------------------------------------------------

print("\n--- Step 6: Interpolation + Mapper ---")

pixelization_obj = instance.galaxies.source.pixelization

with timer.section("interpolation_and_mapper"):
    interpolator = pixelization_obj.mesh.interpolator_from(
        source_plane_data_grid=relocated_grid,
        source_plane_mesh_grid=al.Grid2DIrregular(mesh_grid),
    )
    mapper = al.Mapper(interpolator=interpolator, xp=jnp)

print(f"  mapper.pixels (source): {mapper.pixels}")
print(f"  pix_indexes shape: {mapper.pix_indexes_for_sub_slim_index.shape}")

# ---------------------------------------------------------------------------
# Steps 7-13: Extract matrices from FitImaging inversion for consistency
# ---------------------------------------------------------------------------
# The FitImaging pipeline handles edge pixel zeroing, curvature diagonal
# adjustments, and settings that are difficult to replicate manually.
# We extract the correct matrices from fit.inversion so the step-by-step
# matches the reference, then JIT-profile the linear algebra operations.

print("\n--- Extracting inversion matrices from FitImaging ---")

inversion = fit.inversion

with timer.section("extract_inversion_matrices"):
    # The operated_mapping_matrix is the blurred mapping matrix (post-PSF)
    bmm_ref = jnp.array(inversion.operated_mapping_matrix)
    mapping_matrix_ref = jnp.array(inversion.mapping_matrix)

    # Extract mapper from the inversion's linear object list
    inv_mapper = inversion.cls_list_from(cls=al.Mapper)[0]
    neighbors = inv_mapper.neighbors
    neighbors_array = jnp.array(np.asarray(neighbors))
    neighbors_sizes = jnp.array(neighbors.sizes)

    reg_coefficient = pixelization_obj.regularization.coefficient

print(f"  operated_mapping_matrix shape: {bmm_ref.shape}")
print(f"  mapping_matrix shape: {mapping_matrix_ref.shape}")

# ---------------------------------------------------------------------------
# Step 7: Mapping matrix
# ---------------------------------------------------------------------------

print("\n--- Step 7: Mapping matrix ---")

with timer.section("mapping_matrix"):
    mapping_matrix = inv_mapper.mapping_matrix

print(f"  mapping_matrix shape: {mapping_matrix.shape}")

# ---------------------------------------------------------------------------
# Step 8: Blurred mapping matrix (PSF convolution)
# ---------------------------------------------------------------------------

print("\n--- Step 8: Blurred mapping matrix ---")

with timer.section("blurred_mapping_matrix"):
    blurred_mapping_matrix = dataset.psf.convolved_mapping_matrix_from(
        mapping_matrix=mapping_matrix,
        mask=dataset.mask,
        xp=jnp,
    )
    block(blurred_mapping_matrix)

# JIT-profile the full inversion setup pipeline (steps 4-8 combined):
# border relocation → overlay grid → interpolation → mapper → mapping matrix → PSF convolution.
# These steps are tightly sequential; the full pipeline JIT-compiles them all together.


def blurred_mm_from_params(params_tree):
    """Compute blurred mapping matrix via full inversion setup from a pytree ModelInstance."""
    t = al.Tracer(galaxies=list(params_tree.galaxies), fields=[params_tree.fields])
    fit_jax = al.FitImaging(
        dataset=dataset,
        tracer=t,
        settings=al.Settings(use_border_relocator=True),
        xp=jnp,
    )
    return jnp.array(fit_jax.inversion.operated_mapping_matrix)


_, bmm_jit = jit_profile(blurred_mm_from_params, "inversion_setup_jit", params_tree)
likelihood_steps.append(
    ("Inversion setup (steps 4-8 combined)", timer.records[-1][1] / 10)
)

print(f"  blurred_mapping_matrix (JIT) shape: {bmm_jit.shape}")

bmm_jnp = bmm_ref  # Use the reference matrices for linear algebra steps
print(f"  blurred_mapping_matrix shape: {blurred_mapping_matrix.shape}")

# ---------------------------------------------------------------------------
# Step 9: Data vector (D)
# ---------------------------------------------------------------------------

print("\n--- Step 9: Data vector ---")


def compute_data_vector(blurred_mapping_matrix, image, noise_map):
    return al.util.inversion_imaging.data_vector_via_blurred_mapping_matrix_from(
        blurred_mapping_matrix=blurred_mapping_matrix,
        image=image,
        noise_map=noise_map,
    )


profile_sub_jnp = jnp.array(fit.profile_subtracted_image.array)
noise_jnp = jnp.array(dataset.noise_map.array)

with timer.section("data_vector_eager"):
    data_vector = compute_data_vector(bmm_jnp, profile_sub_jnp, noise_jnp)
    block(data_vector)

_, data_vector = jit_profile(
    compute_data_vector, "data_vector_jit", bmm_jnp, profile_sub_jnp, noise_jnp
)
likelihood_steps.append(("Data vector (D)", timer.records[-1][1] / 10))

print(f"  data_vector shape: {data_vector.shape}")

# ---------------------------------------------------------------------------
# Step 10: Curvature matrix (F)
# ---------------------------------------------------------------------------

print("\n--- Step 10: Curvature matrix ---")

# Match the FitImaging inversion: add_to_curvature_diag=True, with settings
no_reg_list = list(inversion.no_regularization_index_list)


def compute_curvature_matrix(blurred_mapping_matrix, noise_map):
    return al.util.inversion.curvature_matrix_via_mapping_matrix_from(
        mapping_matrix=blurred_mapping_matrix,
        noise_map=noise_map,
        settings=fit.settings,
        add_to_curvature_diag=True,
        no_regularization_index_list=no_reg_list,
        xp=jnp,
    )


with timer.section("curvature_matrix_eager"):
    curvature_matrix = compute_curvature_matrix(bmm_jnp, noise_jnp)
    block(curvature_matrix)

_, curvature_matrix = jit_profile(
    compute_curvature_matrix, "curvature_matrix_jit", bmm_jnp, noise_jnp
)
likelihood_steps.append(("Curvature matrix (F)", timer.records[-1][1] / 10))

print(f"  curvature_matrix shape: {curvature_matrix.shape}")

# ---------------------------------------------------------------------------
# Step 11: Regularization matrix (H)
# ---------------------------------------------------------------------------

print("\n--- Step 11: Regularization matrix ---")


def compute_regularization_matrix(neighbors_array, neighbors_sizes):
    return al.util.regularization.constant_regularization_matrix_from(
        coefficient=reg_coefficient,
        neighbors=neighbors_array,
        neighbors_sizes=neighbors_sizes,
        xp=jnp,
    )


with timer.section("regularization_matrix_eager"):
    regularization_matrix = compute_regularization_matrix(
        neighbors_array, neighbors_sizes
    )
    block(regularization_matrix)

_, regularization_matrix = jit_profile(
    compute_regularization_matrix,
    "regularization_matrix_jit",
    neighbors_array,
    neighbors_sizes,
)
likelihood_steps.append(("Regularization matrix (H)", timer.records[-1][1] / 10))

print(f"  regularization_matrix shape: {regularization_matrix.shape}")

# The H built above spans the *mapper* only (1225 source pixels) — that is the
# quantity the timing above measures. The linear system actually solved spans
# every linear object, which at this fiducial is 1225 source pixels + the 60
# linear MGE lens-light Gaussians (1285 columns in `operated_mapping_matrix`).
# Take the assembled H from the inversion for the maths, exactly as the mapping
# and curvature matrices above are taken from it.
regularization_matrix = jnp.array(inversion.regularization_matrix)

# The MGE columns are unregularized, so the full H is singular (60 zero rows)
# and its log-determinant is -inf. `Inversion.log_det_*` therefore evaluates
# both log-det terms on the *reduced* matrices — the mapper block alone. Mirror
# that here, or the evidence is not the quantity `figure_of_merit` reports.
curvature_reg_reduced = jnp.array(inversion.curvature_reg_matrix_reduced)

# log det H is a pseudo-determinant since PyAutoArray#682. Constant
# regularization has an exact constant null mode, held up only by a ~1e-8
# diagonal jitter, so `Inversion.log_det_regularization_matrix_term` "grounds"
# each such block: it deletes one pixel's row and column and adds log(P_b), the
# log of the block size. Taking slogdet of the jittered matrix instead differs
# by 18.42 in log det H, i.e. 9.21 in the evidence, at this fiducial. Mirror
# the grounding with the inversion's own block bookkeeping, so the evidence
# below is the quantity `figure_of_merit` reports.
_intrinsic_blocks = inversion._intrinsic_regularization_blocks
_grounded_indexes = constant_mode.level_indexes_from(
    regularization_matrix=np.asarray(inversion.regularization_matrix_reduced),
    blocks=_intrinsic_blocks,
)
log_det_regularization_offset = float(
    sum(np.log(params) for _, params in _intrinsic_blocks)
)
_regularization_reduced_np = np.asarray(inversion.regularization_matrix_reduced)
_keep = np.setdiff1d(np.arange(_regularization_reduced_np.shape[0]), _grounded_indexes)
regularization_reduced = jnp.array(_regularization_reduced_np[_keep][:, _keep])

print(f"  regularization_matrix shape (inversion): {regularization_matrix.shape}")
print(f"  reduced (log-det) matrix shape:          {curvature_reg_reduced.shape}")

# ---------------------------------------------------------------------------
# Step 12: Regularized reconstruction: s = (F + H)^{-1} D
# ---------------------------------------------------------------------------

print("\n--- Step 12: Regularized reconstruction ---")


def compute_reconstruction(data_vector, curvature_matrix, regularization_matrix):
    curvature_reg_matrix = curvature_matrix + regularization_matrix
    return al.util.inversion.reconstruction_positive_only_from(
        data_vector=data_vector,
        curvature_reg_matrix=curvature_reg_matrix,
        xp=jnp,
    )


with timer.section("reconstruction_eager"):
    reconstruction = compute_reconstruction(
        jnp.array(data_vector),
        jnp.array(curvature_matrix),
        jnp.array(regularization_matrix),
    )
    block(reconstruction)

_, reconstruction = jit_profile(
    compute_reconstruction,
    "reconstruction_jit",
    jnp.array(data_vector),
    jnp.array(curvature_matrix),
    jnp.array(regularization_matrix),
)
likelihood_steps.append(("Regularized reconstruction", timer.records[-1][1] / 10))

print(f"  reconstruction shape: {reconstruction.shape}")

# ---------------------------------------------------------------------------
# Step 13: Map reconstruction to image + log evidence
# ---------------------------------------------------------------------------

print("\n--- Step 13: Mapped reconstruction + log evidence ---")


def compute_log_evidence(
    data,
    noise_map,
    blurred_image,
    blurred_mapping_matrix,
    reconstruction,
    regularization_matrix,
    curvature_reg_matrix_reduced,
    regularization_matrix_reduced,
    log_det_regularization_offset,
):
    """Compute the full log evidence including all five terms:

    -2 ln e = chi^2 + s^T H s + ln[det(F+H)] - ln[det(H)] + noise_norm

    The chi-squared and s^T H s terms span every linear object (source pixels +
    linear MGE lens light); the two log-determinant terms span the reduced
    (mapper-only) block, because unregularized linear objects make the full H
    singular. This is the decomposition `FitDataset.log_evidence` uses.

    `regularization_matrix_reduced` is the grounded matrix and
    `log_det_regularization_offset` the summed log(P_b) of its grounded blocks
    (PyAutoArray#682), so log det H is the pseudo-determinant the library uses.
    """
    # Map reconstruction to image
    mapped_recon = al.util.inversion.mapped_reconstructed_data_via_mapping_matrix_from(
        mapping_matrix=blurred_mapping_matrix,
        reconstruction=reconstruction,
        xp=jnp,
    )

    # model_data = lens light + pixelized source
    model_data = blurred_image + mapped_recon

    # Chi-squared
    residual = data - model_data
    chi_squared = jnp.sum((residual / noise_map) ** 2)

    # Regularization term: s^T H s
    regularization_term = jnp.dot(
        reconstruction, jnp.dot(regularization_matrix, reconstruction)
    )

    # Log determinant terms (reduced block — see docstring)
    sign_cr, log_det_curvature_reg = jnp.linalg.slogdet(curvature_reg_matrix_reduced)
    sign_r, log_det_regularization = jnp.linalg.slogdet(regularization_matrix_reduced)
    log_det_regularization = log_det_regularization + log_det_regularization_offset

    # Noise normalization
    noise_normalization = jnp.sum(jnp.log(2 * jnp.pi * noise_map**2))

    return -0.5 * (
        chi_squared
        + regularization_term
        + log_det_curvature_reg
        - log_det_regularization
        + noise_normalization
    )


# Two log-evidence values are reported below and they measure different things:
#
#   log_evidence (step-by-step) — the value implied by the reconstruction this
#     script solved for itself in Step 12. This is the *timing* path: every
#     matrix it consumes was built and timed step by step above.
#   log_evidence (inv matrices) — the same five-term formula evaluated on the
#     inversion's own reconstruction. This is the *correctness* path, and it is
#     what the assertion below checks against `FitImaging.figure_of_merit`.
#
# They are not guaranteed to agree to round-off. `use_positive_only_solver` is
# True by default, so the fitted reconstruction is a non-negative (fnnls)
# solution whose active set is chosen iteratively; a re-solve that lands on a
# different active set gives a genuinely different s, hence a different chi^2
# and s^T H s. At this fiducial the fitted solution pins 362 of 1285 parameters
# at exactly zero (an unconstrained solve puts 777 of them negative), so the
# boundary is heavily populated and small numerical differences between the
# eager and JIT solves can move which pixels are active.
# That is a real difference in the solution, not floating-point drift in the
# evidence arithmetic, and it is why the assertion uses the inversion's own
# reconstruction rather than the re-solved one.

blurred_img_jnp = jnp.array(blurred_image.array)
recon_jnp = jnp.array(reconstruction)
reg_jnp = jnp.array(regularization_matrix)

with timer.section("log_evidence_eager"):
    log_evidence = compute_log_evidence(
        data_array,
        noise_jnp,
        blurred_img_jnp,
        bmm_jnp,
        recon_jnp,
        reg_jnp,
        curvature_reg_reduced,
        regularization_reduced,
        log_det_regularization_offset,
    )
    block(log_evidence)

_, log_evidence = jit_profile(
    compute_log_evidence,
    "log_evidence_jit",
    data_array,
    noise_jnp,
    blurred_img_jnp,
    bmm_jnp,
    recon_jnp,
    reg_jnp,
    curvature_reg_reduced,
    regularization_reduced,
    log_det_regularization_offset,
)
likelihood_steps.append(("Mapped recon + log evidence", timer.records[-1][1] / 10))

print(f"  log_evidence (step-by-step) = {log_evidence}")

# Correctness check: the same formula on the inversion's own reconstruction.
inv_recon_jnp = jnp.array(inversion.reconstruction)

log_evidence_check = compute_log_evidence(
    data_array,
    noise_jnp,
    blurred_img_jnp,
    bmm_jnp,
    inv_recon_jnp,
    reg_jnp,
    curvature_reg_reduced,
    regularization_reduced,
    log_det_regularization_offset,
)
print(f"  log_evidence (inv matrices) = {log_evidence_check}")
print(f"  log_evidence (reference)    = {log_evidence_ref}")

np.testing.assert_allclose(
    float(log_evidence_check),
    float(log_evidence_ref),
    rtol=1e-4,
    err_msg="Log_evidence from inversion matrices does not match FitImaging.log_evidence",
)
print(
    "  Assertion PASSED: inversion-matrix log_evidence matches FitImaging.log_evidence"
)

# ===================================================================
# PART C — Full-pipeline JIT for comparison
# ===================================================================

print("\n" + "=" * 70)
print("FULL-PIPELINE JIT (for comparison)")
print("=" * 70)

analysis = al.AnalysisImaging(dataset=dataset, use_jax=True)


def full_pipeline_from_params(params_tree):
    return analysis.log_likelihood_function(instance=params_tree)


_, full_result = jit_profile(full_pipeline_from_params, "full_pipeline", params_tree)
full_pipeline_per_call = timer.records[-1][1] / 10

print(f"  full log_likelihood = {full_result}")

# ===================================================================
# PART D — vmap + correctness
# ===================================================================
#
# NOTE: vmap requires at least one JAX array leaf in the params_tree.
# When model.total_free_parameters == 0 (all params fixed to truth), the
# pytree has no array leaves and vmap cannot batch over it. Skip in that case.

print("\n--- vmap batched evaluation ---")

batch_size = 3
vmap_batch_time = None
vmap_per_call = None
vmap_speedup = None
result_vmap = None

_n_leaves = len(jax.tree_util.tree_leaves(params_tree))
if _n_leaves == 0:
    print(
        f"  SKIPPED: model has 0 free parameters (all fixed to truth); "
        f"vmap requires at least one array leaf."
    )
else:
    parameters = jax.tree_util.tree_map(
        lambda leaf: jnp.broadcast_to(leaf, (batch_size, *leaf.shape)),
        params_tree,
    )

    vmapped_full = jax.jit(jax.vmap(full_pipeline_from_params))

    with timer.section("vmap_first_call"):
        result_vmap = vmapped_full(parameters)
        block(result_vmap)

    n_vmap_repeats = 10
    with timer.section(f"vmap_steady_x{n_vmap_repeats}"):
        for _ in range(n_vmap_repeats):
            result_vmap = vmapped_full(parameters)
            block(result_vmap)

    vmap_batch_time = timer.records[-1][1] / n_vmap_repeats
    vmap_per_call = vmap_batch_time / batch_size
    vmap_speedup = full_pipeline_per_call / vmap_per_call

    print(f"  batch results = {result_vmap}")
    print(f"  vmap batch of {batch_size}:   {vmap_batch_time:.6f} s")
    print(f"  vmap per call:         {vmap_per_call:.6f} s")
    print(f"  single JIT per call:   {full_pipeline_per_call:.6f} s")
    print(f"  vmap speedup:          {vmap_speedup:.1f}x faster per likelihood")

    np.testing.assert_allclose(
        np.array(result_vmap),
        float(full_result),
        rtol=1e-4,
        err_msg="pixelization: JAX vmap likelihood mismatch",
    )
    print("  Correctness check PASSED")

# ===================================================================
# PART E — Static memory analysis
# ===================================================================

print("\n--- Static memory analysis ---")

if _n_leaves == 0:
    print("  SKIPPED: no array leaves in params_tree (all params fixed to truth).")
    memory_analysis = None
else:
    lowered_batched = vmapped_full.lower(parameters)
    compiled_batched = lowered_batched.compile()

    memory_analysis = compiled_batched.memory_analysis()
    print(f"  Output size:  {memory_analysis.output_size_in_bytes / 1024**2:.3f} MB")
    print(f"  Temp size:    {memory_analysis.temp_size_in_bytes / 1024**2:.3f} MB")
    print(
        f"  Total:        "
        f"{(memory_analysis.output_size_in_bytes + memory_analysis.temp_size_in_bytes) / 1024**2:.3f} MB"
    )


# ===================================================================
# JAX Likelihood Function Summary
# ===================================================================

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

al_version = al.__version__

print("\n" + "=" * 70)
print(f"JAX LIKELIHOOD FUNCTION SUMMARY — {instrument.upper()} — v{al_version}")
print("=" * 70)
print(f"  Instrument:            {instrument}")
print(f"  Pixel scale:           {pixel_scale} arcsec/pixel")
print(f"  Mask radius:           {mask_radius} arcsec")
print(f"  Image pixels (masked): {n_image_pixels}")
print(f"  Over-sampled pixels:   {n_over_sampled_pixels}")
print(f"  Mesh shape:            {mesh_shape}")
print(f"  Source pixels:         {n_source_pixels}")
print("-" * 70)

max_label = max(len(label) for label, _ in likelihood_steps)
step_total = 0.0
for i, (label, per_call) in enumerate(likelihood_steps, 1):
    print(f"  {i:>2}. {label:<{max_label}}  {per_call:>12.6f} s")
    step_total += per_call

print("-" * 70)
print(f"      {'TOTAL (step-by-step)':<{max_label}}  {step_total:>12.6f} s")
print(
    f"      {'Full pipeline (single JIT)':<{max_label}}  {full_pipeline_per_call:>12.6f} s"
)
if vmap_per_call is not None:
    print(
        f"      {f'vmap batch={batch_size} (per call)':<{max_label}}  {vmap_per_call:>12.6f} s"
    )
    print(f"      {f'vmap speedup vs single JIT':<{max_label}}  {vmap_speedup:>11.1f}x")
else:
    print(f"      {'vmap':<{max_label}}  {'SKIPPED (0 free params)':>12}")
print("=" * 70)

# --- Save results dictionary ---

likelihood_summary = {
    "autolens_version": al_version,
    "instrument": instrument,
    "configuration": {
        "pixel_scale_arcsec": pixel_scale,
        "mask_radius_arcsec": mask_radius,
        "image_pixels_masked": int(n_image_pixels),
        "over_sampled_pixels": int(n_over_sampled_pixels),
        "mesh_shape": list(mesh_shape),
        "source_pixels": int(n_source_pixels),
    },
    "steps": {label: per_call for label, per_call in likelihood_steps},
    "total_step_by_step": step_total,
    "full_pipeline_single_jit": full_pipeline_per_call,
    "vmap": (
        "SKIPPED — model has 0 free parameters (all fixed to truth)"
        if vmap_per_call is None
        else {
            "batch_size": batch_size,
            "batch_time": vmap_batch_time,
            "per_call": vmap_per_call,
            "speedup_vs_single_jit": round(vmap_speedup, 1),
        }
    ),
}

results_dir = _workspace_root / "jax_profiling" / "results" / "jit" / "imaging"
results_dir.mkdir(parents=True, exist_ok=True)

dict_path = (
    results_dir / f"pixelization_likelihood_summary_{instrument}_v{al_version}.json"
)
dict_path.write_text(json.dumps(likelihood_summary, indent=2))
print(f"\n  Results dict saved to: {dict_path}")

# --- Save bar chart ---

labels = [label for label, _ in likelihood_steps]
times = [per_call for _, per_call in likelihood_steps]

fig, ax = plt.subplots(figsize=(10, 6))
y_pos = range(len(labels))
bars = ax.barh(y_pos, times, color="#4C72B0", edgecolor="white", height=0.6)

for bar, t in zip(bars, times):
    ax.text(
        bar.get_width() + max(times) * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{t:.6f} s",
        va="center",
        fontsize=9,
    )

ax.axvline(
    full_pipeline_per_call,
    color="#C44E52",
    linestyle="--",
    linewidth=1.5,
    label=f"Full pipeline (single JIT): {full_pipeline_per_call:.6f} s",
)
if vmap_per_call is not None:
    ax.axvline(
        vmap_per_call,
        color="#55A868",
        linestyle="--",
        linewidth=1.5,
        label=f"vmap batch={batch_size} per call: {vmap_per_call:.6f} s ({vmap_speedup:.1f}x faster)",
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Time per call (s)", fontsize=11)
fig.suptitle(
    f"Pixelization Imaging Likelihood — {instrument.upper()}",
    fontsize=12,
    fontweight="bold",
)
ax.set_title(
    f'AutoLens v{al_version}  |  {pixel_scale}"/px  |  {n_image_pixels} pixels  |  '
    f"{n_over_sampled_pixels} over-sampled  |  {mesh_shape[0]}x{mesh_shape[1]} mesh  |  "
    f"total: {step_total:.6f} s",
    fontsize=9,
)
ax.legend(loc="lower right", fontsize=9)
ax.margins(x=0.15)
fig.tight_layout()

chart_path = (
    results_dir / f"pixelization_likelihood_summary_{instrument}_v{al_version}.png"
)
fig.savefig(chart_path, dpi=150)
plt.close(fig)
print(f"  Bar chart saved to:    {chart_path}")


# ===================================================================
# Regression assertion — realistic-scale deterministic log-evidence
# ===================================================================
#
# RectangularBilinearAdaptDensity at prior medians is deterministic across the
# eager / full-JIT / vmap paths to within rtol=1e-4 — the constant below
# is the value those three paths agree on.
#
# This constant held BIT-FOR-BIT from its 2026-05-11 pinning until 2026-08-26,
# when a library bug fix moved it. Its history:
#
#   2026-05-11  pinned here, when `RectangularAdaptDensity` meant the empirical
#               rank-CDF transform                             -> 24746.105672366088
#   2026-07-23  PyAutoArray 22b28463 (#402) consolidated the meshes and gave
#               that same class name the kernel-CDF transform. The value the
#               script computed silently changed             -> 25004.71903495436
#   2026-08-21  PyAutoArray f9aceea3 (#461) split the family: Bilinear restores
#               the rank-CDF transform, RTU is the kernel-CDF one under a new
#               name. Naming this script's fiducial explicitly restored the
#               2026-05-11 value BIT-FOR-BIT.
#   2026-08-26  PyAutoArray 72fb01d1 (#490) fixed the adaptive rectangular
#               mapper every one of those meshes shares: its bilinear ROW
#               weights were mirrored (the `up` node carried `1 - t_row`) and
#               the bracketing cell collapsed wherever the index coordinate was
#               exactly integral. A real behaviour change — the reconstruction
#               moves, to a better fit                        -> 26927.750842071207
#   2026-11-09  PyAutoArray a589c35b (#682) made log det H a pseudo-determinant
#               (each block with a constant null mode is grounded, so the log
#               of its ~1e-8 diagonal jitter drops out)       -> +9.21
#   2026-12-21  PyAutoArray e59eac6d (#756) zeroes the adaptive meshes' true
#               guard ring (rows 0-1, columns 0 and n-1) instead of the
#               symmetric edge ring, so the live bottom row is fitted
#                                                             -> 26975.001466643356
#
# Measured on one host and one library set on 2026-12-21: main with #682
# reverted in-process gives 26965.791113527335, and PyAutoArray at #756's
# parent gives 26936.94921094137 (26927.738857817352 with #682 reverted too, the
# 2026-08-26 pin to 4e-7 relative). So the move since 2026-08-26 is #682
# (+9.21) and #756 (+38.05), and nothing else. The lp bins change of
# 2026-09-08 (autolens_profiling#235) left this fiducial within rtol.
#
# So the 1.0e-2 gap between the first two numbers is one identifiable transform
# swap under an unchanged class name, and the 8.8e-2 jump to the last is one
# identifiable mapper fix — neither is accumulated drift. Verified by
# measurement, not inference: at this fiducial PyAutoArray at f9aceea3^ with the
# old `RectangularAdaptDensity` and PyAutoArray at f9aceea3 with
# `RectangularRTUAdaptDensity` both give 25004.71903495436 exactly (RTU really is
# a pure rename), while `RectangularBilinearAdaptDensity` reproduces
# 24746.105672366088 exactly. Re-measured against 72fb01d1^ on 2026-08-26 — this
# fiducial still gives 24746.10567236643 and the step-by-step path
# 24783.19775195944, i.e. the pre-#490 pins to fp64 noise — so the whole
# 2026-05-11 -> 2026-08-26 move is #490 and nothing else.
#
# The value is also cross-checked across two independent implementations of the
# likelihood, so it does not rest on a single code path: the numpy/numba eager
# path (`xp=np`) and the JAX full pipeline (`use_jax=True`) agree to ~1e-7
# relative, with vmap reproducing the JAX value.
#
# And the 2026-05-11 value is corroborated by this script's own committed
# profiling artifacts from the rank-CDF era, which are independent of the pin —
# every fp64 run recorded `eager_log_evidence` bit-identical to it, across two
# GPUs, CPU and two library versions (they predate #490, so they attest to the
# old value, not the current one):
#
#   results/jit/imaging/pixelization/hpc_a100_fp64.json   A100 80GB, v2026.5.1.4
#   results/jit/imaging/pixelization/local_gpu_fp64.json  RTX 2060,  v2026.5.8.2
#   results/jit/imaging/pixelization/local_cpu_fp64.json  CPU,       v2026.5.8.2
#
# (the `_mp.json` siblings record 24746.105678802393 — the same run in mixed
# precision, differing only in the 7th decimal, as expected.)
#
# If you switch the mesh above to RectangularRTUAdaptDensity, the expected value
# becomes 26903.317185248623 (kernel-CDF, measured 2026-08-26 with #490; it was
# 25004.71903495436 before that fix).
EXPECTED_LOG_EVIDENCE_HST = (
    26975.001466643356  # 35x35 = 1225 source pixels, MGE-60 lens light
)

# The step-by-step path re-solves the reconstruction itself and is asserted
# separately — see the note above `compute_log_evidence`. The fnnls active set it
# lands on differs slightly from the fitted one, which moves the evidence by
# ~1.5e-3 relative. That is a property of the non-negative solve, not a bug, so
# it gets its own (looser) pin rather than being silently printed. The re-solve
# does not drop the mesh's zeroed pixels, so #756 leaves it where it was; #682's
# pseudo-determinant moved it by +9.21 (from 26965.853074123428), re-pinned
# 2026-12-21.
EXPECTED_LOG_EVIDENCE_HST_STEP_BY_STEP = 26975.06342724745

np.testing.assert_allclose(
    log_evidence_ref,
    EXPECTED_LOG_EVIDENCE_HST,
    rtol=1e-4,
    err_msg=(
        f"imaging/pixelization[{instrument}]: regression — eager log_evidence drifted "
        f"(got {log_evidence_ref}, expected {EXPECTED_LOG_EVIDENCE_HST})"
    ),
)
print(
    f"  Eager regression assertion PASSED: log_evidence matches "
    f"{EXPECTED_LOG_EVIDENCE_HST:.6f}"
)
np.testing.assert_allclose(
    float(full_result),
    EXPECTED_LOG_EVIDENCE_HST,
    rtol=1e-4,
    err_msg=f"imaging/pixelization[{instrument}]: regression — full log_evidence drifted",
)
np.testing.assert_allclose(
    np.array(result_vmap),
    EXPECTED_LOG_EVIDENCE_HST,
    rtol=1e-4,
    err_msg=f"imaging/pixelization[{instrument}]: regression — vmap log_evidence drifted",
)
print(
    f"  Regression assertion PASSED: log_evidence matches {EXPECTED_LOG_EVIDENCE_HST:.6f}"
)
np.testing.assert_allclose(
    float(log_evidence),
    EXPECTED_LOG_EVIDENCE_HST_STEP_BY_STEP,
    rtol=1e-3,
    err_msg=(
        f"imaging/pixelization[{instrument}]: regression — step-by-step log_evidence "
        f"drifted (got {float(log_evidence)}, expected "
        f"{EXPECTED_LOG_EVIDENCE_HST_STEP_BY_STEP})"
    ),
)
print(
    f"  Step-by-step regression assertion PASSED: log_evidence matches "
    f"{EXPECTED_LOG_EVIDENCE_HST_STEP_BY_STEP:.6f}"
)
