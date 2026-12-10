# Cluster tutorial timing

This folder times the two cluster scripts in `autolens_workspace`, stage by stage, and names the slowest
stage in each:

- `scripts/cluster/start_here.py`, the Pandora (Abell 2744) tutorial: download, loading, figures and the
  Nautilus fit.
- `scripts/cluster/simulator.py`, which simulates the Simple cluster: setup, the first JAX compilation of the
  point solver, warm solves, file output and figures.

It only measures. The fixes are phase 4b of the cluster-usability epic, and the human chooses which one to
make. Once the scripts are fast, their run times move to `autolens_profiling` and Pulse.

**In short:** both scripts spend most of their time drawing critical curves on figures, not modelling. The
curve code computes the same finite-difference Hessian up to eleven times per figure, each time on a
1000 x 1000 grid. In the simulator that is about 80% of the run. In the tutorial it is the largest part of
the fit, and the tutorial's closing figures would take hours.

## Rerun it

Source the environment first:

```bash
source ~/venv/PyAuto313/bin/activate
source <task worktree>/activate.sh   # or set PYTHONPATH to the library checkouts
export MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
cd autolens_workspace_developer/cluster_tutorial_timing
```

Then run each script once per row below. Each run copies the workspace to a new temporary folder, so the real
checkout is never touched.

```bash
# Simulator: cold (empty JAX compilation cache), then cached
JAX_COMPILATION_CACHE_DIR=$(mktemp -d) python time_cluster_scripts.py --script simulator --run jax_cache_empty
python time_cluster_scripts.py --script simulator --run cached

# Tutorial: cold (cutout removed, so it is downloaded), then cached (cutout present; stops when the fit starts)
python time_cluster_scripts.py --script start_here --run cold --remove-cutout --copy-dir /tmp/sh_cold
python time_cluster_scripts.py --script start_here --run cached --skip-fit

# Tutorial: resume the cold run's converged fit in the same copy, to time everything after sampling
python time_cluster_scripts.py --script start_here --run resume --reuse-copy --copy-dir /tmp/sh_cold

# Print the tables below
python summarise.py

# The profiles of the largest stages
python time_cluster_scripts.py --script simulator --run profile --profile-stage figures --profile-callers hessian_from
python time_cluster_scripts.py --script start_here --run profile --reuse-copy --copy-dir /tmp/sh_cold \
    --profile-stage result_figures --profile-cap-s 420 --profile-callers hessian_from
python time_cluster_scripts.py --script start_here --run profile --profile-stage fit --profile-cap-s 600
```

`--profile-stage <stage>` runs cProfile over one stage instead, and writes the top entries to
`results/<script>_profile_<stage>.txt`. Every run stops 30 minutes after the fit starts (`--fit-cap-s`), so
nothing runs for hours on a laptop.

## How it times the scripts

The scripts run unmodified, through `runpy.run_path`, with the workspace copy as the working directory. Two
kinds of timer are installed from outside:

- **Stages.** A `sys.monitoring` line monitor watches only the script's top-level code. Each stage is a range
  of top-level lines, found by an anchor string in the script, and starts the first time one of its lines
  runs. The stages therefore add up to the script's wall clock, and the "untimed gap" row checks this.
- **Library calls.** Wrappers time the library functions the scripts call, such as the download,
  `plot_image_with_points`, `solve_with_flag`, `Nautilus.fit` and its phases, and `LensCalc.hessian_from`.
  Inside the fit, every Nautilus likelihood batch and bound is logged. These numbers are in
  `results/*.json` under `entry_points` and `fit.nautilus_log`.

Warm solves are timed after the simulator finishes. The harness re-solves each source 7 times with the
script's own solver and tracer, each call synchronised with `jax.block_until_ready`.

## Results

Times are in seconds, on the machine in the environment record below.

### start_here.py (Pandora)

| Stage | Cold | Cached | Resumed fit |
|---|---:|---:|---:|
| colab_setup (imports `autolens`) | 2.12 | 2.34 | 2.08 |
| imports | 0.25 | 0.19 | 0.24 |
| **download** (1.44 MB HST cutout) | **0.42** | **0.00** | 0.00 |
| image_load (FITS to array) | 0.72 | 0.60 | 0.64 |
| point_dataset_load (`al.list_from_csv`) | 0.00 | 0.00 | 0.00 |
| **first_data_figure** (`plot_image_with_points`) | **0.26** | **0.30** | 0.24 |
| dataset_info_and_grid_figures | 0.10 | 0.10 | 0.09 |
| model_csv_and_galaxy_table_load | 0.00 | 0.00 | 0.00 |
| solver_setup | 0.00 | 0.00 | 0.00 |
| model_composition | 1.64 | 1.48 | 1.34 |
| model_figure (`af.ModelPlotter`) | 47.8 | 39.7 | 38.5 |
| analysis_and_factor_graph | 0.18 | 0.18 | 0.17 |
| search_setup | 0.00 | 0.00 | 0.00 |
| **fit** (`search.fit`) | **> 1800 (stopped at cap)** | not run | **1089.1** |
| result_figures | not reached | not run | > 714.8 (stopped at cap) |
| **Script wall clock** | 1855.2 | 46.0 | 1848.1 |
| Untimed gap | 0.00 | 0.01 | 0.00 |

The three runs:

- **Cold**: a fresh copy with `data.fits` removed, so the cutout was downloaded. The fit was stopped by the
  30-minute cap while `search.fit` was still writing its results.
- **Cached**: a fresh copy with `data.fits` present. It stopped when the fit started, since every earlier
  stage had been timed.
- **Resumed fit**: the cold run's copy, run again. Nautilus resumed from its converged checkpoint and made no
  new likelihood calls, so this run times everything `search.fit` does after sampling. It completed. The cap
  then stopped the script 715 s into its result figures.

Inside the fit, timed from the Nautilus log and the wrappers:

| Part of `search.fit` | Cold run | Resumed run |
|---|---:|---:|
| Before the first likelihood call: pre-fit output and visualization (in the resumed run, 7 Hessians, 84 s) | 123 | 122 |
| JAX traces and compiles the factor-graph likelihood (first batch). In the resumed run 7 more Hessians, 88 s, ran during it | 324 | 296 |
| Likelihood evaluations (7,600 after the first batch, about 4,000 per second) | 1.9 | 0 |
| Three quick updates (at 2,500, 5,000 and 7,500 calls) | 277 | 0 |
| Building Nautilus bounds | 68 | 0 |
| Other sampler and search overhead, not separated | 35 | 6 |
| Sampler converged (n_like = 7,800, n_eff = 1,648) | at 829 | already converged |
| Final update: `visualize` 457, `visualize_combined` 170, corner plots 10, latents and output 16 | not finished | 653 |
| Finalize and write results | not finished | 12 |
| **Total** | **> 1800** | **1089** |
| Hessian calls inside the fit (`LensCalc.hessian_from`) | not recorded | 42 calls, 457 s |

### simulator.py (Simple)

| Stage | Cold | Cached | First run |
|---|---:|---:|---:|
| imports | 1.80 | 1.84 | 1.98 |
| constants | 0.00 | 0.00 | 0.00 |
| grids_and_over_sampling | 1.14 | 1.29 | 1.15 |
| galaxies_and_tracer | 0.02 | 0.04 | 0.02 |
| solver_setup (`CertifiedPointSolver.for_grid`) | 0.05 | 0.07 | 0.06 |
| **point_solves**: first `solve_with_flag` (JAX compile) | **17.05** | **9.40** | 9.55 |
| point_solves: second source | 0.02 | 0.02 | 0.02 |
| point_dataset_build | 0.00 | 0.00 | 0.00 |
| **file_output_csv_json** | **0.02** | **0.02** | 0.02 |
| imaging_simulation (`SimulatorImaging.via_tracer_from`) | 17.9 | 16.5 | 16.4 |
| fits_output | 0.08 | 0.07 | 0.07 |
| **figures** | **172.0** | **150.4** | 160.8 |
| of which `aplt.subplot_tracer` | 167.0 | 146.4 | 156.5 |
| **Script wall clock** | 210.1 | 179.7 | 190.0 |
| Untimed gap | 0.01 | 0.01 | 0.01 |

The three runs:

- **Cold**: a fresh copy and an empty JAX compilation cache (`JAX_COMPILATION_CACHE_DIR` set to a new
  folder).
- **Cached**: a fresh copy and the default persistent cache (`~/.cache/pyauto_jax`), which earlier runs had
  filled.
- **First run**: the first run of this session, also with the default cache. It shows how much the cached
  numbers vary from run to run.

Warm solves, repeated 7 times after the run, each synchronised:

| Source | Median (ms) | p10 (ms) | p90 (ms) |
|---|---:|---:|---:|
| 0 (z = 1.0, 5 images) | 18.2 to 20.7 | 17.3 to 19.2 | 20.0 to 22.9 |
| 1 (z = 2.0, 2 images) | 17.6 to 18.6 | 16.9 to 18.3 | 18.2 to 20.2 |

The ranges span the three runs. A solve takes about 20 ms once compiled, so the first solve is almost all
compilation: about 17 s with an empty cache and about 9.5 s with a full one. The second source's first
solve takes 0.02 s, which shows it reuses the first compilation.

### Simulator outputs

The files written by the simulator's runs were compared, each run in its own copy:

- **Byte-identical:** `point_datasets.csv`, `scaling_galaxies.csv`, `mass.csv`, `light.csv`, `point.csv`,
  `psf.fits` and the PNG figures.
- **Same content, different bytes:** `point_dataset_0.json`, `point_dataset_1.json` and `tracer.json`. Their
  keys come out in a different order in each process, and the parsed contents are equal.
- **Different:** `data.fits` and `noise_map.fits`. The simulator draws Poisson noise with
  `noise_seed=-1`, a random seed, so the noise differs on every run. The means agree to 1 part in 10^4.

## The slowest stage in each script

### simulator.py: figures, from critical curves

`figures` takes 150 to 172 s, 80% of the run. Almost all of it is one call, `aplt.subplot_tracer`, and
almost all of that call is the critical-curve and caustic overlay. The cProfile of the stage
(`results/simulator_profile_figures.txt`) shows:

- `_compute_critical_curve_lines` takes 151 s of the 174 s profiled.
- It calls `LensCalc.hessian_from` 11 times. Ten of those calls come from
  `tangential_eigen_value_from` (2 calls) and `radial_eigen_value_from` (3 calls). Each of these computes
  `convergence_2d_via_hessian_from` and `shear_yx_2d_via_hessian_from` separately, and each of those
  recomputes the full Hessian. The tangential and radial curves, the radial-curve area check and the two
  caustics each start again from scratch, all on the same grid.
- Each Hessian is computed on the NumPy path, by adaptive Richardson-extrapolated finite differences
  (`_hessian_via_richardson`, 142 s). The 11 Hessians need 63 finite-difference passes, about six each,
  and 266 multi-plane traces through every mass profile (`traced_grid_2d_list_from`, 146 s).
- The grid is large. The `evaluation_grid` decorator resamples the 200 x 200 plotting grid at 0.05" per
  pixel, capped at `max_evaluation_grid_size` = 1000, so every Hessian is computed on 1000 x 1000 = 10^6
  points.

The second-largest stage is `imaging_simulation` (16 to 18 s, a 1000 x 1000 image with up to 32 x 32
oversampling near each galaxy), followed by the first JAX compilation of the solver (9.4 to 17 s).

### start_here.py: the fit, and the result figures after it

The fit is the largest stage that finished: 1089 s when resumed, and more than 30 minutes cold. Fitting
itself is cheap. Nautilus needs 7,800 likelihood calls, and once compiled they take about 2 s in total. The
time goes elsewhere:

1. **Visualization**, mostly critical curves. In the resumed run, 42 Hessian calls inside the fit take 457
   s, 42% of it. The quick updates take 82 to 101 s each, the final `visualize` 457 s and
   `visualize_combined` 170 s. The code path is the same as the simulator's: finite-difference Hessians on a
   1000 x 1000 evaluation grid, here through 191 mass profiles and six source planes (seven sources, two at z = 5.662).
2. **JAX compilation** of the factor-graph likelihood: 324 s cold and 296 s resumed. The persistent
   compilation cache did not shorten the second compile. JAX's log reports "traced, lowered and compiled in
   296.1 seconds". The profile of the first 600 s of a cold fit (`results/start_here_profile_fit.txt`)
   shows that the cost is Python-side tracing, which a compile cache cannot skip. `vmap` tracing of the
   likelihood takes 472 s cumulative under the profiler. Tracing the multi-plane deflections of the 191
   profiles calls `pjit._infer_params` 639,593 times, with 456 s in `pjit` cache misses: many small jitted
   functions, re-traced inside the outer trace.

The result figures at the end of the script are slower still. They draw `aplt.subplot_tracer` for each of
the 7 results. On Pandora's 120 x 120 grid each Hessian took 133 to 180 s: the same 10^6-point evaluation
grid, but through 191 mass profiles. In 715 s the first figure got through 4 Hessians, and none of the 7 figures
finished. **Extrapolation, not a measurement:** if each figure makes 11 Hessian calls, as the simulator's
profiled `subplot_tracer` does, one figure takes about 11 x 160 s, roughly 30 minutes, and all seven take
roughly 3.5 hours.

The profile of this stage (`results/start_here_profile_result_figures.txt`, 420 s) shows the same chain as the
simulator's. `_compute_critical_curve_lines` takes 417 of the 421 s. The tangential eigenvalue map alone
takes 389 s, because it computes the Hessian twice. The 3 Hessians finished in that time needed 21
finite-difference passes, 83 multi-plane traces of about 5 s each. Evaluating dPIE deflections for the 188
members is the largest single cost, 144 s of own time.

Outside the fit, the largest stage is `model_figure`: `af.ModelPlotter(model).figure()` takes 38 to 48 s to
draw the model of 198 galaxies. Downloading the cutout takes 0.42 s, cached loading takes no measurable time,
and the first figure with data is drawn 4.4 s into the script.

## Environment

| Item | Value |
|---|---|
| Datasets | Pandora: `dataset/cluster/a2744` (7 sources, 24 images, 2 BCGs, 188 scaling members, NFW host). Simple: `dataset/cluster/simple`, generated by the simulator (2 sources, 2 main lenses, 10 scaling members, NFW host) |
| Backend | JAX on CPU (`jax.default_backend() == "cpu"`, device `cpu:0`). The laptop has a GPU, but the `PyAuto313` venv sets `JAX_PLATFORMS=cpu` |
| Precision | float64 (`JAX_ENABLE_X64=True`) |
| Threads | `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, set by the venv's `activate` |
| JAX compilation cache | `~/.cache/pyauto_jax` (set by `autolens.jax_wrapper`); an empty folder for the cold simulator run |
| CPU | Intel Core i9-10885H @ 2.40 GHz, 12 logical CPUs, WSL2 (Linux 6.18) |
| Python | 3.13.13 |
| JAX / jaxlib | 0.12.0.1 / 0.12.0.1 |
| NumPy | 2.5.4 |
| Nautilus | 1.0.5 |
| PyAutoFit | `0c52ec052` (main) |
| PyAutoArray | `8d0e5bf1` (main) |
| PyAutoGalaxy | `51a700fd` (main) |
| PyAutoLens | `2265c25c5` (main) |
| PyAutoNerves | `3af6de8` (main) |
| autolens_workspace | `034728ff` (main) |
| Test mode | off: `PYAUTO_TEST_MODE`, `PYAUTO_SMALL_DATASETS` and the skip flags unset (the harness refuses to run otherwise) |

Every result JSON repeats this record under `environment`, with each library's import path.

## Limits

- **The cold fit did not finish.** It was stopped at 30 minutes, after the sampler had converged
  (829 s into the fit) and while `search.fit` was still producing its final output. The resumed run timed
  that output at 665 s. Added to the 829 s, that would give a fit of about 1,500 s, but the cold run was
  still inside `search.fit` 972 s after convergence. Its final update was therefore slower than the resumed
  run's, and these runs do not show why. The cold fit takes more than 30 minutes on this laptop; how much
  more was not measured.
- **The result figures are extrapolated.** No run reached the end of `start_here.py`. The 3.5-hour figure
  above assumes 11 Hessian calls per `subplot_tracer` on Pandora, measured on the simulator. It was not
  observed on Pandora.
- **The tutorial's "cached" column stops at the fit.** The cached run only re-timed the stages before
  `search.fit`. The resumed run is the second measurement of the fit.
- **Hessian calls in the cold fit were not recorded.** The `hessian_from` wrapper was added after the cold
  run. The quick-update times are from the Nautilus log, and the Hessian breakdown is from the resumed run.
- **Fewer profiled entry points than wrapped ones.** `_compute_critical_curve_lines` is imported by name
  into some plotting modules when they load, so the wrapper only sees the calls from `tracer_plots`.
  `LensCalc.hessian_from` is wrapped on the class and sees every call.
- **CPU only, one thread for BLAS.** A GPU, or a fresh `pip install` without the venv's thread settings,
  would give different numbers. The Hessians run on the NumPy path, so a GPU would not speed them up.
- **cProfile adds overhead, and sees only the main thread.** The profiles explain where time goes; the
  tables come from runs without the profiler. The fit profile stops at 600 s, so it covers the pre-fit
  output and the compile but not the final visualization. Its paths read
  `PyAutoLabs-wt/cluster-tutorial-timing/<Library>`: those are symlinks to the canonical library checkouts
  listed below.

## Files

- `time_cluster_scripts.py`: runs one script once and writes `results/<script>_<run>.json`.
- `summarise.py`: prints the stage tables from `results/`, and with `--plot` draws them.
- `results/*.json`: raw stage times, library-call times, the Nautilus log, warm solves, output hashes and the
  environment record.
- `results/*_profile_*.txt`: the cProfile top entries for the largest stages.

<details>
<summary>Notes for agents</summary>

Stage boundaries are anchor strings in `STAGES` in `time_cluster_scripts.py`. If the workspace scripts change,
check the anchors still match: the harness raises if an anchor is missing or out of order. Keep raw `.prof`
dumps and plots out of the repo (Science/scratch/cluster_usability_timing/).

</details>
