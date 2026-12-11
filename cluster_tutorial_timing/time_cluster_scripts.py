"""
Time ``scripts/cluster/start_here.py`` and ``scripts/cluster/simulator.py`` stage by stage.

Each invocation does one run of one script in a fresh process:

1. Copy the autolens_workspace root to a fresh temporary directory (skipping
   ``output/``, ``.git`` and ``notebooks/``), so the run cannot touch the real
   checkout and a cold run can start without the cached ``data.fits``.
2. Install timers from outside the script, then run it unmodified with
   ``runpy.run_path`` and the copy as the working directory.
3. Write the stage timings and an environment record to
   ``results/<script>_<run>.json``.

Two kinds of timer are installed, and neither edits the script:

- A ``sys.monitoring`` LINE monitor on the script's top-level code only. It
  timestamps the first time each top-level line runs. Stages are contiguous
  line ranges, found by anchor strings in the script source, so the stages
  partition the script's wall clock with no gap.
- Wrappers around the library entry points the script calls (download,
  CSV loaders, the first data figure, ``CertifiedPointSolver.solve_with_flag``,
  the ``output_to_*`` writers, ``af.Nautilus.fit``). They give each call's own
  time and act as a cross-check on the line-range stages.

For the Nautilus fit, every likelihood batch and every new bound is logged
(time, likelihood calls, effective sample size, live-set fraction). A watchdog
stops the fit at ``--fit-cap-s`` seconds, writes the partial record and exits,
so the fit time can be extrapolated from the log instead of run in full.

Usage (from this folder, after sourcing the venv and activate.sh)::

    python time_cluster_scripts.py --script simulator --run cold
    python time_cluster_scripts.py --script simulator --run cached
    python time_cluster_scripts.py --script start_here --run cold
    python time_cluster_scripts.py --script start_here --run cached --skip-fit

``--profile-stage NAME`` runs cProfile over one stage instead and writes the
top cumulative entries to ``results/<script>_profile_<stage>.txt``.
"""

import argparse
import cProfile
import functools
import io
import json
import os
import platform
import pstats
import runpy
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_WORKSPACE = Path("/home/jammy/Code/PyAutoLabs/lens/autolens_workspace")

# Stage anchors: (stage name, a string that starts the stage's first line).
# The first stage starts at the top of the script; each later stage starts at the
# first top-level line whose text contains its anchor.
STAGES = {
    "start_here": [
        ("colab_setup", "from autolens import setup_colab"),
        ("imports", "from autolens import jax_wrapper"),
        ("download", "if not small_datasets and not data_fits_path.exists():"),
        ("image_load", "data = None"),
        ("point_dataset_load", "dataset_list = al.list_from_csv("),
        ("first_data_figure", "if data is not None:"),
        ("dataset_info_and_grid_figures", "for dataset in dataset_list:"),
        ("model_csv_and_galaxy_table_load", "mass_table = al.galaxy_models_from_csv("),
        ("solver_setup", "grid = al.Grid2D.uniform("),
        ("model_composition", "redshift_lens = 0.308"),
        ("model_figure", "af.ModelPlotter(model).figure()"),
        ("analysis_and_factor_graph", "analysis_list = ["),
        ("search_setup", "search = af.Nautilus("),
        ("fit", "result_list = search.fit("),
        ("result_figures", 'print("The search has finished'),
    ],
    "simulator": [
        ("imports", "from autolens import jax_wrapper"),
        ("constants", 'dataset_type = "cluster"'),
        ("grids_and_over_sampling", "imaging_grid = al.Grid2D.uniform("),
        ("galaxies_and_tracer", "main_lens_dpie_params = ["),
        ("solver_setup", "solver = al.CertifiedPointSolver.for_grid("),
        ("point_solves", "positions_list = []"),
        ("point_dataset_build", "position_noise = 0.005"),
        ("file_output_csv_json", "for i, dataset in enumerate(dataset_list):\n    al.output_to_json("),
        ("imaging_simulation", "psf = al.Convolver.from_gaussian("),
        ("fits_output", "aplt.fits_imaging("),
        ("figures", "for i, pd in enumerate(dataset_list):\n    aplt.subplot_point_dataset("),
    ],
}

EVENTS = []  # wrapped entry-point calls: dicts with name, t0, t1 (perf_counter)
FIT_LOG = {"batches": [], "bounds": [], "runs": []}
STATE = {"t_run_start": None, "fit_t0": None, "record": None, "out_path": None}


def now():
    return time.perf_counter()


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------


def git_info(path):
    path = Path(path)
    try:
        sha = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return {"path": str(path.resolve()), "commit": sha, "branch": branch,
                "tracked_changes": bool(dirty)}
    except Exception as e:  # not a git checkout
        return {"path": str(path), "error": str(e)}


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def environment_record(workspace):
    import jax
    import numpy as np
    import autofit, autoarray, autogalaxy, autolens

    libs = {}
    for mod in (autofit, autoarray, autogalaxy, autolens):
        libs[mod.__name__] = {
            "version": getattr(mod, "__version__", None),
            "imported_from": str(Path(mod.__file__).resolve()),
            **{"git": git_info(Path(mod.__file__).resolve().parent.parent)},
        }
    try:
        import autonerves
        libs["autonerves"] = {
            "imported_from": str(Path(autonerves.__file__).resolve()),
            "git": git_info(Path(autonerves.__file__).resolve().parent.parent),
        }
    except ImportError:
        pass
    try:
        import nautilus
        nautilus_version = nautilus.__version__
    except ImportError:
        nautilus_version = None
    devices = jax.devices()
    return {
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "jaxlib": getattr(__import__("jaxlib"), "__version__", None),
        "numpy": np.__version__,
        "nautilus": nautilus_version,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(d) for d in devices],
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_compilation_cache_dir": jax.config.jax_compilation_cache_dir,
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": len(os.sched_getaffinity(0)),
        "platform": platform.platform(),
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("PYAUTO", "JAX", "XLA", "OMP", "MKL", "OPENBLAS", "NUMBA", "MPL"))},
        "libraries": libs,
        "workspace": git_info(workspace),
    }


# ---------------------------------------------------------------------------
# Wrappers
# ---------------------------------------------------------------------------


def timed(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = now()
        try:
            return fn(*args, **kwargs)
        finally:
            EVENTS.append({"name": name, "t0": t0, "t1": now()})

    wrapper.__wrapped_timer__ = True
    return wrapper


def wrap_attr(owner, attr, name):
    fn = getattr(owner, attr)
    if getattr(fn, "__wrapped_timer__", False):
        return
    raw = owner.__dict__.get(attr) if isinstance(owner, type) else None
    if isinstance(raw, (classmethod, staticmethod)):
        # getattr gave the function bound to the class; keep it unbound-safe.
        setattr(owner, attr, staticmethod(timed(name, fn)))
    else:
        setattr(owner, attr, timed(name, fn))


def script_globals(script_path):
    """The globals of the running script's module frame."""
    f = sys._getframe(1)
    while f is not None:
        if f.f_code.co_filename == script_path and f.f_code.co_name == "<module>":
            return f.f_globals
        f = f.f_back
    return None


def install_wrappers(script, script_path=None):
    """Wrap the library entry points the scripts call. Done after the libraries are
    imported but before the script runs, so ``al.xxx`` lookups in the script hit
    the wrapped versions."""
    import urllib.request
    import autofit as af
    import autolens as al
    import autolens.plot as aplt

    if script == "start_here":
        wrap_attr(urllib.request, "urlopen", "download_urlopen")
        import pathlib
        wrap_attr(pathlib.Path, "write_bytes", "path_write_bytes")
        wrap_attr(al, "list_from_csv", "al.list_from_csv")
        wrap_attr(al, "galaxy_models_from_csv", "al.galaxy_models_from_csv")
        wrap_attr(al, "galaxy_table_from_csv", "al.galaxy_table_from_csv")
        import autolens.point.plot.multi_source_plots as msp
        wrap_attr(msp, "plot_image_with_points", "plot_image_with_points")
        # The script bound this name with a from-import during its imports stage,
        # so also swap it in the script's own globals.
        g = script_globals(script_path)
        if g is not None and "plot_image_with_points" in g:
            g["plot_image_with_points"] = msp.plot_image_with_points
        else:
            print("[timing] could not rebind plot_image_with_points in the script", flush=True)
        wrap_attr(aplt, "plot_grid", "aplt.plot_grid")
        wrap_attr(af.ModelPlotter, "figure", "ModelPlotter.figure")
        wrap_attr(al.CertifiedPointSolver, "for_grid", "CertifiedPointSolver.for_grid")
        wrap_attr(af.Nautilus, "fit", "Nautilus.fit")
        wrap_attr(aplt, "subplot_tracer", "aplt.subplot_tracer")
        wrap_attr(aplt, "corner_anesthetic", "aplt.corner_anesthetic")
        # Inside search.fit: the search's own phases and the analyses' visualization.
        for meth in ("pre_fit_output", "_fit", "perform_update", "perform_visualization",
                     "plot_results", "plot_latent_results", "finalize_result",
                     "result_via_completed_fit", "post_fit_output", "_complete_fit"):
            if hasattr(af.Nautilus, meth):
                wrap_attr(af.Nautilus, meth, f"Nautilus.{meth}")
        for meth in ("visualize_before_fit", "visualize", "perform_quick_update",
                     "make_result", "save_results", "compute_latent_samples"):
            if hasattr(al.AnalysisPoint, meth):
                wrap_attr(al.AnalysisPoint, meth, f"AnalysisPoint.{meth}")
        for meth in ("visualize_before_fit", "visualize", "visualize_combined",
                     "visualize_before_fit_combined"):
            if hasattr(af.FactorGraphModel, meth):
                wrap_attr(af.FactorGraphModel, meth, f"FactorGraphModel.{meth}")
        install_nautilus_log()
    else:
        wrap_attr(al.util.over_sample, "over_sample_size_via_radial_bins_from",
                  "over_sample_size_via_radial_bins_from")
        wrap_attr(al.CertifiedPointSolver, "for_grid", "CertifiedPointSolver.for_grid")
        wrap_attr(al.CertifiedPointSolver, "solve_with_flag", "solve_with_flag")
        for fn in ("output_to_json", "output_to_csv", "galaxy_table_to_csv",
                   "galaxy_models_to_csv"):
            wrap_attr(al, fn, f"al.{fn}")
        wrap_attr(al.SimulatorImaging, "via_tracer_from", "SimulatorImaging.via_tracer_from")
        for fn in ("fits_imaging", "subplot_point_dataset", "subplot_imaging_dataset",
                   "subplot_tracer", "subplot_galaxies_images"):
            wrap_attr(aplt, fn, f"aplt.{fn}")

    # Both scripts: the critical-curve helper and the Hessian it calls.
    import autolens.lens.plot.critical_curves as cc
    from autogalaxy.operate.lens_calc import LensCalc
    wrap_attr(cc, "_compute_critical_curve_lines", "_compute_critical_curve_lines")
    if not STATE.get("profiling"):
        # Left unwrapped under cProfile so its real callers show in the profile.
        wrap_attr(LensCalc, "hessian_from", "LensCalc.hessian_from")


def install_nautilus_log():
    import nautilus

    Sampler = nautilus.Sampler
    eval_orig = Sampler.evaluate_likelihood
    bound_orig = Sampler.add_bound
    run_orig = Sampler.run

    def evaluate_likelihood(self, points):
        t0 = now()
        out = eval_orig(self, points)
        FIT_LOG["batches"].append({"t0": t0, "t1": now(), "n": len(points),
                                   "n_like": int(self.n_like)})
        return out

    def snapshot(self):
        snap = {"t": now(), "n_like": int(self.n_like)}
        for key in ("n_eff", "f_live", "log_z", "log_v_live"):
            try:
                snap[key] = float(getattr(self, key))
            except Exception:
                pass
        snap["n_bounds"] = len(getattr(self, "bounds", []))
        snap["explored"] = bool(getattr(self, "explored", False))
        return snap

    def add_bound(self, *args, **kwargs):
        t0 = now()
        out = bound_orig(self, *args, **kwargs)
        snap = snapshot(self)
        snap["t0"] = t0
        snap["accepted"] = bool(out)
        FIT_LOG["bounds"].append(snap)
        return out

    def run(self, *args, **kwargs):
        t0 = now()
        out = run_orig(self, *args, **kwargs)
        snap = snapshot(self)
        snap["t0"] = t0
        snap["converged"] = bool(out)
        FIT_LOG["runs"].append(snap)
        return out

    Sampler.evaluate_likelihood = evaluate_likelihood
    Sampler.add_bound = add_bound
    Sampler.run = run


# ---------------------------------------------------------------------------
# Line monitor (stage boundaries)
# ---------------------------------------------------------------------------


class LineMonitor:
    """Timestamp the first execution of each top-level line of one script."""

    def __init__(self, script_path):
        self.script_path = str(script_path)
        self.first_seen = {}  # lineno -> perf_counter
        self.tool = sys.monitoring.PROFILER_ID + 2  # an id cProfile does not use
        self.hooks = {}

    def start(self):
        mon = sys.monitoring
        mon.use_tool_id(self.tool, "cluster_timing")
        mon.register_callback(self.tool, mon.events.PY_START, self._py_start)
        mon.register_callback(self.tool, mon.events.LINE, self._line)
        mon.set_events(self.tool, mon.events.PY_START)

    def stop(self):
        mon = sys.monitoring
        mon.set_events(self.tool, 0)
        mon.free_tool_id(self.tool)

    def _py_start(self, code, offset):
        if code.co_filename == self.script_path and code.co_name == "<module>":
            sys.monitoring.set_local_events(self.tool, code, sys.monitoring.events.LINE)
        return sys.monitoring.DISABLE

    def _line(self, code, lineno):
        if lineno not in self.first_seen:
            t = now()
            self.first_seen[lineno] = t
            hook = self.hooks.get(lineno)
            if hook is not None:
                hook()
        return None


def stage_lines(script, source):
    """Line number at which each stage starts (1-indexed)."""
    out = []
    for name, anchor in STAGES[script]:
        idx = source.find("\n" + anchor)
        if idx < 0 and source.startswith(anchor):
            idx = -1
        elif idx < 0:
            raise RuntimeError(f"anchor for stage {name!r} not found: {anchor!r}")
        out.append((name, source[: idx + 1].count("\n") + 1))
    out[0] = (out[0][0], 1)  # the first stage also owns the module docstring
    lines = [l for _, l in out]
    if lines != sorted(lines):
        raise RuntimeError(f"stage anchors are out of order: {out}")
    return out


def stages_from_lines(boundaries, first_seen, t_end):
    """Stage start = the first time any line in its range ran; end = next start."""
    starts = []
    for i, (name, line0) in enumerate(boundaries):
        line1 = boundaries[i + 1][1] if i + 1 < len(boundaries) else 10**9
        ts = [t for ln, t in first_seen.items() if line0 <= ln < line1]
        starts.append((name, min(ts) if ts else None))
    rows = []
    for i, (name, t0) in enumerate(starts):
        if t0 is None:
            rows.append({"stage": name, "start": None, "seconds": None, "ran": False})
            continue
        later = [t for _, t in starts[i + 1:] if t is not None]
        t1 = later[0] if later else t_end
        rows.append({"stage": name, "start": t0, "seconds": t1 - t0, "ran": True})
    return rows


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def copy_workspace(workspace, dest):
    ignore = shutil.ignore_patterns(".git", "output", "notebooks", "__pycache__")
    shutil.copytree(workspace, dest, ignore=ignore, symlinks=True)


def rel(t):
    return None if t is None else t - STATE["t_run_start"]


def summarise_events():
    out = {}
    for e in EVENTS:
        d = out.setdefault(e["name"], {"calls": 0, "seconds": 0.0, "each": []})
        d["calls"] += 1
        d["seconds"] += e["t1"] - e["t0"]
        d["each"].append({"start": rel(e["t0"]), "seconds": e["t1"] - e["t0"]})
    return out


def fit_log_relative():
    def conv(rows):
        out = []
        for r in rows:
            r = dict(r)
            for k in ("t", "t0", "t1"):
                if k in r:
                    r[k] = rel(r[k])
            out.append(r)
        return out

    return {k: conv(v) for k, v in FIT_LOG.items()}


def write_record(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str))


def fit_watchdog(cap_s, finish):
    while True:
        time.sleep(5)
        t0 = STATE["fit_t0"]
        if t0 is not None and now() - t0 > cap_s:
            print(f"[timing] fit passed the {cap_s:.0f} s cap; writing the partial record and exiting",
                  flush=True)
            finish(stopped_at_cap=True)
            os._exit(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", choices=["start_here", "simulator"], required=True)
    p.add_argument("--run", required=True, help="label, e.g. cold or cached")
    p.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    p.add_argument("--copy-dir", type=Path, default=None,
                   help="where to make the workspace copy (default: a new temp dir)")
    p.add_argument("--reuse-copy", action="store_true",
                   help="run in an existing copy (e.g. to resume a fit whose sampler converged)")
    p.add_argument("--remove-cutout", action="store_true",
                   help="delete dataset/cluster/a2744/data.fits from the copy (cold download)")
    p.add_argument("--skip-fit", action="store_true",
                   help="stop the run when the fit starts (all earlier stages are timed)")
    p.add_argument("--fit-cap-s", type=float, default=1800.0)
    p.add_argument("--warm-repeats", type=int, default=7)
    p.add_argument("--profile-stage", default=None,
                   help="cProfile this stage instead of timing; writes the top entries")
    p.add_argument("--profile-cap-s", type=float, default=300.0,
                   help="stop a profiled stage after this many seconds")
    p.add_argument("--profile-callers", default=None,
                   help="regex of functions whose callers to list in the profile text")
    p.add_argument("--profile-dump", type=Path, default=None,
                   help="also write the raw .prof file here (keep it out of the repo)")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    for key in ("PYAUTO_TEST_MODE", "PYAUTO_SMALL_DATASETS", "PYAUTO_SKIP_FIT_OUTPUT",
                "PYAUTO_SKIP_VISUALIZATION", "PYAUTO_SKIP_CHECKS"):
        if os.environ.get(key) not in (None, "", "0"):
            sys.exit(f"{key} is set; unset it so the scripts run as a user runs them")

    t_process = now()
    workspace = args.workspace.resolve()
    copy_root = args.copy_dir or Path(tempfile.mkdtemp(prefix=f"cluster_{args.script}_{args.run}_"))
    copy = copy_root / "autolens_workspace"
    copy_seconds = None
    if args.reuse_copy:
        if not copy.exists():
            sys.exit(f"--reuse-copy given but {copy} does not exist")
    else:
        if copy_root.exists() and any(copy_root.iterdir()):
            sys.exit(f"copy dir {copy_root} is not empty")
        copy_root.mkdir(parents=True, exist_ok=True)
        t0 = now()
        copy_workspace(workspace, copy)
        copy_seconds = now() - t0
    cutout = copy / "dataset" / "cluster" / "a2744" / "data.fits"
    if args.remove_cutout and cutout.exists():
        cutout.unlink()
    cutout_present_at_start = cutout.exists()

    script_path = (copy / "scripts" / "cluster" / f"{args.script}.py").resolve()
    source = script_path.read_text()
    boundaries = stage_lines(args.script, source)

    out_path = args.out or RESULTS / (
        f"{args.script}_{args.run}.json" if args.profile_stage is None
        else f"{args.script}_profile_{args.profile_stage}.json")
    STATE["out_path"] = out_path

    os.chdir(copy)
    sys.path.insert(0, str(copy))

    # Imports are left to the script (its "imports" stage). Wrappers are installed
    # at the first line of the script's first post-import stage via the line monitor.
    monitor = LineMonitor(script_path)
    install_stage = {"start_here": "download", "simulator": "constants"}[args.script]
    install_line = dict(boundaries)[install_stage]
    wrapper_seconds = {"value": 0.0}

    def install():
        t = now()
        install_wrappers(args.script, str(script_path))
        wrapper_seconds["value"] = now() - t

    monitor.hooks[install_line] = install

    profiler = None
    STATE["profiling"] = args.profile_stage is not None
    if args.profile_stage is not None:
        names = [n for n, _ in boundaries]
        i = names.index(args.profile_stage)
        start_line = boundaries[i][1]
        end_line = boundaries[i + 1][1] if i + 1 < len(boundaries) else None
        profiler = cProfile.Profile()
        prev = monitor.hooks.get(start_line)

        def prof_on():
            if prev:
                prev()
            STATE["profile_t0"] = now()
            profiler.enable()

        monitor.hooks[start_line] = prof_on
        if end_line is not None:
            def prof_off():
                profiler.disable()
                finish_profile(stopped_at_cap=False)
                os._exit(0)

            monitor.hooks[end_line] = prof_off

    def finish_profile(stopped_at_cap):
        profiler.disable()
        s = io.StringIO()
        st = pstats.Stats(profiler, stream=s)
        st.sort_stats("cumulative").print_stats(25)
        s2 = io.StringIO()
        st2 = pstats.Stats(profiler, stream=s2)
        st2.sort_stats("tottime").print_stats(15)
        header = (f"cProfile of stage {args.profile_stage!r} of {args.script}.py "
                  f"({'stopped at the ' + str(args.profile_cap_s) + ' s cap' if stopped_at_cap else 'complete stage'}; "
                  f"{now() - STATE['profile_t0']:.1f} s profiled)\n\n")
        s3 = io.StringIO()
        st3 = pstats.Stats(profiler, stream=s3)
        st3.sort_stats("cumulative").print_callers(args.profile_callers or "^$")
        txt = out_path.with_suffix(".txt")
        txt.parent.mkdir(parents=True, exist_ok=True)
        txt.write_text(header + "== top 25 by cumulative time ==\n" + s.getvalue()
                       + "\n== top 15 by own time ==\n" + s2.getvalue()
                       + (f"\n== callers of {args.profile_callers!r} ==\n" + s3.getvalue()
                          if args.profile_callers else ""))
        if args.profile_dump is not None:
            args.profile_dump.parent.mkdir(parents=True, exist_ok=True)
            profiler.dump_stats(str(args.profile_dump))
        print(f"[timing] wrote {txt}", flush=True)

    if profiler is not None:
        def profile_watchdog():
            while True:
                time.sleep(2)
                t = STATE.get("profile_t0")
                if t is not None and now() - t > args.profile_cap_s:
                    finish_profile(stopped_at_cap=True)
                    os._exit(0)

        threading.Thread(target=profile_watchdog, daemon=True).start()

    fit_line = dict(boundaries).get("fit")
    if fit_line is not None:
        prev_fit = monitor.hooks.get(fit_line)

        def fit_start():
            if prev_fit:
                prev_fit()
            STATE["fit_t0"] = now()
            if args.skip_fit and profiler is None:
                finish(stopped_at_cap=False, skipped_fit=True)
                os._exit(0)

        monitor.hooks[fit_line] = fit_start

    globals_out = {}

    def finish(stopped_at_cap=False, skipped_fit=False, error=None):
        t_end = now()
        rows = stages_from_lines(boundaries, dict(monitor.first_seen), t_end)
        for r in rows:
            r["start"] = rel(r["start"])
            # The harness installs its wrappers at this stage's first line; that
            # time is the harness's, not the script's, so it is taken out here.
            if r["stage"] == install_stage and r["seconds"] is not None:
                r["seconds"] -= wrapper_seconds["value"]
                r["harness_wrapper_install_removed"] = wrapper_seconds["value"]
        total = t_end - STATE["t_run_start"]
        stage_sum = sum(r["seconds"] for r in rows if r["seconds"] is not None) + wrapper_seconds["value"]
        record = {
            "script": f"scripts/cluster/{args.script}.py",
            "run": args.run,
            "copy": str(copy),
            "cutout_present_at_start": cutout_present_at_start if args.script == "start_here" else None,
            "workspace_copy_seconds": copy_seconds,
            "wrapper_install_seconds": wrapper_seconds["value"],
            "script_wall_seconds": total,
            "stage_sum_seconds": stage_sum,
            "untimed_gap_seconds": total - stage_sum,
            "stages": rows,
            "stage_boundaries": [{"stage": n, "line": l} for n, l in boundaries],
            "entry_points": summarise_events(),
            "fit": None,
            "error": error,
        }
        if fit_line is not None:
            fit_wall = None
            if STATE["fit_t0"] is not None:
                ev = [e for e in EVENTS if e["name"] == "Nautilus.fit"]
                fit_wall = (ev[0]["t1"] - ev[0]["t0"]) if ev else (t_end - STATE["fit_t0"])
            fit_done = any(e["name"] == "Nautilus.fit" for e in EVENTS)
            # The cap runs from the fit's start and also covers the stages after it.
            record["run_stopped_at_cap"] = stopped_at_cap
            record["fit"] = {
                "status": ("skipped" if skipped_fit else
                           "complete" if fit_done else
                           "stopped_at_cap" if stopped_at_cap else "not_reached"),
                "cap_seconds": args.fit_cap_s,
                "wall_seconds": fit_wall,
                "nautilus_log": fit_log_relative(),
            }
        record["environment"] = environment_record(workspace)
        write_record(record, out_path)
        print(f"[timing] wrote {out_path}", flush=True)
        return record

    if fit_line is not None and not args.skip_fit and profiler is None:
        threading.Thread(target=fit_watchdog, args=(args.fit_cap_s, finish), daemon=True).start()

    monitor.start()
    STATE["t_run_start"] = now()
    error = None
    try:
        globals_out = runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit:
        raise
    except BaseException as e:  # record and re-raise after writing
        import traceback
        error = traceback.format_exc()
    monitor.stop()

    if profiler is not None:
        finish_profile(stopped_at_cap=False)
        return

    record = finish(error=error)
    if error:
        print(error, file=sys.stderr)
        sys.exit(1)

    if args.script == "simulator":
        record["warm_solves"] = warm_solves(globals_out, args.warm_repeats)
        record["outputs"] = list_outputs(copy / "dataset" / "cluster" / "simple")
        write_record(record, out_path)
        print(f"[timing] wrote {out_path} (with warm solves)", flush=True)


def warm_solves(g, repeats):
    """Re-solve each source with the script's own solver and tracer, synchronised."""
    import jax

    solver, tracer = g["solver"], g["tracer"]
    out = []
    for i, (centre, z) in enumerate(zip(g["source_centres"], g["source_redshifts"])):
        times = []
        for _ in range(repeats):
            t0 = now()
            positions, flag, mags = solver.solve_with_flag(
                tracer=tracer, source_plane_coordinate=centre, plane_redshift=float(z))
            import numpy as np
            jax.block_until_ready((np.asarray(positions), mags))
            times.append(now() - t0)
        times_sorted = sorted(times)
        q = statistics.quantiles(times_sorted, n=10, method="inclusive")
        out.append({"source": i, "repeats": repeats, "seconds": times,
                    "median": statistics.median(times), "p10": q[0], "p90": q[-1]})
    return out


def list_outputs(folder):
    import hashlib

    files = {}
    if folder.exists():
        for f in sorted(folder.iterdir()):
            if f.is_file():
                files[f.name] = {"bytes": f.stat().st_size,
                                 "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    return files


if __name__ == "__main__":
    main()
