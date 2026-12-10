"""
Print the stage tables (stage | cold s | cached s) from ``results/*.json`` as Markdown,
and plot them to ``--plot`` if given.

    python summarise.py
    python summarise.py --plot /mnt/c/Users/Jammy/Workspace/Science/scratch/cluster_usability_timing/stages.png
"""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def load(script, run):
    path = RESULTS / f"{script}_{run}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fmt(x):
    if x is None:
        return "not run"
    return f"{x:.2f}" if x < 10 else f"{x:.1f}"


# Columns per script: (header, results file suffix).
COLUMNS = {
    "start_here": [("Cold (s)", "cold"), ("Cached (s)", "cached"), ("Resumed fit (s)", "resume")],
    "simulator": [("Cold (s)", "jax_cache_empty"), ("Cached (s)", "cached"),
                  ("First run (s)", "cold")],
}


def table(script):
    cols = [(h, load(script, run)) for h, run in COLUMNS[script]]
    first = next(rec for _, rec in cols if rec is not None)
    names = [s["stage"] for s in first["stages"]]

    def seconds(rec, name):
        if rec is None:
            return None
        row = next(s for s in rec["stages"] if s["stage"] == name)
        if name == "fit" and rec.get("fit") and rec["fit"]["status"] == "skipped":
            return None
        return row["seconds"]

    def cell(rec, name):
        x = seconds(rec, name)
        text = fmt(x)
        if x is not None and rec.get("run_stopped_at_cap"):
            last = [s["stage"] for s in rec["stages"] if s["seconds"] is not None][-1]
            if name == last:
                text += " (stopped at cap)"
        return text

    lines = ["| Stage | " + " | ".join(h for h, _ in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(cell(rec, n) for _, rec in cols) + " |")
    for label, key in (("Script wall clock", "script_wall_seconds"),
                       ("Untimed gap", "untimed_gap_seconds")):
        lines.append(f"| **{label}** | " + " | ".join(
            fmt(rec and rec[key]) for _, rec in cols) + " |")
    return "\n".join(lines), cols


def plot(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, script in zip(axes, ("simulator", "start_here")):
        rec = load(script, COLUMNS[script][0][1])
        if rec is None:
            continue
        rows = [s for s in rec["stages"] if s["seconds"]]
        ax.barh([r["stage"] for r in rows], [r["seconds"] for r in rows], color="#4c72b0")
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("seconds (cold run, log scale)")
        ax.set_title(f"{script}.py")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", default=None)
    a = p.parse_args()
    for script in ("start_here", "simulator"):
        if any(load(script, run) for _, run in COLUMNS[script]):
            print(f"\n### {script}.py\n")
            print(table(script)[0])
    if a.plot:
        plot(a.plot)
