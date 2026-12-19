"""
MACS J0416 source- and image-plane pilots
=======================================

__Contents__
- Likelihood: Select one objective for the same constraints and shared model.
- Check: Evaluate the published parameter vector before any search.
- Search: A bounded, four-parameter Nautilus diagnostic, not a full cluster refit.
"""
import argparse
import json
import hashlib
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plane', choices=('source', 'image'), required=True)
    parser.add_argument('--families', nargs='+', help='Original family IDs; default all 88')
    parser.add_argument('--diagnostics', action='store_true', help='Also record chi-squared and model positions; costs extra evaluations')
    parser.add_argument('--run', action='store_true', help='Run capped Nautilus pilot after check')
    parser.add_argument('--jax', action='store_true')
    parser.add_argument('--calls', type=int, default=200)
    parser.add_argument('--precision', type=float, default=0.01)
    parser.add_argument('--tag', default='published_seed_v1')
    args = parser.parse_args()
    from autolens import jax_wrapper
    import autolens as al
    import autofit as af
    import numpy as np
    from model import model_from, ObservedImageFit
    prepared = json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    model = model_from(prepared)
    selected = args.families or list(prepared['families'])
    if len(set(selected)) != len(selected):
        raise ValueError('Duplicate family selection')
    cosmology = al.cosmo.FlatLambdaCDM(**prepared['cosmology'])
    solver = al.PointSolver.for_grid(grid=al.Grid2D.uniform(shape_native=(120, 110),
        pixel_scales=1.0, origin=(-20.0, 5.0)),
        pixel_scale_precision=args.precision, magnification_threshold=0.1)
    # Repeat pairing exposes a chi-squared; all-pair mixture is a different objective.
    fit_cls = al.FitPositionsSourceSolved if args.plane == 'source' else ObservedImageFit
    analyses = []
    for family in selected:
        rows = prepared['families'][family]
        dataset = al.PointDataset(name='point_'+family.replace('.', '_'),
            positions=[(r['y'], r['x']) for r in rows],
            positions_noise_map=[r['sigma'] for r in rows], redshift=rows[0]['redshift'])
        analyses.append(al.AnalysisPoint(dataset=dataset, solver=solver,
            fit_positions_cls=fit_cls, cosmology=cosmology, use_jax=args.jax))
    """__Check__ — report actual evaluations, including compilation/startup costs."""
    instance = model.instance_from_prior_medians()
    results = []
    output = Path('output/paper_ii/macs0416') / args.plane / args.tag
    output.mkdir(parents=True, exist_ok=True)
    for family, analysis in zip(selected, analyses):
        start = time.perf_counter()
        value = float(analysis.log_likelihood_function(instance))
        record = dict(family=family, log_likelihood=value, seconds=time.perf_counter()-start)
        if args.diagnostics:
            fit = analysis.fit_from(instance).positions
            record['chi_squared'] = float(fit.chi_squared)
            positions = np.asarray(fit.model_data.array)
            record['model_positions_yx'] = positions[np.isfinite(positions).all(axis=1)].tolist()
            record['model_position_plane'] = args.plane
        results.append(record)
        print(json.dumps(record), flush=True)
        if not np.isfinite(value):
            raise ValueError(f'Nonfinite likelihood for family {family}')
    report = dict(plane=args.plane, fit_class=fit_cls.__name__, free_parameters=model.prior_count,
        families=selected, jax=args.jax, precision=args.precision, results=results,
        unmatched_model_policy=getattr(fit_cls, 'unmatched_model_policy', None),
        provenance=prepared['provenance'], status='fixed published seed check; not posterior convergence')
    (output / 'check.json').write_text(json.dumps(report, indent=2)+'\n')
    """__Search__ — never add source- and image-plane likelihoods together."""
    if args.run:
        graph = af.FactorGraphModel(*[af.AnalysisFactor(prior_model=model, analysis=a)
            for a in analyses], use_jax=args.jax)
        search = af.Nautilus(path_prefix='paper_ii/macs0416', name=args.plane+'_pilot',
            unique_tag=args.tag+'_'+hashlib.sha256(json.dumps(selected).encode()).hexdigest()[:12], n_live=30, n_batch=1, n_like_max=args.calls)
        search.fit(model=graph.global_prior_model, analysis=graph)


if __name__ == '__main__':
    main()
