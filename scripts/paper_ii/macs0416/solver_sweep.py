"""
MACS J0416 solver configuration audit
======================================

__Contents__
- Reference: Compare against local roots at the same library-solved source centres.
- Configuration: Change only initial grid scale and neighbour expansion.
- Coverage: Count reference roots missed, retaining every returned candidate.

This checks known observed-image branches, not completeness of unobserved images.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import autolens as al
from model import model_from, ObservedImageFit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--families',nargs='+',default=['12.2','12.3','12.4','12.5','16.2','203'])
    parser.add_argument('--scale',type=float,default=.5)
    parser.add_argument('--neighbors',type=int,default=1)
    parser.add_argument('--patch-width',type=float)
    parser.add_argument('--probe',type=Path)
    args=parser.parse_args()
    p=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    reference=json.loads(Path('output/paper_ii/macs0416/validation/local_refinement_v1/library_solved_centres.json').read_text())
    names=list(p['families'])
    instance=model_from(p).instance_from_prior_medians()
    probe=None
    if args.probe:
        probe=json.loads(args.probe.read_text())
        for i,sigma in enumerate(probe['sigmas']):
            row=p['components'][i]
            getattr(instance.galaxies,f'lens_{i:03d}').mass=al.mp.dPIEMass(
                centre=(row['y_centre'],row['x_centre']),ellipticity=row['ellipticite'],
                angle_pos=row['angle_pos'],sigma=sigma,r_core=row['core_radius'],
                r_cut=row['cut_radius'],redshift_object=row['z_lens'],redshift_source=6.629,
                **p['cosmology'])
    solver=al.PointSolver.for_grid(grid=al.Grid2D.uniform(
        shape_native=(round(120/args.scale),round(110/args.scale)),
        pixel_scales=args.scale,origin=(-20.,5.)),
        pixel_scale_precision=.005,magnification_threshold=.1,neighbor_degree=args.neighbors)
    out=Path('output/paper_ii/macs0416/solver_sweep')/f'scale_{args.scale}_neighbors_{args.neighbors}'
    if args.patch_width:
        out=out.with_name(out.name+f'_patch_{args.patch_width}')
    if probe:
        out=out.with_name(out.name+'_'+probe['name'])
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for family in args.families:
        dest=out/(family+'.json')
        if dest.exists():
            results.append(json.loads(dest.read_text())); continue
        rows=p['families'][family]
        dataset=al.PointDataset(name='point_'+family.replace('.','_'),
            positions=[(r['y'],r['x']) for r in rows],positions_noise_map=[r['sigma'] for r in rows])
        analysis=al.AnalysisPoint(dataset=dataset,solver=solver,fit_positions_cls=ObservedImageFit,
            cosmology=al.cosmo.FlatLambdaCDM(**p['cosmology']),use_jax=False)
        fit=analysis.fit_from(instance).positions
        centre=fit.source_plane_coordinate if probe else reference['source_centres_yx'][names.index(family)]
        start=time.perf_counter()
        solvers=[solver]
        if args.patch_width:
            size=round(args.patch_width/args.scale)
            solvers=[al.PointSolver.for_grid(grid=al.Grid2D.uniform(
                shape_native=(size,size),pixel_scales=args.scale,origin=(r['y'],r['x'])),
                pixel_scale_precision=.005,magnification_threshold=.1,neighbor_degree=args.neighbors)
                for r in rows]
        arrays=[]
        for candidate_solver in solvers:
            candidate=np.asarray(candidate_solver.solve(tracer=fit.tracer,source_plane_coordinate=centre,
                plane_redshift=rows[0]['redshift'],remove_infinities=False).array).reshape(-1,2)
            arrays.append(candidate[np.isfinite(candidate).all(axis=1)])
        predictions=np.concatenate(arrays)
        ids={r['id'] for r in rows}
        refs=[r for r in reference['images'] if r['id'] in ids]
        target=np.array([r['predicted_yx'] for r in refs])
        if probe:
            candidates=np.asarray(probe['nine_roots'][family])
            obs=np.array([(r['y'],r['x']) for r in rows])
            indexes=np.linalg.norm(obs[:,None]-candidates[None,:],axis=2).argmin(axis=1)
            target=candidates[indexes]
            refs=rows
        distance=np.linalg.norm(target[:,None]-predictions[None,:],axis=2).min(axis=1) if len(predictions) else np.full(len(target),np.inf)
        result=dict(family=family,probe=probe['name'] if probe else None,scale=args.scale,neighbor_degree=args.neighbors,patch_width=args.patch_width,
            predicted_yx=predictions.tolist(),max_reference_distance_arcsec=float(distance.max()),
            missing_ids=[r['id'] for r,d in zip(refs,distance) if d>.02],seconds=time.perf_counter()-start)
        dest.write_text(json.dumps(result,indent=2)+'\n')
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='predicted_yx'}),flush=True)
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
