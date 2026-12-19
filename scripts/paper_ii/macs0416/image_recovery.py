"""
Matched MACS J0416 image-plane recovery pilot
=============================================

__Contents__
- Gates: Require expanded parameter-coverage and independent triangle checks.
- Parity: Check the objective against the library's observed-only image-pair fit.
- Sampling: Use the same four dispersions, ±5% priors and 50 live points as source mode.

Source centres are analytically solved as in the existing image-pair-solved class;
they are not extra free parameters or optimized in the image plane. Known-image
local searches do not establish global completeness of additional images.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from image_engine import ImageEngine
from expanded_coverage import DENSE25, DENSE49
from model import model_from, ObservedImageFit
import autolens as al


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calls',type=int,default=1000)
    parser.add_argument('--timeout',type=float,default=600.)
    parser.add_argument('--tag',default='matched_image_v1')
    args=parser.parse_args()
    root=Path('output/paper_ii/macs0416')
    """__Gates__ — finite probe coverage is evidence, not a whole-prior proof."""
    audits=[]
    for name in ['prior_0','prior_1','prior_2','prior_3','posterior_0']:
        audit=json.loads((root/'varying_coverage_v1'/f'{name}_expanded.json').read_text())
        assert audit['max_residual_difference']<.02 and abs(audit['logl_difference'])<.05, f'Coverage unresolved for {name}'
        assert not audit['no_image_families']
        audits.append({k:v for k,v in audit.items() if k!='roots_49'})
    for probe in ['posterior_0','prior_0']:
        for family in ['1','14.1','16.2']:
            path=root/'solver_sweep'/f'scale_0.1_neighbors_1_patch_6.0_{probe}'/f'{family}.json'
            audit=json.loads(path.read_text())
            assert not audit['missing_ids'],f'Triangle agreement unresolved: {probe}/{family}'
            expanded=json.loads((root/'varying_coverage_v1'/f'{probe}_expanded.json').read_text())
            catalogue=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())['families'][family]
            observed=np.array([(r['y'],r['x']) for r in catalogue])
            triangle=np.array(audit['predicted_yx'])
            local=np.array(expanded['roots_49'][family])
            tri_res=np.linalg.norm(observed[:,None]-triangle[None,:],axis=2).min(axis=1)
            loc_res=np.linalg.norm(observed[:,None]-local[None,:],axis=2).min(axis=1)
            assert np.max(abs(tri_res-loc_res))<.02,f'Expanded root/triangle residual disagreement: {probe}/{family}'
    prepared=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    instance=model_from(prepared).instance_from_prior_medians()
    engine=ImageEngine(prepared,instance)
    baseline=engine.solve(engine.cache.seed,offsets=DENSE25)
    """__Parity__ — supply identical solved positions to the existing likelihood."""
    class FrozenPositions(ObservedImageFit):
        @property
        def model_data(self):
            return self.saved_positions
    library_logl=0.
    for i,name in enumerate(engine.cache.names):
        rows=prepared['families'][name]
        fit=FrozenPositions(name='point_'+name.replace('.','_'),
            data=al.Grid2DIrregular(values=[(r['y'],r['x']) for r in rows]),
            noise_map=al.ArrayIrregular(values=[r['sigma'] for r in rows]),
            tracer=None,solver=None,profile=al.ps.PointSolved())
        fit.saved_positions=al.Grid2DIrregular(values=baseline['roots'][name])
        library_logl+=float(fit.log_likelihood)
    assert abs(library_logl-baseline['log_likelihood'])<1e-8
    out=root/'recovery'/args.tag
    out.mkdir(parents=True,exist_ok=True)
    if (out/'nautilus.hdf5').exists() or (out/'evaluations.jsonl').exists():
        raise FileExistsError('Use a new tag to preserve the previous pilot')
    metadata=dict(n_images=237,n_families=88,free_parameters=4,n_live=50,n_batch=10,
        prior='independent uniform 0.95–1.05 times published dispersions',
        starting_offsets=DENSE25,baseline_log_likelihood=baseline['log_likelihood'],
        baseline_rms_arcsec=baseline['rms_arcsec'],library_log_likelihood_parity=library_logl-baseline['log_likelihood'],
        coverage=audits,backend='JAX CPU; existing library dPIE deflections',
        objective='Observed-only nearest image chi-squared, repeats allowed; library-solved source centres')
    (out/'setup.json').write_text(json.dumps(metadata,indent=2)+'\n')
    from nautilus import Sampler
    samples=[]
    def prior(cube):
        return engine.cache.seed*(.95+.1*np.asarray(cube))
    stream=(out/'evaluations.jsonl').open('a',buffering=1)
    def likelihood(sigmas):
        start=time.perf_counter()
        result=engine.global_fallback(sigmas,engine.solve(sigmas,offsets=DENSE25))
        audit=None
        if len(samples)%10==0 or not samples or result['log_likelihood']>max(r['log_likelihood'] for r in samples):
            wider=engine.global_fallback(sigmas,engine.solve(sigmas,offsets=DENSE49))
            audit=dict(max_residual_difference=float(np.max(abs(result['residuals']-wider['residuals']))),
                logl_difference=result['log_likelihood']-wider['log_likelihood'])
            if audit['max_residual_difference']>.02 or abs(audit['logl_difference'])>.05:
                (out/'coverage_failure.json').write_text(json.dumps(dict(sigmas=np.asarray(sigmas).tolist(),**audit),indent=2)+'\n')
                raise RuntimeError('Runtime root coverage discrepancy: see coverage_failure.json')
        row=dict(coverage_audit=audit,fallback_families=result['fallback_families'],sigmas=np.asarray(sigmas).tolist(),log_likelihood=result['log_likelihood'],
            rms_arcsec=result['rms_arcsec'],no_image_families=result['no_image_families'],seconds=time.perf_counter()-start)
        stream.write(json.dumps(row)+'\n'); samples.append(row)
        if len(samples)%10==0:
            print(f'{len(samples)} calls; best logL {max(r["log_likelihood"] for r in samples):.4f}',flush=True)
        return result['log_likelihood']
    sampler=Sampler(prior=prior,likelihood=likelihood,n_dim=4,n_live=50,n_batch=10,
        seed=416,filepath=str(out/'nautilus.hdf5'),resume=False)
    start=time.perf_counter()
    converged=sampler.run(n_like_max=args.calls,n_eff=1000,timeout=args.timeout,verbose=False)
    stream.close()
    summary=dict(n_calls=len(samples),converged=bool(converged),ess=float(sampler.n_eff),
        sampling_seconds=time.perf_counter()-start,best=max(samples,key=lambda r:r['log_likelihood']),
        requested_cap=args.calls,timeout_seconds=args.timeout,setup=metadata,
        caveat='Bounded pilot; local known-image search; finite coverage probes are not proof of whole-prior completeness')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if converged:
        points,log_weights,logl=sampler.posterior()
        np.savez(out/'posterior.npz',points=points,log_weights=log_weights,log_likelihoods=logl)
    print(json.dumps({k:v for k,v in summary.items() if k!='setup'},indent=2),flush=True)


if __name__=='__main__':
    main()
