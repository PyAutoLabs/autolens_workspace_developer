"""
Bounded MACS J0416 Nautilus recovery
===================================

__Contents__
- Basis: Cache library deflections/Jacobians at observed positions for fixed shapes.
- Parity: Compare the four-parameter cached likelihood with standard PyAutoLens.
- Recovery: Run a capped Nautilus diagnostic only after image-validation review.

This shortcut is exact for a single mass plane with fixed centres/shapes/radii and
four variable dPIE sigma values (deflections scale as sigma squared). It is not a
benchmark of the general cluster likelihood or an implementation of a new library API.
Reference: PyAutoLens:autolens/point/fit/positions/source/separations.py.
"""
import argparse
import json
import shutil
from pathlib import Path
import time
import numpy as np


class CachedLikelihood:
    def __init__(self, prepared, instance):
        import autolens as al
        import autogalaxy as ag
        self.names=list(prepared['families'])
        self.rows=[r for rows in prepared['families'].values() for r in rows]
        self.groups=np.repeat(np.arange(len(self.names)),[len(prepared['families'][n]) for n in self.names])
        self.theta=np.array([(r['y'],r['x']) for r in self.rows])
        self.sigma=np.array([r['sigma'] for r in self.rows])
        self.seed=np.array([r['v_disp'] for r in prepared['components'][:4]])
        zmax=max(r['redshift'] for r in self.rows)
        zl={r['z_lens'] for r in prepared['components']}
        assert len(zl)==1, 'Linear basis requires one mass plane'
        cosmology=al.cosmo.FlatLambdaCDM(**prepared['cosmology'])
        scale=np.array([cosmology.scaling_factor_between_redshifts_from(
            redshift_0=next(iter(zl)),redshift_1=r['redshift'],redshift_final=zmax) for r in self.rows])
        grid=al.Grid2DIrregular(values=self.theta)
        lenses=[getattr(instance.galaxies,f'lens_{i:03d}') for i in range(222)]
        self.alpha=[]; self.hessian=[]
        for galaxies in [lenses[4:]]+[[lens] for lens in lenses[:4]]:
            tracer=al.Tracer(galaxies=galaxies+[al.Galaxy(redshift=zmax)],cosmology=cosmology)
            alpha=np.asarray(tracer.deflections_yx_2d_from(grid=grid).array)
            jac=np.asarray(ag.LensCalc.from_tracer(tracer=tracer,use_multi_plane=False).jacobian_from(grid=grid))
            # Library Jacobian is (x,y); all positional vectors here are (y,x).
            jac=np.moveaxis(jac,-1,0)[:,::-1,::-1]
            self.alpha.append(alpha*scale[:,None])
            self.hessian.append((np.eye(2)-jac)*scale[:,None,None])
        self.alpha=np.array(self.alpha)
        self.hessian=np.array(self.hessian)
        self.noise=self.sum_groups(np.log((2*np.pi)**2*self.sigma**4))

    def sum_groups(self, values):
        result=np.zeros((len(self.names),)+values.shape[1:])
        np.add.at(result,self.groups,values)
        return result

    def per_family(self, sigmas):
        weights=np.r_[1.,(np.asarray(sigmas)/self.seed)**2]
        beta=self.theta-np.einsum('b,bni->ni',weights,self.alpha)
        jac=np.eye(2)-np.einsum('b,bnij->nij',weights,self.hessian)
        inv=np.linalg.inv(jac)
        precision=np.einsum('nji,njk->nik',inv,inv)/self.sigma[:,None,None]**2
        total=self.sum_groups(precision)
        rhs=self.sum_groups(np.einsum('nij,nj->ni',precision,beta))
        centres=np.linalg.solve(total,rhs[...,None])[...,0]
        delta=beta-centres[self.groups]
        chi=self.sum_groups(np.einsum('ni,nij,nj->n',delta,precision,delta))
        sign,logdet=np.linalg.slogdet(total)
        if not np.all(sign>0):
            raise ValueError('Invalid source precision')
        return -.5*(chi+self.noise)-.5*(logdet-2*np.log(2*np.pi))

    def __call__(self, sigmas):
        try:
            value=float(self.per_family(sigmas).sum())
            return value if np.isfinite(value) else -1e99
        except np.linalg.LinAlgError:
            return -1e99


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--calls',type=int,default=1000)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--target-ess',type=int,default=1000)
    parser.add_argument('--timeout',type=float,default=180.)
    parser.add_argument('--validation',type=Path,default=Path('output/paper_ii/macs0416/validation/local_refinement_v1/literature_centres.json'))
    parser.add_argument('--tag',default='bounded_recovery_v1')
    args=parser.parse_args()
    import autolens as al
    from model import model_from
    from nautilus import Sampler
    prepared=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    model=model_from(prepared)
    instance=model.instance_from_prior_medians()
    start=time.perf_counter()
    cache=CachedLikelihood(prepared,instance)
    build_seconds=time.perf_counter()-start
    out=Path('output/paper_ii/macs0416/recovery')/args.tag
    out.mkdir(parents=True,exist_ok=True)
    """__Parity__ — all 88 seed values plus perturbed parameters across redshifts."""
    standard=json.loads(Path('output/paper_ii/macs0416/source/published_seed_v1/check.json').read_text())
    expected={r['family']:r['log_likelihood'] for r in standard['results']}
    errors=cache.per_family(cache.seed)-np.array([expected[n] for n in cache.names])
    assert np.max(abs(errors))<1e-4, f'Seed parity failed: {np.max(abs(errors))}'
    comparisons=[]
    for factors in ([1.02,.98,1.01,.99],[.96,1.04,.97,1.03]):
        sigmas=cache.seed*np.array(factors)
        changed=model.instance_from_prior_medians()
        # Reconstruct profiles: mutating sigma alone would not update normalized b0.
        for i,sigma in enumerate(sigmas):
            row=prepared['components'][i]
            getattr(changed.galaxies,f'lens_{i:03d}').mass=al.mp.dPIEMass(
                centre=(row['y_centre'],row['x_centre']),ellipticity=row['ellipticite'],
                angle_pos=row['angle_pos'],sigma=float(sigma),r_core=row['core_radius'],
                r_cut=row['cut_radius'],redshift_object=row['z_lens'],redshift_source=6.629,
                **prepared['cosmology'])
        cached=cache.per_family(sigmas)
        for family in ('12.1','1','211'):
            rows=prepared['families'][family]
            dataset=al.PointDataset(name='point_'+family.replace('.','_'),
                positions=[(r['y'],r['x']) for r in rows],positions_noise_map=[r['sigma'] for r in rows])
            analysis=al.AnalysisPoint(dataset=dataset,solver=None,fit_positions_cls=al.FitPositionsSourceSolved,
                cosmology=al.cosmo.FlatLambdaCDM(**prepared['cosmology']),use_jax=False)
            actual=float(analysis.log_likelihood_function(changed))
            delta=float(cached[cache.names.index(family)]-actual)
            assert abs(delta)<1e-4, f'Perturbed parity failed: {family}, {delta}'
            comparisons.append(dict(family=family,scale_factors=factors,difference=delta))
    parity=dict(seed_max_abs_difference=float(np.max(abs(errors))),perturbed=comparisons,
        build_seconds=build_seconds,seed_log_likelihood=cache(cache.seed))
    (out/'parity.json').write_text(json.dumps(parity,indent=2)+'\n')
    print(json.dumps(parity,indent=2),flush=True)
    if not args.run:
        return
    """__Recovery__ — guard against unreviewed image-finding failures."""
    validation=json.loads(args.validation.read_text())
    assert validation['n_images']==237 and validation['n_families']==88
    assert not validation['unexpected_duplicate_families']
    assert not validation.get('failed_images', [])
    assert validation.get('max_lens_equation_error', float('inf'))<1e-7
    assert abs(validation['rms_arcsec']-validation['literature_rounded_rms_arcsec'])<.1
    # Retain every evaluated point even if the cap stops before posterior extraction.
    samples=[]
    checkpoint=out/'nautilus.hdf5'
    if checkpoint.exists():
        raise FileExistsError('Choose a new run tag to preserve the existing checkpoint')
    if args.resume_from:
        previous=json.loads((args.resume_from/'summary.json').read_text())
        assert np.allclose(previous['seed_sigmas'],cache.seed)
        assert abs(cache(previous['best']['sigmas'])-previous['best']['log_likelihood'])<1e-4
        samples=json.loads((args.resume_from/'evaluations.json').read_text())
        shutil.copyfile(args.resume_from/'nautilus.hdf5',checkpoint)
    initial_count=len(samples)
    def prior(cube):
        return cache.seed*(.95+.1*np.asarray(cube))
    def likelihood(sigmas):
        value=cache(sigmas)
        samples.append(dict(sigmas=np.asarray(sigmas).tolist(),log_likelihood=value))
        return value
    sampler=Sampler(prior=prior,likelihood=likelihood,n_dim=4,n_live=50,n_batch=50,
        seed=416,filepath=str(checkpoint),resume=bool(args.resume_from))
    assert sampler.n_like==initial_count
    start=time.perf_counter()
    converged=sampler.run(n_like_max=args.calls,n_eff=args.target_ess,timeout=args.timeout,verbose=True)
    elapsed=time.perf_counter()-start
    best=max(samples,key=lambda r:r['log_likelihood'])
    summary=dict(n_calls=len(samples),requested_cap=args.calls,sampling_seconds=elapsed,
        converged=bool(converged),target_ess=args.target_ess,ess=float(sampler.n_eff),
        resumed_from=str(args.resume_from) if args.resume_from else None,
        initial_count=initial_count,new_calls=len(samples)-initial_count,
        seed_sigmas=cache.seed.tolist(),seed_log_likelihood=cache(cache.seed),
        best=best,parity=parity,validation=str(args.validation),
        status='bounded four-parameter recovery, not a full cluster refit',
        caveat='Cached fixed-shape single-plane likelihood; timing is not a general cluster benchmark')
    assert sampler.n_like==len(samples)
    if converged:
        points,log_weights,log_likelihoods=sampler.posterior()
        np.savez(out/'posterior.npz',points=points,log_weights=log_weights,log_likelihoods=log_likelihoods)
    (out/'evaluations.json').write_text(json.dumps(samples)+'\n')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
