"""
Observed-image refinement for MACS J0416 validation
==================================================

__Contents__
- Reference: Recover shared source centres from rounded literature predictions.
- Refinement: Solve the lens equation near each observed image using library fields.
- Audit: Compare all residuals and report root failures and duplicate solutions.

This is a local validation of known images, not a global search for additional images.
"""
import json
import argparse
from pathlib import Path
import numpy as np
import autolens as al
import autogalaxy as ag
from model import model_from
from recovery import CachedLikelihood


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recovery',type=Path)
    parser.add_argument('--tag')
    args=parser.parse_args()
    p=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    instance=model_from(p).instance_from_prior_medians()
    cache=CachedLikelihood(p,instance)
    if args.recovery:
        sigmas=json.loads(args.recovery.read_text())['best']['sigmas']
        for i,sigma in enumerate(sigmas):
            row=p['components'][i]
            getattr(instance.galaxies,f'lens_{i:03d}').mass=al.mp.dPIEMass(
                centre=(row['y_centre'],row['x_centre']),ellipticity=row['ellipticite'],
                angle_pos=row['angle_pos'],sigma=sigma,r_core=row['core_radius'],
                r_cut=row['cut_radius'],redshift_object=row['z_lens'],redshift_source=6.629,
                **p['cosmology'])
    cosmology=al.cosmo.FlatLambdaCDM(**p['cosmology'])
    scale=np.array([cosmology.scaling_factor_between_redshifts_from(redshift_0=.396,redshift_1=r['redshift'],redshift_final=6.629) for r in cache.rows])
    tracer=al.Tracer(galaxies=[getattr(instance.galaxies,f'lens_{i:03d}') for i in range(222)]+[al.Galaxy(redshift=6.629)],cosmology=cosmology)
    calc=ag.LensCalc.from_tracer(tracer=tracer,use_multi_plane=False)
    def fields(theta):
        grid=al.Grid2DIrregular(values=theta)
        alpha=np.asarray(tracer.deflections_yx_2d_from(grid=grid).array)*scale[:,None]
        jac=np.moveaxis(np.asarray(calc.jacobian_from(grid=grid)),-1,0)[:,::-1,::-1]
        jac=np.eye(2)-(np.eye(2)-jac)*scale[:,None,None]
        return theta-alpha,jac
    def centres(theta, use_noise=False):
        beta,jac=fields(theta)
        inv=np.linalg.inv(jac)
        w=np.einsum('nji,njk->nik',inv,inv)
        if use_noise:
            w/=cache.sigma[:,None,None]**2
        return np.linalg.solve(cache.sum_groups(w),cache.sum_groups(np.einsum('nij,nj->ni',w,beta))[...,None])[...,0]
    reference={}
    for line in Path('dataset/paper_ii/macs0416/raw/chires.dat').read_text().splitlines():
        r=line.split()
        if len(r)==13 and r[0].isdigit() and r[3]=='1' and r[10]!='N/A':
            reference[r[1]]=dict(offset=[float(r[11]),-float(r[10])],rms=float(r[9]))
    offsets=np.array([reference[r['id']]['offset'] for r in cache.rows])
    ref_positions=cache.theta+offsets
    report={}
    out=Path('output/paper_ii/macs0416/validation')/(args.tag or ('recovered_local_v1' if args.recovery else 'local_refinement_v1'))
    out.mkdir(parents=True,exist_ok=True)
    modes=[('library_solved_centres',cache.theta,centres(cache.theta,use_noise=True))]
    if not args.recovery:
        modes.insert(0,('literature_centres',ref_positions,centres(ref_positions)))
    for mode,start,source in modes:
        target=source[cache.groups]
        theta=start.copy()
        for iteration in range(40):
            beta,jac=fields(theta)
            residual=beta-target
            error=np.linalg.norm(residual,axis=1)
            print(mode,iteration,'unconverged',int(np.sum(error>1e-7)),'max source error',float(error.max()),flush=True)
            if np.all(error<1e-7):
                break
            step=np.linalg.solve(jac,residual[...,None])[...,0]
            step*=np.minimum(1.,1./np.maximum(np.linalg.norm(step,axis=1),1e-30))[:,None]
            step[error<1e-7]=0.
            theta-=step
        beta,jac=fields(theta)
        error=np.linalg.norm(beta-target,axis=1)
        residual=np.linalg.norm(theta-cache.theta,axis=1)
        literature=np.array([reference[r['id']]['rms'] for r in cache.rows])
        duplicates=[]
        unexpected_duplicates=[]
        for i,name in enumerate(cache.names):
            positions=theta[cache.groups==i]
            dist=np.linalg.norm(positions[:,None]-positions[None,:],axis=2)
            np.fill_diagonal(dist,np.inf)
            if dist.min()<.005:
                duplicates.append(name)
                ref=ref_positions[cache.groups==i]
                ref_dist=np.linalg.norm(ref[:,None]-ref[None,:],axis=2)
                if np.any((dist<.005)&(ref_dist>.02)):
                    unexpected_duplicates.append(name)
        images=[dict(id=r['id'],predicted_yx=pos.tolist(),residual_arcsec=float(res),literature_residual_arcsec=float(lit),lens_equation_error=float(err)) for r,pos,res,lit,err in zip(cache.rows,theta,residual,literature,error)]
        summary=dict(n_images=237,n_families=88,rms_arcsec=float(np.sqrt(np.mean(residual**2))),
            literature_rounded_rms_arcsec=float(np.sqrt(np.mean(literature**2))),
            max_lens_equation_error=float(error.max()),failed_images=[r['id'] for r,e in zip(cache.rows,error) if e>1e-7],
            duplicate_families=duplicates,unexpected_duplicate_families=unexpected_duplicates,
            median_absolute_residual_difference_arcsec=float(np.median(abs(residual-literature))),
            max_absolute_residual_difference_arcsec=float(np.max(abs(residual-literature))),
            source_centres_yx=source.tolist(),images=images,
            caveat='Local roots near known images; not global image completeness. Literature centres are inferred from rounded published residuals.')
        (out/(mode+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
        report[mode]={k:v for k,v in summary.items() if k not in ('images','source_centres_yx')}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
