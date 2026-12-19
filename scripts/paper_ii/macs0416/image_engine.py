"""
Vectorized MACS J0416 image-plane fields
=======================================

__Contents__
- Fields: Evaluate unchanged library dPIE deflections with JAX across components.
- Coordinates: Preserve north/west positions and per-source distance scaling.

Fixed profile shapes and four variable dispersions only. No library source edits.
"""
from autolens import jax_wrapper
import jax
import jax.numpy as jnp
import numpy as np
import autolens as al
from recovery import CachedLikelihood


class ImageEngine:
    def __init__(self, prepared, instance):
        self.prepared=prepared
        self.cache=CachedLikelihood(prepared,instance)
        masses=[getattr(instance.galaxies,f'lens_{i:03d}').mass for i in range(222)]
        params=jnp.array([list(m.centre)+list(m.ell_comps)+[m.ra,m.rs,m.b0] for m in masses])
        cosmology=al.cosmo.FlatLambdaCDM(**prepared['cosmology'])
        self.scale=np.array([cosmology.scaling_factor_between_redshifts_from(
            redshift_0=.396,redshift_1=r['redshift'],redshift_final=6.629) for r in self.cache.rows])
        def one_profile(p,theta):
            mass=al.mp.dPIEMassB0(centre=(p[0],p[1]),ell_comps=(p[2],p[3]),ra=p[4],rs=p[5],b0=p[6])
            values=mass.deflections_yx_2d_from(grid=al.Grid2DIrregular(values=theta,xp=jnp),xp=jnp)
            return values.array if hasattr(values,'array') else values
        def deflections(theta,sigmas):
            amplitudes=jnp.ones(222).at[:4].set((sigmas/jnp.asarray(self.cache.seed))**2)
            return jnp.einsum('m,mni->ni',amplitudes,jax.vmap(one_profile,in_axes=(0,None))(params,theta))
        self.deflections=jax.jit(deflections)
        # Central finite differences use the same actual library deflection function.
        def fields(theta,sigmas,scales):
            alpha=deflections(theta,sigmas)*scales[:,None]
            step=1e-5
            dy=(deflections(theta+jnp.array([step,0.]),sigmas)-deflections(theta-jnp.array([step,0.]),sigmas))/(2*step)
            dx=(deflections(theta+jnp.array([0.,step]),sigmas)-deflections(theta-jnp.array([0.,step]),sigmas))/(2*step)
            jac=jnp.eye(2)-jnp.stack([dy,dx],axis=-1)*scales[:,None,None]
            return theta-alpha,jac
        self.fields=jax.jit(fields)

    def centres(self, sigmas):
        weights=np.r_[1.,(np.asarray(sigmas)/self.cache.seed)**2]
        beta=self.cache.theta-np.einsum('b,bni->ni',weights,self.cache.alpha)
        jac=np.eye(2)-np.einsum('b,bnij->nij',weights,self.cache.hessian)
        inv=np.linalg.inv(jac)
        w=np.einsum('nji,njk->nik',inv,inv)/self.cache.sigma[:,None,None]**2
        return np.linalg.solve(self.cache.sum_groups(w),self.cache.sum_groups(
            np.einsum('nij,nj->ni',w,beta))[...,None])[...,0]

    def solve(self,sigmas,offsets=((0.,0.),),max_steps=40):
        sigmas=np.asarray(sigmas,dtype=float)
        centres=self.centres(sigmas)
        nstart=len(offsets)
        theta=np.concatenate([self.cache.theta+offset for offset in offsets])
        scales=np.tile(self.scale,nstart)
        groups=np.tile(self.cache.groups,nstart)
        target=centres[groups]
        # A compiled loop avoids Python dispatch for every Newton iteration.
        if not hasattr(self,'_solve'):
            def iterate(theta,sigmas,scales,target,max_steps):
                def condition(state):
                    k,x,error=state
                    return (k<max_steps)&jnp.any(error>1e-7)
                def body(state):
                    k,x,_=state
                    beta,jac=self.fields(x,sigmas,scales)
                    error=jnp.linalg.norm(beta-target,axis=1)
                    step=jnp.linalg.solve(jac,(beta-target)[...,None])[...,0]
                    step=jnp.nan_to_num(step)
                    step*=jnp.minimum(1.,1./jnp.maximum(jnp.linalg.norm(step,axis=1),1e-30))[:,None]
                    step=jnp.where((error>1e-7)[:,None],step,0.)
                    return k+1,x-step,error
                return jax.lax.while_loop(condition,body,(0,theta,jnp.full(theta.shape[0],jnp.inf)))[1]
            self._solve=jax.jit(iterate)
        theta=np.asarray(self._solve(jnp.asarray(theta),jnp.asarray(sigmas),jnp.asarray(scales),jnp.asarray(target),max_steps))
        beta,jac=self.fields(theta,sigmas,scales)
        error=np.linalg.norm(np.asarray(beta)-target,axis=1)
        mu=1./np.linalg.det(np.asarray(jac))
        valid=np.isfinite(theta).all(axis=1)&(error<1e-7)&(np.abs(mu)>=.1)
        residual=np.full(237,1e4)
        roots={}
        for i,name in enumerate(self.cache.names):
            candidates=theta[valid&(groups==i)]
            roots[name]=candidates
            if len(candidates):
                obs=self.cache.theta[self.cache.groups==i]
                residual[self.cache.groups==i]=np.linalg.norm(obs[:,None]-candidates[None,:],axis=2).min(axis=1)
        # Match the existing image-pair fit's model-independent noise normalization.
        logl=-.5*(np.sum((residual/self.cache.sigma)**2)+np.log(2*np.pi*self.cache.sigma**2).sum())
        return dict(log_likelihood=float(logl),residuals=residual,roots=roots,
            n_failed_starts=int((~valid).sum()),no_image_families=[n for n,v in roots.items() if not len(v)],
            rms_arcsec=float(np.sqrt(np.mean(residual**2))))

    def global_fallback(self,sigmas,result):
        """Use the unchanged global solver when local starts find no image for a family.

        A local search failure must not silently turn into a missing-image penalty.
        If the full-field search also fails, stop for a coverage investigation.
        """
        if not result['no_image_families']:
            result['fallback_families']=[]
            return result
        from model import model_from, ObservedImageFit
        instance=model_from(self.prepared).instance_from_prior_medians()
        for i,sigma in enumerate(sigmas):
            row=self.prepared['components'][i]
            getattr(instance.galaxies,f'lens_{i:03d}').mass=al.mp.dPIEMass(
                centre=(row['y_centre'],row['x_centre']),ellipticity=row['ellipticite'],
                angle_pos=row['angle_pos'],sigma=float(sigma),r_core=row['core_radius'],
                r_cut=row['cut_radius'],redshift_object=row['z_lens'],redshift_source=6.629,
                **self.prepared['cosmology'])
        solver=al.PointSolver.for_grid(grid=al.Grid2D.uniform(shape_native=(240,220),
            pixel_scales=.5,origin=(-20.,5.)),pixel_scale_precision=.005,magnification_threshold=.1)
        centres=self.centres(sigmas)
        fallback=list(result['no_image_families'])
        for name in fallback:
            i=self.cache.names.index(name); rows=self.prepared['families'][name]
            dataset=al.PointDataset(name='point_'+name.replace('.','_'),
                positions=[(r['y'],r['x']) for r in rows],positions_noise_map=[r['sigma'] for r in rows])
            analysis=al.AnalysisPoint(dataset=dataset,solver=solver,fit_positions_cls=ObservedImageFit,
                cosmology=al.cosmo.FlatLambdaCDM(**self.prepared['cosmology']),use_jax=False)
            fit=analysis.fit_from(instance).positions
            positions=np.asarray(solver.solve(tracer=fit.tracer,source_plane_coordinate=centres[i],
                plane_redshift=rows[0]['redshift'],remove_infinities=False).array).reshape(-1,2)
            positions=positions[np.isfinite(positions).all(axis=1)]
            if not len(positions):
                raise RuntimeError(f'No global images for family {name}; coverage requires review')
            scales=np.full(len(positions),self.scale[np.flatnonzero(self.cache.groups==i)[0]])
            target=np.repeat(centres[i][None,:],len(positions),axis=0)
            positions=np.asarray(self._solve(jnp.asarray(positions),jnp.asarray(sigmas),
                jnp.asarray(scales),jnp.asarray(target),40))
            beta,jac=self.fields(positions,np.asarray(sigmas),scales)
            valid=(np.linalg.norm(np.asarray(beta)-target,axis=1)<1e-7)&(np.abs(1./np.linalg.det(np.asarray(jac)))>=.1)
            positions=positions[valid]
            if not len(positions):
                raise RuntimeError(f'Global candidates fail lens equation for {name}')
            result['roots'][name]=positions
            obs=self.cache.theta[self.cache.groups==i]
            result['residuals'][self.cache.groups==i]=np.linalg.norm(obs[:,None]-positions[None,:],axis=2).min(axis=1)
        result['no_image_families']=[]
        result['fallback_families']=fallback
        result['log_likelihood']=float(-.5*(np.sum((result['residuals']/self.cache.sigma)**2)+np.log(2*np.pi*self.cache.sigma**2).sum()))
        result['rms_arcsec']=float(np.sqrt(np.mean(result['residuals']**2)))
        return result


if __name__=='__main__':
    import json,time
    from pathlib import Path
    from model import model_from
    p=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    e=ImageEngine(p,model_from(p).instance_from_prior_medians())
    start=time.perf_counter()
    beta,jac=e.fields(e.cache.theta,e.cache.seed,e.scale)
    beta=np.asarray(beta); jac=np.asarray(jac)
    expected=e.cache.theta-e.cache.alpha.sum(axis=0)
    print('compile/evaluation seconds',time.perf_counter()-start,flush=True)
    print('deflection max difference',np.max(abs(beta-expected)),flush=True)
    assert np.max(abs(beta-expected))<1e-8
    assert np.isfinite(jac).all()
