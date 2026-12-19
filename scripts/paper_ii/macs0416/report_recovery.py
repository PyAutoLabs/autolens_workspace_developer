"""
MACS J0416 restricted posterior review
======================================

__Contents__
- Posterior: Summarize weighted samples from the completed bounded continuation.
- Figure: Show conditional halo-dispersion posteriors relative to the literature seed.

These uncertainties condition on all other mass parameters being fixed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    summary=json.loads((args.run/'summary.json').read_text())
    assert summary['converged'], 'Posterior report requires sampler stopping criteria'
    samples=np.load(args.run/'posterior.npz')
    points=samples['points']; logw=samples['log_weights']
    weights=np.exp(logw-logw.max()); weights/=weights.sum()
    seed=np.array(summary['seed_sigmas'])
    offset=(points/seed-1)*100
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    rows=[]
    for i,ax in enumerate(axes.flat):
        order=np.argsort(points[:,i]); cdf=np.cumsum(weights[order])-.5*weights[order]
        quant=np.interp([.16,.5,.84],cdf,points[order,i])
        rows.append(dict(halo=i+1,seed_km_s=float(seed[i]),quantiles_16_50_84_km_s=quant.tolist(),
            probability_in_outer_tenth_of_prior=float(weights[np.abs(offset[:,i])>4].sum())))
        ax.hist(offset[:,i],bins=np.linspace(-5,5,51),weights=weights,color='#0072B2',alpha=.8)
        ax.axvline(0,color='black',ls='--',label='Published seed')
        ax.set(xlabel='Dispersion shift from published seed (%)',ylabel='Posterior probability per bin',
            title=f'Halo {i+1}: median {quant[1]:.2f} km/s',xlim=(-5,5))
    axes[0,0].legend()
    fig.suptitle('MACS J0416 — four free dispersions; all other mass parameters fixed',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(args.output/'conditional_posterior.png',dpi=180)
    plt.close(fig)
    mean=np.sum(points*weights[:,None],axis=0)
    covariance=np.einsum('n,ni,nj->ij',weights,points-mean,points-mean)
    std=np.sqrt(np.diag(covariance))
    report=dict(halos=rows,correlation=(covariance/std[:,None]/std[None,:]).tolist(),
        effective_sample_size=float(1/np.sum(weights**2)),sampler_summary=summary,
        caveat='Conditional restricted posterior; not full cluster uncertainties or an independent-run convergence check')
    (args.output/'posterior_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
