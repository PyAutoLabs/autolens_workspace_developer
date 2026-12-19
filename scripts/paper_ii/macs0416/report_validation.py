"""
MACS J0416 validation review figures
====================================

__Contents__
- Literature: Compare observed-image residuals with rounded published residuals.
- Recovery: Show the bounded sample's four halo velocity dispersions.

Reads completed receipts only; performs no fitting.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    root=Path('output/paper_ii/macs0416')
    validation=json.loads((root/'validation/local_refinement_v1/literature_centres.json').read_text())
    images=validation['images']
    literature=np.array([i['literature_residual_arcsec'] for i in images])
    ours=np.array([i['residual_arcsec'] for i in images])
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    axes[0].scatter(literature,ours,s=15,alpha=.7)
    limit=max(literature.max(),ours.max())*1.05
    axes[0].plot([0,limit],[0,limit],color='0.6',ls='--')
    axes[0].set(xlabel='Published residual (arcsec; rounded)',ylabel='PyAutoLens local-root residual (arcsec)',
                title='237 images, published mass model')
    axes[1].hist(ours-literature,bins=30,color='#0072B2')
    axes[1].set(xlabel='Residual-magnitude difference (arcsec)',ylabel='Images',title='Reference source centres inferred from rounded offsets')
    fig.tight_layout()
    fig.savefig(args.output/'residual_comparison.png',dpi=180)
    plt.close(fig)
    files={'literature_validation.json':root/'validation/local_refinement_v1/literature_centres.json',
           'source_centre_validation.json':root/'validation/local_refinement_v1/library_solved_centres.json',
           'global_solver_validation.json':root/'validation/published_all_v1/summary.json',
           'recovered_image_validation.json':root/'validation/recovered_local_v1/library_solved_centres.json',
           'recovery_summary.json':root/'recovery/bounded_recovery_v1/summary.json',
           'likelihood_parity.json':root/'recovery/bounded_recovery_v1/parity.json'}
    for name,path in files.items():
        shutil.copyfile(path,args.output/name)
    recovery=json.loads(files['recovery_summary.json'].read_text())
    fig,ax=plt.subplots(figsize=(8,4))
    seed=np.array(recovery['seed_sigmas']); best=np.array(recovery['best']['sigmas'])
    ax.scatter(range(1,5),seed,marker='s',s=60,label='Published seed')
    ax.scatter(range(1,5),best,marker='o',s=60,label='Best bounded pilot sample')
    ax.vlines(range(1,5),seed*.95,seed*1.05,color='0.7',label='±5% prior range')
    ax.set(xlabel='Diffuse halo',ylabel='Lenstool fiducial dispersion (km/s)',xticks=range(1,5),
           title='Four-parameter Nautilus diagnostic — no posterior uncertainty claim')
    ax.legend()
    fig.tight_layout(); fig.savefig(args.output/'recovery.png',dpi=180); plt.close(fig)
    print(args.output.resolve())


if __name__=='__main__':
    main()
