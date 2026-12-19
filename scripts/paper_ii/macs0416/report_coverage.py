"""
MACS J0416 varying-parameter coverage report
===========================================

__Contents__
- Evidence: Preserve posterior/prior probes and expanded-start checks.
- Figure: Show why the smaller starting grids were insufficient.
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
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    root=Path('output/paper_ii/macs0416/varying_coverage_v1')
    records=json.loads((root/'summary.json').read_text())
    expanded=[json.loads(p.read_text()) for p in sorted(root.glob('*_expanded.json'))]
    summary=dict(probes=records,expanded=[{k:v for k,v in r.items() if k!='roots_49'} for r in expanded],
        scope='Finite probes of four posterior draws, four full-prior draws and the seed; no whole-prior completeness proof')
    (args.output/'coverage.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(len(records))
    ax.scatter(x,[max(1e-8,r['single_nine_max_residual_difference']) for r in records],label='One vs nine starts',s=50)
    ax.scatter(x,[max(1e-8,r['five_nine_max_residual_difference']) for r in records],label='Five vs nine starts',marker='s',s=50)
    names=[r['name'] for r in records]
    ax.scatter([names.index(r['name']) for r in expanded],
        [max(1e-8,r['max_residual_difference']) for r in expanded],label='25 vs 49 starts',marker='^',s=70)
    ax.axhline(.02,color='0.5',ls='--',label='0.02 arcsec audit threshold')
    ax.set(yscale='log',ylabel='Largest per-image residual difference (arcsec)',
        title='MACS J0416: root-search stability as mass parameters vary',xticks=x,xticklabels=names)
    ax.tick_params(axis='x',rotation=35)
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(args.output/'coverage.png',dpi=180); plt.close(fig)


if __name__=='__main__':
    main()
