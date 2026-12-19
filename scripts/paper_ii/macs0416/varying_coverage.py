"""
MACS J0416 image-solver coverage under parameter variation
=========================================================

__Contents__
- Draws: Reproducible posterior and full-prior parameter probes.
- Seeds: Compare observed-only, five-start and wider nine-start root searches.
- Gate: Save every per-image discrepancy; never silently drop failed roots.
"""
import json
from pathlib import Path
import time
import numpy as np
from model import model_from
from image_engine import ImageEngine

FIVE=[(0.,0.),(.5,0.),(-.5,0.),(0.,.5),(0.,-.5)]
NINE=[(y,x) for y in (-1.,0.,1.) for x in (-1.,0.,1.)]


def main():
    p=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    engine=ImageEngine(p,model_from(p).instance_from_prior_medians())
    posterior=np.load('output/paper_ii/macs0416/recovery/continued_recovery_v1/posterior.npz')
    weights=np.exp(posterior['log_weights']-posterior['log_weights'].max()); weights/=weights.sum()
    rng=np.random.default_rng(416)
    indices=rng.choice(len(weights),size=4,replace=False,p=weights)
    draws=[('seed',engine.cache.seed)]+[(f'posterior_{i}',posterior['points'][j]) for i,j in enumerate(indices)]
    draws += [(f'prior_{i}',engine.cache.seed*(.95+.1*u)) for i,u in enumerate(rng.random((4,4)))]
    out=Path('output/paper_ii/macs0416/varying_coverage_v1'); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,sigmas in draws:
        start=time.perf_counter()
        results={label:engine.solve(sigmas,offsets=offsets) for label,offsets in [('single',[(0.,0.)]),('five',FIVE),('nine',NINE)]}
        record=dict(name=name,sigmas=sigmas.tolist(),seconds=time.perf_counter()-start,
            results={label:{k:v for k,v in result.items() if k not in ('roots','residuals')} for label,result in results.items()},
            five_nine_max_residual_difference=float(np.max(abs(results['five']['residuals']-results['nine']['residuals']))),
            five_nine_logl_difference=results['five']['log_likelihood']-results['nine']['log_likelihood'],
            single_nine_max_residual_difference=float(np.max(abs(results['single']['residuals']-results['nine']['residuals']))))
        # Keep candidate roots for independent library-triangle checks.
        record['nine_roots']={n:v.tolist() for n,v in results['nine']['roots'].items()}
        (out/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        records.append(record)
        print(json.dumps({k:v for k,v in record.items() if k!='nine_roots'}),flush=True)
    (out/'summary.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='nine_roots'} for r in records],indent=2)+'\n')


if __name__=='__main__':
    main()
