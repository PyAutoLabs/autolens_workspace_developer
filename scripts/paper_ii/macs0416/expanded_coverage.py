"""
Expanded starting-grid coverage checks
======================================

__Contents__
- Nested starts: Compare 13, 25 and 49 local starting offsets.
- Variation: Check wide-prior cases that defeated small starting sets.
"""
import json
from pathlib import Path
import time
import numpy as np
from image_engine import ImageEngine
from model import model_from

DENSE25=[(y,x) for y in np.linspace(-1,1,5) for x in np.linspace(-1,1,5)]
DENSE49=[(y,x) for y in np.linspace(-1.5,1.5,7) for x in np.linspace(-1.5,1.5,7)]


def main():
    p=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    engine=ImageEngine(p,model_from(p).instance_from_prior_medians())
    root=Path('output/paper_ii/macs0416/varying_coverage_v1')
    for name in ['prior_0','prior_1','prior_2','prior_3','posterior_0']:
        record=json.loads((root/(name+'.json')).read_text())
        start=time.perf_counter()
        a=engine.solve(record['sigmas'],offsets=DENSE25)
        b=engine.solve(record['sigmas'],offsets=DENSE49)
        result=dict(name=name,sigmas=record['sigmas'],seconds=time.perf_counter()-start,
            max_residual_difference=float(np.max(abs(a['residuals']-b['residuals']))),
            logl_difference=a['log_likelihood']-b['log_likelihood'],
            logl_25=a['log_likelihood'],logl_49=b['log_likelihood'],
            no_image_families=b['no_image_families'],
            roots_49={n:v.tolist() for n,v in b['roots'].items()})
        (root/(name+'_expanded.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='roots_49'}),flush=True)


if __name__=='__main__':
    main()
