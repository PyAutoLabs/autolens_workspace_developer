"""
Audit MACS J0416 literature residual conventions
===============================================

__Contents__
- Coordinates: Reconstruct predicted positions from rounded published dx/dy.
- Ray tracing: Check whether those positions converge to a common source.

No source library changes. Residual vectors are only rounded to 0.01 arcsec.
"""
import json
from pathlib import Path
import numpy as np
import autolens as al
from model import model_from


def main():
    p=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    instance=model_from(p).instance_from_prior_medians()
    names=list(p['families']); rows=[r for rs in p['families'].values() for r in rs]
    groups=np.repeat(np.arange(88),[len(rs) for rs in p['families'].values()])
    reference={}
    for line in Path('dataset/paper_ii/macs0416/raw/chires.dat').read_text().splitlines():
        r=line.split()
        if len(r)==13 and r[0].isdigit() and r[3]=='1' and r[10]!='N/A':
            reference[r[1]]=[float(r[11]),float(r[10])]
    theta=np.array([(r['y'],r['x']) for r in rows]); delta=np.array([reference[r['id']] for r in rows])
    cosmology=al.cosmo.FlatLambdaCDM(**p['cosmology'])
    scale=np.array([cosmology.scaling_factor_between_redshifts_from(redshift_0=.396,redshift_1=r['redshift'],redshift_final=6.629) for r in rows])
    tracer=al.Tracer(galaxies=[getattr(instance.galaxies,f'lens_{i:03d}') for i in range(222)]+[al.Galaxy(redshift=6.629)],cosmology=cosmology)
    result={}
    variants={'observed':np.zeros_like(delta)}
    for swap in (False,True):
        for sy in (-1,1):
            for sx in (-1,1):
                variants[f'swap{swap}_sy{sy}_sx{sx}']=(delta[:,::-1] if swap else delta)*[sy,sx]
    for sign,offset in variants.items():
        positions=theta+offset
        beta=positions-np.asarray(tracer.deflections_yx_2d_from(grid=al.Grid2DIrregular(values=positions)).array)*scale[:,None]
        families=[]
        for i,name in enumerate(names):
            b=beta[groups==i]
            families.append(dict(family=name,centre=b.mean(axis=0).tolist(),source_rms=float(np.sqrt(np.mean(np.sum((b-b.mean(axis=0))**2,axis=1))))))
        result[str(sign)]=families
        print(sign,'median family source scatter',np.median([r['source_rms'] for r in families]),'max',max(r['source_rms'] for r in families),flush=True)
    out=Path('output/paper_ii/macs0416/validation/reference_audit.json')
    out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
