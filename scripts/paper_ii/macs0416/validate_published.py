"""
Validate the published MACS J0416 model
======================================

__Contents__
- Reference: Read authors' rounded per-image residuals, excluding family totals.
- Prediction: Solve all families with the unchanged library and published mass seed.
- Comparison: Record every observed image, nearest prediction and ambiguous match.

Reference: PyAutoLens:autolens/point/fit/positions/image/abstract.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision',type=float,default=.005)
    parser.add_argument('--tag',default='published_all_v1')
    args=parser.parse_args()
    import autolens as al
    from model import model_from, ObservedImageFit
    root=Path('dataset/paper_ii/macs0416')
    prepared=json.loads((root/'prepared.json').read_text())
    reference={}
    for line in (root/'raw/chires.dat').read_text().splitlines():
        row=line.split()
        if len(row)==13 and row[0].isdigit() and row[3]=='1' and row[10]!='N/A':
            reference[row[1]]=dict(rms=float(row[9]),dx=float(row[10]),dy=float(row[11]))
    assert len(reference)==237
    model=model_from(prepared)
    instance=model.instance_from_prior_medians()
    solver=al.PointSolver.for_grid(grid=al.Grid2D.uniform(shape_native=(120,110),
        pixel_scales=1.,origin=(-20.,5.)),pixel_scale_precision=args.precision,magnification_threshold=.1)
    out=Path('output/paper_ii/macs0416/validation')/args.tag
    out.mkdir(parents=True,exist_ok=True)
    settings=dict(precision=args.precision,prepared_sha256=hashlib.sha256((root/'prepared.json').read_bytes()).hexdigest(),
        objective='Jacobian solved source centre; observed-only nearest image residual',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    setting_path=out/'settings.json'
    if setting_path.exists():
        assert json.loads(setting_path.read_text())==settings, 'Use a new tag after changing inputs/settings/script'
    else:
        setting_path.write_text(json.dumps(settings,indent=2)+'\n')
    families=[]
    for family,rows in prepared['families'].items():
        receipt=out/(family+'.json')
        if receipt.exists():
            families.append(json.loads(receipt.read_text()))
            continue
        start=time.perf_counter()
        dataset=al.PointDataset(name='point_'+family.replace('.','_'),
            positions=[(r['y'],r['x']) for r in rows],positions_noise_map=[r['sigma'] for r in rows])
        analysis=al.AnalysisPoint(dataset=dataset,solver=solver,fit_positions_cls=ObservedImageFit,
            cosmology=al.cosmo.FlatLambdaCDM(**prepared['cosmology']),use_jax=False)
        fit=analysis.fit_from(instance).positions
        predicted=np.asarray(fit.model_data.array)
        predicted=predicted[np.isfinite(predicted).all(axis=1)]
        observed=np.asarray(dataset.positions.array)
        if not len(predicted):
            raise RuntimeError(f'No images found for family {family}')
        distances=np.linalg.norm(observed[:,None,:]-predicted[None,:,:],axis=2)
        nearest=distances.argmin(axis=1)
        images=[]
        for index,row in enumerate(rows):
            images.append(dict(id=row['id'],observed_yx=observed[index].tolist(),
                predicted_yx=predicted[nearest[index]].tolist(),
                residual_arcsec=float(distances[index,nearest[index]]),
                literature_residual_arcsec=reference[row['id']]['rms'],
                literature_dx_dy=[reference[row['id']]['dx'],reference[row['id']]['dy']],
                sigma_arcsec=row['sigma']))
        record=dict(family=family,images=images,predicted_yx=predicted.tolist(),
            duplicate_nearest_match=len(set(nearest))<len(rows),seconds=time.perf_counter()-start)
        receipt.write_text(json.dumps(record,indent=2)+'\n')
        families.append(record)
        print(f'{len(families)}/88 family {family}: max residual {distances.min(axis=1).max():.4f} arcsec; duplicate={record["duplicate_nearest_match"]}',flush=True)
    images=[i for f in families for i in f['images']]
    residual=np.array([i['residual_arcsec'] for i in images])
    literature=np.array([i['literature_residual_arcsec'] for i in images])
    summary=dict(n_images=len(images),n_families=len(families),
        rms_arcsec=float(np.sqrt(np.mean(residual**2))),
        literature_rounded_rms_arcsec=float(np.sqrt(np.mean(literature**2))),
        median_absolute_residual_difference_arcsec=float(np.median(abs(residual-literature))),
        max_absolute_residual_difference_arcsec=float(np.max(abs(residual-literature))),
        duplicate_families=[f['family'] for f in families if f['duplicate_nearest_match']],
        worst_images=sorted(images,key=lambda i:abs(i['residual_arcsec']-i['literature_residual_arcsec']),reverse=True)[:12],
        settings=settings)
    assert len(images)==237 and len(families)==88
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
