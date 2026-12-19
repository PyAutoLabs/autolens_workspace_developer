"""
Collect MACS J0416 solver configuration evidence
================================================

__Contents__
- Baseline: Compare every original solver result with the same-source local roots.
- Alternatives: Find tested configurations that cover missing observed branches.
- Receipt: Record seed-only coverage; do not imply completeness across priors.
"""
import json
from pathlib import Path
import numpy as np


def main():
    root=Path('output/paper_ii/macs0416')
    prepared=json.loads(Path('dataset/paper_ii/macs0416/prepared.json').read_text())
    reference=json.loads((root/'validation/local_refinement_v1/library_solved_centres.json').read_text())
    families=[]
    for name,rows in prepared['families'].items():
        baseline=json.loads((root/'validation/published_all_v1'/f'{name}.json').read_text())
        ids={r['id'] for r in rows}
        refs=[r for r in reference['images'] if r['id'] in ids]
        target=np.array([r['predicted_yx'] for r in refs]); predicted=np.array(baseline['predicted_yx'])
        distance=np.linalg.norm(target[:,None]-predicted[None,:],axis=2).min(axis=1)
        missing=[r['id'] for r,d in zip(refs,distance) if d>.02]
        tests=[]
        if missing:
            for path in sorted((root/'solver_sweep').glob(f'*/{name}.json')):
                result=json.loads(path.read_text())
                if result.get('probe'):
                    continue
                tests.append(dict(path=str(path),**{k:v for k,v in result.items() if k!='predicted_yx'}))
        passing=[r for r in tests if not r['missing_ids']]
        families.append(dict(family=name,baseline_missing_ids=missing,tests=tests,
            seed_coverage_passed=not missing or bool(passing)))
    report=dict(n_images=237,n_families=88,
        baseline_failing_families=[r['family'] for r in families if r['baseline_missing_ids']],
        remaining_failing_families=[r['family'] for r in families if not r['seed_coverage_passed']],
        families=families,
        scope='Known image roots at the published mass seed and library-solved source centres only; not whole-prior or extra-image completeness')
    (root/'solver_sweep/coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='families'},indent=2))


if __name__=='__main__':
    main()
