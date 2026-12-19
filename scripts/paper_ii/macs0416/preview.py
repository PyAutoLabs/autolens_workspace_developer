"""
MACS J0416 catalogue preview
===========================

__Contents__
- Cross-check: Compare original image positions with the CDS publication table.
- Figure: Show image constraints and published mass-component centres.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('output/paper_ii/macs0416/preview'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path('dataset/paper_ii/macs0416')
    data = json.loads((root/'prepared.json').read_text())
    rows = [r for family in data['families'].values() for r in family]
    """__Cross-check__ — the authors' higher-precision catalogue drives the fit."""
    cds = {}
    table = root/'raw/images_harvard.tsv'
    if table.exists():
        for line in table.read_text().splitlines():
            fields = [v.strip() for v in line.split('\t')]
            if len(fields) == 6 and fields[0].isdigit():
                cds[fields[1]] = dict(ra=float(fields[3]), dec=float(fields[4]),
                                     z=float(fields[5]), comment=fields[2])
    report = dict(images=len(rows), families=len(data['families']),
                  mass_components=len(data['components']),
                  redshift_range=[min(r['redshift'] for r in rows), max(r['redshift'] for r in rows)],
                  catalogue_sigma_arcsec=sorted({r['sigma'] for r in rows}))
    if cds:
        assert set(cds) == {r['id'] for r in rows}
        offsets = [3600*np.hypot((r['ra']-cds[r['id']]['ra'])*np.cos(np.deg2rad(r['dec'])),
                                r['dec']-cds[r['id']]['dec']) for r in rows]
        assert max(offsets) < 0.01
        assert all(abs(r['redshift']-cds[r['id']]['z']) < 0.0011 for r in rows)
        report['cds_max_offset_arcsec'] = max(offsets)
        report['cds_comments'] = {key:value['comment'] for key,value in cds.items()}
    """__Figure__ — catalogue view, not a reconstructed image or completed fit."""
    fig, ax = plt.subplots(figsize=(8, 8))
    for family in data['families'].values():
        ax.plot([r['x'] for r in family], [r['y'] for r in family], color='0.8', lw=0.5, zorder=0)
    members = data['components'][10:]
    ax.scatter([r['x_centre'] for r in members], [r['y_centre'] for r in members],
               s=10, color='0.65', marker='+', label='Published member mass centres')
    halos = data['components'][:4]
    ax.scatter([r['x_centre'] for r in halos], [r['y_centre'] for r in halos],
               s=140, facecolors='none', edgecolors='black', marker='s', label='Diffuse dark-matter halos')
    points = ax.scatter([r['x'] for r in rows], [r['y'] for r in rows],
                        c=[r['redshift'] for r in rows], s=22, cmap='viridis')
    fig.colorbar(points, ax=ax, label='Source redshift')
    ax.set(xlabel='West offset (arcsec)', ylabel='North offset (arcsec)',
           title='MACS J0416: 237 images, 88 source families', xlim=(-55,65), ylim=(-85,45))
    ax.set_aspect('equal')
    ax.legend(loc='lower left', fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output/'catalogue.png', dpi=180)
    plt.close(fig)
    (args.output/'catalogue_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'cds_comments'}, indent=2))


if __name__ == '__main__':
    main()
