"""
MACS J0416 dataset visualization review
======================================

Plot observed positions, errors, redshifts and member catalogue coordinates only.
No model, tracer, solver or likelihood is constructed.

__Contents__
- Native plot: Exercise the current PyAutoLens cluster dataset visualization unchanged.
- Overview: Show catalogue redshifts and observed member positions.
- Atlas: Preserve actual image IDs and uncertainties in readable family panels.

API reference: PyAutoLens:autolens/cluster/plot/cluster_plots.py.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import autolens.plot as aplt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    root = Path('dataset/paper_ii/macs0416')
    data = json.loads((root/'prepared.json').read_text())
    families = data['families']
    names = sorted(families, key=lambda s: tuple(map(int, s.split('.'))))
    positions = [np.array([(r['y'], r['x']) for r in families[n]]) for n in names]
    ra0, dec0 = data['reference_ra_dec']
    members = np.loadtxt(root/'raw/CM_cat_MACSJ0416.cat')
    mx = -(members[:, 1]-ra0)*3600*np.cos(np.deg2rad(dec0))
    my = (members[:, 2]-dec0)*3600

    """__Native plot__ — retain defaults to expose real scaling/readability problems."""
    aplt.subplot_cluster_dataset(positions_list=positions,
        centres=np.column_stack([my, mx]), title='MACS J0416 — current cluster dataset plot',
        output_path=str(out), output_filename='01_native_cluster_dataset', output_format='png')
    plt.close('all')
    (out/'native_source_index.json').write_text(json.dumps(dict(enumerate(names)), indent=2)+'\n')

    """__Overview__ — observed member positions, never fitted halo centres."""
    rows = [r for n in names for r in families[n]]
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(mx, my, marker='+', c='0.65', s=22, lw=.7, label='Member catalogue')
    for p in positions:
        ax.plot(p[:,1], p[:,0], color='0.85', lw=.5, zorder=0)
    points = ax.scatter([r['x'] for r in rows], [r['y'] for r in rows],
        c=[r['redshift'] for r in rows], cmap='viridis', s=24, edgecolors='white', linewidths=.25)
    fig.colorbar(points, ax=ax, shrink=.8, label='Spectroscopic source redshift')
    ax.set(xlabel='West offset (arcsec)', ylabel='North offset (arcsec)',
           title='MACS J0416 | 237 observed images · 88 knot families',
           xlim=(-55,65), ylim=(-85,45))
    ax.set_aspect('equal')
    ax.legend(loc='lower left')
    fig.text(.12,.035,'Lines associate images of the same knot; no lens model or image background.',fontsize=9)
    fig.savefig(out/'02_observed_catalogue.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

    """__Atlas__ — small multiples keep 88 families distinguishable without 88 colours."""
    pages=[]
    for start in range(0,len(names),8):
        fig, axes = plt.subplots(2,4,figsize=(16,9))
        subset=names[start:start+8]
        for ax, name in zip(axes.flat, subset):
            rows=families[name]
            x=np.array([r['x'] for r in rows]); y=np.array([r['y'] for r in rows])
            sigma=np.array([r['sigma'] for r in rows])
            ax.scatter(mx,my,c='0.85',s=8,marker='+',zorder=0)
            ax.plot(x,y,c='0.8',lw=.7,zorder=0)
            ax.errorbar(x,y,xerr=sigma,yerr=sigma,fmt='o',ms=4,color='#0072B2',capsize=2,lw=.8)
            for j,r in enumerate(rows):
                dx = -8 if r['x'] > np.mean(x) else 8
                dy = 12*(j-(len(rows)-1)/2)
                ax.annotate(r['id'],(r['x'],r['y']),xytext=(dx,dy),
                    textcoords='offset points',fontsize=8,
                    ha='right' if dx < 0 else 'left',
                    arrowprops=dict(arrowstyle='-',color='0.5',lw=.5))
            span=max(np.ptp(x),np.ptp(y),3.)*1.2+4.
            cx=(x.max()+x.min())/2; cy=(y.max()+y.min())/2
            ax.set(xlim=(cx-span/2,cx+span/2),ylim=(cy-span/2,cy+span/2),
                   title=f"Family {name} | z={rows[0]['redshift']:.3f}",
                   xlabel='West (arcsec)',ylabel='North (arcsec)')
            ax.set_aspect('equal')
            ax.tick_params(labelsize=8)
        for ax in list(axes.flat)[len(subset):]:
            ax.set_visible(False)
        fig.suptitle('MACS J0416 — observed image families (adopted catalogue position errors)',fontsize=16)
        fig.tight_layout(rect=(0,0,1,.95))
        filename=f'families_{start//8+1:02d}.png'
        fig.savefig(out/filename,dpi=160)
        plt.close(fig)
        pages.append(filename)
    cards=['01_native_cluster_dataset.png','02_observed_catalogue.png']+pages
    html='<!doctype html><meta charset="utf-8"><title>MACS J0416 dataset review</title><style>body{font:17px system-ui;max-width:1400px;margin:32px auto;padding:0 24px;background:#f5f5f5}img{width:100%;background:white}section{margin:36px 0}a{color:#17609b}</style><h1>MACS J0416: dataset-only review</h1><p>237 observed images, 88 knot families. No modelling. No Hubble image is loaded. First: unchanged library defaults; then catalogue overview and labelled family atlas.</p>'
    html+='<p><strong>Initial assessment:</strong> the native plot has an oversized 88-entry legend, repeating eight-colour palette, generic source indices and oversized member markers. The overview and atlas are review aids written in this workspace, not library fixes. Imaging overlays, WCS alignment and arc visibility still require a Hubble image. Error bars show the adopted catalogue errors, not a newly estimated astrometric precision.</p>'
    html+=''.join(f'<section><h2>{name}</h2><a href="{name}"><img loading="lazy" src="{name}"></a></section>' for name in cards)
    (out/'index.html').write_text(html)
    print(f'{len(cards)} plots saved to {out.resolve()}')


if __name__=='__main__':
    main()
