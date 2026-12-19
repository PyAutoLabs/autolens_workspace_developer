"""
MACS J0416 published constraints
==============================

__Contents__
- Acquisition: Preserve the authors' original files with SHA256 receipts.
- Preparation: Keep separate knots as separate source families in a west/north frame.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

ROOT = Path('dataset/paper_ii/macs0416')
BASE = 'https://www.fe.infn.it/astro/lensing/M0416_Bergamini22/'
FILES = ('best.par', 'bestopt.par', 'obs_arcs.cat', 'chires.dat',
         'CM_cat_MACSJ0416.cat', 'Bergamini22_MACS0416.par',
         'Bergamini22_MACS0416_README.txt')

SOURCES = {name: BASE + name for name in FILES}
SOURCES['images_harvard.tsv'] = ('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?'
    '-source=J%2FA%2BA%2F674%2FA79%2Ftablea1&-out.all=1&-out.max=unlimited')


def prepare(download=False):
    """__Acquisition__ — preserve the published model, not an inferred scaling law."""
    raw = ROOT / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if download:
            with urlopen(url, timeout=60) as response:
                content = response.read()
            (raw / name).write_bytes(content)
    receipts = {name: dict(url=url,
        sha256=hashlib.sha256((raw / name).read_bytes()).hexdigest()) for name, url in SOURCES.items()}
    text = (raw / 'best.par').read_text()
    reference = re.search(r'reference\s+3\s+([\d.]+)\s+([-\d.]+)', text)
    ra0, dec0 = map(float, reference.groups())
    import numpy as np
    components = []
    for label, block in re.findall(r'potentiel\s+(\S+)\s*\n(.*?)\bend\b', text, re.S):
        values = {row[0]: float(row[1]) for line in block.splitlines()
                  if len(row := line.split()) == 2}
        assert values['profil'] == 81
        assert 0 <= values['core_radius'] < values['cut_radius']
        components.append(dict(label=label, **values))
    families = defaultdict(list)
    for line in (raw / 'obs_arcs.cat').read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        ident, ra, dec, a, b, angle, z, mag = line.split()
        match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)[a-z]', ident)
        if not match:
            raise ValueError(f'Unrecognized image ID: {ident}')
        if float(a) != float(b):
            raise ValueError('Anisotropic positional errors need explicit support')
        families[match[1]].append(dict(id=ident, ra=float(ra), dec=float(dec),
            y=(float(dec)-dec0)*3600,
            x=-(float(ra)-ra0)*np.cos(np.deg2rad(dec0))*3600,
            sigma=float(a), redshift=float(z)))
    for rows in families.values():
        assert len(rows) >= 2 and len({r['redshift'] for r in rows}) == 1
    assert len(components) == 222
    assert len(families) == 88
    assert sum(map(len, families.values())) == 237
    assert len({r['id'] for rows in families.values() for r in rows}) == 237
    prepared = dict(reference_ra_dec=[ra0, dec0], frame='y=north, x=west, arcsec; linear Lenstool tangent offsets',
        cosmology=dict(H0=70.0, Om0=0.3), components=components, families=dict(families),
        provenance=receipts, paper='https://doi.org/10.1051/0004-6361/202244834')
    (ROOT / 'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n')
    print(f'Prepared 237 images / 88 families / 222 dPIE components in {ROOT}')
    return prepared


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    prepare(parser.parse_args().download)
