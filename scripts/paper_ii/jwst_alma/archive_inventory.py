"""
Record SPT0418 calibration and PSF inputs
=======================================

Query public Gaia and ALMA services without requesting staging or contacting staff.

__Contents__

- **Gaia:** Save point-source candidates for empirical PSF validation.
- **ALMA:** Save datalink product inventories and delivery READMEs for all three MOUSs.
"""
from pathlib import Path
import urllib.parse
import urllib.request
from astropy.io.votable import parse_single_table

ROOT = Path("dataset/paper_ii/spt0418/archive")


def get(url, destination):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    destination.write_bytes(data)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    """__Gaia__ — coordinates are locators; refine centroids in the actual exposure."""
    query = ("SELECT TOP 100 source_id,ra,dec,phot_g_mean_mag,ruwe FROM gaiadr3.gaia_source "
             "WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',64.66533,-47.86463,0.04)) "
             "ORDER BY phot_g_mean_mag")
    url = 'https://gea.esac.esa.int/tap-server/tap/sync?' + urllib.parse.urlencode(
        {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':query})
    get(url, ROOT/'gaia_stars.csv')
    """__ALMA__ — inventories distinguish image products from calibrated visibilities."""
    for uid in ('uid://A001/X894/X2f','uid://A001/X894/X2d','uid://A001/X87a/X837'):
        name=uid.replace('uid://','').replace('/','_')
        url='https://almascience.eso.org/datalink/sync?' + urllib.parse.urlencode({'ID':uid})
        destination=ROOT/f'{name}_datalink.xml'
        get(url,destination)
        table=parse_single_table(destination).to_table()
        for row in table:
            product=str(row['access_url'])
            if product.endswith('README.txt'):
                get(product, ROOT/product.rsplit('/',1)[-1])
    print(ROOT.resolve())


if __name__ == '__main__':
    main()
