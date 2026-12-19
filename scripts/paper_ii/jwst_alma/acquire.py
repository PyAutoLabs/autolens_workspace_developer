"""
SPT0418 archive acquisition
==========================

Download public JWST preview mosaics and record the ALMA observation inventory.
These products are not automatically approved inputs to a scientific fit.

__Contents__

- **Inventory:** Query the ALMA TAP service for the two published projects.
- **JWST:** Download the Grizli v4 F444W science and weight mosaics.
- **Provenance:** Record URLs, hashes and the missing preparation steps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

BASE = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v4/"
ROOT = Path("dataset/paper_ii/spt0418")


def retrieve(url, path):
    """Stream to a temporary path; do not replace existing observations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        temporary.rename(path)
    return {"url": url, "path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}


def main():
    """__Inventory__ — use published project IDs and live archive column names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-jwst", action="store_true")
    parser.add_argument("--mast-f444w", action="store_true", help="Download current MAST SCI/ERR/variance product")
    args = parser.parse_args()
    query = ("SELECT DISTINCT proposal_id,member_ous_uid,target_name,s_ra,s_dec,band_list,"
             "spatial_resolution,data_rights,access_url FROM ivoa.obscore WHERE "
             "proposal_id IN ('2016.1.01374.S','2016.1.01499.S') AND target_name LIKE '%0418%'")
    url = "https://almascience.eso.org/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query})
    receipt = [retrieve(url, ROOT / "raw/alma_inventory.csv")]
    """__JWST__ — exploratory mosaics; PSF and noise calibration remain outstanding."""
    if args.download_jwst:
        for kind in ("sci", "wht"):
            filename = f"spt0418-grizli-v4.0-f444w-clear_drc_{kind}.fits.gz"
            receipt.append(retrieve(BASE + filename, ROOT / "raw" / filename))
    if args.mast_f444w:
        filename = "jw01355-o016_t001_nircam_clear-f444w_i2d.fits"
        uri = "mast:JWST/product/" + filename
        url = "https://mast.stsci.edu/api/v0.1/Download/file?" + urllib.parse.urlencode({"uri": uri})
        receipt.append(retrieve(url, ROOT / "raw" / filename))
    """__Provenance__ — downloaded does not mean fit-ready."""
    output = ROOT / "acquisition.json"
    if output.exists():
        previous = json.loads(output.read_text()).get("products", [])
        by_path = {item["path"]: item for item in previous}
        by_path.update({item["path"]: item for item in receipt})
        receipt = list(by_path.values())
    output.write_text(json.dumps({"target": "SPT0418-47", "fit_ready": False,
        "products": receipt, "missing": ["JWST PSF", "validated noise model and units",
        "calibrated line-free ALMA visibilities and weights", "common sky frame",
        "lens centre, companion treatment and masks"]}, indent=2) + "\n")
    print(output.resolve())


if __name__ == "__main__":
    main()
