"""Phase 0 — fetch the M5 raw files into data/raw/.

Kaggle (the official host) requires a signed-in account. This script instead
downloads the identical competition zip from a public Zenodo mirror
(config.MIRROR_RECORD), verifies its MD5, and extracts only the three files the
project uses. If the zip is already in data/raw/ it is not downloaded again.
Files downloaded manually from Kaggle can simply be placed in data/raw/ instead.

Usage:
    .venv/bin/python scripts/00_download_data.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile

import config as C


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if all((C.RAW_DIR / f).exists() for f in C.RAW_FILES.values()):
        print(f"Raw files already present in {C.RAW_DIR}; nothing to do.")
        return

    zip_path = C.RAW_DIR / C.MIRROR_ZIP
    if not zip_path.exists():
        print(f"Downloading {C.MIRROR_ZIP} from {C.MIRROR_RECORD} ...")
        urllib.request.urlretrieve(C.MIRROR_URL, zip_path)

    digest = md5(zip_path)
    if digest != C.MIRROR_MD5:
        zip_path.unlink()
        sys.exit(f"MD5 mismatch ({digest} != {C.MIRROR_MD5}); download removed. Try again.")
    print(f"MD5 verified: {digest}")

    with zipfile.ZipFile(zip_path) as zf:
        for name in C.RAW_FILES.values():
            zf.extract(name, C.RAW_DIR)
            print(f"  extracted {name}")
    zip_path.unlink()
    print("Done. Next: scripts/01_build_warehouse.py")


if __name__ == "__main__":
    main()
