#!/usr/bin/env python3
"""Download the released GO-3055 galaxy images into the project's data folder.

Examples, from code/: py jwst_gal_download.py --check
                     py jwst_gal_download.py --galaxies "NGC 1380"
"""

from sbf.download import main


if __name__ == "__main__":
    raise SystemExit(main())
