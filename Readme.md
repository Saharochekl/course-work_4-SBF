# JWST surface-brightness fluctuations — GO-3055

F150W and F090W measurements for 14 nearby galaxies, with manuscripts and frozen
analysis products. [Russian version](Readme_RUS.md).

## Adopted manuscript results and clipping experiments

The manuscript adopts the **3.5σ hard mask** for all 14 galaxies in F150W
and F090W. Pixels whose normalized residual falls outside the thresholds
are excluded from the annular power spectrum. The adopted columns in
[Table 10 (distances, Mpc)](runs/clear-comparison/jobs/20261204T182519989878Z/report/tables/Table10.csv)
and [Table 11 (distance moduli, mag)](runs/clear-comparison/jobs/20261204T182519989878Z/report/tables/Table11.csv)
are **`F150W 3.5s` and `F090W 3.5s`**. Winsorization and `clear` are comparison cases.

- [Three-treatment report: 26 figures and both final tables](runs/clear-comparison/jobs/20261204T182519989878Z/report/GO3055_clear_comparison.pdf).
  [First experiment: winsorization and hard masking](runs/hard-mask-3p5/reports/F150W_F090W_20261204T060523064608Z/GO3055_hard_mask_3p5_final.pdf).
- [F150W](runs/clear-comparison/jobs/20261204T182519989878Z/F150W/) and [F090W](runs/clear-comparison/jobs/20261204T182519989878Z/F090W/):
  select `branch=new` in `galaxies.csv` for the adopted measurements and leave-one-out distances.
  In `fits.csv`, select `branch=new` and `adopted=True` for the calibration
  (constant for F150W, linear in colour for F090W).
- [Hard-mask workflow](code/hardmask/README.md) and [three-treatment workflow](code/hardmask/README_clear.md).
  The [archived results](runs/clear-comparison/jobs/20261204T182519989878Z/) correspond to run `20261204T182519989878Z` on branch `hard-mask-3p5`.

## Release layout

```text
code/
  jwst_gal_download.py    download/check images and optional WSS wavefront files
  jwst_sbf.py             process FITS directly, without executing notebooks
  sbf/                   ordinary Python processing modules
  tests/                 small offline and synthetic tests
  requirements.txt       tested direct package versions
  legacy/                previous processor, notebooks, analysis and plotting
data/                    manifests, metadata, images and PSF reference data
materials/baseline/      reference tables for the earlier processing
runs/                    processing results and clipping experiments
texts/                   manuscripts and their publication figures
Readme.md
Readme_RUS.md
```

Processing writes to `runs/release/`. Clipping experiments are stored under `runs/`.
Existing local `runs/F150W` and `runs/F090W` are untouched. No filesystem aliases
are used. The processor needs only code, prepared data and its environment,
not legacy, manuscripts or old runs.

## Run

All commands run **from `code/`**, with the environment already activated.
`py` denotes its Python interpreter. Tested: Python 3.13 on macOS; the
run-directory lock requires POSIX.

```bash
py -m pip install -r requirements.txt
py jwst_gal_download.py --check --opd
py jwst_gal_download.py --opd
```

The first downloader command is read-only and offline; the second downloads
missing images and time-matched WSS OPDs. Without `--opd`, only images are
handled. Inputs are listed in `data/config/targets_go3055_manifest.csv`.
Interrupted transfers use validated HTTP ranges and `.part` files. Completed
FITS must have a matching identity and full FITS extent. A structurally valid
file may differ from the recorded size by up to 1%, with a warning; actual
HTTP transfer lengths remain strictly checked.

Install the **STPSF reference library separately** in `data/stpsf-data/`, or
use `STPSF_PATH` / `--stpsf-dir` for an existing installation. Neither pip nor
the OPD download installs this library. Processing performs no archive downloads
and starts from calibrated i2d mosaics, not detector-level exposures.

```bash
py jwst_sbf.py --dry-run
py jwst_sbf.py
py jwst_sbf.py --galaxies "NGC 4636"
py jwst_sbf.py --galaxies "NGC 4636" --filters F090W --force-spectra
```

By default, each galaxy is processed in F150W then F090W. F150W preparation
also measures the matched F090W−F150W colour and supplies the centre for F090W.
The same annular colours are combined with each band's own SBF weights.
An F090W-only restart requires the completed F150W preparation in the same run.
`--force-spectra` reuses source preparation; `--force-source` rebuilds preparation
and spectra. `--data-dir` and `--output-dir` select alternative locations.
A dry run checks selected input availability, not numerical correctness;
the downloader's `--check` validates FITS structure.

## Products and restarts

Within `runs/release/NGC_.../F150W/` or `F090W/`:

- `source/`: model, raw residual, exclusion mask, PSFs, catalogue, sky diagnostics
  and manifest; F150W also contains matched annular colours.
- `spectra/`: normalized/winsorized residual, exact centred FFT inputs for both
  annuli, power spectra, per-PSF fits and apparent-magnitude error tables.
- `inputs.json`: readable input locations, sizes and modification times.

The run root contains `progress.csv`, `measurements.csv` and, upon failures,
`errors.txt`. Console progress includes dates and times. Repeat the same command
after interruption: completed stages are reused, incomplete preparation is
rebuilt. Changed inputs require an explicit rebuild or a new output directory.
E(k) caches compare actual masks, PSFs and settings, without hash-named markers.
Historical per-galaxy exports formerly under data are in legacy/data_exports.

The release processor, `code/jwst_sbf.py`, measures **apparent SBF magnitudes**.
Reference tables for the earlier processing are frozen in `materials/baseline/`.
Tables 10 and 11 above give the calibrated distances for the adopted treatment.

## Processing modules

| Module | Responsibility |
|---|---|
| `download.py` | Manifest, validated HTTP transfer, WSS |
| `pipeline.py` | CLI, jobs, progress and restart |
| `reduction.py` | Explicit preparation stages and source manifest |
| `image_background.py` | FITS validity, centre, scalar sky |
| `image_model.py` | Sersic seed, isophotes, F090W model checks |
| `image_sources.py` | Source masks, catalogue, unresolved-source power |
| `image_psf.py` | Local time-matched STPSF ensemble |
| `image_color.py` | WCS/PSF-matched annular colour |
| `spectra.py`, `spectrum_math.py` | Normalization, FFT, fits, error propagation |

The `code/jwst_sbf.py` recipe uses 8.2–16.4 and 16.4–32.8 arcsec annuli, global
3.5-sigma winsorization **after** division by the square root of the model,
129-pixel PSFs, 64 expectation realizations and a primary fit interval of
0.04–0.25 cycles/pixel. Numerical constants have explanatory comments.
The spectral model is `P0 E(k) + P1`; unresolved-source power is subtracted
before conversion to an AB fluctuation magnitude. Annular half-differences
are diagnostics, not an extra random-error term.

This architecture refactor does not remove known PSF, sky and correlated-noise
limitations or establish a new calibration. Common calibration errors and TRGB
distances belong to subsequent analysis, not apparent image-measurement errors.

## Tests

```bash
py -m unittest discover -s tests -p 'test_release_*.py' -v
```

Tests cover offline downloads, image-stage helpers, interrupted-run behaviour,
and an artificial signal saved to FITS and recovered through the FFT stage.
They do not replace a fresh 14-galaxy numerical regression or a full STPSF run.
Original manuscript products are preserved for that comparison.
