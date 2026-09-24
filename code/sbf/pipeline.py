"""Direct FITS-to-SBF orchestration / Запуск обработки и простые контрольные точки.

Only code, input data and the Python environment are required. The CSV journal
records progress; JSON checkpoints describe files and input sizes/times, not
opaque hashes. Calibration and publication notebooks are not run here.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from .download import ROOT, log, read_products

FILTER_ORDER = ("F150W", "F090W")  # F150W supplies the accepted centre and matched colour.
JOURNAL_COLUMNS = ("galaxy", "filter", "stage", "started", "finished", "message")


def write_json(path: Path, value: dict) -> None:
    """Atomically publish a readable checkpoint only after its products exist."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def input_record(paths: dict[str, Path], base: Path | None = None) -> dict:
    """Describe exact input locations, sizes and modification times without hashes."""
    return {key: {"path": os.path.relpath(path.resolve(), base) if base else str(path.resolve()), "bytes": path.stat().st_size,
                  "modified_ns": path.stat().st_mtime_ns} for key, path in paths.items()}


def update_journal(root: Path, galaxy: str, band: str, stage: str, message="") -> None:
    """Replace one job's progress row; preserve other galaxies and original start time."""
    path = root / "progress.csv"
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    previous = next((row for row in rows if (row["galaxy"], row["filter"]) == (galaxy, band)), {})
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = [row for row in rows if (row["galaxy"], row["filter"]) != (galaxy, band)]
    rows.append({"galaxy": galaxy, "filter": band, "stage": stage,
                 "started": previous.get("started", now),
                 "finished": now if stage in {"done", "failed", "interrupted"} else "",
                 "message": message})
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=JOURNAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


@contextmanager
def exclusive_run(root: Path):
    """Prevent two processes from writing the same run directory concurrently."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is using {root}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def stored_result(directory: Path) -> dict | None:
    """Accept a completed spectrum only when its tables and FITS still exist."""
    path = directory / "measurement.json"
    if not path.is_file():
        return None
    from astropy.io import fits

    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        for value in result["table_paths"].values():
            table = directory / value
            with table.open(newline="", encoding="utf-8") as stream:
                if not list(csv.DictReader(stream)):
                    return None
        for value in [result["normalized_fits"], *result["ring_fits"].values()]:
            with fits.open(directory / value, memmap=True) as hdul:
                if hdul[0].data is None or hdul[0].data.ndim != 2:
                    return None
        if not all(math.isfinite(result["summary"][key]) for key in ("mbar", "sigma_mbar_internal")):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return result


def portable_result(result: dict) -> dict:
    """Store output basenames so a completed run can move as one directory."""
    return {**result, "normalized_fits": Path(result["normalized_fits"]).name,
            "ring_fits": {key: Path(value).name for key, value in result["ring_fits"].items()},
            "table_paths": {key: Path(value).name for key, value in result["table_paths"].items()}}


def process_job(galaxy, band, products, args, metadata, reference_center=None) -> dict:
    """Resume source/spectral stages for one target; never read archived run products."""
    from .reduction import prepare_source, load_source
    from .spectra import process_spectra

    directory = args.output_dir / galaxy.replace(" ", "_") / band
    source_dir, spectrum_dir = directory / "source", directory / "spectra"
    # Invalidate before any operation that can fail, not after a successful fit.
    if args.force_source or args.force_spectra or not (source_dir / "preparation.json").exists():
        (spectrum_dir / "measurement.json").unlink(missing_ok=True)
    inputs = {"signal": products[band].path, "metadata": args.metadata}
    if band == "F150W":
        inputs["color"] = products["F090W"].path
    record = {"inputs": input_record(inputs, args.data_dir), "reference_center": reference_center,
              "stpsf_dir": os.path.relpath(args.stpsf_dir, args.data_dir), "opd_inputs": input_record({
                  path.name: path for path in sorted(args.opd_dir.glob("*.fits"))}, args.opd_dir)}
    directory.mkdir(parents=True, exist_ok=True)
    record_path = directory / "inputs.json"
    if record_path.exists() and not args.force_source:
        old = json.loads(record_path.read_text(encoding="utf-8"))
        if old != record:
            (spectrum_dir / "measurement.json").unlink(missing_ok=True)
            raise ValueError("Inputs changed since this checkpoint; use --force-source or a new --output-dir")
    write_json(record_path, record)
    if args.force_source:
        (source_dir / "preparation.json").unlink(missing_ok=True)
        (spectrum_dir / "measurement.json").unlink(missing_ok=True)
    update_journal(args.output_dir, galaxy, band, "source")
    if (source_dir / "preparation.json").exists() and not args.force_source:
        source = load_source(source_dir)
        log(f"{galaxy} {band}: using completed source preparation")
    else:
        source = prepare_source(products[band].path,
                                products["F090W"].path if band == "F150W" else None,
                                source_dir, galaxy, band, metadata,
                                args.stpsf_dir, args.opd_dir, reference_center=reference_center, progress=log)
        # A newly prepared image invalidates any old spectral completion marker.
        (spectrum_dir / "measurement.json").unlink(missing_ok=True)
    update_journal(args.output_dir, galaxy, band, "spectra")
    result = None if args.force_spectra or args.force_source else stored_result(spectrum_dir)
    if result is None:
        (spectrum_dir / "measurement.json").unlink(missing_ok=True)
        result = portable_result(process_spectra(source, spectrum_dir, progress=log))
        write_json(spectrum_dir / "measurement.json", result)
    else:
        log(f"{galaxy} {band}: using completed spectral measurement")
    update_journal(args.output_dir, galaxy, band, "done")
    return source


def matched_color_columns(galaxy_dir: Path, summary: dict | None) -> dict:
    """Weight shared annular colours by this filter's SBF weights; retain gradients."""
    columns = {key: '' for key in (
        'color_F090W_F150W_observed', 'color_F090W_F150W_extinction_corrected',
        'color_inner_observed', 'color_outer_observed',
        'color_inner_extinction_corrected', 'color_outer_extinction_corrected',
        'color_annulus_half_difference_diagnostic', 'sigma_color_extinction',
        'color_weight_source')}
    source_dir = galaxy_dir / 'F150W' / 'source'
    manifest = source_dir / 'preparation.json'
    if summary is None or not manifest.is_file():
        return columns
    source = json.loads(manifest.read_text(encoding='utf-8'))
    color_file = source.get('color_annuli_path')
    if not color_file or not (source_dir / color_file).is_file():
        return columns
    with (source_dir / color_file).open(newline='', encoding='utf-8') as stream:
        rings = {row['region']: row for row in csv.DictReader(stream)}
    if not {'inner', 'outer'} <= rings.keys():
        return columns
    weights = [float(summary[f'weight_{ring}']) for ring in ('inner', 'outer')]
    if not all(math.isfinite(weight) and weight > 0 for weight in weights):
        raise ValueError(f'{galaxy_dir.name}: invalid {summary["filter"]} colour weights')
    for state in ('observed', 'extinction_corrected'):
        values = [float(rings[ring][f'color_F090W_F150W_{state}']) for ring in ('inner', 'outer')]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f'{galaxy_dir.name}: non-finite annular {state} colour')
        columns[f'color_F090W_F150W_{state}'] = sum(w * value for w, value in zip(weights, values)) / sum(weights)
        for ring, value in zip(('inner', 'outer'), values):
            columns[f'color_{ring}_{state}'] = value
    columns['color_annulus_half_difference_diagnostic'] = abs(
        columns['color_outer_extinction_corrected'] - columns['color_inner_extinction_corrected']) / 2
    extinction_errors = [rings[ring].get('sigma_color_extinction', '') for ring in ('inner', 'outer')]
    if all(extinction_errors):
        inner, outer = map(float, extinction_errors)
        if not (math.isfinite(inner) and inner >= 0 and math.isclose(inner, outer)):
            raise ValueError(f'{galaxy_dir.name}: inconsistent common colour-extinction error')
        columns['sigma_color_extinction'] = inner
    # No pixel SEM is promoted to a total error and no radial gradient is added.
    columns['color_weight_source'] = f'{summary["filter"]} spectral annulus weights'
    return columns


def collect_measurements(root: Path) -> None:
    """Combine completed measurements and their current-run matched colours."""
    completed = []
    for path in sorted(root.glob("*/*/spectra/measurement.json")):
        result = stored_result(path.parent)
        if result is not None:
            completed.append((path.parents[2], path.parents[1].name, result['summary']))
    rows = [summary | matched_color_columns(galaxy, summary) for galaxy, _, summary in completed]
    if rows:
        with (root / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        (root / "measurements.csv").unlink(missing_ok=True)


def parse_arguments(argv=None):
    """Define a small processing CLI; resolve all default paths from the checkout."""
    parser = argparse.ArgumentParser(description="GO-3055 FITS → models, masks, PSFs and SBF; no notebooks")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "release")
    parser.add_argument("--galaxies", nargs="+", help='For example: "NGC 4636"')
    parser.add_argument("--filters", nargs="+", choices=FILTER_ORDER, default=list(FILTER_ORDER))
    parser.add_argument("--stpsf-dir", type=Path, help="Default: STPSF_PATH or <data-dir>/stpsf-data")
    parser.add_argument("--opd-dir", type=Path, help="Default: <data-dir>/wss_opd")
    parser.add_argument("--dry-run", action="store_true", help="Check selected inputs without processing or writing")
    parser.add_argument("--force-source", action="store_true", help="Rebuild source preparation AND spectra")
    parser.add_argument("--force-spectra", action="store_true", help="Refit spectra using completed source preparation")
    args = parser.parse_args(argv)
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.stpsf_dir = (args.stpsf_dir or Path(os.environ.get("STPSF_PATH", args.data_dir / "stpsf-data"))).expanduser().resolve()
    args.opd_dir = (args.opd_dir or args.data_dir / "wss_opd").resolve()
    args.metadata = args.data_dir / "go3055_paper_iv_metadata.csv"
    return args


def main(argv=None) -> int:
    """Validate inputs, process targets sequentially and retain failures for restart."""
    args = parse_arguments(argv)
    try:
        # F150W needs F090W even in a single-band run, for matched-aperture colour.
        needed = list(FILTER_ORDER) if "F150W" in args.filters else ["F090W"]
        products = read_products(args.data_dir / "config" / "targets_go3055_manifest.csv",
                                 args.data_dir, args.galaxies, needed)
        grouped = {}
        for product in products:
            grouped.setdefault(product.target, {})[product.filter_name] = product
        with args.metadata.open(newline="", encoding="utf-8") as stream:
            metadata = {row["galaxy"]: row for row in csv.DictReader(stream)}
        problems = [f"Missing FITS: {product.path}" for product in products if not product.path.is_file()]
        problems += [f"Missing metadata: {galaxy}" for galaxy in grouped if galaxy not in metadata]
        if not (args.stpsf_dir / "version.txt").is_file():
            problems.append(f"Missing STPSF reference library: {args.stpsf_dir}")
        if not list(args.opd_dir.glob("*.fits")):
            problems.append(f"Missing WSS OPDs: {args.opd_dir}")
        if "F090W" in args.filters and "F150W" not in args.filters:
            for galaxy in grouped:
                source = args.output_dir / galaxy.replace(" ", "_") / "F150W" / "source" / "preparation.json"
                if not source.is_file():
                    problems.append(f"{galaxy}: F090W requires the current F150W centre; run both filters first")
        for galaxy, bands in grouped.items():
            log(f"{galaxy}: {', '.join(band for band in FILTER_ORDER if band in args.filters)}; input files {len(bands)}")
        if problems:
            for problem in problems:
                log(problem)
            return 1
        log(f"Inputs present. New output: {args.output_dir}")
        if args.dry_run:
            log("Dry run: no FITS processing, network access or output writes")
            return 0
        failures = 0
        with exclusive_run(args.output_dir):
            for galaxy, bands in grouped.items():
                center = None
                if "F150W" not in args.filters:
                    from .reduction import load_source
                    reference = args.output_dir / galaxy.replace(" ", "_") / "F150W" / "source"
                    center = load_source(reference)["center_world"]
                for band in FILTER_ORDER:
                    if band not in args.filters:
                        continue
                    try:
                        source = process_job(galaxy, band, bands, args, metadata[galaxy], center)
                        if band == "F150W":
                            center = source["center_world"]
                    except KeyboardInterrupt:
                        update_journal(args.output_dir, galaxy, band, "interrupted", "Keyboard interrupt")
                        collect_measurements(args.output_dir)
                        log("Interrupted; completed stages are preserved")
                        return 130
                    except Exception as error:
                        failures += 1
                        update_journal(args.output_dir, galaxy, band, "failed", str(error))
                        log(f"FAILED {galaxy} {band}: {error}")
                        with (args.output_dir / "errors.txt").open("a", encoding="utf-8") as stream:
                            stream.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {galaxy} {band}\n")
                            stream.write(traceback.format_exc())
                        # Do not silently choose a different F090W centre after F150W failure.
                        if band == "F150W":
                            break
                collect_measurements(args.output_dir)
        log(f"Finished; failed jobs: {failures}. Journal: {args.output_dir / 'progress.csv'}")
        return 1 if failures else 0
    except (OSError, ValueError, RuntimeError) as error:
        log(f"Cannot start: {error}")
        return 1
