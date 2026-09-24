"""Manifest-based JWST downloads; no notebooks or previous runs are required.

RU: загрузка i2d из MAST, проверка FITS и безопасная докачка временных файлов.
EN: fetch MAST i2d products, validate FITS, and resume interrupted transfers.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import socket
import time
import warnings
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]  # Resolve paths independently of cwd.
MAST_ENDPOINT = "https://mast.stsci.edu/api/v0.1/Download/file"
FITS_BLOCK = 2880  # FITS headers and data occupy complete 2880-byte blocks.
CHUNK_BYTES = 1024 * 1024  # Bound transfer memory to one MiB.
PROGRESS_SECONDS = 10.0  # Report progress without flooding a long-running shell.
MAX_OPD_DAYS = 7.0  # Same observation/OPD age ceiling as the released PSF pipeline.
SIZE_DRIFT_LIMIT = 0.01  # Legacy manifests predate small archive header revisions.
RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}  # Transient HTTP failures.
RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Product:
    """One immutable archive identity and its expected on-disk location."""

    target: str
    program: str
    filter_name: str
    uri: str
    path: Path
    size: int

    @property
    def url(self) -> str:
        """Encode the MAST URI without interpreting it as a local path."""
        return f"{MAST_ENDPOINT}?{urlencode({'uri': self.uri})}"


def log(message: str) -> None:
    """Print local date/time and flush progress immediately."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def read_products(manifest: Path, data_dir: Path, galaxies=None, filters=None) -> list[Product]:
    """Read enabled manifest rows and reject ambiguous or unsafe destinations."""
    wanted = set(galaxies or [])
    bands = set(filters or ("F090W", "F150W"))
    products, known, by_path = [], set(), {}
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            enabled = row.get("download_enabled", "true").strip().lower()
            if enabled in {"false", "0", "no"}:
                continue
            if enabled not in {"", "true", "1", "yes"}:
                raise ValueError(f"Invalid download_enabled value: {enabled!r}")
            target = row["target"].strip()
            known.add(target)
            if wanted and target not in wanted:
                continue
            for role in ("signal", "color"):
                band = row[f"{role}_filter"].strip().upper()
                if band not in bands:
                    continue
                name = row[f"{role}_product"].strip()
                for component in (target, name):
                    if not component or Path(component).name != component or component in {".", ".."}:
                        raise ValueError(f"Unsafe manifest path component: {component!r}")
                size = int(row[f"{role}_content_length_bytes"])
                if size <= 0 or size % FITS_BLOCK:
                    raise ValueError(f"Invalid expected FITS size for {name}: {size}")
                uri = row[f"{role}_product_uri"].strip()
                if not uri.startswith("mast:JWST/product/"):
                    raise ValueError(f"Not a JWST product URI: {uri!r}")
                product = Product(target, str(int(row["program"])), band, uri, data_dir / target / name, size)
                if product.path in by_path and by_path[product.path] != product:
                    raise ValueError(f"Conflicting manifest entries for {product.path}")
                if product.path not in by_path:
                    products.append(product)
                    by_path[product.path] = product
    if wanted - known:
        raise ValueError(f"Unknown galaxies: {', '.join(sorted(wanted - known))}")
    if not products:
        raise ValueError("No enabled products match the requested galaxies and filters")
    return products


def check_manifest_size(size: int, product: Product) -> None:
    """Allow only the old bounded header-size tolerance, never arbitrary size drift."""
    if size <= 0 or size % FITS_BLOCK or abs(size - product.size) > SIZE_DRIFT_LIMIT * product.size:
        raise ValueError(f"{product.path.name}: {size} bytes; manifest expects {product.size}. "
                         "The archive may have reprocessed this product; review the manifest, do not overwrite blindly.")


def validate_fits(path: Path, product: Product, expected_size: int | None = None) -> None:
    """Require intact FITS/identity and exact HTTP size; flag small manifest drift."""
    from astropy.io import fits

    size = path.stat().st_size
    check_manifest_size(size, product)
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{path.name}: {size} bytes; HTTP response requires exactly {expected_size}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with fits.open(path, memmap=True, lazy_load_hdus=False) as hdus:
            hdus.verify("exception")
            header = hdus[0].header
            if str(int(header.get("PROGRAM", -1))) != product.program:
                raise ValueError(f"{path.name}: wrong PROGRAM")
            if header.get("FILTER", "").strip().upper() != product.filter_name:
                raise ValueError(f"{path.name}: wrong FILTER")
            if header.get("FILENAME", "").strip() != product.path.name:
                raise ValueError(f"{path.name}: wrong or missing FILENAME")
            science = hdus["SCI"]
            if not science.shape or len(science.shape) != 2 or min(science.shape) <= 0:
                raise ValueError(f"{path.name}: missing two-dimensional SCI image")
            # Check byte extents before touching data, including truncated files.
            ends = [int(hdus.fileinfo(i)["datLoc"]) + int(hdus.fileinfo(i)["datSpan"])
                    for i in range(len(hdus))]
            if max(ends) != size:
                raise ValueError(f"{path.name}: FITS extent does not match file size")
            _ = science.data[0, 0], science.data[-1, -1]
            for hdu in hdus:
                if "CHECKSUM" in hdu.header and hdu.verify_checksum() != 1:
                    raise ValueError(f"{path.name}: checksum verification failed")
                if "DATASUM" in hdu.header and hdu.verify_datasum() != 1:
                    raise ValueError(f"{path.name}: datasum verification failed")
    invalid = ("truncated", "missing end", "checksum verification failed", "datasum verification failed")
    problems = [str(w.message) for w in caught if any(t in str(w.message).lower() for t in invalid)]
    if problems:
        raise ValueError(f"{path.name}: {'; '.join(problems)}")
    if size != product.size:
        log(f"WARNING: {path.name}: valid FITS size {size} differs from manifest {product.size}; "
            "within the allowed header-revision tolerance; existing data are preserved")


def inspect_product(product: Product) -> str:
    """Report readiness without creating directories or making network requests."""
    if not product.path.exists():
        partial = Path(str(product.path) + ".part")
        return f"partial ({partial.stat().st_size} bytes)" if partial.exists() else "missing"
    try:
        validate_fits(product.path, product)
        return "ready"
    except (OSError, ValueError, KeyError) as exc:
        return f"invalid: {exc}"


def read_transfer_metadata(product: Product, metadata: Path) -> dict:
    """Validate a partial transfer's identity before trusting its HTTP byte count."""
    saved = json.loads(metadata.read_text(encoding="utf-8"))
    if saved.get("uri") != product.uri or saved.get("manifest_size") != product.size:
        raise ValueError(f"Partial-file metadata does not match {product.path.name}")
    check_manifest_size(saved["size"], product)
    return saved


def transfer_once(product: Product, timeout: float) -> int:
    """Transfer into .part; append only a validated range of the same HTTP entity."""
    partial = Path(str(product.path) + ".part")
    metadata = Path(str(partial) + ".http.json")
    offset, validator, total = 0, "", product.size
    if partial.exists() and metadata.exists():
        saved = read_transfer_metadata(product, metadata)
        validator = saved.get("validator", "")
        total = saved["size"]
        offset = partial.stat().st_size if validator else 0
    if offset > total:
        raise ValueError(f"Partial file is larger than expected: {partial}")
    headers = {"User-Agent": "jwst-sbf-release/1.0", "Accept-Encoding": "identity"}
    if offset:
        headers.update({"Range": f"bytes={offset}-", "If-Range": validator})
    request = Request(product.url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        status = response.status
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Compressed HTTP response cannot be resumed as FITS bytes")
        if status == 206:
            match = RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if not match:
                raise ValueError("Missing or malformed Content-Range")
            start, end, response_total = map(int, match.groups())
            if start != offset or not start <= end < response_total or (offset and response_total != total):
                raise ValueError(f"Unexpected Content-Range: {match.group(0)}")
            total = response_total
            expected = end - start + 1
        elif status == 200:
            total = int(response.headers.get("Content-Length", product.size))
            offset, expected = 0, total  # Server ignored Range or entity changed.
        else:
            raise ValueError(f"Unexpected HTTP status: {status}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != expected:
            raise ValueError(f"Unexpected Content-Length: {length}; expected {expected}. "
                             "Check whether MAST reprocessed the manifest product.")
        check_manifest_size(total, product)
        etag = response.headers.get("ETag", "")
        new_validator = etag if etag and not etag.startswith("W/") else response.headers.get("Last-Modified", "")
        if status == 206 and offset and new_validator and new_validator != validator:
            raise ValueError("HTTP entity changed during the resumed transfer")
        received, last_report = 0, time.monotonic()
        with partial.open("ab" if offset else "wb") as stream:
            metadata.write_text(json.dumps({"uri": product.uri, "manifest_size": product.size,
                                            "size": total, "validator": new_validator}), encoding="utf-8")
            while block := response.read(CHUNK_BYTES):
                if received + len(block) > expected:
                    raise ValueError("HTTP response exceeds its declared byte range")
                stream.write(block)
                received += len(block)
                if time.monotonic() - last_report >= PROGRESS_SECONDS:
                    log(f"{product.target} {product.filter_name}: {(offset + received) / 1024**2:.1f} / {total / 1024**2:.1f} MiB")
                    last_report = time.monotonic()
        if received != expected or partial.stat().st_size != total:
            raise IncompleteRead(b"", max(total - partial.stat().st_size, 0))
        return total


def download_product(product: Product, timeout: float = 30.0, attempts: int = 3) -> None:
    """Validate existing files; retry only transient failures; publish atomically."""
    if attempts < 1 or timeout <= 0:
        raise ValueError("Attempts and timeout must be positive")
    if product.path.exists():
        validate_fits(product.path, product)  # Never overwrite a wrong completed FITS.
        log(f"Ready: {product.target} {product.filter_name}")
        return
    product.path.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(product.path) + ".part")
    metadata = Path(str(partial) + ".http.json")
    for attempt in range(1, attempts + 1):
        try:
            # A transfer interrupted after its final byte needs no new request.
            expected_size = read_transfer_metadata(product, metadata)["size"] if metadata.exists() else product.size
            if not partial.exists() or partial.stat().st_size != expected_size:
                log(f"Download {product.target} {product.filter_name}, attempt {attempt}/{attempts}")
                expected_size = transfer_once(product, timeout)
            validate_fits(partial, product, expected_size)
            partial.replace(product.path)
            Path(str(partial) + ".http.json").unlink(missing_ok=True)
            log(f"Saved: {product.path}")
            return
        except HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP:
                raise
            error = exc
        except (URLError, socket.timeout, TimeoutError, ConnectionError, IncompleteRead) as exc:
            error = exc
        if attempt == attempts:
            raise RuntimeError(f"Download failed after {attempts} attempts: {product.path.name}") from error
        log(f"Interrupted: {error}; partial file retained")
        time.sleep(min(2 ** (attempt - 1), 10))  # Short bounded backoff, never an endless retry.


def fits_date(path: Path) -> float:
    """Read an observation timestamp as UTC MJD from a primary FITS header."""
    from astropy.io import fits
    from astropy.time import Time

    header = fits.getheader(path, 0)
    return float(Time(f"{header['DATE-OBS']}T{header.get('TIME-OBS', '00:00:00')}",
                      format="isot", scale="utc").mjd)


def nearest_opd(output_dir: Path, science_mjd: float) -> tuple[Path | None, float]:
    """Find a structurally valid local WSS OPD and its absolute age in days."""
    from astropy.io import fits

    candidates = []
    for path in sorted(output_dir.glob("*.fits")):
        try:
            with fits.open(path, memmap=True, lazy_load_hdus=False) as hdus:
                hdus.verify("exception")
                ends = [int(hdus.fileinfo(i)["datLoc"]) + int(hdus.fileinfo(i)["datSpan"])
                        for i in range(len(hdus))]
                if max(ends) != path.stat().st_size or not any(hdu.shape for hdu in hdus):
                    raise ValueError("Incomplete OPD image")
            candidates.append((abs(fits_date(path) - science_mjd), path))
        except (OSError, ValueError, KeyError) as exc:
            log(f"Invalid OPD retained, not used: {path.name}: {exc}")
    return (min(candidates)[1], min(candidates)[0]) if candidates else (None, float("inf"))


def prepare_opds(products: list[Product], data_dir: Path, check: bool = False) -> int:
    """Check or fetch measured WSS OPDs for the selected completed science images."""
    from astropy.time import Time

    output_dir = data_dir / "wss_opd"
    dates = sorted({fits_date(product.path) for product in products})
    failures = 0
    for mjd in dates:
        path, age = nearest_opd(output_dir, mjd)
        if age > MAX_OPD_DAYS and not check:
            # STPSF's public client chooses the closest measured WSS wavefront.
            from stpsf import mast_wss

            output_dir.mkdir(parents=True, exist_ok=True)
            log(f"Download WSS OPD near {Time(mjd, format='mjd').isot}")
            mast_wss.get_opd_at_time(Time(mjd, format="mjd", scale="utc"),
                                    choice="closest", verbose=True, output_path=str(output_dir))
            path, age = nearest_opd(output_dir, mjd)
        ready = age <= MAX_OPD_DAYS
        log(f"OPD {'ready' if ready else 'missing/stale'}: {Time(mjd, format='mjd').isot}; "
            f"age={age:.3f} days; file={path.name if path else 'none'}")
        failures += not ready
    return failures


def main(argv=None) -> int:
    """Run a local inventory or download the selected products sequentially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--manifest", type=Path, help="Default: <data-dir>/config/targets_go3055_manifest.csv")
    parser.add_argument("--galaxies", nargs="+", help='For example: "NGC 1380" "NGC 1399"')
    parser.add_argument("--filters", nargs="+", choices=("F090W", "F150W"))
    parser.add_argument("--check", "--dry-run", action="store_true", help="Offline inventory only; no writes")
    parser.add_argument("--opd", action="store_true", help="Also obtain/check measured WSS OPDs after science images are ready")
    parser.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds (default: 30)")
    parser.add_argument("--attempts", type=int, default=3, help="Maximum attempts per product (default: 3)")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.attempts < 1:
        parser.error("--timeout and --attempts must be positive")
    data_dir = args.data_dir.resolve()
    manifest = args.manifest or data_dir / "config" / "targets_go3055_manifest.csv"
    try:
        products = read_products(manifest, data_dir, args.galaxies, args.filters)
        failures = 0
        for index, product in enumerate(products, 1):
            log(f"[{index}/{len(products)}] {product.target} {product.filter_name}")
            if args.check:
                status = inspect_product(product)
                log(status)
                failures += status != "ready"
                continue
            try:
                download_product(product, args.timeout, args.attempts)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                log(f"ERROR: {exc}; no completed file was overwritten")
                failures += 1
        log(f"{'Checked' if args.check else 'Finished'}: {len(products) - failures}/{len(products)} ready")
        if args.opd:
            if failures:
                log("OPD preparation skipped: selected science images are not all ready")
            else:
                failures += prepare_opds(products, data_dir, args.check)
        return 1 if failures else 0
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0
