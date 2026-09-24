"""Offline release-downloader tests using small generated FITS and fake HTTP."""

import csv
from dataclasses import replace
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np
from astropy.io import fits

from sbf import download


def fits_bytes(name, band="F150W", date="2023-01-01", pixels=8, extra_cards=0):
    """Build a complete JWST-like science FITS with identity and checksum cards."""
    primary = fits.PrimaryHDU()
    primary.header.update(PROGRAM="03055", FILTER=band, FILENAME=name, **{"DATE-OBS": date})
    for index in range(extra_cards):
        primary.header[f"H{index}"] = index
    science = fits.ImageHDU(np.ones((pixels, pixels), dtype=np.float32), name="SCI")
    stream = io.BytesIO()
    fits.HDUList([primary, science]).writeto(stream, checksum=True)
    return stream.getvalue()


class Response(io.BytesIO):
    """The small subset of urllib's response protocol used by the downloader."""

    def __init__(self, payload, status=200, **headers):
        """Expose controlled HTTP status and headers around an in-memory body."""
        super().__init__(payload)
        self.status = status
        self.headers = {"Content-Length": str(len(payload)), "ETag": '"fixture-v1"', **headers}


class ReleaseDownloadTests(unittest.TestCase):
    """Exercise happy paths, interrupted transfers, refusal cases and offline checks."""

    def setUp(self):
        """Create an isolated tiny science product for each test."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.name = "jw03055-o001_t001_nircam_clear-f150w_i2d.fits"
        self.payload = fits_bytes(self.name)
        self.product = download.Product("NGC 1380", "3055", "F150W",
                                        "mast:JWST/product/" + self.name,
                                        self.root / "data" / "NGC 1380" / self.name,
                                        len(self.payload))
        self.partial = Path(str(self.product.path) + ".part")

    def tearDown(self):
        """Remove only this test's temporary directory."""
        self.tmp.cleanup()

    def partial_file(self, count):
        """Prepare a resumable prefix with its matching HTTP entity validator."""
        self.partial.parent.mkdir(parents=True, exist_ok=True)
        self.partial.write_bytes(self.payload[:count])
        Path(str(self.partial) + ".http.json").write_text(json.dumps({
            "uri": self.product.uri, "manifest_size": self.product.size,
            "size": self.product.size, "validator": '"fixture-v1"'}))

    def manifest(self, **changes):
        """Write a paired-filter manifest outside the requested data directory."""
        row = {"target": "NGC 1380", "program": "3055"}
        for role, band in (("signal", "F150W"), ("color", "F090W")):
            name = self.name.replace("f150w", band.lower())
            row.update({f"{role}_filter": band, f"{role}_product": name,
                        f"{role}_product_uri": "mast:JWST/product/" + name,
                        f"{role}_content_length_bytes": len(self.payload)})
        row.update(changes)
        path = self.root / "manifest.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_manifest_selection_and_unknown_target(self):
        """Select filters explicitly and fail rather than ignoring misspelled names."""
        manifest = self.manifest()
        rows = download.read_products(manifest, self.root / "data", ["NGC 1380"], ["F150W"])
        self.assertEqual(rows, [self.product])
        with self.assertRaisesRegex(ValueError, "Unknown galaxies"):
            download.read_products(manifest, self.root, ["NGC 1381"])

    def test_manifest_rejects_unsafe_path(self):
        """Do not let a manifest destination escape the user's data directory."""
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            download.read_products(self.manifest(target="../escape"), self.root)

    def test_manifest_requires_exact_positive_fits_size(self):
        """Reject a missing or invalid expected size before any network transfer."""
        with self.assertRaisesRegex(ValueError, "Invalid expected FITS size"):
            download.read_products(self.manifest(signal_content_length_bytes=1), self.root)

    def test_offline_check_has_no_network_or_writes(self):
        """A missing-file inventory returns nonzero but creates no download folder."""
        manifest = self.manifest()
        with patch.object(download, "urlopen") as request:
            status = download.main(["--manifest", str(manifest), "--data-dir", str(self.root / "data"), "--check", "--opd"])
        self.assertEqual(status, 1)
        self.assertFalse((self.root / "data").exists())
        request.assert_not_called()

    def test_full_download(self):
        """Publish a validated body and remove temporary transfer metadata."""
        with patch.object(download, "urlopen", return_value=Response(self.payload)):
            download.download_product(self.product)
        self.assertEqual(self.product.path.read_bytes(), self.payload)
        self.assertFalse(self.partial.exists())
        self.assertFalse(Path(str(self.partial) + ".http.json").exists())

    def test_ready_product_skips_network(self):
        """Do not re-download a complete validated FITS."""
        self.product.path.parent.mkdir(parents=True)
        self.product.path.write_bytes(self.payload)
        with patch.object(download, "urlopen") as request:
            download.download_product(self.product)
        request.assert_not_called()

    def test_wrong_completed_product_is_preserved(self):
        """Refuse to overwrite a different filter with the same apparent filename."""
        wrong = fits_bytes(self.name, band="F090W")
        self.product.path.parent.mkdir(parents=True)
        self.product.path.write_bytes(wrong)
        with patch.object(download, "urlopen") as request:
            with self.assertRaisesRegex(ValueError, "FILTER"):
                download.download_product(self.product)
        self.assertEqual(self.product.path.read_bytes(), wrong)
        request.assert_not_called()

    def test_validated_resume(self):
        """Append only the exact advertised suffix of the previously saved entity."""
        offset = len(self.payload) // 2
        self.partial_file(offset)
        response = Response(self.payload[offset:], 206, **{"Content-Range": f"bytes {offset}-{len(self.payload)-1}/{len(self.payload)}"})
        with patch.object(download, "urlopen", return_value=response) as request:
            download.download_product(self.product)
        self.assertEqual(request.call_args.args[0].get_header("Range"), f"bytes={offset}-")
        self.assertEqual(request.call_args.args[0].get_header("If-range"), '"fixture-v1"')
        self.assertEqual(self.product.path.read_bytes(), self.payload)

    def test_bad_content_range_preserves_prefix(self):
        """Reject an incorrect start offset before appending any received bytes."""
        offset = len(self.payload) // 2
        self.partial_file(offset)
        response = Response(self.payload[offset:], 206, **{"Content-Range": f"bytes 1-{len(self.payload)-1}/{len(self.payload)}"})
        with patch.object(download, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                download.download_product(self.product)
        self.assertEqual(self.partial.read_bytes(), self.payload[:offset])

    def test_changed_entity_on_partial_response_is_rejected(self):
        """Do not mix bytes when a server violates the If-Range contract."""
        offset = len(self.payload) // 2
        self.partial_file(offset)
        response = Response(self.payload[offset:], 206, **{
            "Content-Range": f"bytes {offset}-{len(self.payload)-1}/{len(self.payload)}", "ETag": '"different"'})
        with patch.object(download, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "entity changed"):
                download.download_product(self.product)

    def test_ignored_range_restarts_instead_of_appending(self):
        """A complete HTTP 200 body replaces the partial body, never doubles it."""
        self.partial_file(len(self.payload) // 2)
        with patch.object(download, "urlopen", return_value=Response(self.payload)):
            download.download_product(self.product)
        self.assertEqual(self.product.path.read_bytes(), self.payload)

    def test_unidentified_partial_is_not_appended(self):
        """A legacy prefix without an HTTP validator must be downloaded afresh."""
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(b"unidentified old content")
        with patch.object(download, "urlopen", return_value=Response(self.payload)) as request:
            download.download_product(self.product)
        self.assertIsNone(request.call_args.args[0].get_header("Range"))
        self.assertEqual(self.product.path.read_bytes(), self.payload)

    def test_content_length_mismatch_does_not_create_partial(self):
        """Detect archive-size drift before writing any body to disk."""
        response = Response(self.payload, **{"Content-Length": str(len(self.payload) + 2880)})
        with patch.object(download, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "manifest expects"):
                download.download_product(self.product)
        self.assertFalse(self.partial.exists())

    def test_bad_checksum_is_not_published(self):
        """A structurally valid but corrupted download stays a diagnostic .part file."""
        damaged = bytearray(self.payload)
        damaged[5760] ^= 1  # First SCI data byte after two FITS header blocks.
        with patch.object(download, "urlopen", return_value=Response(bytes(damaged))):
            with self.assertRaisesRegex(ValueError, "[Cc]hecksum|[Dd]atasum"):
                download.download_product(self.product)
        self.assertFalse(self.product.path.exists())
        self.assertTrue(self.partial.exists())

    def test_valid_header_revision_is_accepted_with_warning(self):
        """Preserve a complete local FITS with a small, explicitly reported size drift."""
        original = fits_bytes(self.name, pixels=320)
        revised = fits_bytes(self.name, pixels=320, extra_cards=40)
        product = replace(self.product, size=len(original))
        product.path.parent.mkdir(parents=True)
        product.path.write_bytes(revised)
        with patch.object(download, "urlopen") as request, patch.object(download, "log") as log:
            download.download_product(product)
        request.assert_not_called()
        self.assertTrue(any("WARNING" in call.args[0] for call in log.call_args_list))
        self.assertEqual(product.path.read_bytes(), revised)

    def test_download_uses_authoritative_http_size_within_tolerance(self):
        """A fully validated archive header revision uses HTTP size, not stale metadata."""
        original = fits_bytes(self.name, pixels=320)
        revised = fits_bytes(self.name, pixels=320, extra_cards=40)
        product = replace(self.product, size=len(original))
        with patch.object(download, "urlopen", return_value=Response(revised)):
            download.download_product(product)
        self.assertEqual(product.path.read_bytes(), revised)

    def test_small_truncation_is_not_mistaken_for_header_revision(self):
        """Size tolerance never bypasses SCI completeness or exact HDU byte extents."""
        complete = fits_bytes(self.name, pixels=320)
        product = replace(self.product, size=len(complete))
        product.path.parent.mkdir(parents=True)
        product.path.write_bytes(complete[:-2880])
        with self.assertRaises((ValueError, OSError, TypeError)):
            download.validate_fits(product.path, product)

    def test_http_size_is_exact_even_inside_manifest_tolerance(self):
        """A declared HTTP byte count remains exact even for an otherwise valid FITS."""
        complete = fits_bytes(self.name, pixels=320)
        product = replace(self.product, size=len(complete))
        product.path.parent.mkdir(parents=True)
        product.path.write_bytes(complete)
        with self.assertRaisesRegex(ValueError, "HTTP response requires exactly"):
            download.validate_fits(product.path, product, expected_size=len(complete) + 2880)

    def test_interrupted_transfer_resumes_on_retry(self):
        """A short body retains its prefix and retries from the actual saved byte."""
        offset = len(self.payload) // 2
        first = Response(self.payload[:offset], **{"Content-Length": str(len(self.payload))})
        second = Response(self.payload[offset:], 206, **{"Content-Range": f"bytes {offset}-{len(self.payload)-1}/{len(self.payload)}"})
        with patch.object(download, "urlopen", side_effect=[first, second]) as request, patch.object(download.time, "sleep"):
            download.download_product(self.product)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args.args[0].get_header("Range"), f"bytes={offset}-")
        self.assertEqual(self.product.path.read_bytes(), self.payload)

    def test_completed_partial_needs_no_http_request(self):
        """Recover an interruption after download completion but before final rename."""
        self.partial_file(len(self.payload))
        with patch.object(download, "urlopen") as request:
            download.download_product(self.product)
        request.assert_not_called()
        self.assertEqual(self.product.path.read_bytes(), self.payload)

    def test_permanent_http_failure_is_not_retried(self):
        """A missing MAST product cannot be fixed by repeating a 404 request."""
        error = HTTPError(self.product.url, 404, "missing", {}, None)
        with patch.object(download, "urlopen", side_effect=error) as request:
            with self.assertRaises(HTTPError):
                download.download_product(self.product)
        self.assertEqual(request.call_count, 1)

    def test_transient_failures_have_finite_retries(self):
        """A persistent service error stops at the configured attempt count."""
        error = HTTPError(self.product.url, 503, "unavailable", {}, None)
        with patch.object(download, "urlopen", side_effect=error) as request, patch.object(download.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
                download.download_product(self.product, attempts=3)
        self.assertEqual(request.call_count, 3)

    def test_opd_check_is_offline(self):
        """An existing dated OPD satisfies the seven-day policy without importing STPSF."""
        self.product.path.parent.mkdir(parents=True)
        self.product.path.write_bytes(self.payload)
        opd_dir = self.root / "data" / "wss_opd"
        opd_dir.mkdir()
        (opd_dir / "wavefront.fits").write_bytes(fits_bytes("wavefront.fits", date="2023-01-02"))
        with patch.object(download, "urlopen") as request:
            self.assertEqual(download.prepare_opds([self.product], self.root / "data", check=True), 0)
        request.assert_not_called()

    def test_missing_opd_offline_does_not_create_directory(self):
        """An offline OPD check reports missing coverage without fetching anything."""
        self.product.path.parent.mkdir(parents=True)
        self.product.path.write_bytes(self.payload)
        self.assertEqual(download.prepare_opds([self.product], self.root / "data", check=True), 1)
        self.assertFalse((self.root / "data" / "wss_opd").exists())

    def test_explicit_opd_uses_public_client(self):
        """Exercise OPD retrieval with a fake STPSF client and no external connection."""
        self.product.path.parent.mkdir(parents=True)
        self.product.path.write_bytes(self.payload)

        def save_opd(_time, *, choice, verbose, output_path):
            """Emulate the public STPSF signature by creating a tiny local OPD."""
            self.assertEqual(choice, "closest")
            path = Path(output_path) / "wavefront.fits"
            path.write_bytes(fits_bytes(path.name, date="2023-01-02"))
            return str(path)

        fake = types.SimpleNamespace(mast_wss=types.SimpleNamespace(get_opd_at_time=save_opd))
        with patch.dict("sys.modules", {"stpsf": fake}):
            self.assertEqual(download.prepare_opds([self.product], self.root / "data"), 0)


if __name__ == "__main__":
    unittest.main()
