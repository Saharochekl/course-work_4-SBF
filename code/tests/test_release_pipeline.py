"""Offline orchestration/checkpoint tests; all heavy SBF stages are mocked."""

import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from astropy.io import fits

from sbf import pipeline


def write_csv(path, rows):
    """Create a tiny input/result table using its first row as the column schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_bytes(name, band):
    """Create one valid tiny FITS without touching real project data."""
    primary = fits.PrimaryHDU()
    primary.header.update(PROGRAM="03055", FILTER=band, FILENAME=name)
    output = io.BytesIO()
    fits.HDUList([primary, fits.ImageHDU(np.ones((4, 4)), name="SCI")]).writeto(output)
    return output.getvalue()


def fake_prepare(signal, color, output, galaxy, band, metadata, stpsf, opd,
                 reference_center=None, progress=print):
    """Represent expensive preparation with one image and a final completion marker."""
    output.mkdir(parents=True, exist_ok=True)
    fits.writeto(output / "residual.fits", np.ones((4, 4)), overwrite=True)
    source = {"galaxy": galaxy, "filter": band,
              "center_world": reference_center or [123.0, 45.0], "residual_path": "residual.fits"}
    (output / "preparation.json").write_text(json.dumps(source), encoding="utf-8")
    return fake_load(output)


def fake_load(output):
    """Load the fake source contract and fail when one declared file disappears."""
    source = json.loads((output / "preparation.json").read_text(encoding="utf-8"))
    source["residual_path"] = str(output / source["residual_path"])
    if not Path(source["residual_path"]).is_file():
        raise FileNotFoundError(source["residual_path"])
    return source


def fake_spectra(source, output, progress=print):
    """Produce the minimal complete measurement contract, with no FFT or fit."""
    output.mkdir(parents=True, exist_ok=True)
    for name in ("normalized.fits", "inner.fits", "outer.fits"):
        fits.writeto(output / name, np.ones((4, 4)), overwrite=True)
    summary = {"galaxy": source["galaxy"], "filter": source["filter"],
               "mbar": 29.0, "sigma_mbar_internal": 0.03}
    write_csv(output / "summary.csv", [summary])
    return {"summary": summary, "normalized_fits": str(output / "normalized.fits"),
            "ring_fits": {"inner": str(output / "inner.fits"), "outer": str(output / "outer.fits")},
            "table_paths": {"summary": str(output / "summary.csv")}}


class ReleasePipelineTests(unittest.TestCase):
    """Verify release CLI isolation, restart semantics, and portable output paths."""

    def setUp(self):
        """Build one complete target and one deliberately absent, unselected target."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.output = self.root / "runs" / "release"
        self.target = "NGC 1380"
        rows = []
        for target, obsid in ((self.target, "001"), ("NGC 1399", "002")):
            row = {"program": "3055", "target": target}
            for role, band in (("signal", "F150W"), ("color", "F090W")):
                name = f"jw03055-o{obsid}_t{obsid}_nircam_clear-{band.lower()}_i2d.fits"
                payload = image_bytes(name, band)
                row.update({f"{role}_filter": band, f"{role}_product": name,
                            f"{role}_product_uri": "mast:JWST/product/" + name,
                            f"{role}_content_length_bytes": len(payload)})
                if target == self.target:
                    path = self.data / target / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
            rows.append(row)
        write_csv(self.data / "config" / "targets_go3055_manifest.csv", rows)
        write_csv(self.data / "go3055_paper_iv_metadata.csv", [{"galaxy": self.target}])
        stpsf = self.data / "stpsf-data"
        stpsf.mkdir()
        (stpsf / "version.txt").write_text("test library\n")
        opd = self.data / "wss_opd"
        opd.mkdir()
        fits.writeto(opd / "test.fits", np.ones((4, 4)))
        self.prepare = Mock(side_effect=fake_prepare)
        self.load = Mock(side_effect=fake_load)
        self.spectra = Mock(side_effect=fake_spectra)
        self.modules = patch.dict(sys.modules, {
            "sbf.reduction": types.SimpleNamespace(prepare_source=self.prepare, load_source=self.load),
            "sbf.spectra": types.SimpleNamespace(process_spectra=self.spectra)})
        self.modules.start()
        self.quiet = patch.object(pipeline, "log")
        self.quiet.start()

    def tearDown(self):
        """Restore imported modules and remove only the fixture directory."""
        self.quiet.stop()
        self.modules.stop()
        self.tmp.cleanup()

    def arguments(self, *extra):
        """Return an isolated CLI independent of the real checkout and environment."""
        return ["--data-dir", str(self.data), "--output-dir", str(self.output),
                "--stpsf-dir", str(self.data / "stpsf-data"),
                "--galaxies", self.target, *extra]

    def band_dir(self, band="F150W"):
        """Resolve a fixture target's output directory."""
        return self.output / "NGC_1380" / band

    def records(self):
        """Read the aggregate measurement table, treating absence as no completed jobs."""
        path = self.output / "measurements.csv"
        if not path.exists():
            return []
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_dry_run_is_read_only_and_selected_target_only(self):
        """Unselected missing images/metadata do not fail or create a run directory."""
        before = {path.relative_to(self.root): path.stat().st_mtime_ns
                  for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(pipeline.main(self.arguments("--dry-run")), 0)
        after = {path.relative_to(self.root): path.stat().st_mtime_ns
                 for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(self.output.exists())
        self.prepare.assert_not_called()
        self.spectra.assert_not_called()

    def test_dry_run_reports_missing_selected_input(self):
        """The F090W colour image is required even for F150W-only processing."""
        next((self.data / self.target).glob("*f090w*.fits")).unlink()
        self.assertEqual(pipeline.main(self.arguments("--filters", "F150W", "--dry-run")), 1)
        self.assertFalse(self.output.exists())

    def test_f090w_only_requires_current_f150w_preparation(self):
        """A fresh F090W-only run must not silently adopt a different centre."""
        self.assertEqual(pipeline.main(self.arguments("--filters", "F090W", "--dry-run")), 1)
        self.assertFalse(self.output.exists())
        self.assertEqual(pipeline.main(self.arguments("--filters", "F150W")), 0)
        self.assertEqual(pipeline.main(self.arguments("--filters", "F090W")), 0)
        self.assertEqual(self.prepare.call_args.kwargs["reference_center"], [123.0, 45.0])

    def test_entrypoint_dry_run_from_another_directory(self):
        """The real script resolves imports correctly outside the checkout's cwd."""
        script = Path(pipeline.__file__).resolve().parents[1] / "jwst_sbf.py"
        result = subprocess.run([sys.executable, str(script), *self.arguments("--dry-run")],
                                cwd=self.root, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.output.exists())

    def test_direct_run_and_restart_reuse_both_stages(self):
        """A second invocation reopens completed products rather than rerunning work."""
        self.assertEqual(pipeline.main(self.arguments()), 0)
        self.assertEqual([call.args[4] for call in self.prepare.call_args_list], ["F150W", "F090W"])
        self.assertEqual(self.prepare.call_args_list[1].kwargs["reference_center"], [123.0, 45.0])
        self.assertEqual(len(self.records()), 2)
        self.assertEqual(pipeline.main(self.arguments()), 0)
        self.assertEqual(self.prepare.call_count, 2)
        self.assertEqual(self.spectra.call_count, 2)
        self.assertFalse((self.root / "legacy").exists())

    def test_force_spectra_reuses_source(self):
        """The spectral-only force flag must not redo galaxy modelling."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        self.assertEqual(pipeline.main([*args, "--force-spectra"]), 0)
        self.assertEqual(self.prepare.call_count, 1)
        self.assertEqual(self.spectra.call_count, 2)

    def test_force_source_rebuilds_both_stages(self):
        """A forced source rebuild necessarily discards the old spectral completion."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        self.assertEqual(pipeline.main([*args, "--force-source"]), 0)
        self.assertEqual(self.prepare.call_count, 2)
        self.assertEqual(self.spectra.call_count, 2)

    def test_spectral_failure_preserves_preparation_for_restart(self):
        """Restart after a failed fit reuses successful source preparation."""
        self.spectra.side_effect = RuntimeError("test spectral failure")
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 1)
        self.assertTrue((self.band_dir() / "source" / "preparation.json").exists())
        self.assertFalse((self.band_dir() / "spectra" / "measurement.json").exists())
        self.spectra.side_effect = fake_spectra
        self.assertEqual(pipeline.main(args), 0)
        self.assertEqual(self.prepare.call_count, 1)

    def test_forced_spectral_failure_removes_stale_aggregate(self):
        """A failed refit cannot leave the previous aggregate looking current."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        self.spectra.side_effect = RuntimeError("forced failure")
        self.assertEqual(pipeline.main([*args, "--force-spectra"]), 1)
        self.assertFalse((self.band_dir() / "spectra" / "measurement.json").exists())
        self.assertEqual(self.records(), [])

    def test_missing_source_marker_invalidates_old_spectra_before_rebuild(self):
        """Failed source reconstruction must not republish its obsolete spectrum."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        (self.band_dir() / "source" / "preparation.json").unlink()
        self.prepare.side_effect = RuntimeError("source rebuild failed")
        self.assertEqual(pipeline.main(args), 1)
        self.assertFalse((self.band_dir() / "spectra" / "measurement.json").exists())
        self.assertEqual(self.records(), [])

    def test_forced_spectra_with_broken_source_invalidates_old_marker(self):
        """Invalid source inputs cannot leave a forced measurement marked complete."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        (self.band_dir() / "source" / "residual.fits").unlink()
        self.assertEqual(pipeline.main([*args, "--force-spectra"]), 1)
        self.assertFalse((self.band_dir() / "spectra" / "measurement.json").exists())
        self.assertEqual(self.records(), [])

    def test_changed_input_requires_explicit_source_rebuild(self):
        """Size/time changes reject cache reuse instead of silently mixing inputs."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        metadata = self.data / "go3055_paper_iv_metadata.csv"
        metadata.write_text(metadata.read_text() + "\n")
        self.assertEqual(pipeline.main(args), 1)
        self.assertEqual(self.prepare.call_count, 1)
        self.assertEqual(self.records(), [])
        self.assertEqual(pipeline.main([*args, "--force-source"]), 0)
        self.assertEqual(self.prepare.call_count, 2)

    def test_completed_result_is_portable(self):
        """Published product paths remain valid after moving the output directory."""
        self.assertEqual(pipeline.main(self.arguments("--filters", "F150W")), 0)
        result = json.loads((self.band_dir() / "spectra" / "measurement.json").read_text())
        values = [result["normalized_fits"], *result["ring_fits"].values(), *result["table_paths"].values()]
        self.assertTrue(all(Path(value).name == value for value in values))
        moved = self.root / "other-place" / "spectra"
        shutil.copytree(self.band_dir() / "spectra", moved)
        self.assertIsNotNone(pipeline.stored_result(moved))

    def test_relocated_data_and_runs_resume_without_old_paths(self):
        """Moving a complete data/run tree preserves the checkpoints and file contracts."""
        self.assertEqual(pipeline.main(self.arguments()), 0)
        moved = self.root / "relocated"
        shutil.copytree(self.data, moved / "data")
        shutil.copytree(self.output, moved / "runs")
        args = ["--data-dir", str(moved / "data"), "--output-dir", str(moved / "runs"),
                "--stpsf-dir", str(moved / "data" / "stpsf-data"), "--galaxies", self.target]
        shutil.rmtree(self.data)
        self.assertEqual(pipeline.main(args), 0)
        self.assertEqual(self.prepare.call_count, 2)
        self.assertEqual(self.spectra.call_count, 2)

    def test_interrupted_forced_refit_does_not_leave_stale_aggregate(self):
        """A keyboard interrupt preserves source cache but not an obsolete distance row."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        self.spectra.side_effect = KeyboardInterrupt
        self.assertEqual(pipeline.main([*args, "--force-spectra"]), 130)
        self.assertFalse((self.band_dir() / "spectra" / "measurement.json").exists())
        self.assertEqual(self.records(), [])

    def test_missing_completed_table_triggers_spectral_rebuild(self):
        """A completion marker alone is insufficient when a result table is absent."""
        args = self.arguments("--filters", "F150W")
        self.assertEqual(pipeline.main(args), 0)
        (self.band_dir() / "spectra" / "summary.csv").unlink()
        self.assertEqual(pipeline.main(args), 0)
        self.assertEqual(self.prepare.call_count, 1)
        self.assertEqual(self.spectra.call_count, 2)

    def test_f150w_failure_prevents_unmatched_f090w_job(self):
        """The two-band run never silently switches F090W centre after F150W failure."""
        self.prepare.side_effect = RuntimeError("F150W unavailable")
        self.assertEqual(pipeline.main(self.arguments()), 1)
        self.assertEqual(self.prepare.call_count, 1)
        self.assertFalse(self.band_dir("F090W").exists())

    def test_run_lock_prevents_concurrent_writers(self):
        """A second invocation cannot write into a directory held by an active run."""
        with pipeline.exclusive_run(self.output):
            self.assertEqual(pipeline.main(self.arguments()), 1)
        self.prepare.assert_not_called()
        self.spectra.assert_not_called()

    def test_journal_reports_failed_stage_and_timestamps(self):
        """An interrupted computation has an explicit failure row rather than done."""
        self.spectra.side_effect = RuntimeError("controlled test failure")
        self.assertEqual(pipeline.main(self.arguments("--filters", "F150W")), 1)
        with (self.output / "progress.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["stage"], "failed")
        self.assertTrue(row["started"])
        self.assertTrue(row["finished"])
        self.assertIn("controlled test failure", row["message"])


if __name__ == "__main__":
    unittest.main()
