"""Small deterministic checks of the standalone spectral path; no real galaxies."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.fft import fft2

from sbf.spectra import (
    SpectralConfig, combine_annuli, expectation_profiles, process_spectra,
    save_normalized_residual,
)
from sbf.spectrum_math import (
    monte_carlo_expectation, power_to_magnitude, psf_transfer,
    radial_mean_sem, radial_plan, weighted_fit,
)


class SpectralKernelsTest(unittest.TestCase):
    """Unit, normalization and covariance checks independent of old modules."""

    def test_published_defaults(self):
        """Freeze the adopted numerical settings, not experimental alternatives."""
        config = SpectralConfig()
        self.assertEqual((config.clip_sigma, config.k_bins, config.e_realizations,
                          config.random_seed, config.crop_pad_pixels), (3.5, 80, 64, 1489, 129))
        self.assertEqual(config.kmins, (0.01, 0.03, 0.04))
        self.assertEqual((config.adopted_kmin, config.kmax), (0.04, 0.25))

    def test_hermitian_sem_against_explicit_unique_pairs(self):
        """Compare bincount output with weighted independent conjugate pairs."""
        for shape in ((32, 40), (31, 37)):
            rng = np.random.default_rng(581)
            power = np.abs(fft2(rng.normal(size=shape))) ** 2
            plan = radial_plan(shape, 12)
            mean, sem, count = radial_mean_sem(power, plan, 2)
            unique = {}
            for y in range(shape[0]):
                for x in range(shape[1]):
                    pair = ((-y) % shape[0], (-x) % shape[1])
                    if (y, x) > pair:
                        continue
                    index = y * shape[1] + x
                    if not plan["valid"][index]:
                        continue
                    weight = 1 if (y, x) == pair else 2
                    unique.setdefault(plan["ids"][index], []).append((power[y, x], weight))
            for index, entries in unique.items():
                values, weights = np.array(entries).T
                if len(values) < 2:
                    continue
                total, squared = weights.sum(), (weights**2).sum()
                expected_mean = np.average(values, weights=weights)
                variance = np.sum(weights * (values - expected_mean)**2) / (total - squared / total)
                self.assertAlmostEqual(mean[index], expected_mean, places=9)
                self.assertAlmostEqual(sem[index], np.sqrt(variance * squared / total**2), places=9)
                self.assertEqual(count[index], total)

    def test_fit_covariance_and_negative_intercept(self):
        """The original unconstrained WLS permits P1<0 and scales covariance only up."""
        expectation = np.linspace(0.1, 0.9, 20)
        error = np.linspace(0.004, 0.012, 20)
        values = 0.9 * expectation - 0.05 + 0.025 * np.sin(np.arange(20))
        fit = weighted_fit(values, error, expectation)
        design = np.column_stack((expectation, np.ones(20)))
        covariance0 = np.linalg.inv(design.T @ ((1 / error**2)[:, None] * design))
        beta = covariance0 @ design.T @ (values / error**2)
        self.assertAlmostEqual(fit["P0"], beta[0], places=12)
        self.assertLess(fit["P1"], 0)
        self.assertAlmostEqual(fit["P0_sigma"]**2, covariance0[0, 0] * max(fit["chi2_reduced"], 1), places=12)

    def test_flux_conversion_and_invalid_power(self):
        """One AB-reference pixel gives zero mag; power scales logarithmically."""
        area = 1e-14
        self.assertAlmostEqual(power_to_magnitude(3631 / (1e6 * area), area), 0)
        self.assertAlmostEqual(power_to_magnitude(10, area) - power_to_magnitude(1, area), -2.5)
        for power in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                power_to_magnitude(power, area)

    def test_half_difference_not_added_to_error(self):
        """A radial gradient remains diagnostic, while common terms do not average down."""
        rows = [{"ring": ring, "requested_kmin": 0.04, "mbar": value,
                 "sigma_weight_mag": 0.02, "sigma_spectrum_mag": 0.02,
                 "sigma_psf_mag": 0.003, "sigma_Pr_mag": 0.002, "sigma_sky_mag": 0.004}
                for ring, value in (("inner", 28.0), ("outer", 29.0))]
        result = combine_annuli(rows, SpectralConfig())
        self.assertEqual(result["annulus_half_difference"], 0.5)
        self.assertEqual(result["mbar"], 28.5)
        self.assertAlmostEqual(result["sigma_mbar_internal"], np.sqrt(0.02**2 / 2 + 0.003**2 + 0.002**2 + 0.004**2))
        self.assertLess(result["sigma_mbar_internal"], result["annulus_half_difference"])


class SpectralProductsTest(unittest.TestCase):
    """Exercise actual FITS/CSV boundaries with artificial, small images."""

    def setUp(self):
        """Create a private test directory and a known SBF plus white-noise image."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shape = (256, 256)
        yy, xx = np.indices(shape)
        model = (25 + 150 * np.exp(-np.hypot(xx - 128, yy - 128) / 60)).astype(np.float32)
        py, px = np.indices((9, 9))
        psf = np.exp(-((px - 4)**2 + (py - 4)**2) / (2 * 1.15**2))
        psf /= psf.sum()
        rng = np.random.default_rng(20260925)
        self.injected_p0, self.injected_p1 = 0.9, 0.04
        q = np.sqrt(self.injected_p0) * np.real(np.fft.ifft2(
            fft2(rng.normal(size=shape)) * psf_transfer(psf, shape)
        )) + np.sqrt(self.injected_p1) * rng.normal(size=shape)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[70:84, 120:132] = 1
        raw = np.asarray(q * np.sqrt(model), dtype=np.float32)
        for name, array in (("residual", raw), ("model", model), ("mask", mask)):
            fits.PrimaryHDU(array).writeto(self.root / f"{name}.fits")
        fits.PrimaryHDU(np.array([psf], dtype=np.float32)).writeto(self.root / "psfs.fits")
        self.source = {
            "galaxy": "SYNTHETIC", "filter": "F150W",
            "residual_path": str(self.root / "residual.fits"),
            "model_path": str(self.root / "model.fits"), "mask_path": str(self.root / "mask.fits"),
            "psf_path": str(self.root / "psfs.fits"), "pixel_scale_arcsec": 1.0,
            "pixel_area_sr": 2.2588e-14, "center_xy": [128.0, 128.0], "sky_sigma": 0.02,
            "rings": {"inner": {"radii_arcsec": [30, 60], "Pr": 0.01},
                      "outer": {"radii_arcsec": [60, 105], "Pr": 0.01}},
        }

    def test_global_normalization_and_clipping(self):
        """Both annuli use the same thresholds measured on the full valid model."""
        raw = fits.getdata(self.source["residual_path"])
        model = fits.getdata(self.source["model_path"])
        valid = ~fits.getdata(self.source["mask_path"]).astype(bool)
        config = SpectralConfig()
        path = self.root / "normalized.fits"
        limits = save_normalized_residual(self.source, path, config)
        _, median, scale = sigma_clipped_stats(raw[valid] / np.sqrt(model[valid].astype(float)), sigma=3.5, maxiters=5)
        self.assertEqual(limits["lower"], median - 3.5 * scale)
        self.assertEqual(limits["upper"], median + 3.5 * scale)
        expected = np.clip(raw[valid] / np.sqrt(model[valid]), limits["lower"], limits["upper"])
        actual = fits.getdata(path)
        np.testing.assert_array_equal(actual[valid], expected)
        self.assertTrue(np.isnan(actual[~valid]).all())
        self.assertFalse(fits.getheader(path)["MEANSUB"])

    def test_end_to_end_known_signal_and_saved_fft_input(self):
        """Recover artificial SBF after persisted normalization and exact mean subtraction."""
        config = SpectralConfig(e_realizations=16, fft_workers=1)
        result = process_spectra(self.source, self.root / "spectra", config, progress=lambda _: None)
        normalized = fits.getdata(result["normalized_fits"])
        for ring, path in result["ring_fits"].items():
            with fits.open(path) as hdul:
                window = hdul["WINDOW"].data.astype(bool)
                expected = np.zeros(normalized.shape)
                expected[window] = normalized[window].astype(float) - np.mean(normalized[window].astype(float))
                np.testing.assert_array_equal(hdul["FFTINPUT"].data, expected)
                self.assertAlmostEqual(hdul["FFTINPUT"].data[window].mean(), 0, places=14)
                self.assertTrue(np.isnan(hdul[0].data[~window]).all())
        fits_table = pd.read_csv(result["table_paths"]["fit_summary"])
        adopted = fits_table[np.isclose(fits_table.requested_kmin, 0.04)]
        self.assertEqual(set(adopted.ring), {"inner", "outer"})
        # This finite simulation checks normalization, not unmodelled real-image systematics.
        np.testing.assert_allclose(adopted.P0, self.injected_p0, rtol=0.2)
        expected_mag = power_to_magnitude(self.injected_p0 - 0.01, self.source["pixel_area_sr"])
        self.assertLess(abs(result["summary"]["mbar"] - expected_mag), 0.15)
        self.assertGreater(result["summary"]["sigma_mbar_internal"], 0)

    def test_expectation_cache_checks_actual_mask_and_settings(self):
        """E(k) cache has no hashes and rejects changed masks instead of trusting filenames."""
        config = SpectralConfig(e_realizations=2, min_modes_per_bin=2)
        window = np.ones((32, 32), dtype=bool)
        plan = radial_plan(window.shape, config.k_bins)
        psfs = np.ones((1, 3, 3)) / 9
        path = self.root / "expectation.npz"
        messages = []
        first = expectation_profiles(window, plan, psfs, path, config, messages.append)
        second = expectation_profiles(window, plan, psfs, path, config, messages.append)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(any("cache hit" in message for message in messages))
        window[:10, :10] = False
        changed = expectation_profiles(window, plan, psfs, path, config, messages.append)
        self.assertFalse(np.allclose(first, changed, equal_nan=True))


if __name__ == "__main__":
    unittest.main()
