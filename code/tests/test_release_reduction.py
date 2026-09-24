"""Small offline tests of image preparation; no notebook or real galaxy runs."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from sbf.image_background import ARCSEC2_PER_SR, estimate_sky, guess_center, read_image
from sbf.image_color import measure_colors
from sbf.image_model import bootstrap_rank, check_sequence, choose_center, sequence_diagnostics
from sbf.image_psf import PSF_SIZE, build_psfs, detector_psf, observation_time, select_wavefronts
from sbf.image_sources import build_catalogue, build_premask, fit_luminosity_function, integrate_unresolved_variance
from sbf.reduction import load_source, prepare_source
from sbf.pipeline import collect_measurements, matched_color_columns


class ReductionTests(unittest.TestCase):
    """Exercise units, masks, QC, unresolved variance and portable manifests."""

    def setUp(self):
        """Allocate one disposable test directory and reproducible array fixture."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def image_file(self, image, weight=None, filter_name='F150W', name='science.fits'):
        """Write a minimal i2d fixture with valid sky-coordinate and unit metadata."""
        header = fits.Header({'PIXAR_SR': .03 ** 2 * ARCSEC2_PER_SR, 'BUNIT': 'MJy/sr',
                              'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN', 'CRPIX1': 20., 'CRPIX2': 20.,
                              'CRVAL1': 30., 'CRVAL2': -10., 'CDELT1': -.03 / 3600, 'CDELT2': .03 / 3600})
        primary = fits.PrimaryHDU(header=fits.Header({'FILTER': filter_name, 'TARG_RA': 30., 'TARG_DEC': -10.}))
        hdus = [primary, fits.ImageHDU(image, header, name='SCI')]
        if weight is not None:
            hdus.append(fits.ImageHDU(weight, name='WHT'))
        path = self.root / name
        fits.HDUList(hdus).writeto(path)
        return path

    def test_fits_weight_and_unit_validation(self):
        """Zero weights and NaNs are invalid; filter/unit mismatches are fatal."""
        image = np.ones((40, 40)); image[0, 0] = np.nan
        weight = np.ones_like(image); weight[0, 1] = 0
        path = self.image_file(image, weight)
        _, valid, _, _, _, area = read_image(path, 'F150W')
        self.assertEqual(valid.sum(), image.size - 2)
        self.assertAlmostEqual(area / ARCSEC2_PER_SR, .03 ** 2)
        with self.assertRaises(ValueError):
            read_image(path, 'F090W')
        with fits.open(path, mode='update') as hdul:
            hdul['SCI'].header['BUNIT'] = 'electron/s'
        with self.assertRaises(ValueError):
            read_image(path)

    def test_center_and_f090_guard(self):
        """An off-target bright feature cannot displace the accepted F090W anchor."""
        yy, xx = np.indices((400, 400))
        image = 30 * np.exp(-((xx - 200) ** 2 + (yy - 200) ** 2) / 300.)
        valid = np.ones_like(image, dtype=bool)
        x, y = guess_center(image, valid)
        self.assertLess(np.hypot(x - 200, y - 200), 5)
        image += 100 * np.exp(-((xx - 320) ** 2 + (yy - 200) ** 2) / 100.)
        self.assertEqual(choose_center(image, valid, ~valid, 'F090W', (200., 200.)), (200., 200.))
        with self.assertRaises(ValueError):
            choose_center(image, valid, ~valid, 'F090W', (-1, 5))

    def isophotes(self, stops=None):
        """Create smooth converged isophotes that cross the axial PA wrap."""
        return [SimpleNamespace(sma=20. + i * 20, x0=50., y0=50., eps=.2,
                                pa=np.pi - .001 if i < 5 else .001,
                                intens=100. / (i + 1), stop_code=0 if stops is None else stops[i])
                for i in range(12)]

    def test_qc_wrap_and_frozen_fit_rejection(self):
        """An axial PA wrap is continuous, while propagated frozen fits fail QC."""
        good = sequence_diagnostics(self.isophotes(), (50., 50.))
        self.assertLess(good['max_shape_step'], .001)
        self.assertTrue(check_sequence(good, 150.)[0])
        bad = sequence_diagnostics(self.isophotes([4] * 12), (50., 50.))
        self.assertFalse(check_sequence(bad, 150.)[0])
        self.assertLess(bootstrap_rank(good, 50., 1), bootstrap_rank(bad, 50., 1))

    def test_empty_qc_rejected(self):
        """An empty failed solver result never counts as a valid cached model."""
        self.assertFalse(check_sequence(sequence_diagnostics([], (0., 0.)), 100.)[0])

    def test_lf_sparse_data_not_silently_zero(self):
        """Insufficient LF samples produce no fit instead of a false zero P_r."""
        self.assertIsNone(fit_luminosity_function([23., 24.], 100., 25.))
        with self.assertRaises(ValueError):
            integrate_unresolved_variance(None, 25., 1e-14, .1)

    def test_background_variance_integral(self):
        """Check the numerical LF integral against its finite-range analytic value."""
        fit = {'gclf_phi_peak': 0., 'gclf_turnover_mag': 25., 'background_phi_mcut': 1e-5, 'lf_gamma': .3}
        mcut, area, inverse = 25., 1e-14, .1
        result = integrate_unresolved_variance(fit, mcut, area, inverse)
        zeropoint = -2.5 * np.log10(1e6 * area / 3631.)
        expected = 1e-5 * 10 ** (-.8 * (mcut - zeropoint)) * (1 - 10 ** (-.5 * 12)) / (.5 * np.log(10)) * inverse
        self.assertAlmostEqual(result['Pr'] / expected, 1., places=5)
        self.assertEqual(result['Pr_gc'], 0.)

    def test_catalogue_signed_flux_and_final_mask(self):
        """A final mask follows the same catalogue m_cut used by unresolved counts."""
        shape = (40, 40)
        model = np.full(shape, 10.)
        image = model.copy(); labels = np.zeros(shape, dtype=int)
        for label in range(1, 11):
            labels[label * 3:label * 3 + 2, 10:12] = label
            image[label * 3:label * 3 + 2, 10:12] += label
        fake = SimpleNamespace(labels=np.arange(1, 11), data=labels)
        with patch('sbf.image_sources.segment', return_value=fake):
            cat, segmentation, mask, cut, method = build_catalogue(
                image, model, np.ones(shape, bool), np.ones(shape), np.zeros(shape, bool), 1e-14, self.root)
        np.testing.assert_allclose(cat.flux_img_signed, np.arange(10, 0, -1) * 4.)
        self.assertTrue(np.any(mask))
        self.assertTrue(np.all(cat.mask_brighter_than_mcut == (cat.mag_ab <= cut)))
        self.assertEqual(method, 'catalog_quantile_fallback')

    def test_psf_extension_normalization_and_sampling(self):
        """Only detector-sampled PSFs with consistent pixel scale are accepted."""
        hdu = fits.ImageHDU(np.ones((PSF_SIZE, PSF_SIZE)), name='DET_DIST')
        hdu.header['PIXELSCL'] = .03
        product = fits.HDUList([fits.PrimaryHDU(), hdu])
        result, _, _ = detector_psf(product, .03)
        self.assertAlmostEqual(result.sum(), 1.)
        with self.assertRaises(ValueError):
            detector_psf(product, .06)

    def test_psf_missing_reference_data_fails_before_import(self):
        """An empty reference directory must not trigger any implicit download."""
        with self.assertRaises(FileNotFoundError):
            build_psfs({}, {}, 'F150W', .03, self.root, self.root, self.root, lambda _: None)

    def test_wavefront_time_selection(self):
        """Select time-matched physical WSS dates, not filesystem modification time."""
        for index, date in enumerate(('2023-01-02', '2023-01-20')):
            fits.HDUList([fits.PrimaryHDU(header=fits.Header({'DATE-OBS': date})),
                          fits.ImageHDU(np.ones((4, 4)), name='RESULT_PHASE')]).writeto(self.root / f'{index}.fits')
        rows = select_wavefronts(self.root, Time('2023-01-01'), 3)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][0], 1.)
        self.assertEqual(float(observation_time({'MJD-AVG': 60000}).mjd), 60000.)

    def test_scalar_sky_and_brightness_dependent_noise(self):
        """Exercise actual small-image background/noise estimators, not mocked science."""
        rng = np.random.default_rng(156)
        yy, xx = np.indices((512, 512))
        radius = np.hypot(xx - 256, yy - 256)
        model = 200 * np.exp(-radius / 80.)
        image = model + 1.2 + rng.normal(size=model.shape) * np.sqrt(model + 1)
        valid = np.ones(model.shape, bool)
        sky, sigma, details = estimate_sky(image, valid, (256, 256), .25, lambda _: None)
        self.assertTrue(np.isfinite([sky, sigma]).all())
        values = [details[key] for key in ['four_corners', 'r_quarter_profile', 'iterative_smooth_residual'] if np.isfinite(details[key])]
        self.assertEqual(sky, float(np.median(values)))
        self.assertEqual(sigma, float(np.max(abs(np.asarray(values) - sky))))
        with patch('sbf.image_sources.segment', return_value=None):
            mask, external, noise = build_premask(image - sky, valid, (256, 256), .25, 'F150W', self.root)
        self.assertFalse(mask.any())
        self.assertFalse(external.any())
        self.assertTrue(np.isfinite(noise).all())
        self.assertTrue((noise > 0).all())
        noise_table = pd.read_csv(self.root / 'premask_noise.csv')
        self.assertTrue((np.diff(noise_table.sigma_monotonic) >= 0).all())

    def test_prepare_contract_and_relocation(self):
        """Mock slow solvers but exercise actual FITS products and portable manifest."""
        image = np.full((40, 40), 12.)
        path = self.image_file(image)
        out = self.root / 'source'
        shape = image.shape
        zero = np.zeros(shape, bool)
        rings = {name: {'radii_arcsec': radii, 'Pr': .001} for name, radii in
                 [('inner', [8.2, 16.4]), ('outer', [16.4, 32.8])]}

        def psfs(*args):
            """Write a tiny valid PSF product without invoking STPSF."""
            target = out / 'psf_library.fits'
            fits.writeto(target, np.ones((1, 3, 3)) / 9, overwrite=True)
            return target

        with patch('sbf.reduction.estimate_sky', return_value=(1., .01, {})), \
             patch('sbf.reduction.build_premask', return_value=(zero, zero, image)), \
             patch('sbf.reduction.choose_center', return_value=(20., 20.)), \
             patch('sbf.reduction.build_model', return_value=(np.full(shape, 10., dtype='f4'), (20., 20.), {})), \
             patch('sbf.reduction.build_catalogue', return_value=(None, None, zero, 25., 'test')), \
             patch('sbf.reduction.unresolved_variance', return_value=rings), \
             patch('sbf.reduction.build_psfs', side_effect=psfs):
            result = prepare_source(path, None, out, 'test galaxy', 'F150W', {}, self.root, self.root, progress=lambda _: None)
        self.assertEqual(result['center_xy'], [20., 20.])
        np.testing.assert_allclose(fits.getdata(result['residual_path']), 1.)
        raw = json.loads((out / 'preparation.json').read_text())
        self.assertEqual(raw['residual_path'], 'residual.fits')
        relocated = self.root / 'relocated'
        out.rename(relocated)
        self.assertTrue(Path(load_source(relocated)['psf_path']).is_file())
        with fits.open(relocated / 'residual.fits', mode='update') as hdul:
            hdul[0].header['SBF_NORM'] = True
        with self.assertRaises(ValueError):
            load_source(relocated)

    def test_matched_colour_extinction_and_ring_outputs(self):
        """Exercise WCS reprojection and PSF matching on a positive two-band fixture."""
        yy, xx = np.indices((256, 256))
        image150 = 30 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / 10000.)
        path = self.image_file(image150 * .6 + 1.2, filter_name='F090W')
        header = fits.getheader(path, 'SCI')
        ypsf, xpsf = np.indices((33, 33))
        paths = []
        for name, width in [('150', 2.), ('090', 1.)]:
            array = np.exp(-((xpsf - 16) ** 2 + (ypsf - 16) ** 2) / (2 * width ** 2))
            output = self.root / f'psf{name}.fits'
            fits.writeto(output, (array / array.sum())[None])
            paths.append(output)
        good = np.ones(image150.shape, bool)
        metadata = {'A_F090W': .03, 'A_F150W': .01, 'sigma_color_extinction': .005}
        with patch('sbf.image_color.corner_sky', return_value=1.2):
            output = measure_colors(image150, good, header, ~good, (128., 128.), .25,
                                     path, *paths, metadata, self.root)
        table = pd.read_csv(output)
        self.assertEqual(table.region.tolist(), ['inner', 'outer'])
        self.assertTrue(np.isfinite(table.color_F090W_F150W).all())
        np.testing.assert_allclose(table.color_F090W_F150W_observed - table.color_F090W_F150W, .02)
        self.assertTrue((table.n_clip > 100).all())

    def test_aggregate_uses_own_filter_weights_for_shared_ring_colours(self):
        """Shared annular photometry retains the original band-specific SBF weights."""
        galaxy = self.root / 'NGC_1380'
        source = galaxy / 'F150W' / 'source'
        source.mkdir(parents=True)
        (source / 'preparation.json').write_text(json.dumps({'color_annuli_path': 'color_annuli.csv'}))
        pd.DataFrame([
            {'region': 'inner', 'color_F090W_F150W_observed': .5,
             'color_F090W_F150W_extinction_corrected': .48, 'sigma_color_extinction': .004},
            {'region': 'outer', 'color_F090W_F150W_observed': .7,
             'color_F090W_F150W_extinction_corrected': .68, 'sigma_color_extinction': .004},
        ]).to_csv(source / 'color_annuli.csv', index=False)
        for band in ('F150W', 'F090W'):
            directory = galaxy / band / 'spectra'
            directory.mkdir(parents=True)
            (directory / 'measurement.json').write_text('{}')

        def result(directory):
            """Different SBF weights make accidental common F150 weighting detectable."""
            band = directory.parent.name
            weight = .75 if band == 'F150W' else .10
            return {'summary': {'galaxy': 'NGC 1380', 'filter': band,
                                'weight_inner': weight, 'weight_outer': 1. - weight}}

        with patch('sbf.pipeline.stored_result', side_effect=result):
            collect_measurements(self.root)
        frame = pd.read_csv(self.root / 'measurements.csv')
        frame = frame.set_index('filter')
        self.assertAlmostEqual(frame.loc['F150W', 'color_F090W_F150W_observed'], .55)
        self.assertAlmostEqual(frame.loc['F090W', 'color_F090W_F150W_observed'], .68)
        self.assertAlmostEqual(frame.loc['F150W', 'color_F090W_F150W_extinction_corrected'], .53)
        self.assertAlmostEqual(frame.loc['F090W', 'color_F090W_F150W_extinction_corrected'], .66)
        np.testing.assert_allclose(frame.color_inner_observed, .5)
        np.testing.assert_allclose(frame.color_outer_observed, .7)
        self.assertEqual(frame.loc['F090W', 'color_weight_source'], 'F090W spectral annulus weights')
        np.testing.assert_allclose(frame.color_annulus_half_difference_diagnostic, .10)
        np.testing.assert_allclose(frame.sigma_color_extinction, .004)
        self.assertNotIn('sigma_color_total', frame.columns)

    def test_unfinished_colour_is_blank_and_empty_aggregate_is_removed(self):
        """Missing current-run colour products never cause an old-run lookup."""
        values = matched_color_columns(self.root / 'missing', None)
        self.assertTrue(all(value == '' for value in values.values()))
        aggregate = self.root / 'measurements.csv'
        aggregate.write_text('obsolete\n')
        collect_measurements(self.root)
        self.assertFalse(aggregate.exists())


if __name__ == '__main__':
    unittest.main()
