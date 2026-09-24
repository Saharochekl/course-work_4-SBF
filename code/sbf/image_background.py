"""FITS loading and the adopted scalar sky estimate (MJy/sr).

RU: фон оценивается тремя способами; из изображения вычитается только скаляр.
EN: only a scalar is subtracted; the auxiliary smooth map is a sky diagnostic.
"""

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.wcs import WCS
from photutils.background import Background2D, MedianBackground
from scipy.ndimage import gaussian_filter

ARCSEC2_PER_SR = 2.350443e-11  # One square arcsecond in steradians.


def read_image(path, expected_filter=None):
    """Read an i2d SCI image; reject invalid or zero-weight mosaic pixels."""
    with fits.open(path, memmap=False) as hdul:
        primary = hdul[0].header.copy()
        header = hdul['SCI'].header.copy()
        image = hdul['SCI'].data.astype(float)
        valid = np.isfinite(image)
        if 'WHT' in hdul:
            weight = hdul['WHT'].data
            valid &= np.isfinite(weight) & (weight > 0)
    if expected_filter and primary.get('FILTER', '').upper() != expected_filter:
        raise ValueError(f'{path}: expected {expected_filter}, found {primary.get("FILTER")}')
    if header.get('BUNIT', '').strip().upper() != 'MJY/SR':
        raise ValueError(f'{path}: SCI must be in MJy/sr')
    area_sr = float(header['PIXAR_SR'])
    if not np.isfinite(area_sr) or area_sr <= 0:
        raise ValueError('PIXAR_SR must be finite and positive')
    return image, valid, header, primary, WCS(header), area_sr


def guess_center(image, valid, down=4):
    """Locate the bright core on a weighted, smoothed, downsampled image."""
    small = image[::down, ::down]
    good = valid[::down, ::down] & np.isfinite(small)
    if not good.any():
        raise ValueError('No valid pixels for the galaxy centre')
    # Three coarse pixels smooth stars; the brightest 0.5% locate the core.
    numerator = gaussian_filter(np.where(good, small, 0).astype('f4'), 3.)
    denominator = gaussian_filter(good.astype('f4'), 3.)
    smooth = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                       where=denominator > 1e-6)
    select = np.isfinite(smooth) & (smooth >= np.nanpercentile(smooth, 99.5))
    if select.sum() < 50:
        y, x = np.unravel_index(np.nanargmax(smooth), smooth.shape)
        return float(x * down), float(y * down)
    y, x = np.nonzero(select)
    weights = smooth[select] - np.nanmin(smooth[select]) + 1e-12
    return float(np.sum(x * weights) / weights.sum() * down), float(np.sum(y * weights) / weights.sum() * down)


def target_center(primary, wcs, image, valid):
    """Use target sky coordinates for the background profile, or detect the core."""
    if 'TARG_RA' in primary and 'TARG_DEC' in primary:
        center = wcs.celestial.all_world2pix([[primary['TARG_RA'], primary['TARG_DEC']]], 0)[0]
        if np.isfinite(center).all():
            return tuple(map(float, center))
    return guess_center(image, valid, down=8)


def clipped_stats(values, minimum=100):
    """Return the 3-sigma clipped median/scatter after at most five iterations."""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if len(values) < minimum:
        return np.nan, np.nan
    _, median, scatter = sigma_clipped_stats(values, sigma=3., maxiters=5)
    return float(median), float(scatter)


def estimate_sky(image, valid, center, pixel_scale, progress=print):
    """Median-combine corner, r-quarter-profile, and outer-residual sky estimates.

    Numerical settings preserve the adopted measurement: sample every eighth
    pixel, 64 radial bins, 500 trial skies, three outer-map iterations. The
    uncertainty is the largest difference from the adopted scalar, not a SEM.
    """
    step = 8  # Sparse diagnostic sampling keeps full mosaics affordable.
    small = image[::step, ::step]
    good = valid[::step, ::step] & np.isfinite(small)
    yy, xx = np.indices(small.shape)
    radius = np.hypot(xx * step - center[0], yy * step - center[1])
    if not good.any():
        raise ValueError('No valid pixels for sky estimation')
    height, width = (max(1, int(n * .1)) for n in small.shape)
    corners = [(slice(None, height), slice(None, width)),
               (slice(None, height), slice(-width, None)),
               (slice(-height, None), slice(None, width)),
               (slice(-height, None), slice(-width, None))]
    sky_corners, _ = clipped_stats(np.concatenate([small[s][good[s]] for s in corners]))
    outer = good & (radius >= np.quantile(radius[good], .8))
    sky_outer, std_outer = clipped_stats(small[outer])
    radius_max = float(np.percentile(radius[good], 98.))
    # Stay outside the core and avoid the poorly sampled outermost edge.
    edges = np.linspace(max(300., .06 * radius_max), .90 * radius_max, 65)
    profile = []
    for low, high in zip(edges[:-1], edges[1:]):
        select = good & (radius >= low) & (radius < high)
        median, _ = clipped_stats(small[select])
        if np.isfinite(median):
            profile.append(((low + high) / 2, median))
    sky_r14 = np.nan
    if len(profile) >= 12 and np.isfinite([sky_outer, std_outer]).all():
        radii, intensity = np.asarray(profile).T
        epsilon = max(1e-8, max(abs(sky_outer), 1.) * 1e-6)
        high = float(intensity.min() - epsilon)
        low = max(float(np.percentile(small[good], .5)), sky_outer - 8 * max(std_outer, epsilon))
        if not np.isfinite(low) or low >= high:
            low = high - max(abs(high) * .5, 10 * epsilon)
        best = np.inf
        for trial in np.linspace(low, high, 500):
            logarithm = np.log(intensity - trial)
            coefficients = np.polyfit(radii ** .25, logarithm, 1)
            residual = logarithm - np.polyval(coefficients, radii ** .25)
            scatter = 1.4826 * np.median(abs(residual - np.median(residual)))
            if scatter < best:
                best, sky_r14 = scatter, float(trial)
    seeds = [v for v in (sky_corners, sky_r14, sky_outer) if np.isfinite(v)]
    if not seeds:
        raise ValueError('All scalar sky estimates failed')
    sky_model = float(np.median(seeds))
    model_radius = max(1.5 * 32.8 / pixel_scale, .45 * radius_max)
    for _ in range(3):
        residual = small - sky_model
        fit_outer = good & (radius >= model_radius)
        median, scatter = clipped_stats(residual[fit_outer])
        if not np.isfinite([median, scatter]).all():
            break
        source = abs(residual - median) > 3 * max(scatter, 1e-12)
        try:
            smooth = Background2D(residual, box_size=32, filter_size=(3, 3),
                                  sigma_clip=SigmaClip(sigma=3, maxiters=5),
                                  bkg_estimator=MedianBackground(),
                                  mask=(~good) | (radius < model_radius) | source,
                                  exclude_percentile=95.)
            correction, _ = clipped_stats(smooth.background[fit_outer & ~source])
        except ValueError as error:
            # Original estimator uses the measured outer median if boxes fail.
            progress(f'Sky outer-map unavailable; using outer median: {error}')
            correction = median
        if not np.isfinite(correction):
            break
        sky_model += correction
        if abs(correction) <= max(1e-8, 1e-4 * max(abs(sky_model), 1.)):
            break
    adopted = np.asarray([sky_corners, sky_r14, sky_model])
    adopted = adopted[np.isfinite(adopted)]
    if len(adopted) < 2:
        raise ValueError('Fewer than two usable scalar sky estimates')
    sky = float(np.median(adopted))
    diagnostics = {'four_corners': sky_corners, 'r_quarter_profile': sky_r14,
                   'iterative_smooth_residual': sky_model, 'outer_pixels_diagnostic': sky_outer}
    return sky, float(np.max(abs(adopted - sky))), diagnostics
