"""The adopted WCS/PSF-matched annular F090W-F150W photometry.

RU: возвращает цвета колец, их радиальный разброс и формальный SEM-прокси.
EN: the pixel SEM is not a complete colour-error or image-covariance model.
"""

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from photutils.psf.matching import SplitCosineBellWindow, create_matching_kernel
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from .image_background import clipped_stats, read_image


def psf_core_sigma(psf):
    """Measure a PSF core's second-moment width within the adopted eight pixels."""
    yy, xx = np.indices(psf.shape, dtype=float)
    total = psf.sum()
    x, y = np.sum(xx * psf) / total, np.sum(yy * psf) / total
    radius2 = (xx - x) ** 2 + (yy - y) ** 2
    core = (radius2 <= 8. ** 2) & np.isfinite(psf) & (psf >= 0)
    return float(np.sqrt(np.sum(psf[core] * radius2[core]) / (2 * psf[core].sum())))


def corner_sky(image, valid):
    """Use the median of valid corner medians for auxiliary F090W photometry."""
    height, width = [max(1, round(.10 * n)) for n in image.shape]
    corners = [(slice(None, height), slice(None, width)), (slice(None, height), slice(-width, None)),
               (slice(-height, None), slice(None, width)), (slice(-height, None), slice(-width, None))]
    values = [clipped_stats(image[s][valid[s]])[0] for s in corners]
    values = [value for value in values if np.isfinite(value)]
    if len(values) < 2:
        raise ValueError('Fewer than two valid F090W corners for colour photometry')
    return float(np.median(values))


def measure_colors(image150, valid150, header150, mask150, center, pixel_scale,
                   f090_path, psf150_path, psf090_path, metadata, output_dir):
    """Measure integrated colours on common pixels after matching F090W to F150W."""
    image090, valid090, header090, _, wcs090, _ = read_image(f090_path, 'F090W')
    yy, xx = np.ogrid[:image150.shape[0], :image150.shape[1]]
    radius2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    union = (radius2 >= (8.2 / pixel_scale) ** 2) & (radius2 <= (32.8 / pixel_scale) ** 2)
    y, x = np.nonzero(union)
    y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1
    box = np.s_[y0:y1, x0:x1]
    yc, xc = np.indices(radius2[box].shape, dtype=float)
    ra, dec = WCS(header150).pixel_to_world_values(xc + x0, yc + y0)
    x090, y090 = wcs090.world_to_pixel_values(ra, dec)
    coords = np.vstack([y090.ravel(), x090.ravel()])
    sky = corner_sky(image090, valid090)
    projected = map_coordinates(image090 - sky, coords, order=1, mode='constant',
                                cval=np.nan, prefilter=False).reshape(xc.shape)
    valid = map_coordinates(valid090.astype(float), coords, order=0, mode='constant',
                            cval=0., prefilter=False).reshape(xc.shape) > .5
    valid &= (x090 >= 0) & (x090 <= image090.shape[1] - 1) & (y090 >= 0) & (y090 <= image090.shape[0] - 1)
    valid &= np.isfinite(projected)
    psf150, psf090 = [np.asarray(fits.getdata(path)[0], dtype=float) for path in (psf150_path, psf090_path)]
    sigma150, sigma090 = psf_core_sigma(psf150), psf_core_sigma(psf090)
    if sigma090 >= sigma150:
        raise ValueError('F090W matching PSF is not narrower than F150W')
    # The original cosine taper suppresses poorly constrained high frequencies.
    kernel = create_matching_kernel(psf090, psf150, window=SplitCosineBellWindow(alpha=.35, beta=.30))
    numerator = fftconvolve(np.nan_to_num(projected, nan=0.) * valid, kernel, mode='same')
    denominator = fftconvolve(valid.astype(float), kernel, mode='same')
    matched = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > .95)
    a090, a150 = float(metadata['A_F090W']), float(metadata['A_F150W'])
    rows = []
    for name, limits in [('inner', (8.2, 16.4)), ('outer', (16.4, 32.8))]:
        use = ((radius2[box] >= (limits[0] / pixel_scale) ** 2) & (radius2[box] <= (limits[1] / pixel_scale) ** 2) & ~mask150[box]
               & valid150[box] & (denominator > .95) & np.isfinite(matched) & np.isfinite(image150[box]))
        v150, v090 = image150[box][use], matched[use]
        if len(v150) <= 100:
            raise ValueError(f'{name}: insufficient common colour pixels')
        med150, std150 = clipped_stats(v150)
        med090, std090 = clipped_stats(v090)
        keep = (abs(v150 - med150) <= 3 * std150) & (abs(v090 - med090) <= 3 * std090)
        raw_count = len(v150)
        v150, v090 = v150[keep], v090[keep]
        if len(v150) <= 100 or v150.sum() <= 0 or v090.sum() <= 0:
            raise ValueError(f'{name}: insufficient positive common colour flux')
        observed = float(-2.5 * np.log10(v090.sum() / v150.sum()))
        positive = (v150 > 0) & (v090 > 0)
        pixels = -2.5 * np.log10(v090[positive] / v150[positive])
        scatter = float(1.4826 * np.median(abs(pixels - np.median(pixels))))
        rows.append({'region': name, 'rin_arcsec': limits[0], 'rout_arcsec': limits[1],
                     'n_raw': raw_count, 'n_clip': len(v150), 'F150_sum': float(v150.sum()),
                     'F090_sum': float(v090.sum()), 'color_F090W_F150W_observed': observed,
                     'color_F090W_F150W_extinction_corrected': observed - a090 + a150,
                     'color_F090W_F150W': observed - a090 + a150, 'color_scatter': scatter,
                     'color_sem_proxy': scatter / np.sqrt(len(pixels)),
                     'sigma_color_extinction': float(metadata['sigma_color_extinction']),
                     'A_F090W': a090, 'A_F150W': a150, 'F090W_scalar_sky': sky,
                     'psf_match_sigma_pix': float(np.sqrt(sigma150 ** 2 - sigma090 ** 2))})
    path = output_dir / 'color_annuli.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
