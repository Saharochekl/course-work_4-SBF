"""Compact-source masks and unresolved-source variance, in the image units.

RU: один каталог и предел m_cut используются и в маске, и в интеграле P_r.
EN: completeness is an adopted catalogue approximation, not an injection test.
"""

import numpy as np
import pandas as pd
from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import detect_sources, deblend_sources
from scipy.ndimage import binary_dilation, find_objects
from scipy.optimize import curve_fit

from .image_background import ARCSEC2_PER_SR, clipped_stats

AB_ZEROPOINT_JY = 3631.  # AB-system flux reference.
COMPACT_MAX_AREA = 5000  # Adopted segmentation ceiling, not an astrophysical size.
GCLF_SIGMA = 1.2  # Adopted Gaussian GCLF width in magnitudes for both filters.


def segment(image, threshold, npixels):
    """Detect and deblend residual sources with the frozen eight-level settings."""
    labels = detect_sources(image, threshold=threshold, npixels=npixels, connectivity=8)
    if labels is not None:
        # A single process avoids notebook/spawn recursion without changing data.
        labels = deblend_sources(image, labels, npixels=npixels, nlevels=8,
                                 contrast=.001, nproc=1, progress_bar=False)
    return labels


def build_premask(image, valid, center, pixel_scale, filter_name, output_dir):
    """Construct a brightness-dependent detection-noise map and modelling mask."""
    use = valid & np.isfinite(image)
    if use.sum() < 5000:
        raise ValueError('Fewer than 5000 valid pixels for primary masking')
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    radius = 1.15 * max(2000., 32.8 / pixel_scale)
    work = use & ((xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2)
    preliminary = np.where(use, image, np.nan).astype('f4')
    smooth = Background2D(preliminary, box_size=128, filter_size=(5, 5),
                          sigma_clip=SigmaClip(sigma=3., maxiters=5),
                          bkg_estimator=MedianBackground(), mask=~use, exclude_percentile=90.)
    model = np.clip(smooth.background.astype('f4'), 0., None)
    residual = (image - model).astype('f4')
    sampled = work[::8, ::8]
    sample_model = model[::8, ::8][sampled]
    sample_residual = residual[::8, ::8][sampled]
    finite = np.isfinite(sample_model) & np.isfinite(sample_residual)
    sample_model, sample_residual = sample_model[finite], sample_residual[finite]
    if len(sample_model) < 100:
        raise ValueError('Fewer than 100 samples for the primary noise map')
    edges = np.unique(np.quantile(sample_model, np.linspace(0., 1., 21)))
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        choose = (sample_model >= low) & ((sample_model <= high) if high == edges[-1] else (sample_model < high))
        median, scatter = clipped_stats(sample_residual[choose])
        if np.isfinite(scatter) and scatter > 0:
            rows.append((np.median(sample_model[choose]), median, scatter))
    if len(rows) < 5:
        raise ValueError('Fewer than five populated primary noise-model bins')
    table = pd.DataFrame(rows, columns=['model_intensity', 'residual_median', 'residual_sigma']).sort_values('model_intensity')
    table['sigma_monotonic'] = np.maximum.accumulate(table.residual_sigma)
    table.to_csv(output_dir / 'premask_noise.csv', index=False)
    noise = np.maximum(np.interp(model, table.model_intensity, table.sigma_monotonic).astype('f4'), 1e-12)
    labels = segment(np.where(work, residual, 0.), np.where(work, 3.5 * noise, np.inf), 9)
    selected = np.zeros(image.shape, dtype=bool)
    external = np.zeros(image.shape, dtype=bool)
    external_rows = []
    if labels is not None:
        counts = np.bincount(labels.data.ravel())
        compact = labels.labels[(counts[labels.labels] > 0) & (counts[labels.labels] <= COMPACT_MAX_AREA)]
        selected = np.isin(labels.data, compact)
        if filter_name == 'F090W':
            # Huge off-core stars can exceed the compact-source area ceiling.
            boxes = find_objects(labels.data)
            for label in labels.labels[counts[labels.labels] > COMPACT_MAX_AREA]:
                box = boxes[label - 1]
                component = labels.data[box] == label
                y, x = np.nonzero(component)
                y, x = y + box[0].start, x + box[1].start
                min_radius = float(np.min(np.hypot(x - center[0], y - center[1])))
                peak = float(np.max(residual[y, x] / noise[y, x]))
                keep = min_radius > 250. and peak > 100.
                external_rows.append(dict(label=int(label), area=int(counts[label]),
                                          min_radius_pixels=min_radius, peak_snr=peak, selected=keep))
                if keep:
                    external[box] |= component
    selected |= external
    mask = binary_dilation(selected, iterations=2) & work
    external = binary_dilation(external, iterations=2) & work
    pd.DataFrame(external_rows, columns=['label', 'area', 'min_radius_pixels', 'peak_snr', 'selected']).to_csv(
        output_dir / 'external_contaminants.csv', index=False)
    return mask, external, noise


def build_catalogue(image, model, valid, noise, external_mask, pixel_area_sr, output_dir):
    """Photometer signed segmentation fluxes and mask objects brighter than m_cut."""
    support = np.isfinite(model) & (model > 0)
    y, x = np.nonzero(support)
    if not len(y):
        raise ValueError('No positive model support for source detection')
    y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1
    box = np.s_[y0:y1, x0:x1]
    local_support = support[box]
    residual = np.where(local_support, image[box] - model[box], np.nan)
    good = local_support & np.isfinite(residual)
    median, scatter = clipped_stats(residual[good])
    if not np.isfinite(scatter):
        raise ValueError('Insufficient residual pixels for source detection')
    local_noise = noise[box]
    labels = segment(np.where(good, residual, 0.),
                     np.where(good, median + 2.5 * local_noise, np.inf), 4)
    columns = ['label', 'xcentroid', 'ycentroid', 'area_pix', 'flux_img_signed',
               'flux_err_img', 'snr', 'flux_jy', 'mag_ab']
    rows = []
    segmentation = np.zeros(model.shape, dtype='i4')
    if labels is not None:
        data = labels.data.copy()
        data[~local_support] = 0
        counts = np.bincount(data.ravel(), minlength=int(labels.labels.max()) + 1)
        ysrc, xsrc = np.nonzero(data > 0)
        lab = data[ysrc, xsrc]
        length = len(counts)
        flux = np.bincount(lab, weights=residual[ysrc, xsrc], minlength=length)
        variance = np.bincount(lab, weights=local_noise[ysrc, xsrc] ** 2, minlength=length)
        xsum = np.bincount(lab, weights=xsrc, minlength=length)
        ysum = np.bincount(lab, weights=ysrc, minlength=length)
        keep = []
        for label in labels.labels:
            if not (0 < counts[label] <= COMPACT_MAX_AREA and np.isfinite(flux[label]) and flux[label] > 0):
                continue
            error = float(np.sqrt(max(variance[label], 1e-24)))
            # Use the same rounded arcsec conversion as the frozen photometry.
            jy_per_pixel = 2.350443e-5 * pixel_area_sr / ARCSEC2_PER_SR
            flux_jy = flux[label] * jy_per_pixel
            rows.append((int(label), x0 + xsum[label] / counts[label],
                         y0 + ysum[label] / counts[label], counts[label], flux[label], error,
                         flux[label] / error, flux_jy, -2.5 * np.log10(flux_jy / AB_ZEROPOINT_JY)))
            keep.append(label)
        segmentation[box] = np.where(np.isin(data, keep), data, 0)
    catalogue = pd.DataFrame(rows, columns=columns).sort_values(['mag_ab', 'label']).reset_index(drop=True)
    if catalogue.empty:
        raise ValueError('No compact sources: cannot estimate a masking magnitude or P_r')
    reliable = catalogue[catalogue.snr >= 5.]
    # This is the original approximate completeness cut, not measured completeness.
    if len(reliable) >= 20:
        m_cut = float(reliable.mag_ab.quantile(.95))
        method = 'catalog_snr5_q95_approximation'
    else:
        m_cut = float(catalogue.mag_ab.quantile(.80))
        method = 'catalog_quantile_fallback'
    catalogue['mask_brighter_than_mcut'] = catalogue.mag_ab <= m_cut
    bright = catalogue.loc[catalogue.mask_brighter_than_mcut, 'label'].to_numpy(int)
    source_mask = binary_dilation(np.isin(segmentation, bright), iterations=3)
    mask = (~valid) | source_mask | external_mask
    catalogue.to_csv(output_dir / 'compact_source_catalogue.csv', index=False)
    return catalogue, segmentation, mask, m_cut, method


def fit_luminosity_function(magnitudes, area, m_cut):
    """Fit Gaussian GCLF plus background counts using Poisson-weighted bins."""
    values = np.asarray(magnitudes, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5 or area <= 0:
        return None
    bright = float(max(values.min(), m_cut - 5.))
    values = values[(values >= bright) & (values <= m_cut)]
    edges = np.arange(bright, m_cut + 1.01 * .25, .25)
    if len(values) < 5 or len(edges) < 4:
        return None
    count, edges = np.histogram(values, edges)
    use = count > 0
    if use.sum() < 4:
        return None
    x = ((edges[:-1] + edges[1:]) / 2)[use]
    y = count[use] / (area * .25)
    error = np.sqrt(count[use]) / (area * .25)

    def density(mag, phi_gc, turnover, phi_bg, gamma):
        """Number density per pixel and magnitude of the two source populations."""
        return phi_gc * np.exp(-.5 * ((mag - turnover) / GCLF_SIGMA) ** 2) + phi_bg * 10. ** (gamma * (mag - m_cut))

    initial = (max(float(y.max()), 1e-12), float(np.median(values)), max(float(y[-1]) * .5, 1e-12), .30)
    try:
        parameters, _ = curve_fit(density, x, y, p0=initial, sigma=np.maximum(error, 1e-12),
                                  absolute_sigma=True, maxfev=50000,
                                  bounds=((0., bright - 2., 0., .1), (np.inf, m_cut + 3., np.inf, .7)))
        method = 'poisson_weighted_gclf_plus_background'
    except (ValueError, RuntimeError, ArithmeticError):
        # Preserve the documented sparse/ill-conditioned LF fallback.
        turnover, gamma = initial[1], initial[3]
        design = np.column_stack([np.exp(-.5 * ((x - turnover) / GCLF_SIGMA) ** 2), 10. ** (gamma * (x - m_cut))])
        phi_gc, phi_bg = np.maximum(np.linalg.lstsq(design, y, rcond=None)[0], 0.)
        parameters = phi_gc, turnover, phi_bg, gamma
        method = 'fixed_shape_nonnegative_fallback'
    return dict(zip(('gclf_phi_peak', 'gclf_turnover_mag', 'background_phi_mcut', 'lf_gamma'), map(float, parameters))) | {'lf_fit_method': method}


def integrate_unresolved_variance(fit, m_cut, pixel_area_sr, inverse_model):
    """Integrate flux-squared times unresolved counts in normalised-image units."""
    if fit is None:
        raise ValueError('Neither local nor global luminosity function could be fitted')
    # Twelve faint magnitudes and 4097 samples reproduce the adopted quadrature.
    mag = np.linspace(m_cut, m_cut + 12., 4097)
    gc = fit['gclf_phi_peak'] * np.exp(-.5 * ((mag - fit['gclf_turnover_mag']) / GCLF_SIGMA) ** 2)
    bg = fit['background_phi_mcut'] * 10. ** (fit['lf_gamma'] * (mag - m_cut))
    zeropoint = -2.5 * np.log10(1e6 * pixel_area_sr / AB_ZEROPOINT_JY)
    flux = 10. ** (-.4 * (mag - zeropoint))
    pr_gc = float(np.trapezoid(gc * flux ** 2, mag) * inverse_model)
    pr_bg = float(np.trapezoid(bg * flux ** 2, mag) * inverse_model)
    return {'Pr': pr_gc + pr_bg, 'Pr_gc': pr_gc, 'Pr_background': pr_bg}


def unresolved_variance(catalogue, segmentation, model, mask, center, pixel_scale, pixel_area_sr, m_cut):
    """Estimate P_r per science annulus, using global LF only for sparse rings."""
    support = np.isfinite(model) & (model > 0)
    global_fit = fit_luminosity_function(catalogue.mag_ab, int(support.sum()), m_cut)
    yy, xx = np.ogrid[:model.shape[0], :model.shape[1]]
    radius2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    output = {}
    for name, radii in [('inner', (8.2, 16.4)), ('outer', (16.4, 32.8))]:
        region = support & (radius2 >= (radii[0] / pixel_scale) ** 2) & (radius2 <= (radii[1] / pixel_scale) ** 2)
        use = region & ~mask
        if use.sum() < 5000:
            raise ValueError(f'{name}: fewer than 5000 usable SBF pixels')
        labels = np.unique(segmentation[region & (segmentation > 0)])
        objects = catalogue[catalogue.label.isin(labels)]
        local_fit = fit_luminosity_function(objects.mag_ab, int(region.sum()), m_cut)
        fit = global_fit if local_fit is None else local_fit
        parts = integrate_unresolved_variance(fit, m_cut, pixel_area_sr, float(np.mean(1. / model[use])))
        output[name] = {'radii_arcsec': list(radii), 'n_sources': len(objects), 'm_cut': m_cut,
                        'lf_scope': 'global' if local_fit is None else 'local', **fit, **parts}
    return output
