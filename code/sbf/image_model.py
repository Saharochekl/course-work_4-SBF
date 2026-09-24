"""Galaxy geometry and measured isophotal models; no outer extrapolation.

RU: Sersic используется только для инициализации и заполнения дыр при fallback.
EN: final models always come from fitted isophotes, not from the Sersic seed.
"""

import numpy as np
import pandas as pd
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.modeling.models import Sersic2D
from photutils.isophote import Ellipse, EllipseGeometry, build_ellipse_model

from .image_background import guess_center

# Engineering gates adopted for F090W, not statistical confidence intervals.
QC_LIMITS = {'stop2_fraction': .30, 'max_consecutive_stop2': 8,
             'frozen_stop_fraction': .25, 'max_consecutive_frozen_stop': 20,
             'singular_stop_count': 0}
SCIENCE_QC_LIMITS = {'max_center_shift_px': 15., 'max_center_step_px': 10.,
                     'max_eps_step': .03, 'max_shape_step': .05,
                     'max_intensity_rise_fraction': .05}


def choose_center(image, valid, premask, filter_name, anchor=None):
    """Detect F150W's core; refine an F090W sky/reference anchor by at most 50 px."""
    if filter_name == 'F150W':
        return guess_center(image, valid & ~premask)
    if anchor is None:
        raise ValueError('F090W requires a target or F150W reference centre')
    x, y = map(float, anchor)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        raise ValueError('F090W reference centre lies outside its image')
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    # Restrict detection to the target, preventing a bright field star takeover.
    local = valid & ~premask & ((xx - x) ** 2 + (yy - y) ** 2 <= 250. ** 2)
    if local.sum() >= 50:
        refined = guess_center(image, local)
        if np.hypot(refined[0] - x, refined[1] - y) <= 50.:
            return refined
    return x, y


def sersic_seed(image, valid, mask, center, progress=print):
    """Fit a subsampled bounded Sersic profile solely as an isophote seed."""
    y, x = np.nonzero(valid & ~mask & np.isfinite(image))
    # Every sixteenth valid pixel preserves the original sampling order.
    y, x = y[::16], x[::16]
    values = image[y, x]
    if not len(values):
        raise ValueError('No unmasked pixels for the Sersic seed')
    initial = Sersic2D(amplitude=max(float(np.percentile(values, 95)), 1e-6),
                       r_eff=max(min(image.shape) / 8., 10.), n=4.,
                       x_0=center[0], y_0=center[1], ellip=.2, theta=0.)
    initial.amplitude.bounds = (0., None)
    initial.r_eff.bounds = (5., float(max(image.shape)))
    initial.n.bounds = (.5, 8.)
    initial.x_0.bounds = (0., image.shape[1] - 1.)
    initial.y_0.bounds = (0., image.shape[0] - 1.)
    initial.ellip.bounds = (0., .9)
    initial.theta.bounds = (-np.pi / 2, np.pi / 2)
    try:
        return LevMarLSQFitter()(initial, x, y, values)
    except (ValueError, RuntimeError) as error:
        progress(f'Sersic initialization failed; using initial geometry: {error}')
        return initial


def longest_run(values):
    """Count the longest consecutive run of failed convergence flags."""
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def sequence_diagnostics(items, center, radial_range=None):
    """Measure convergence, centre drift, and axial-shape continuity of a fit."""
    if items is None or not len(items):
        return {'n_isophotes': 0, 'quality_n_isophotes': 0, 'max_sma_px': np.nan,
                'median_center_shift_px': np.nan}
    rows = [{key: float(getattr(iso, key, np.nan))
             for key in ('sma', 'x0', 'y0', 'eps', 'pa', 'intens', 'stop_code')}
            for iso in items]
    frame = pd.DataFrame(rows).sort_values('sma')
    frame = frame[np.isfinite(frame.sma)]
    if frame.empty:
        return sequence_diagnostics([], center)
    result = {'n_isophotes': len(frame), 'max_sma_px': float(frame.sma.max()),
              'median_center_shift_px': float(np.median(np.hypot(frame.x0 - center[0], frame.y0 - center[1])))}
    if radial_range is not None:
        frame = frame[frame.sma.between(*radial_range)]
    result['quality_n_isophotes'] = len(frame)
    if len(frame) < 2:
        return result
    stop2 = np.isclose(frame.stop_code, 2.)
    frozen = np.isin(frame.stop_code, [1., 4., 5.])
    intensity = frame.intens.to_numpy()
    good = np.isfinite(intensity[:-1]) & np.isfinite(intensity[1:]) & (intensity[:-1] > 0)
    rise = np.diff(intensity)[good] / intensity[:-1][good]
    complex_shape = frame.eps.to_numpy() * np.exp(2j * frame.pa.to_numpy())
    result.update(stop2_fraction=float(stop2.mean()), max_consecutive_stop2=longest_run(stop2),
                  frozen_stop_fraction=float(frozen.mean()), max_consecutive_frozen_stop=longest_run(frozen),
                  singular_stop_count=int(np.isclose(frame.stop_code, 3.).sum()),
                  max_center_shift_px=float(np.max(np.hypot(frame.x0 - center[0], frame.y0 - center[1]))),
                  max_center_step_px=float(np.max(np.hypot(np.diff(frame.x0), np.diff(frame.y0)))),
                  max_eps_step=float(np.max(abs(np.diff(frame.eps)))),
                  max_shape_step=float(np.max(abs(np.diff(complex_shape)))),
                  max_intensity_rise_fraction=float(np.max(rise)) if len(rise) else np.nan)
    return result


def check_sequence(details, required_radius, full=False):
    """Reject short, off-centre, stalled or discontinuous F090W profiles."""
    reasons = []
    if details['n_isophotes'] < 10:
        reasons.append('fewer than ten isophotes')
    if not np.isfinite(details['max_sma_px']) or details['max_sma_px'] < required_radius:
        reasons.append('insufficient radial coverage')
    shift = details['median_center_shift_px']
    if not np.isfinite(shift) or shift > 50.:
        reasons.append('median centre shift exceeds 50 pixels')
    if details['quality_n_isophotes'] < 2:
        reasons.append('insufficient QC samples')
    else:
        limits = QC_LIMITS | (SCIENCE_QC_LIMITS if full else {})
        for name, limit in limits.items():
            value = details.get(name, np.nan)
            if not np.isfinite(value) or value > limit:
                reasons.append(f'{name}={value:g} exceeds {limit:g}')
    return not reasons, '; '.join(reasons)


def bootstrap_rank(details, start, start_index):
    """Rank short fits by convergence and smoothness, not larger starting radius."""
    keys = ('stop2_fraction', 'max_consecutive_stop2', 'frozen_stop_fraction',
            'max_consecutive_frozen_stop', 'singular_stop_count')
    values = [details.get(key, np.nan) for key in keys]
    values += [details.get('max_eps_step', np.nan) / .03,
               details.get('max_shape_step', np.nan) / .05,
               max(0., details.get('max_intensity_rise_fraction', np.nan)) / .05,
               details['median_center_shift_px'] / 50., abs(start - 50.), start_index]
    return tuple(float(v) if np.isfinite(v) else np.inf for v in values)


def fit_f090_isophotes(datasets, center, seed, pixel_scale, attempts_path, progress):
    """Quality-rank short trial fits, then require full science-annulus coverage."""
    eps, pa = .2, 0.
    seed_values = np.asarray([seed.amplitude.value, seed.ellip.value, seed.theta.value,
                              seed.x_0.value, seed.y_0.value])
    # The centre comparison is supplied in the seed's full-image coordinates.
    if np.isfinite(seed_values).all() and seed_values[0] > 1e-6 and .05 <= seed_values[1] <= .85:
        eps, pa = float(seed_values[1]), float(seed_values[2] % np.pi)
    rows = []

    def fit_once(data, mode, fixed, start, step, full):
        """Run one bounded isophote attempt and persist its QC outcome."""
        items, error = None, ''
        try:
            geometry = EllipseGeometry(x0=center[0], y0=center[1], sma=start, eps=eps, pa=pa)
            items = Ellipse(data, geometry).fit_image(minsma=15., maxsma=2000. if full else 200.,
                                                     step=step, linear=True, fix_center=fixed,
                                                     fix_pa=False, fix_eps=False)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            error = f'{type(exc).__name__}: {exc}'
        details = sequence_diagnostics(items, center, (8.2 / pixel_scale, 32.8 / pixel_scale) if full else None)
        okay, reason = check_sequence(details, 32.8 / pixel_scale if full else 150., full)
        rows.append(dict(dataset=mode, fixed_center=fixed, start_sma=start, step=step,
                         phase='full' if full else 'bootstrap', accepted=okay,
                         reason=error or reason, **details))
        pd.DataFrame(rows).to_csv(attempts_path, index=False)
        progress(f'Isophotes {mode}, start={start:g}, step={step:g}, full={full}: {"accepted" if okay else reason}')
        return items, details, okay

    for mode, data in datasets:
        if data.count() < 5000:
            continue
        for fixed in (False, True):
            candidates = []
            for index, start in enumerate((40., 50., 60., 70., 100.)):
                for step in (10., 20.):
                    _, details, okay = fit_once(data, mode, fixed, start, step, False)
                    if okay:
                        candidates.append((bootstrap_rank(details, start, index), start, step))
                        break
            for _, start, preferred_step in sorted(candidates):
                for step in (20.,) if preferred_step == 20. else (10., 20.):
                    items, details, okay = fit_once(data, mode, fixed, start, step, True)
                    if okay:
                        return items, {'mode': mode, 'fixed_center': fixed, 'start_sma': start, 'step': step, **details}
    raise RuntimeError(f'No F090W isophote fit passes QC; see {attempts_path}')


def build_model(image, valid, premask, center, galaxy, filter_name, pixel_scale, output_dir, progress=print):
    """Build a full-frame measured model, preserving the NGC 4636 F090W guard."""
    seed = sersic_seed(image, valid, premask, center, progress)
    ny, nx = image.shape
    x1, x2 = max(0, int(center[0] - 3000)), min(nx, int(center[0] + 3000))
    y1, y2 = max(0, int(center[1] - 3000)), min(ny, int(center[1] + 3000))
    crop = image[y1:y2, x1:x2].copy()
    good = valid[y1:y2, x1:x2]
    mask = premask[y1:y2, x1:x2].copy()
    local_center = (center[0] - x1, center[1] - y1)
    yy, xx = np.indices(crop.shape, dtype=float)
    if filter_name == 'F090W' and galaxy == 'NGC 4636':
        # This only changes the modelling mask; the science mask is untouched.
        mask[np.hypot(xx - local_center[0], yy - local_center[1]) < 8.2 / pixel_scale] = False
    real = np.ma.array(crop, mask=mask | ~good | ~np.isfinite(crop))
    filled = crop.copy()
    invalid = ~good | ~np.isfinite(crop)
    filled[invalid] = seed(xx[invalid] + x1, yy[invalid] + y1)
    datasets = [('real_only', real), ('filled_fallback', np.ma.array(filled, mask=mask | ~np.isfinite(filled)))]
    if filter_name == 'F090W':
        # Reject a wildly displaced seed before passing its geometry downstream.
        if np.hypot(seed.x_0.value - center[0], seed.y_0.value - center[1]) > 100.:
            seed.ellip = .2
            seed.theta = 0.
        items, diagnostics = fit_f090_isophotes(datasets, local_center, seed, pixel_scale,
                                               output_dir / 'isophote_attempts.csv', progress)
    else:
        items = None
        for mode, data in datasets:
            if data.count() < 5000:
                continue
            geometry = EllipseGeometry(x0=local_center[0], y0=local_center[1], sma=50., eps=.2, pa=0.)
            try:
                candidate = Ellipse(data, geometry).fit_image(minsma=15., maxsma=2000., step=10., linear=True)
            except (ValueError, RuntimeError, ArithmeticError) as error:
                progress(f'Isophotes {mode} failed: {error}')
                continue
            if len(candidate) >= 10:
                items, diagnostics = candidate, {'mode': mode, 'n_isophotes': len(candidate)}
                break
        if items is None:
            raise RuntimeError('F150W isophote fit returned fewer than ten isophotes')
    measured = build_ellipse_model(crop.shape, items)
    model = np.full(image.shape, np.nan, dtype='f4')
    model[y1:y2, x1:x2] = measured
    model[(~valid) | ~np.isfinite(image) | ~np.isfinite(model) | (model <= 0)] = np.nan
    table = pd.DataFrame([{'sma_px': iso.sma, 'x_full': x1 + iso.x0, 'y_full': y1 + iso.y0,
                           'eps': iso.eps, 'pa_rad': iso.pa, 'intensity': iso.intens,
                           'stop_code': iso.stop_code} for iso in items])
    table.to_csv(output_dir / 'isophotes.csv', index=False)
    fitted_center = (float(table.x_full.median()), float(table.y_full.median()))
    return model, fitted_center, diagnostics
