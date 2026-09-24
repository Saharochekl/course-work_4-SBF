"""Local, time-matched STPSF models in detector sampling.

RU: это прежний ансамбль модели PSF, не эффективная drizzle-PSF мозаики.
EN: this preserves the published processing recipe, including its limitations.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time

PSF_SIZE = 129  # Odd stamp with tested finite-wing truncation; not a new choice.
FIELD_OFFSETS = ((256, 0), (-256, 0), (0, 256), (0, -256))  # Adopted field sensitivity probes.
MAX_OPD_DAYS = 7.  # Reject stale wavefront files instead of silently using any OPD.


def observation_time(*headers):
    """Read the physical exposure time, preferring SCI metadata over primary."""
    for header in headers:
        for key in ('MJD-AVG', 'MJD-BEG', 'MJD-OBS'):
            if key in header:
                return Time(float(header[key]), format='mjd', scale='utc')
        for key in ('DATE-AVG', 'DATE-BEG', 'DATE-OBS', 'DATE'):
            if header.get(key):
                value = str(header[key])
                if key == 'DATE-OBS' and 'T' not in value and header.get('TIME-OBS'):
                    value += 'T' + header['TIME-OBS']
                return Time(value, scale='utc')
    raise ValueError('FITS headers contain no physical observation timestamp')


def select_wavefronts(directory, time, count, progress=print):
    """Validate local WSS files and select the nearest eligible observation dates."""
    candidates = []
    for path in sorted(Path(directory).glob('*.fits')):
        try:
            if not path.stat().st_size or path.stat().st_size % 2880:
                raise ValueError('incomplete FITS blocks')
            with fits.open(path, memmap=True) as hdul:
                hdul.verify('exception')
                if 'RESULT_PHASE' not in hdul or not hdul['RESULT_PHASE'].shape:
                    raise ValueError('missing RESULT_PHASE')
                observed = observation_time(hdul[0].header)
            delta = float((observed - time).to_value('day'))
            if abs(delta) <= MAX_OPD_DAYS:
                candidates.append((abs(delta), delta, path))
        except (ValueError, OSError) as error:
            progress(f'Rejected OPD {path.name}: {error}')
    if not candidates:
        raise FileNotFoundError(f'No valid WSS OPD within {MAX_OPD_DAYS:g} days in {directory}')
    return sorted(candidates)[:count]


def ascii_opd_path(path):
    """Give STPSF an ASCII filename suitable for its FITS HISTORY cards."""
    absolute = Path(path).resolve()
    for candidate in (os.path.relpath(absolute, Path.cwd()), str(absolute)):
        if candidate.isascii() and Path(candidate).is_file():
            return candidate
    raise ValueError(f'Run from the project/code directory: STPSF needs an ASCII relative path for {absolute.name}')


def detector_psf(product, pixel_scale):
    """Select a distorted detector-sampled image and enforce shape/scale/flux."""
    name = next((name for name in ('DET_DIST', 'DET_SAMP') if name in product), None)
    if name is None:
        raise ValueError('STPSF product contains no detector-sampled extension')
    array = np.asarray(product[name].data, dtype=float)
    if array.ndim == 3:
        array = array.sum(axis=0)
    scale = float(product[name].header['PIXELSCL'])
    if not np.isfinite(scale) or abs(scale / pixel_scale - 1.) > .01:
        raise ValueError(f'PSF/image sampling mismatch: {scale} versus {pixel_scale} arcsec/pixel')
    if array.shape != (PSF_SIZE, PSF_SIZE) or not np.isfinite(array).all() or array.sum() <= 0:
        raise ValueError('Invalid PSF shape or normalisation')
    return array / array.sum(), name, scale


def build_psfs(primary, sci_header, filter_name, pixel_scale, stpsf_dir, opd_dir, output_dir, progress=print, ensemble=True):
    """Create the nearest-WSS PSF and the adopted detector-position ensemble."""
    directory = Path(stpsf_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f'STPSF reference data are missing: {directory}')
    if not (directory / 'version.txt').is_file() or not (directory / 'NIRCam').is_dir():
        raise FileNotFoundError(f'Incomplete local STPSF data (version.txt/NIRCam): {directory}')
    os.environ['STPSF_PATH'] = str(directory)
    import stpsf  # Load only after the explicitly configured reference-data path.

    if primary.get('INSTRUME', '').upper() != 'NIRCAM':
        raise ValueError('Only NIRCam i2d inputs are supported')
    time = observation_time(sci_header, primary)
    count = 1 if filter_name == 'F090W' or not ensemble else 3  # Original filter-specific ensemble prescription.
    wavefronts = select_wavefronts(opd_dir, time, count, progress)
    sim = stpsf.instrument(primary['INSTRUME'])
    pupil = primary.get('PUPIL', 'CLEAR')
    sim.filter = pupil if pupil.startswith('F') and pupil[-1:] in ('N', 'M') else filter_name
    sim.set_position_from_aperture_name(primary['APERNAME'])
    if pupil != 'CLEAR' and not pupil.startswith(('F', 'MASK')):
        sim.pupil_mask = pupil
    sim.options['output_mode'] = 'both'
    nominal = tuple(sim.detector_position)
    requests = [(path, nominal, delta, 'model') for _, delta, path in wavefronts]
    _, nearest_delta, nearest_path = wavefronts[0]
    for dx, dy in FIELD_OFFSETS if ensemble else ():
        position = (int(np.clip(nominal[0] + dx, 0, 2047)), int(np.clip(nominal[1] + dy, 0, 2047)))
        if position != nominal:
            requests.append((nearest_path, position, nearest_delta, 'model_field_variation'))
    arrays, rows = [], []
    previous = None
    for index, (path, position, delta, kind) in enumerate(requests):
        progress(f'PSF {index + 1}/{len(requests)}: {path.name}, position={position}')
        if path != previous:
            sim.load_wss_opd(ascii_opd_path(path), verbose=False, plot=False)
            previous = path
        sim.detector_position = position
        # Seven wavelengths and oversampling four retain the accepted PSF recipe.
        product = sim.calc_psf(nlambda=7, fov_pixels=PSF_SIZE, fft_oversample=4,
                               detector_oversample=1, add_distortion=True)
        array, extension, scale = detector_psf(product, pixel_scale)
        arrays.append(array.astype('f4'))
        rows.append({'psf_id': f'PSF{index:02d}', 'opd_file': path.name,
                     'opd_delta_days': delta, 'kind': kind, 'detector': str(sim.detector),
                     'detector_position': str(position), 'selected_extension': extension,
                     'psf_pixel_scale_arcsec': scale})
    header = fits.Header({'FILTER': filter_name, 'PSFSIZE': PSF_SIZE,
                          'SCI_PXS': pixel_scale, 'SCIMJD': float(time.mjd),
                          'PSFMETH': 'stpsf_local_wss_time_and_field_ensemble_v1'})
    path = output_dir / 'psf_library.fits'
    fits.writeto(path, np.stack(arrays), header, overwrite=True, checksum=True)
    pd.DataFrame(rows).to_csv(output_dir / 'psf_library.csv', index=False)
    return path
