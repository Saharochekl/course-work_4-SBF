"""Explicit image preparation for standalone SBF processing.

RU: обычные вызовы функций, без чтения/исполнения notebook и старых runs.
EN: the manifest is written last, so incomplete preparation is never resumed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from .image_background import ARCSEC2_PER_SR, estimate_sky, read_image, target_center
from .image_color import measure_colors
from .image_model import build_model, choose_center
from .image_psf import build_psfs
from .image_sources import build_catalogue, build_premask, unresolved_variance


def load_source(output_dir):
    """Load a completed portable source manifest and resolve only its file paths."""
    directory = Path(output_dir).resolve()
    source = json.loads((directory / 'preparation.json').read_text())
    for key, value in source.items():
        if key.endswith('_path') and value:
            source[key] = str(directory / value)
            if not Path(source[key]).is_file():
                raise FileNotFoundError(source[key])
    shapes = []
    for key in ('residual_path', 'model_path', 'mask_path'):
        with fits.open(source[key], memmap=True) as hdul:
            shapes.append(hdul[0].shape)
            if key == 'residual_path' and hdul[0].header.get('SBF_NORM', False):
                raise ValueError('Source residual was already normalised')
    if len(set(shapes)) != 1 or shapes[0] is None or len(shapes[0]) != 2:
        raise ValueError('Cached residual/model/mask have inconsistent image shapes')
    with fits.open(source['psf_path'], memmap=True) as hdul:
        if hdul[0].shape is None or len(hdul[0].shape) != 3:
            raise ValueError('Cached PSF library must contain a primary image cube')
    return source


def prepare_source(signal_path, color_path, output_dir, galaxy, filter_name,
                   metadata, stpsf_dir, opd_dir, reference_center=None, progress=print):
    """Prepare raw residual, measured model, final mask, PSFs, and annular P_r.

    ``reference_center`` is optional (RA, Dec) in degrees from the current
    F150W preparation, never a lookup in an older run. Masks mark excluded
    pixels. Residuals are not normalised or winsorised here: the spectral stage
    applies those operations once. All path values in the manifest are relative.
    """
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / 'preparation.json'
    # A force-rebuild that fails must not leave an older success marker behind.
    if manifest_path.exists():
        manifest_path.unlink()
    progress(f'{galaxy} {filter_name}: loading science image')
    image, valid, header, primary, wcs, area_sr = read_image(signal_path, filter_name)
    scale = float(np.sqrt(area_sr / ARCSEC2_PER_SR))
    background_center = target_center(primary, wcs, image, valid)
    progress(f'{galaxy} {filter_name}: estimating scalar sky')
    sky, sky_sigma, sky_details = estimate_sky(image, valid, background_center, scale, progress)
    image -= sky
    pd.DataFrame([sky_details | {'adopted': sky, 'sigma': sky_sigma}]).to_csv(directory / 'sky.csv', index=False)
    progress(f'{galaxy} {filter_name}: primary compact-source mask')
    premask, external, noise = build_premask(image, valid, background_center, scale, filter_name, directory)
    anchor = background_center
    if reference_center is not None:
        anchor = tuple(map(float, wcs.celestial.world_to_pixel_values(*reference_center)))
    center = choose_center(image, valid, premask, filter_name, anchor)
    progress(f'{galaxy} {filter_name}: Sersic seed and measured isophotes')
    model, center, diagnostics = build_model(image, valid, premask, center, galaxy, filter_name, scale, directory, progress)
    progress(f'{galaxy} {filter_name}: final source catalogue and unresolved variance')
    catalogue, segmentation, mask, m_cut, cut_method = build_catalogue(image, model, valid, noise, external, area_sr, directory)
    rings = unresolved_variance(catalogue, segmentation, model, mask, center, scale, area_sr, m_cut)
    residual = (image - model).astype('f4')
    residual[mask | ~np.isfinite(model)] = np.nan
    output_header = header.copy()
    output_header['SBF_X0'], output_header['SBF_Y0'] = center
    output_header['SBF_SKY'], output_header['SBF_ESKY'] = sky, sky_sigma
    output_header['SBF_NORM'] = (False, 'Raw residual: not divided by sqrt(model)')
    for name, array in [('residual', residual), ('model', model), ('mask', mask.astype('u1'))]:
        saved_header = output_header.copy()
        if name == 'mask':
            saved_header['BUNIT'] = '1=excluded'
        fits.writeto(directory / f'{name}.fits', array, saved_header, overwrite=True, checksum=True)
    progress(f'{galaxy} {filter_name}: time-matched PSF ensemble')
    psf_path = build_psfs(primary, header, filter_name, scale, stpsf_dir, opd_dir, directory, progress)
    color_path_out = None
    if filter_name == 'F150W' and color_path is not None:
        progress(f'{galaxy}: annulus-matched F090W-F150W colour')
        color_dir = directory / 'color_psf'
        color_dir.mkdir(exist_ok=True)
        with fits.open(color_path, memmap=True) as hdul:
            color_primary, color_header = hdul[0].header.copy(), hdul['SCI'].header.copy()
        color_psf = build_psfs(color_primary, color_header, 'F090W', scale, stpsf_dir, opd_dir, color_dir, progress, ensemble=False)
        color_path_out = measure_colors(image, valid, header, mask, center, scale, color_path,
                                        psf_path, color_psf, metadata, directory)
    world = list(map(float, wcs.celestial.pixel_to_world_values(*center)))
    source = {'galaxy': galaxy, 'filter': filter_name, 'residual_path': 'residual.fits',
              'model_path': 'model.fits', 'mask_path': 'mask.fits', 'psf_path': psf_path.name,
              'color_annuli_path': None if color_path_out is None else color_path_out.name,
              'pixel_scale_arcsec': scale, 'pixel_area_sr': area_sr,
              'center_xy': list(center), 'center_world': world, 'sky_sigma': sky_sigma,
              'sky_scalar': sky, 'rings': rings, 'mask_cut_method': cut_method,
              'isophotes': diagnostics, 'source_file': Path(signal_path).name}
    temporary = directory / 'preparation.json.tmp'
    temporary.write_text(json.dumps(source, indent=2, allow_nan=False) + '\n')
    temporary.replace(manifest_path)
    progress(f'{galaxy} {filter_name}: source products complete')
    return load_source(directory)
