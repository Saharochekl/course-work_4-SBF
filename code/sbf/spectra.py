"""Standalone adopted SBF measurement / Самостоятельное измерение SBF.

Input: files produced by ``reduction.prepare_source``. Output: full normalized
FITS, the exact per-annulus FFT inputs, spectra, fits and an apparent-magnitude
error budget. No notebook, archived measurement or calibration is executed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.fft import fft2, set_workers

from .spectrum_math import (
    MAD_TO_SIGMA, MAG_PER_LN, monte_carlo_expectation, power_to_magnitude,
    psf_transfer, radial_mean_sem, radial_plan, robust_mag_scatter, weighted_fit,
)


@dataclass(frozen=True)
class SpectralConfig:
    """Adopted settings, including their numerical purpose / Настройки измерения."""

    clip_sigma: float = 3.5  # Adopted global winsorization, after division by sqrt(model).
    clip_iterations: int = 5  # Fixed cap for robust threshold estimation, not pixel removal.
    kmins: tuple[float, ...] = (0.01, 0.03, 0.04)  # Two sensitivity windows + adopted window.
    adopted_kmin: float = 0.04  # Avoid the strongest large-scale galaxy residuals.
    kmax: float = 0.25  # Adopted high-frequency cutoff, in cycles per pixel.
    k_bins: int = 80  # Edges, hence 79 bins; matches the article estimator.
    e_realizations: int = 64  # Fixed Monte Carlo budget per PSF, not an accuracy guarantee.
    random_seed: int = 1489  # Arbitrary fixed seed for repeatable Monte Carlo expectations.
    fft_workers: int = -1  # SciPy convention: all available CPU workers.
    crop_pad_pixels: int = 129  # One adopted PSF stamp around the geometric annulus.
    min_pixels: int = 5000  # Original guard against poorly sampled annuli.
    min_modes_per_bin: int = 10  # Full-grid support required for the empirical radial SEM.
    min_fit_bins: int = 10  # Minimum constraints for the two-parameter power fit.
    min_field_waves: float = 10.0  # Original finite-crop low-frequency guard.
    pr_fractional_error: float = 0.25  # Assumed unresolved-source uncertainty, not measured.


def _validate_config(config: SpectralConfig) -> None:
    """Reject impossible settings before reading images / Проверка параметров."""
    if not (0 < config.adopted_kmin < config.kmax <= 0.5):
        raise ValueError("Expected 0 < adopted_kmin < kmax <= 0.5")
    if config.adopted_kmin not in config.kmins or any(k <= 0 or k >= config.kmax for k in config.kmins):
        raise ValueError("kmins must include adopted_kmin and lie below kmax")
    if min(config.clip_sigma, config.clip_iterations, config.e_realizations,
           config.min_pixels, config.min_modes_per_bin, config.min_fit_bins) <= 0:
        raise ValueError("Clipping and support settings must be positive")
    if config.k_bins <= config.min_fit_bins or config.crop_pad_pixels < 0 or config.pr_fractional_error < 0:
        raise ValueError("Invalid frequency bins, crop padding or P_r uncertainty")


def load_psfs(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read a PSF cube or image extensions and normalize each / Прочитать библиотеку PSF."""
    images, labels = [], []
    with fits.open(path, memmap=True) as hdul:
        for hdu in hdul:
            if hdu.data is None or hdu.data.ndim not in (2, 3):
                continue
            planes = hdu.data[None] if hdu.data.ndim == 2 else hdu.data
            for plane in planes:
                psf = np.asarray(plane, dtype=float)
                if not np.all(np.isfinite(psf)) or psf.sum() <= 0:
                    raise ValueError(f"Invalid PSF in {path}")
                # Retain the float32 PSF quantization used by the published pipeline.
                images.append(np.asarray(psf / psf.sum(), dtype=np.float32).astype(float))
                labels.append(str(hdu.header.get("PSFID", f"psf_{len(images) - 1}")))
    if not images or len({image.shape for image in images}) != 1:
        raise ValueError("PSF library must contain equally sized finite images")
    return np.stack(images), labels


def save_normalized_residual(source: dict, destination: Path, config: SpectralConfig) -> dict:
    """Normalize and globally winsorize; save the actual measurement FITS / Сохранить Q."""
    with fits.open(source["residual_path"], memmap=True) as residual_hdul, \
            fits.open(source["model_path"], memmap=True) as model_hdul:
        raw = np.asarray(residual_hdul[0].data, dtype=np.float32)
        model = np.asarray(model_hdul[0].data, dtype=np.float32)
        mask = np.asarray(fits.getdata(source["mask_path"]), dtype=bool)
        if raw.shape != model.shape or raw.shape != mask.shape or raw.ndim != 2:
            raise ValueError("Residual, model and source mask must have the same 2-D shape")
        valid = ~mask & np.isfinite(raw) & np.isfinite(model) & (model > 0)
        if valid.sum() < config.min_pixels:
            raise ValueError("Insufficient usable model support")
        # Threshold arithmetic is float64; the saved image division is float32,
        # reproducing the established normalized_full_3p5 measurement boundary.
        threshold_values = raw[valid] / np.sqrt(model[valid].astype(float))
        _, median, scale = sigma_clipped_stats(
            threshold_values, sigma=config.clip_sigma, maxiters=config.clip_iterations
        )
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Normalized residuals have no finite positive robust scale")
        lower, upper = median - config.clip_sigma * scale, median + config.clip_sigma * scale
        values = raw[valid] / np.sqrt(model[valid])
        changed = (values < lower) | (values > upper)
        normalized = np.full(raw.shape, np.nan, dtype=np.float32)
        normalized[valid] = np.clip(values, lower, upper)
        header = residual_hdul[0].header.copy()
    limits = {"median": float(median), "scale": float(scale), "lower": float(lower),
              "upper": float(upper), "n_valid": int(valid.sum()), "n_clipped": int(changed.sum())}
    for keyword in ("BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM"):
        header.pop(keyword, None)
    header.update({"BUNIT": "sqrt(MJy/sr)", "NORMBY": "SQRTMODEL", "CLIPSPC": "NORMFULL",
                   "CLIPSIG": config.clip_sigma, "CLIPMED": float(median), "CLIPSCL": float(scale),
                   "CLIPLO": float(lower), "CLIPHI": float(upper), "MEANSUB": False,
                   "NVALID": limits["n_valid"], "NCLIPPED": limits["n_clipped"],
                   "GALAXY": source["galaxy"], "FILTER": source["filter"]})
    header.add_history("NaN outside valid support. Next: select annulus, subtract mean, FFT.")
    fits.PrimaryHDU(normalized, header).writeto(destination, overwrite=True, checksum=True)
    return limits


def ring_geometry(shape: tuple[int, int], source: dict, ring: str, padding: int) -> tuple:
    """Return geometric annulus and padded bounds before source masking / Геометрия кольца."""
    x, y = source["center_xy"]
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    rmin, rmax = source["rings"][ring]["radii_arcsec"]
    if not (0 <= rmin < rmax):
        raise ValueError(f"Invalid {ring} annulus radii")
    # Both boundaries were inclusive in the adopted notebook geometry.
    radius2 = (xx.astype(float) - float(x))**2 + (yy.astype(float) - float(y))**2
    scale = float(source["pixel_scale_arcsec"])
    region = (radius2 >= (rmin / scale)**2) & (radius2 <= (rmax / scale)**2)
    ys, xs = np.where(region)
    if not ys.size:
        raise ValueError(f"The {ring} annulus lies outside the image")
    bounds = (max(0, int(ys.min()) - padding), min(shape[0], int(ys.max()) + padding + 1),
              max(0, int(xs.min()) - padding), min(shape[1], int(xs.max()) + padding + 1))
    return region, bounds


def save_ring_input(normalized_path: Path, source: dict, ring: str, output: Path, config: SpectralConfig) -> tuple:
    """Read saved Q, select ring and subtract its mean; save exact FFT array / Вход FFT."""
    with fits.open(normalized_path, memmap=True) as hdul:
        region, bounds = ring_geometry(hdul[0].data.shape, source, ring, config.crop_pad_pixels)
        y0, y1, x0, x1 = bounds
        crop = np.array(hdul[0].data[y0:y1, x0:x1], dtype=float)
        window = region[y0:y1, x0:x1] & np.isfinite(crop)
        if window.sum() < config.min_pixels:
            raise ValueError(f"Insufficient valid pixels in {ring} annulus")
        mean = float(np.mean(crop[window]))
        fft_input = np.zeros(crop.shape)
        fft_input[window] = crop[window] - mean
        display = np.full(crop.shape, np.nan)
        display[window] = fft_input[window]
        header = hdul[0].header.copy()
    for name, offset in (("CRPIX1", x0), ("CRPIX2", y0)):
        if name in header:
            header[name] -= offset
    header.update({"SBFREG": ring, "MEANSUB": True, "SUBMEAN": mean, "NUSE": int(window.sum())})
    fits.HDUList([fits.PrimaryHDU(display, header), fits.ImageHDU(fft_input, name="FFTINPUT"),
                  fits.ImageHDU(window.astype(np.uint8), name="WINDOW")]).writeto(
        output, overwrite=True, checksum=True
    )
    return fft_input, window, bounds


def expectation_profiles(window, plan, psfs, cache_path, config, progress) -> np.ndarray:
    """Reuse E(k) only for identical masks, PSFs and settings / Кэш без хэшей."""
    settings = np.array([config.k_bins, config.e_realizations, config.random_seed,
                         config.min_modes_per_bin], dtype=np.int64)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            matches = (np.array_equal(cache["settings"], settings)
                       and np.array_equal(cache["window"], window)
                       and np.array_equal(cache["psfs"], psfs))
            if matches:
                progress(f"E(k): cache hit ({cache_path.name})")
                return cache["profiles"].copy()
    profiles = []
    for index, psf in enumerate(psfs):
        progress(f"E(k): PSF {index + 1}/{len(psfs)}, {config.e_realizations} realizations")
        profiles.append(monte_carlo_expectation(
            window, plan, psf_transfer(psf, window.shape), config.e_realizations,
            config.random_seed + index, config.min_modes_per_bin,
        ))
    profiles = np.asarray(profiles)
    # An interrupted write must not replace a previously usable cache.
    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, settings=settings, window=window, psfs=psfs, profiles=profiles)
    temporary.replace(cache_path)
    return profiles


def fit_ring_spectrum(pk, error, profiles, psf_ids, plan, window, pr, pixel_area, config) -> tuple:
    """Fit every PSF/window and retain separate uncertainty terms / Фиты одного кольца."""
    if not np.isfinite(pr) or pr < 0:
        raise ValueError("P_r must be a finite non-negative power")
    per_psf, summaries = [], []
    for requested in config.kmins:
        effective = max(requested, config.min_field_waves / min(window.shape))
        fits_at_k = []
        for psf_id, profile in zip(psf_ids, profiles):
            selected = ((plan["k"] >= effective) & (plan["k"] <= config.kmax)
                        & np.isfinite(pk) & np.isfinite(error) & (error > 0)
                        & np.isfinite(profile) & (profile > 0))
            if selected.sum() < config.min_fit_bins:
                raise ValueError("Too few supported frequency bins; enlarge image support")
            fit = weighted_fit(pk[selected], error[selected], profile[selected])
            if not np.isfinite(fit["P0"]) or fit["P0"] <= pr:
                raise ValueError(f"Non-positive SBF power after P_r subtraction ({psf_id})")
            row = {**fit, "psf_id": psf_id, "requested_kmin": requested,
                   "effective_kmin": effective, "kmax": config.kmax, "n_fit": int(selected.sum())}
            fits_at_k.append(row)
            per_psf.append(row)
        p0s = np.array([fit["P0"] for fit in fits_at_k])
        p0 = float(np.median(p0s))
        formal = float(np.median([fit["P0_sigma"] for fit in fits_at_k]))
        psf_error = float(MAD_TO_SIGMA * np.median(np.abs(p0s - p0)))
        factor = MAG_PER_LN / (p0 - pr)
        summaries.append({
            "requested_kmin": requested, "effective_kmin": effective, "kmax": config.kmax,
            "P0": p0, "P1": float(np.median([fit["P1"] for fit in fits_at_k])),
            "P0_sigma_formal": formal, "P0_psf_mad": psf_error,
            "Pr": pr, "P_fluctuation": p0 - pr, "n_psf": len(fits_at_k),
            "mbar": power_to_magnitude(p0 - pr, pixel_area),
            "sigma_fit_mag": factor * formal, "sigma_psf_mag": factor * psf_error,
            "sigma_Pr_mag": factor * config.pr_fractional_error * pr,
            "chi2_reduced": float(np.median([fit["chi2_reduced"] for fit in fits_at_k])),
        })
    scatter = robust_mag_scatter([row["mbar"] for row in summaries])
    for row in summaries:
        row["k_window_scatter"] = scatter
        row["sigma_spectrum_mag"] = max(row["sigma_fit_mag"], scatter)
        # Keep the historical weights; common terms are propagated separately below.
        row["sigma_weight_mag"] = max(np.hypot(row["sigma_fit_mag"], row["sigma_psf_mag"]), scatter)
    return per_psf, summaries


def combine_annuli(rows: list[dict], config: SpectralConfig) -> dict:
    """Combine mbar; ring difference is diagnostic, not random error / Объединить кольца."""
    adopted = {row["ring"]: row for row in rows if row["requested_kmin"] == config.adopted_kmin}
    pair = [adopted["inner"], adopted["outer"]]
    inverse = 1 / np.array([row["sigma_weight_mag"] for row in pair]) ** 2
    weights = inverse / inverse.sum()
    result = {"mbar": float(sum(w * row["mbar"] for w, row in zip(weights, pair))),
              "weight_inner": float(weights[0]), "weight_outer": float(weights[1]),
              "mbar_inner": pair[0]["mbar"], "mbar_outer": pair[1]["mbar"],
              "annulus_half_difference": abs(pair[1]["mbar"] - pair[0]["mbar"]) / 2}
    result["sigma_spectrum_mag"] = float(np.sqrt(sum(
        (w * row["sigma_spectrum_mag"]) ** 2 for w, row in zip(weights, pair)
    )))
    for term in ("sigma_psf_mag", "sigma_Pr_mag", "sigma_sky_mag"):
        result[term] = float(sum(w * row[term] for w, row in zip(weights, pair)))
    result["sigma_mbar_internal"] = float(np.sqrt(sum(result[term] ** 2 for term in (
        "sigma_spectrum_mag", "sigma_psf_mag", "sigma_Pr_mag", "sigma_sky_mag"
    ))))
    return result


def process_spectra(source: dict, output_dir: str | Path, config=None, progress=print) -> dict:
    """Measure both annuli from prepared files; return JSON-ready paths and results.

    RU: ``source`` содержит galaxy/filter, residual_path/model_path/mask_path,
    psf_path, pixel_scale_arcsec, pixel_area_sr, center_xy, sky_sigma и rings
    (inner/outer: radii_arcsec и Pr). Это только измерение видимой SBF-величины:
    поглощение, TRGB-калибровка и расстояния относятся к отдельному анализу.
    """
    config = SpectralConfig(**config) if isinstance(config, dict) else (config or SpectralConfig())
    _validate_config(config)
    if not np.isfinite(source["sky_sigma"]) or source["sky_sigma"] < 0:
        raise ValueError("sky_sigma must be a finite non-negative intensity")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = output_dir / "normalized_residual.fits"
    progress(f"{source['galaxy']} {source['filter']}: normalize and winsorize full support")
    clipping = save_normalized_residual(source, normalized_path, config)
    psfs, ids = load_psfs(source["psf_path"])
    all_fits, summaries, spectra, ring_paths = [], [], [], {}
    for ring in ("inner", "outer"):
        progress(f"{source['galaxy']} {source['filter']}: {ring} annulus")
        ring_paths[ring] = str(output_dir / f"{ring}_fft_input.fits")
        image, window, bounds = save_ring_input(normalized_path, source, ring, Path(ring_paths[ring]), config)
        plan = radial_plan(window.shape, config.k_bins)
        with set_workers(config.fft_workers):
            pk, error, count = radial_mean_sem(np.abs(fft2(image)) ** 2 / window.sum(), plan, config.min_modes_per_bin)
            profiles = expectation_profiles(window, plan, psfs, output_dir / f"{ring}_expectation.npz", config, progress)
        fits_rows, ring_rows = fit_ring_spectrum(
            pk, error, profiles, ids, plan, window, float(source["rings"][ring]["Pr"]),
            float(source["pixel_area_sr"]), config,
        )
        y0, y1, x0, x1 = bounds
        with fits.open(source["model_path"], memmap=True) as hdul:
            mean_model = float(np.mean(hdul[0].data[y0:y1, x0:x1][window]))
        for row in fits_rows:
            all_fits.append({"ring": ring, **row})
        for row in ring_rows:
            summaries.append({"ring": ring, "n_use": int(window.sum()), "mean_model": mean_model,
                              "sigma_sky_mag": MAG_PER_LN * source["sky_sigma"] / mean_model, **row})
        spectra.append(pd.DataFrame({"ring": ring, "k": plan["k"], "Pk": pk, "Pk_error": error,
            "Pk_count": count, "Pk_independent_count": plan["independent_count"],
            "Pk_effective_count": plan["effective_count"], "E_median": np.nanmedian(profiles, axis=0)}))
    combined = {"galaxy": source["galaxy"], "filter": source["filter"], **combine_annuli(summaries, config)}
    tables = {"power_spectra": pd.concat(spectra, ignore_index=True), "fit_per_psf": pd.DataFrame(all_fits),
              "fit_summary": pd.DataFrame(summaries), "combined_annuli": pd.DataFrame([combined])}
    table_paths = {}
    for name, table in tables.items():
        path = output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        table_paths[name] = str(path)
    progress(f"{source['galaxy']} {source['filter']}: mbar={combined['mbar']:.4f}, sigma={combined['sigma_mbar_internal']:.4f} mag")
    return {"summary": combined, "table_paths": table_paths, "normalized_fits": str(normalized_path),
            "ring_fits": ring_paths, "clipping": clipping, "config": asdict(config)}
