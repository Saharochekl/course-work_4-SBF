"""Numerical SBF kernels / Численные ядра спектрального измерения SBF.

The adopted estimator is unchanged: |FFT|²/N_use, conjugate-aware radial SEM,
Monte Carlo E(k), and weighted P0 E(k) + P1 with inflated fit covariance.
These functions do not read notebooks, historical runs or external catalogues.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import fft2, fftfreq

MAG_PER_LN = 2.5 / np.log(10.0)  # Derivative converting relative flux error to mag.
MAD_TO_SIGMA = 1.4826  # Gaussian-equivalent scale of median absolute deviation.
AB_ZERO_JY = 3631.0  # Definition of the AB flux-density reference.
POSITIVE_FLOOR = 1e-12  # Numerical division guard; not a measurement error floor.


def radial_plan(shape: tuple[int, int], k_bins: int) -> dict:
    """Build radial bins; count Hermitian pairs once for the SEM / План FFT-бинов."""
    radius = np.hypot(fftfreq(shape[1])[None, :], fftfreq(shape[0])[:, None])
    edges = np.linspace(0.0, float(radius.max()), k_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ids = np.searchsorted(edges, radius.ravel(), side="right") - 1
    valid = (ids >= 0) & (ids < centers.size)
    multiplicity = np.full(shape, 2, dtype=np.uint8)
    self_y = [0] + ([shape[0] // 2] if shape[0] % 2 == 0 else [])
    self_x = [0] + ([shape[1] // 2] if shape[1] % 2 == 0 else [])
    multiplicity[np.ix_(self_y, self_x)] = 1
    multiplicity = multiplicity.ravel()
    count = np.bincount(ids[valid], minlength=centers.size)
    squared_weights = np.bincount(
        ids[valid], weights=multiplicity[valid], minlength=centers.size
    )
    return {
        "k": centers, "ids": ids, "valid": valid, "n_bins": centers.size,
        "mode_multiplicity": multiplicity,
        "independent_count": np.bincount(
            ids[valid], weights=1.0 / multiplicity[valid], minlength=centers.size
        ).astype(int),
        "effective_count": np.divide(
            count.astype(float) ** 2, squared_weights,
            out=np.zeros(centers.size), where=squared_weights > 0,
        ),
    }


def radial_mean_sem(power: np.ndarray, plan: dict, min_count: int) -> tuple:
    """Return full-grid mean, conjugate-aware SEM and counts / Среднее и SEM.

    This removes duplicate conjugate samples, not mask-induced correlations
    between different Fourier modes. The latter remain a scientific limitation.
    """
    values = np.asarray(power, dtype=float).ravel()
    selected = plan["valid"] & np.isfinite(values)
    ids, values = plan["ids"][selected], values[selected]
    bins = int(plan["n_bins"])
    count = np.bincount(ids, minlength=bins).astype(int)
    total = np.bincount(ids, weights=values, minlength=bins)
    total2 = np.bincount(ids, weights=values**2, minlength=bins)
    squared_weights = np.bincount(
        ids, weights=plan["mode_multiplicity"][selected], minlength=bins
    )
    effective = np.divide(
        count.astype(float) ** 2, squared_weights,
        out=np.zeros(bins), where=squared_weights > 0,
    )
    mean, sem = np.full(bins, np.nan), np.full(bins, np.nan)
    enough = count >= min_count
    mean[enough] = total[enough] / count[enough]
    supported = enough & (effective > 1)
    variance = (total2[supported] - total[supported] ** 2 / count[supported]) / (
        count[supported] - squared_weights[supported] / count[supported]
    )
    sem[supported] = np.sqrt(np.maximum(variance, 0) / effective[supported])
    return mean, sem, count


def psf_transfer(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Embed a unit-flux PSF in the FFT crop / Вложить PSF без смены масштаба."""
    if any(p > s for p, s in zip(psf.shape, shape)):
        raise ValueError("PSF stamp is larger than the Fourier crop")
    padded = np.zeros(shape, dtype=float)
    y0, x0 = (s // 2 - p // 2 for p, s in zip(psf.shape, shape))
    padded[y0:y0 + psf.shape[0], x0:x0 + psf.shape[1]] = psf
    return fft2(padded)


def monte_carlo_expectation(window, plan, transfer, realizations, seed, min_count):
    """Simulate unit SBF with the actual mask and mean subtraction / Получить E(k)."""
    rng = np.random.default_rng(seed)
    n_use = int(window.sum())
    power_sum = np.zeros(window.shape, dtype=float)
    for _ in range(realizations):
        white = rng.normal(size=window.shape)
        field = np.real(np.fft.ifft2(fft2(white) * transfer))
        sampled = np.zeros_like(field)
        sampled[window] = field[window] - np.mean(field[window])
        power_sum += np.abs(fft2(sampled)) ** 2 / n_use
    return radial_mean_sem(power_sum / realizations, plan, min_count)[0]


def weighted_fit(y, y_error, expectation) -> dict:
    """Fit P0 E + P1; inflate covariance by max(χ²ν, 1) / Взвешенный МНК."""
    design = np.column_stack([expectation, np.ones_like(expectation)])
    safe_error = np.maximum(y_error, POSITIVE_FLOOR)
    weighted_design, weighted_y = design / safe_error[:, None], y / safe_error
    if np.linalg.matrix_rank(weighted_design) < 2:
        raise ValueError("The PSF expectation does not constrain P0 and P1 separately")
    beta = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)[0]
    residual = y - design @ beta
    chi2 = float(np.sum((residual / safe_error) ** 2))
    reduced = chi2 / max(len(y) - 2, 1)
    covariance = np.linalg.pinv(weighted_design.T @ weighted_design) * max(reduced, 1.0)
    return {
        "P0": float(beta[0]), "P1": float(beta[1]),
        "P0_sigma": float(np.sqrt(max(covariance[0, 0], 0))),
        "chi2": chi2, "chi2_reduced": reduced,
        "aicc": float(chi2 + 4.0 + 12.0 / max(len(y) - 3, 1)),
        "condition_number": float(np.linalg.cond(weighted_design)),
    }


def robust_mag_scatter(values) -> float:
    """Use MAD across frequency windows; use sample SD for zero MAD / Разброс k-окон."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 0.0
    mad = MAD_TO_SIGMA * np.median(np.abs(values - np.median(values)))
    return float(mad if values.size >= 3 and mad > 0 else np.std(values, ddof=1))


def power_to_magnitude(power: float, pixel_area_sr: float) -> float:
    """Convert normalized MJy/sr fluctuation power into AB mag / P_SBF → mbar."""
    if not np.isfinite(power) or power <= 0 or not np.isfinite(pixel_area_sr) or pixel_area_sr <= 0:
        raise ValueError("SBF power and pixel solid angle must be finite and positive")
    return float(-2.5 * np.log10(power) - 2.5 * np.log10(1e6 * pixel_area_sr / AB_ZERO_JY))
