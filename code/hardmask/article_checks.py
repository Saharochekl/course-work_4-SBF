"""Reproduce the short article's secondary fits from saved tables only.

Run: astro_env/bin/python code/hardmask/article_checks.py
Both branches are reported; "old" closes against the archived article tables.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/legacy/sbf"))
from hardmask.calibrate import _PublishedFit, _loo
from sbf_calibration_covariance import constant_loo_distance_covariance

RUN = ROOT / "runs/hard-mask-3p5"
BASE = ROOT / "materials/baseline"
TAB150 = BASE / "F150W/analysis/tables"
TAB090 = BASE / "F090W/analysis/tables"
FIG04 = ROOT / "runs/clear-comparison/jobs/20261204T182519989878Z/report/figures/Fig04.csv"


def same_eight(frame, members):
    """F150W: 8 measured galaxies, 7 training points per held-out prediction."""
    data = frame.loc[frame.index.isin(members)].reset_index()
    if len(data) != 8 or set(data.galaxy) != members:
        raise ValueError("Check Jensen overlap IDs against Fig04.")
    engine = _PublishedFit(ROOT, "F150W", data)
    return [np.sqrt(np.mean([
        _loo(engine, data, "F150W", model, i, errors=False)["residual"]**2
        for i in data.index
    ])) for model in ("constant", "linear")]


def radial(band, frame, rings, local, master090, annulus):
    """Native linear EIV fit to 14 absolute magnitudes in one annulus."""
    c = local.loc[local.annulus == annulus].set_index("galaxy")
    r = rings.loc[rings.ring == annulus].set_index("galaxy").loc[c.index]
    d = frame.loc[c.index].copy()
    meta = master090.loc[c.index]
    if len(d) != 14:
        raise ValueError("Expected 14 galaxies in each annulus.")
    if band == "F150W":
        d["color"] = c.color_F090W_F150W
        extinction = c.mbar_F150W_observed - c.mbar_F150W
        extinction_var = d.color_reddening_err**2
        sy_key, sx_key = "sigma_Mbar_internal", "sigma_color_stat_mag"
    else:
        d["color"] = c.color_F090W_F150W_observed - (meta.A_F090W - meta.A_F150W)
        extinction = meta.A_F090W
        extinction_var = 0.0  # F090W and TRGB use the same reddening coefficient
        sy_key, sx_key = "sigma_Mbar_F090W", "sigma_color_adopted_mag"
    d["color_F090W_F150W"] = d.color
    d["Mbar_" + band] = r.mbar - extinction - d.mu_trgb
    errors = r[["sigma_spectrum_mag", "sigma_psf_mag", "sigma_Pr_mag", "sigma_sky_mag"]]
    d[sy_key] = np.sqrt(errors.pow(2).sum(axis=1, skipna=False)
                        + d.mu_trgb_nored_err**2 + extinction_var)
    d[sx_key] = np.hypot(c.color_sem_proxy, d.color_reddening_err)
    d = d.reset_index()
    fit = _PublishedFit(ROOT, band, d).fit(d, "linear")
    return fit.get("slope", fit.get("slope_at_center")), fit["sigma_int"]


def f160_offset(f, sigma_int):
    """Five overlaps; conditional fixed-weight GLS, as in sbf-2-graph."""
    j = pd.read_csv(TAB150 / "go3055_current_f150w_vs_jensen2015_f160w.csv").set_index("galaxy")
    if len(j) != 5 or not j.index.isin(f.index).all():
        raise ValueError("Check Jensen F160W overlap IDs.")
    cov, _ = constant_loo_distance_covariance(
        f.mbar_internal_err, f.mu_trgb_nored_err, f.ebv_err, f.Mbar_err,
        f.loo_sigma_int, sigma_int, 0.6021, 1.4156, 0.047,
    )
    i = f.index.get_indexer(j.index)
    gz = j.g475_z850.to_numpy() - 1.4
    # Independent random terms; fully shared intercept/Cepheid-scale terms;
    # shared colour-slope error. Adopt Cov(intercept, slope)=0 at the pivot.
    cov160 = (np.diag(j.sigma_m160_ab**2 + (2.13*j.sigma_g475_z850)**2 + 0.114**2)
              + (0.028**2 + 0.10**2) + 0.27**2 * np.outer(gz, gz))
    w = np.linalg.solve(cov[np.ix_(i, i)] + cov160, np.ones(len(j)))
    delta = f.loc[j.index].mu - j.mu_F160W_jensen2015
    return np.dot(w, delta) / w.sum(), 1 / np.sqrt(w.sum())


def main():
    points = pd.read_csv(FIG04).query("kind == 'point' and branch == 'new'")
    members = set(points.galaxy)
    local = pd.read_csv(TAB150 / "go3055_annulus_local_measurements.csv")
    master090 = pd.read_csv(TAB090 / "go3055_f090w_master.csv").set_index("galaxy")
    ref8 = pd.read_csv(TAB150 / "go3055_same8_f150w_vs_paper3_f110w.csv")
    ref8 = ref8[ref8.dataset.str.startswith("Our F150W")].set_index("model")
    ref160 = pd.read_csv(TAB150 / "go3055_current_f150w_vs_jensen2015_f160w_summary.csv").iloc[0]
    ref150 = pd.read_csv(TAB150 / "go3055_annulus_local_fit_summary.csv").set_index("annulus")
    ref090 = pd.read_csv(TAB090 / "go3055_f090w_annulus_comparison.csv").set_index("measurement")
    for band in ("F150W", "F090W"):
        sample = pd.read_csv(RUN / band / "galaxies.csv")
        rings = pd.read_csv(RUN / band / "rings.csv")
        fits = pd.read_csv(RUN / band / "fits.csv")
        for branch in ("old", "new"):
            f = sample.loc[sample.branch == branch].set_index("galaxy")
            r = rings.loc[rings.branch == branch]
            for annulus in ("inner", "outer"):
                result = radial(band, f, r, local, master090, annulus)
                print(f"{band} {branch} {annulus} (14): slope {result[0]:.6f}, "
                      f"intrinsic scatter {result[1]:.6f} mag")
                if branch == "old":
                    ref = (ref150.loc[annulus, ["slope", "sigma_int"]] if band == "F150W"
                           else ref090.loc[annulus.capitalize()+" annulus",
                                           ["linear_slope", "linear_sigma_int"]])
                    np.testing.assert_allclose(result, ref.astype(float), atol=1e-6, rtol=0)
            if band != "F150W":
                continue
            rms = same_eight(f, members)
            scatter = fits.loc[(fits.branch == branch) & (fits.model == "constant"), "sigma_int"].item()
            delta = f160_offset(f, scatter)
            print(f"F150W {branch} common eight: LOO RMS (constant, linear) "
                  f"{rms[0]:.6f}, {rms[1]:.6f} mag")
            print(f"F150W {branch} five F160W overlaps: GLS mu150-mu160 "
                  f"{delta[0]:+.6f} +/- {delta[1]:.6f} mag")
            if branch == "old":
                np.testing.assert_allclose(rms, ref8.loc[["constant", "linear"], "loo_rmse_mag"],
                                           atol=1e-6, rtol=0)
                np.testing.assert_allclose(delta, [ref160.weighted_mean_delta_mu_F150W_minus_F160W,
                                                   ref160.sigma_weighted_mean_delta_mu],
                                           atol=1e-6, rtol=0)


if __name__ == "__main__":
    main()
