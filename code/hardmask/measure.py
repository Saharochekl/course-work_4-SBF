"""Re-measure GO-3055 annuli from the two archived, pre-clipping NPZ cutouts.

The comparison shares the article's thresholds, photometric scale, source
catalogue/LF, sky solution, PSFs and frequency windows. Only the treatment
of outliers changes. Original input and reference files are read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import fft2, set_workers

from sbf.spectra import SpectralConfig
from sbf.spectrum_math import (MAG_PER_LN, MAD_TO_SIGMA, monte_carlo_expectation,
                               psf_transfer, radial_mean_sem, radial_plan,
                               robust_mag_scatter, weighted_fit)
from .inputs import STAGE, cache_file, manifest

MASTER = {"F150W": "go3055_master_measurements.csv", "F090W": "go3055_f090w_master.csv"}
ADOPTED = "normalized_full_3p5"
_CACHE_VERSION = "hardmask-expectation-v1"
# Numerical audit guard, in magnitudes, for the change in normalization precision.
CLEAR_PRECISION_TOL_MAG = 1e-5


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as stream:
            write(stream)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def window_and_field(raw, model, old_window, lower, upper, branch):
    """Return Q, effective window and both tail counts.

    The historical normalized-full FITS was divided in float32; threshold
    estimation ran in float64 on the full frame. Exact boundary ties stay.
    All science arms share the same pre-threshold Q values. The separate
    archival control reconstructs the historical float64 no_winsor field.
    """
    raw, model = (np.asarray(x, dtype=np.float32) for x in (raw, model))
    w0 = np.asarray(old_window, dtype=bool)
    if not (raw.shape == model.shape == w0.shape and lower < upper):
        raise ValueError("Incompatible input arrays or reversed clipping limits")
    if not (np.isfinite(raw[w0]).all() and np.isfinite(model[w0]).all() and (model[w0] > 0).all()):
        raise ValueError("Invalid raw pixel or model within archived window")
    q = np.zeros(raw.shape, dtype=np.float32)
    q[w0] = raw[w0] / np.sqrt(model[w0])
    below, above = w0 & (q < float(lower)), w0 & (q > float(upper))
    if branch == "old":
        q[w0] = np.clip(q[w0], float(lower), float(upper))
        use = w0
    elif branch == "new":
        use = w0 & ~below & ~above
    elif branch == "clear":
        use = w0
    else:
        raise ValueError(branch)
    return q, use, int(below.sum()), int(above.sum())


def _archival_unlimited(raw, model, w0):
    """Reconstruct the archived no_winsor comparator before mean subtraction."""
    q = np.zeros(w0.shape, dtype=np.float64)
    q[w0] = raw[w0].astype(np.float64) / np.sqrt(model[w0].astype(np.float64))
    return q


def _new_expectation(window, psfs, plan, config, directory, source_key):
    """Checkpoint each PSF separately; hash the actual pixels in the mask."""
    digest = hashlib.sha256()
    digest.update(json.dumps([_CACHE_VERSION, source_key, window.shape,
                              config.k_bins, config.random_seed, config.e_realizations,
                              config.min_modes_per_bin]).encode())
    digest.update(np.packbits(window).tobytes())
    rows = []
    for i, psf in enumerate(psfs):
        key = digest.copy()
        key.update(json.dumps([i, psf.shape]).encode())
        key.update(np.ascontiguousarray(psf, dtype="<f8").tobytes())
        name = directory / f"psf{i}_{key.hexdigest()}.npz"
        if name.is_file():
            with np.load(name, allow_pickle=False) as f:
                e = f["E"]
                if f["key"].item() != key.hexdigest() or not np.array_equal(f["k"], plan["k"]):
                    raise ValueError(f"Stale/corrupt hard-mask expectation: {name}")
        else:
            print(f"    E(k): PSF {i+1}/{len(psfs)}, {config.e_realizations} realizations", flush=True)
            e = monte_carlo_expectation(window, plan, psf_transfer(psf, window.shape),
                                        config.e_realizations, config.random_seed + i,
                                        config.min_modes_per_bin)
            _atomic(name, lambda f: np.savez_compressed(f, k=plan["k"], E=e, key=key.hexdigest()))
        if e.shape != plan["k"].shape or not np.isfinite(e).any():
            raise ValueError(f"Invalid cached E(k): {name}")
        rows.append(e)
    return np.stack(rows)


def _close(value, expected, what, *, rtol=2e-7, atol=1e-10):
    if not np.isclose(value, expected, rtol=rtol, atol=atol):
        raise ValueError(f"Archive closure failed for {what}: computed {value}, saved {expected}")


def _fits(q, use, profiles, psf_ids, plan, pr, meta, config):
    """Both the FFT normalization and the mean use the effective support."""
    image = np.zeros(q.shape, dtype=float)
    samples = np.asarray(q[use], dtype=float)
    average = float(np.mean(samples))
    image[use] = samples - average
    power = np.abs(fft2(image)) ** 2 / len(samples)
    pk, err, counts = radial_mean_sem(power, plan, config.min_modes_per_bin)
    fits, summaries = [], []
    for kmin in config.kmins:
        effective = max(kmin, config.min_field_waves/min(use.shape))
        group = []
        for label, e in zip(psf_ids, profiles, strict=True):
            selection = ((plan["k"] >= effective) & (plan["k"] <= config.kmax) &
                         np.isfinite(pk) & np.isfinite(err) & (err > 0) & np.isfinite(e) & (e > 0))
            if selection.sum() < config.min_fit_bins:
                continue
            fit = weighted_fit(pk[selection], err[selection], e[selection])
            if fit["P0"] <= 0 or not np.isfinite(fit["P0"]):
                continue
            group.append(dict(fit, requested_kmin=kmin, effective_kmin=effective, kmax=config.kmax,
                              psf_id=label, n_fit=int(selection.sum())))
        if not group:
            raise ValueError(f"No valid positive-P0 fit: {meta['galaxy']}, kmin={kmin}")
        fits.extend(group)
        p0s = np.array([row["P0"] for row in group])
        p0 = float(np.median(p0s))
        psf_mad = float(MAD_TO_SIGMA * np.median(np.abs(p0s - p0)))
        formal = float(np.median([row["P0_sigma"] for row in group]))
        fluctuation = p0-pr
        factor = MAG_PER_LN / fluctuation if fluctuation > 0 else np.nan
        mbar = meta["ab_zeropoint_per_pixel"]-2.5*np.log10(fluctuation) if fluctuation > 0 else np.nan
        summaries.append(dict(requested_kmin=kmin, effective_kmin=effective, kmax=config.kmax,
            n_psf=len(group), P0=p0, P1=float(np.median([row["P1"] for row in group])),
            P0_sigma_formal=formal,P0_psf_mad=psf_mad, Pr=pr, P_fluctuation=fluctuation,
            chi2_reduced=float(np.median([row["chi2_reduced"] for row in group])),
            measurement_ok=bool(fluctuation>0), mbar=mbar, sigma_fit_mag=factor*formal,
            sigma_psf_mag=factor*psf_mad, sigma_Pr_mag=factor*pr*config.pr_fractional_error))
    scatter = robust_mag_scatter([row["mbar"] for row in summaries])
    for row in summaries:
        row.update(k_window_scatter=scatter, sigma_spectrum_mag=max(row["sigma_fit_mag"],scatter),
                   sigma_weight_mag=max(np.hypot(row["sigma_fit_mag"],row["sigma_psf_mag"]),scatter))
    adopted = next(r.copy() for r in summaries if r["requested_kmin"] == config.adopted_kmin)
    return average, pk, err, counts, fits, summaries, adopted


def _write_mask(out, band, slug, ring, use, crop, limits):
    path = out / "windows" / f"{band}_{slug}_{ring}.npz"
    _atomic(path, lambda f: np.savez_compressed(f, window=use.astype(np.uint8),
            crop=np.asarray(crop), lower=limits["lower"], upper=limits["upper"]))


def measure_band(root: Path, band: str, out: Path, archive: Path,
                 galaxies=None, workers=1, check_only=False, *, clear_only=False):
    """Run one band; archive is the parent of F150W/ and F090W/.

    check_only reproduces the old branch. A scientific run first validates
    the old branch of each ring, then measures its hard-mask counterpart.
    Outputs share a band-specific directory selected by the caller.
    """
    root, archive, out = map(Path, (root, archive, out))
    if band not in STAGE:
        raise ValueError(f"Unknown band: {band}")
    if clear_only and check_only:
        raise ValueError("Select exactly one measurement mode.")
    branches = ("clear",) if clear_only else (("old",) if check_only else ("old", "new"))
    stage = Path(band, STAGE[band])
    batch = archive / stage / "batch"
    refs = pd.read_csv(batch / "aggregates/all_galaxies_fit_summary.csv")
    clips = pd.read_csv(batch / "aggregates/all_galaxies_clipping.csv")
    master = pd.read_csv(root / "materials/baseline" / band / "analysis/tables" / MASTER[band])
    master = master.set_index("galaxy", verify_integrity=True)
    requested = list(master.index) if galaxies is None else list(dict.fromkeys(galaxies))
    if not requested or set(requested) - set(master.index):
        raise ValueError(f"Expected archived galaxy names: {list(master.index)}; got {requested}")
    for source_dir in (root / "materials/baseline", archive / stage, root / "runs" / stage / "cache"):
        if out.resolve().is_relative_to(source_dir.resolve()):
            raise ValueError(f"Refusing to write into article inputs: {out}")
    refs = refs.set_index(["galaxy","ring","branch","requested_kmin"], verify_integrity=True)
    clips = clips.set_index(["galaxy","ring","branch"], verify_integrity=True)
    output = {"rings": [], "spectra": [], "psf_fits": [], "frequency_windows": []}
    if clear_only:
        output["clear_archive_closure"] = []
    for num, galaxy in enumerate(requested, 1):
        slug = galaxy.replace(" ", "_")
        print(f"[{num}/{len(requested)}] {band} {galaxy}", flush=True)
        result = manifest(archive, band, galaxy)
        in_file = cache_file(root, archive, band, result, "inputs")
        exp_file = cache_file(root, archive, band, result, "expectation")
        with np.load(in_file, allow_pickle=False) as inputs, np.load(exp_file, allow_pickle=False) as expectation:
            meta, em = [json.loads(a["metadata_json"].item()) for a in (inputs, expectation)]
            src = meta["source_key"]
            limits = meta["normalized_full"]
            if not (meta["galaxy"] == galaxy and meta["psf_ids"] == em["psf_ids"] and
                    result["source_key"] == em["source_key"] == src and
                    limits == result["candidate_limits"] and limits["sigma"] == 3.5 and
                    result["candidate_branch"] == ADOPTED):
                raise ValueError(f"{galaxy}: source lineage or thresholds differ from the article")
            run = result["config"]
            config = SpectralConfig(kmins=tuple(run["kmins"]), kmax=run["kmax"], k_bins=run["k_bins"],
                                    e_realizations=run["e_realizations"], random_seed=run["random_seed"],
                                    min_modes_per_bin=run["min_modes_per_bin"], fft_workers=workers)
            if ((em["k_bins"], em["seed"], em["realizations"], em["min_count"]) !=
                    (config.k_bins, config.random_seed, config.e_realizations, config.min_modes_per_bin)):
                raise ValueError(f"Original MC settings mismatch: {galaxy}")
            psfs = np.asarray(inputs["psfs"], dtype=float) if "new" in branches else None
            for ring in ("inner", "outer"):
                print(f"  {ring}: measuring {', '.join(branches)}", flush=True)
                raw, model = (inputs[f"{ring}_{k}"] for k in ("raw","model"))
                w0 = inputs[f"{ring}_window"].astype(bool)
                plan = radial_plan(w0.shape, config.k_bins)
                e0 = expectation[f"{ring}_E"]
                if not np.allclose(plan["k"], expectation[f"{ring}_k"], rtol=0, atol=2e-15):
                    raise ValueError(f"{galaxy} {ring}: incompatible frequency grid")
                oldclip = clips.loc[galaxy, ring, ADOPTED]
                _close(int(w0.sum()), oldclip.n_use, "archived support", rtol=0)
                old_inv = np.mean(1.0 / model[w0].astype(float))
                prod = next(r for r in meta["production_rows"] if r["region"] == f"circular_{ring}_lit")
                # The original LF integral factors as const(catalogue, area, mcut)*<1/M>_W.
                pr0 = float(prod["Pr"])
                with set_workers(workers):
                    for branch in branches:
                        q, w, low, high = window_and_field(raw, model, w0, limits["lower"], limits["upper"], branch)
                        _close(low + high, oldclip.changed_pixels, "archived tail count", rtol=0)
                        if w.sum() < config.min_pixels:
                            raise ValueError(f"{galaxy} {ring}: insufficient usable area")
                        if branch == "new":
                            print(f"  {ring}: {low}+{high} pixels excluded; measuring", flush=True)
                            _write_mask(out, band, slug, ring, w, meta["rings"][ring]["crop"], limits)
                            profiles = _new_expectation(w, psfs, plan, config, out / "expectation" / slug / ring, src)
                        else:
                            profiles = e0
                        inv = np.mean(1.0 / model[w].astype(float))
                        pr = pr0 * (inv / old_inv) if branch == "new" else pr0
                        avg, pk, err, counts, fits, summaries, adopted = _fits(
                            q,w,profiles,meta["psf_ids"],plan,pr,meta,config)
                        key = dict(galaxy=galaxy, band=band, ring=ring, branch=branch)
                        if branch in ("old", "clear"):
                            archive_branch = "no_winsor" if branch == "clear" else ADOPTED
                            clip_ref = clips.loc[galaxy, ring, archive_branch]
                            _close(w.sum(), clip_ref.n_use, "archived measurement window", rtol=0)
                            ref_mean, ref_summaries = avg, summaries
                            if branch == "clear":
                                check = _fits(_archival_unlimited(raw, model, w0), w0, e0,
                                              meta["psf_ids"], plan, pr0, meta, config)
                                ref_mean, ref_summaries = check[0], check[5]
                            _close(ref_mean, clip_ref.subtracted_mean, "subtracted mean")
                            for science, row in zip(summaries, ref_summaries, strict=True):
                                ref = refs.loc[galaxy,ring,archive_branch,row["requested_kmin"]]
                                delta = {}
                                for column in ("P0","P1","Pr","P0_sigma_formal","P0_psf_mad","mbar",
                                               "k_window_scatter","chi2_reduced"):
                                    _close(row[column], ref[column], f"{galaxy} {ring} {column}")
                                    delta["delta_"+column] = row[column] - ref[column]
                                _close(row["sigma_weight_mag"], ref.sigma_measurement, "annulus weight")
                                if branch == "clear":
                                    _close(science["mbar"], row["mbar"], f"{galaxy} {ring} clear32/64 mbar",
                                           rtol=0, atol=CLEAR_PRECISION_TOL_MAG)
                                    output["clear_archive_closure"].append(dict(
                                        **key, archive_branch=archive_branch, requested_kmin=row["requested_kmin"],
                                        delta_n_use=int(w.sum())-int(clip_ref.n_use),
                                        delta_mean=ref_mean-clip_ref.subtracted_mean,
                                        delta_sigma_weight=row["sigma_weight_mag"]-ref.sigma_measurement,
                                        delta32_64_mean=avg-ref_mean,
                                        delta32_64_P0=science["P0"]-row["P0"],
                                        delta32_64_mbar=science["mbar"]-row["mbar"],
                                        delta32_64_sigma_weight=science["sigma_weight_mag"]-row["sigma_weight_mag"],
                                        delta32_64_inverse_variance_weight=1/max(science["sigma_weight_mag"],1e-6)**2
                                            - 1/max(row["sigma_weight_mag"],1e-6)**2,
                                        tolerance32_64_mbar=CLEAR_PRECISION_TOL_MAG,
                                        passed=True, **delta))
                            if branch == "old":
                                pub = (f"adopted_{ring}_mbar" if band == "F150W" else f"mbar_{ring}_observed")
                                _close(adopted["mbar"], master.loc[galaxy,pub], f"{galaxy} {ring} master mbar")
                        mean_model = float(np.mean(model[w], dtype=float))
                        adopted.update(key, sigma_weight=adopted["sigma_weight_mag"],
                                       sigma_sky_mag=MAG_PER_LN * master.loc[galaxy,"background_systematic_MJy_sr"] / mean_model,
                                       n_use=int(w.sum()), n_old=int(w0.sum()), n_excluded_low=low if branch=="new" else 0,
                                       n_excluded_high=high if branch=="new" else 0, n_tail_low=low, n_tail_high=high,
                                       mean_model=mean_model, mean_inverse_model=inv, subtracted_mean=avg,
                                       clip_lo=limits["lower"], clip_hi=limits["upper"], source_key=src,
                                       Pr_gc=float(prod["Pr_gc"])*inv/old_inv,
                                       Pr_background=float(prod["Pr_background"])*inv/old_inv)
                        output["rings"].append(adopted)
                        for row in fits:
                            fpower = row["P0"] - pr
                            row.update(key, Pr=pr, mbar=meta["ab_zeropoint_per_pixel"]-2.5*np.log10(fpower)
                                       if fpower > 0 else np.nan)
                        output["psf_fits"].extend(fits)
                        output["frequency_windows"].extend([dict(row, **key) for row in summaries])
                        def save_profile(pk, err, counts, profiles, adopted, branch):
                            med = np.median(profiles, axis=0)
                            output["spectra"].extend(dict(key, branch=branch, k=k, Pk=y, Pk_error=s,
                                Pk_count=int(n), E=e, model=adopted["P0"]*e+adopted["P1"])
                                for k,y,s,n,e in zip(plan["k"],pk,err,counts,med))
                        save_profile(pk, err, counts, profiles, adopted, branch)
                        if branch=="old" and galaxy=="NGC 1380":
                            # The historical no_winsor comparison operated in float64.
                            q0 = _archival_unlimited(raw,model,w0)
                            _, pk0, err0, n0, _, _, row0 = _fits(q0,w0,e0,meta["psf_ids"],plan,pr0,meta,config)
                            _close(row0["mbar"],refs.loc[galaxy,ring,"no_winsor",0.04]["mbar"],"no_winsor")
                            save_profile(pk0,err0,n0,e0,row0,"no_winsor")
    for name, rows in output.items():
        frame = pd.DataFrame(rows)
        _atomic(out / (name+".csv"), lambda f: frame.to_csv(f, index=False))
    return pd.DataFrame(output["rings"])
