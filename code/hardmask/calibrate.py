"""Rebuild paired GO-3055 calibrations from per-ring measurements.

The photometric rings, extinction, and individual TRGB anchors are fixed inputs.
The weights, colours, EIV fits, intrinsic scatter and held-out predictions are
recomputed in each branch. The likelihood implementations are imported directly
from the two version-controlled notebooks: only named function definitions are
compiled, never notebook top-level code (plotting, writes, campaigns, etc.).
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize


MODELS = {"F150W": ("constant", "linear", "quadratic", "broken"),
          "F090W": ("constant", "linear", "quadratic", "cubic", "logarithmic",
                    "log_quadratic", "exponential")}
ADOPTED = {"F150W": "constant", "F090W": "linear"}
SEED = {"F150W": 3055, "F090W": 3090}
COMMON = 0.047
R150, R090 = 0.6021, 1.4156


def _tables(root, band):
    p = Path(root) / "materials" / "baseline" / band / "analysis" / "tables"
    return p


def _read(root, band, stem):
    return pd.read_csv(_tables(root, band) / (stem + ".csv"))


def _write(frame, path):
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _full_sample(root, band, rows):
    """Construct exactly one calibration point per galaxy, in original order."""
    f150 = band == "F150W"
    refs = _read(root, band, "go3055_master_measurements" if f150 else "go3055_f090w_master")
    local = _read(root, "F150W", "go3055_annulus_local_measurements").set_index(["galaxy", "annulus"])
    keys = ["galaxy", "ring"]
    expected = {(g, r) for g in refs.galaxy for r in ("inner", "outer")}
    if len(refs) != 14 or len(rows) != len(expected) or set(map(tuple, rows[keys].values)) != expected:
        raise ValueError(f"{band}: calibration requires the same 14 targets and both paper rings.")
    rows = rows.set_index(keys)
    points = []
    for ref in refs.itertuples(index=False):
        g = ref.galaxy
        rr = rows.loc[[(g, "inner"), (g, "outer")]]
        cc = local.loc[[(g, "inner"), (g, "outer")]]
        errors = rr.sigma_weight.to_numpy(float)
        if np.any(~np.isfinite(errors)) or np.any(errors <= 0):
            raise ValueError(f"{g}: invalid ring weights")
        inverse = 1 / np.maximum(errors, 1e-6)**2
        w = inverse / inverse.sum()
        if not f150:
            w[1] = 1 - w[0]
        weights = lambda v: np.dot(w, np.asarray(v, float))
        # Spectrum formal/window selection independent between rings; sky,
        # PSF, residual-source LF and extinction shared across them.
        vals = rr[["mbar", "sigma_spectrum_mag", "sigma_psf_mag", "sigma_Pr_mag",
                   "sigma_sky_mag"]].to_numpy(float)
        if not np.isfinite(vals).all() or (vals[:, 1:] < 0).any():
            raise ValueError(f"{g}: invalid apparent SBF or error term")
        v = {"var_spectrum": np.sum((w * rr.sigma_spectrum_mag.to_numpy())**2),
             "var_psf": weights(rr.sigma_psf_mag)**2, "var_Pr": weights(rr.sigma_Pr_mag)**2,
             "var_sky": weights(rr.sigma_sky_mag)**2}
        vm = sum(v.values())
        ext = ref.A_F150W_mag if f150 else ref.A_F090W
        ea = ref.sigma_A_F150W_mag if f150 else ref.sigma_A_F090W
        se = ref.sigma_EBV if f150 else ref.sigma_E_BV
        sred = ref.sigma_reddening_color_mag if f150 else ref.sigma_color_extinction
        expected_ext = (R150 if f150 else R090) * se
        # The F090W metadata CSV stores independently rounded extinctions.
        if not np.isclose(ea, expected_ext, rtol=1e-5, atol=5e-8):
            raise ValueError(f"{g}: reddening convention mismatch")
        vxphot = np.sum((w * cc.color_sem_proxy.to_numpy(float))**2)
        if f150:
            color = weights(cc.color_F090W_F150W)
        else:
            color = weights(cc.color_F090W_F150W_observed) - (ref.A_F090W - ref.A_F150W)
        m0 = weights(rr.mbar) - ext
        mu = ref.mu_lit
        # Paper IV TRGB shares the F090W extinction term. For M150 its
        # residual is -Delta_R in colour-vs-M covariance; for M090 it cancels.
        va_y = sred**2 if f150 else 0.
        sy = np.sqrt(vm + ref.sigma_mu_without_reddening_mag**2 + va_y)
        points.append(dict(galaxy=g, band=band, color=color, color_err=np.sqrt(vxphot+sred**2),
            mbar0=m0, mbar_err=np.sqrt(vm+ea**2), Mbar=m0-mu, Mbar_err=sy,
            mu_trgb=mu, mu_trgb_err=ref.sigma_mu_lit, weight_inner=w[0], weight_outer=w[1],
            environment=ref.environment, color_phot_err=np.sqrt(vxphot),
            color_reddening_err=sred, ebv_err=se, mbar_internal_err=np.sqrt(vm),
            mu_trgb_nored_err=ref.sigma_mu_without_reddening_mag,
            cov_color_Mbar_extinction=-va_y, var_extinction=ea**2, **v))
    data = pd.DataFrame(points).sort_values("galaxy").reset_index(drop=True)
    if not np.isfinite(data.select_dtypes("number").to_numpy()).all():
        raise ValueError("Non-finite calibration input")
    # Exact notebook field names expected by the native likelihoods.
    data["color_F090W_F150W"] = data.color
    data["Mbar_" + band] = data.Mbar
    data["sigma_Mbar_internal" if f150 else "sigma_Mbar_F090W"] = data.Mbar_err
    data["sigma_color_stat_mag" if f150 else "sigma_color_adopted_mag"] = data.color_err
    data["cov_color_Mbar"] = data.cov_color_Mbar_extinction
    return data


class _PublishedFit:
    """Bind the article's checked-in likelihood to one sample's colour pivot."""

    def __init__(self, root, band, frame):
        self.band = band
        self.pivot = float(frame.color.median())
        legacy = Path(root) / "code" / "legacy"
        f150 = band == "F150W"
        notebook = legacy / ("sbf-2-graph.ipynb" if f150 else "sbf-f090w-graph.ipynb")
        names = ({"fit_relation", "predict_relation", "relation_derivative"} if f150 else
                 {"fit_model", "predict_model", "model_derivative", "model_basis"})
        ns = dict(np=np, minimize=minimize, USE_COLOR_ERRORS_IN_FIT=True,
                  COLOR_MODELS=MODELS[band], COLOR_CENTER=self.pivot, EXP_SCALE=.05)
        if f150:
            spec = importlib.util.spec_from_file_location(
                "_go3055_covariance", legacy / "sbf" / "sbf_calibration_covariance.py")
            cov = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cov)
            ns.update(shared_anchor_covariance=cov.shared_anchor_covariance,
                      validate_color_covariance=cov.validate_color_covariance)
        functions = []
        for i, cell in enumerate(json.loads(notebook.read_text())["cells"]):
            source = "".join(cell.get("source", ()))
            if cell["cell_type"] != "code" or not any(f"def {n}(" in source for n in names):
                continue
            functions.extend(node for node in ast.parse(source).body
                             if isinstance(node, ast.FunctionDef) and node.name in names)
        if sorted(node.name for node in functions) != sorted(names):
            raise ValueError(f"{notebook}: expected unique fit definitions {sorted(names)}")
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(notebook), "exec"), ns)
        self.ns = ns

    def fit(self, data, model):
        if self.band == "F150W":
            return self.ns["fit_relation"](data, color_center=self.pivot, model=model)
        return self.ns["fit_model"](data, model)

    def predict(self, result, color):
        return self.ns["predict_relation" if self.band == "F150W" else "predict_model"](result, color)

    def derivative(self, fit, color):
        if self.band == "F150W":
            return float(self.ns["relation_derivative"](fit, color))
        return float(self.ns["model_derivative"](fit["model"], color, fit["coefficients"], self.pivot).item())


def _bootstrap(engine, frame, model, n, seed, target=None):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        draw = frame.iloc[rng.integers(0, len(frame), len(frame))]
        try:
            fit = engine.fit(draw, model)
            draws.append(engine.predict(fit, target) if target is not None else
                         [fit["intercept"], fit.get("slope", fit.get("slope_at_center")), fit["sigma_int"]])
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError):
            continue
    if len(draws) < n // 2:
        raise RuntimeError(f"{engine.band}/{model}: only {len(draws)}/{n} successful bootstrap fits.")
    return np.asarray(draws)


def _loo(engine, frame, band, model, index, *, errors=True):
    train = frame.drop(index=index)
    row = frame.loc[index].to_dict()
    fit = engine.fit(train, model)
    p = float(engine.predict(fit, row["color"]))
    b = engine.derivative(fit, row["color"])
    mu = row["mbar0"] - p
    row.update(mu=mu, loo_predicted_M=p, loo_slope=b, model=model,
               loo_sigma_int=fit["sigma_int"], residual=mu-row["mu_trgb"])
    if not errors:
        return row
    f150 = band == "F150W"
    n = 300 if f150 else 350
    offset = sum(map(ord, row["galaxy"])) if f150 else index
    seed = SEED[band] + 1000 * MODELS[band].index(model) + offset
    draws = _bootstrap(engine, train, model, n, seed, row["color"])
    vcal = np.var(draws, ddof=1)
    vcolor = (b * row["color_phot_err"])**2
    vext = ((R150 if f150 else R090) - b*(R090-R150))**2 * row["ebv_err"]**2
    sint = fit["sigma_int"]
    vind = row["mbar_internal_err"]**2 + vcolor + vext + sint**2 + vcal
    verr = (row["mbar_internal_err"]**2 + vcolor + row["mu_trgb_nored_err"]**2 +
            ((int(f150)+b)*row["color_reddening_err"])**2 + sint**2 + vcal)
    D = 10**((mu-25)/5)
    mu_err = np.sqrt(vind+COMMON**2)
    row.update(var_color=vcolor, var_extinction_loo=vext, var_intrinsic=sint**2,
               var_calibration=vcal, var_common=COMMON**2, mu_err=mu_err,
               mu_ind_err=np.sqrt(vind), mu_validation_err=np.sqrt(verr),
               D=D, D_err=np.log(10)/5*D*mu_err,
               bootstrap_success=len(draws), bootstrap_attempts=n)
    return row


def _check_old(root, band, gal, fits):
    """Compare against frozen paper measurements BEFORE publishing paired files.

    For 300/350 resamples, optimizer/BLAS differences can change the set of
    converged draws. Central values have a tighter threshold than bootstrap
    errors; both thresholds and all measured deviations are exported.
    """
    f150 = band == "F150W"
    ref = _read(root, band, "go3055_master_measurements" if f150 else "go3055_f090w_master").set_index("galaxy")
    old = gal.loc[gal.branch.eq("old")].set_index("galaxy").reindex(ref.index)
    records = []
    def check(field, a, b, tol):
        delta = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        records.append(dict(field=field, maximum_absolute_difference=delta, tolerance=tol,
                            passed=np.isfinite(delta) and delta <= tol))
    for name, col in [("mbar0", "mbar_F150W" if f150 else "mbar_F090W_0"),
                      ("mbar_internal_err","sigma_mbar_internal"), ("color","color_F090W_F150W"),
                      ("Mbar_err", "sigma_Mbar_internal" if f150 else "sigma_Mbar_F090W")]:
        check(name, old[name], ref[col], 5e-6)
    distance = _read(root, band, "go3055_distance_predictions_full_errors" if f150 else "go3055_f090w_distances_all_models")
    distance = distance.loc[distance.model.eq(ADOPTED[band])].set_index("galaxy").reindex(ref.index)
    for name,col,tol in [("mu", "mu_sbf_loo" if f150 else "mu_sbf", .0001),
                         ("mu_err","sigma_mu_sbf_absolute" if f150 else "sigma_mu_total",.0005),
                         ("mu_validation_err","sigma_validation_residual_internal" if f150 else "sigma_delta_validation",.0005)]:
        check(name,old[name],distance[col],tol)
    compare = _read(root, band, "go3055_color_model_comparison" if f150 else "go3055_f090w_color_model_comparison")
    # Main models are well-conditioned. High-order polynomial parameters
    # are exploratory fits and are exported alongside their AICc and LOO RMS.
    checkfits = fits[(fits.branch=="old") & fits.model.isin(["constant","linear"])].set_index("model")
    compare = compare.set_index("model").reindex(checkfits.index)
    for name,col,tol in [("a","intercept" if f150 else "intercept_mag",.0001),
                         ("b","slope" if f150 else "slope_at_center",.002),
                         ("sigma_int","sigma_int" if f150 else "sigma_int_mag",.0001)]:
        check("fit."+name,checkfits[name],compare[col],tol)
    return pd.DataFrame(records)


def _coefficient_json(band, model, fit):
    """Encode the native F090W vector or the historical F150W named fields."""
    if band == "F090W":
        values = fit["coefficients"]
    elif band == "F150W":
        # Preserve the published table layout, including zero slope for a constant.
        values = [fit["intercept"], fit["slope"]]
        if model == "quadratic":
            values.append(fit["curvature"])
        elif model == "broken":
            values.append(fit["slope_change"])
    else:
        raise ValueError(f"Unknown calibration band: {band}")
    return json.dumps(np.asarray(values, dtype=float).tolist(), allow_nan=False)


def calibrate_rows(root, band, measurements, branches):
    """Apply identical published calibrations to each requested complete arm."""
    root = Path(root)
    if band not in MODELS:
        raise ValueError(band)
    if not branches or set(measurements.branch.unique()) != set(branches):
        raise ValueError("Unexpected calibration branches")
    galaxies, fits, loos = [], [], []
    for branch in branches:
        frame = _full_sample(root, band, measurements.loc[measurements.branch.eq(branch)])
        engine = _PublishedFit(root, band, frame)
        for i, model in enumerate(MODELS[band]):
            print(f"{band} {branch}: calibration/LOO {model}", flush=True)
            fit = engine.fit(frame, model)
            # F150W reports a full LOO error budget for every candidate;
            # F090W reports it for constant/linear and checks remaining models by RMS.
            loo = pd.DataFrame([_loo(engine,frame,band,model,idx,
                errors=band=="F150W" or model in ("constant","linear")) for idx in frame.index])
            loo["branch"] = branch
            loos.append(loo)
            if model == ADOPTED[band]:
                galaxies.append(loo)
            info = dict(branch=branch,band=band,model=model,adopted=model==ADOPTED[band],
                        a=fit["intercept"], b=fit.get("slope",fit.get("slope_at_center")),
                        pivot=engine.pivot,sigma_int=fit["sigma_int"],aicc=fit["aicc"],
                        coefficients=_coefficient_json(band,model,fit),
                        loo_rms=np.sqrt(np.mean(loo.residual**2)),loo_bias=loo.residual.mean())
            if band=="F090W" or model in ("constant","linear"):
                n = 2000 if band=="F150W" else 400
                offset = (60 if model=="constant" else 0) if band=="F150W" else 100+i
                draws = _bootstrap(engine, frame, model, n, SEED[band]+offset)
                for j,name in enumerate(("a","b","sigma_int")):
                    info[name+"_err"] = np.std(draws[:,j],ddof=1)
                    for q in (16,50,84):
                        info[f"{name}_p{q}"] = np.percentile(draws[:,j],q)
                info.update(bootstrap_success=len(draws),bootstrap_attempts=n)
            fits.append(info)
    return pd.concat(galaxies,ignore_index=True), pd.DataFrame(fits), pd.concat(loos,ignore_index=True)


def calibrate_band(root, band, out):
    """Run after BOTH 28-ring arms of one band exist. Outputs in out only."""
    root, out = Path(root), Path(out)
    measurements = pd.read_csv(out / "rings.csv")
    gal, fitted, loos = calibrate_rows(root, band, measurements, ("old","new"))
    qc = _check_old(root,band,gal,fitted)
    _write(qc,out/"calibration_closure.csv")
    if not qc.passed.all():
        raise RuntimeError(f"Original calibration closure failed: {qc.loc[~qc.passed].to_dict('records')}")
    _write(loos,out/"loo_models.csv")
    _write(fitted,out/"fits.csv")
    _write(gal,out/"galaxies.csv")
    return gal, fitted
