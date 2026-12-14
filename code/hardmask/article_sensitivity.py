"""Reproduce the short paper's F150W source-correction, anchor and sample checks.

Run: astro_env/bin/python -B code/hardmask/article_sensitivity.py
Uses the frozen ring and galaxy tables; all fits and reports stay in memory.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate import _PublishedFit


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/clear-comparison/jobs/20261204T182519989878Z/F150W"
BASE = ROOT / "materials/baseline/F150W/analysis/tables"
R090, R150 = 1.4156, 0.6021


def source_shifts(galaxies, rings, width_ratios):
    """Keep annular weights fixed; apply the archive's LF-integral ratios to GC variance."""
    data = rings.join(width_ratios, validate="one_to_one")
    if data.gclf_1p35_to_1p20_ratio.isna().any():
        raise ValueError("Missing GCLF ratio for an annulus")
    ix = data.index.get_level_values("galaxy")
    ring = data.index.get_level_values("ring")
    weights = np.where(ring == "inner", galaxies.weight_inner.loc[ix], galaxies.weight_outer.loc[ix])
    special = data.Pr_background + data.Pr_gc * data.gclf_1p35_to_1p20_ratio
    for label, correction in [("P_r=0", 0), ("2 P_r", 2 * data.Pr), ("GCLF widths 1.35", special)]:
        ratio = (data.P0 - correction) / (data.P0 - data.Pr)
        if not (ratio > 0).all():
            raise ValueError(f"{label}: positive fluctuation powers required")
        shift = (-2.5 * np.log10(ratio) * weights).groupby("galaxy").sum()
        g = shift.abs().idxmax()
        print(f"{label}: largest absolute change {abs(shift[g]):.8f} mag ({g})")


def scores(engine, frame, model):
    fit = engine.fit(frame, model)
    residuals = []
    for g, row in frame.iterrows():
        loo = engine.fit(frame.drop(index=g), model)
        residuals.append(row.Mbar_F150W - engine.predict(loo, row.color))
    return fit["aicc"], np.sqrt(np.mean(np.square(residuals)))


def compare(engine, frame, label):
    for model in ("constant", "linear"):
        aicc, rms = scores(engine, frame, model)
        print(f"{label}; {model}; n={len(frame)}, AICc={aicc:.5f}, LOO RMS={rms:.7f} mag")


def main():
    def selected(name):
        table = pd.read_csv(RUN / (name + ".csv"))
        return table.loc[table.branch.eq("new")]

    galaxies = selected("galaxies").set_index("galaxy", verify_integrity=True)
    rings = selected("rings").set_index(["galaxy", "ring"], verify_integrity=True)
    ratios = pd.read_csv(BASE / "go3055_Pr_annulus_inputs.csv").set_index(
        ["galaxy", "ring"], verify_integrity=True)["gclf_1p35_to_1p20_ratio"]
    source_shifts(galaxies, rings, ratios)

    engine = _PublishedFit(ROOT, "F150W", galaxies)
    anchors = pd.read_csv(BASE / "go3055_distance_anchor_components.csv", keep_default_na=False)
    for label, scenario in anchors.groupby("anchor_scenario", sort=False):
        frame = galaxies.join(scenario.set_index("galaxy"), validate="one_to_one")
        if frame.mu_anchor.isna().any():
            raise ValueError(f"{label}: missing distance anchor")
        individual = frame.anchor_covariance_group.eq("")
        frame["Mbar_F150W"] = frame.mbar0 - frame.mu_anchor
        # Individual TRGB anchors share A090 with the SBF colour.
        # Cluster anchors carry a shared mean-distance covariance in the native fitter.
        v_anchor = frame.sigma_mu_anchor**2 - np.where(individual, (R090 * frame.ebv_err)**2, 0)
        v_ext = np.where(individual, frame.color_reddening_err**2, frame.var_extinction)
        frame["sigma_Mbar_internal"] = np.sqrt(frame.mbar_internal_err**2 + v_anchor + v_ext)
        frame["cov_color_Mbar_extinction"] = np.where(individual, -frame.color_reddening_err**2,
                                                     R150 * frame.ebv_err * frame.color_reddening_err)
        compare(engine, frame, label)

    flags = pd.read_csv(BASE / "go3055_sample_flags.csv").set_index("galaxy").loc[galaxies.index]
    for mask in ("include_visual_clean", "include_residual_clean", "include_paper_iv_high_quality"):
        compare(engine, galaxies.loc[flags[mask]], mask)


if __name__ == "__main__":
    main()
