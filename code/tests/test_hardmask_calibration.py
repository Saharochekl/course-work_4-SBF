"""Reproduce the published calibration from independent frozen per-ring tables."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from hardmask.calibrate import ADOPTED, MODELS, _PublishedFit, _coefficient_json, _full_sample, _loo, _read


def original_rings(band):
    f150 = band == "F150W"
    master = _read(ROOT,band,"go3055_master_measurements" if f150 else "go3055_f090w_master")
    pieces=[]
    for r in ("inner","outer"):
        part = pd.DataFrame(dict(galaxy=master.galaxy,ring=r))
        fields = {"mbar":f"{r}_mbar" if f150 else f"mbar_{r}_observed",
                  "sigma_weight":f"{r}_mbar_sigma" if f150 else f"sigma_{r}_runner",
                  "sigma_spectrum_mag":f"{r}_sigma_measurement_no_psf" if f150 else f"{r}_sigma_spectrum_no_psf_mag",
                  "sigma_psf_mag":f"{r}_psf_scatter_mag" if f150 else f"{r}_sigma_psf_mag",
                  "sigma_Pr_mag":f"{r}_sigma_Pr_mag", "sigma_sky_mag":f"{r}_sigma_sky_mag"}
        for name,source in fields.items():
            part[name] = master[source]
        pieces.append(part)
    return pd.concat(pieces,ignore_index=True)


class HardmaskCalibrationTest(unittest.TestCase):
    def test_coefficient_export_uses_each_filters_fit_schema(self):
        sizes = {"constant": 1, "linear": 2, "quadratic": 3, "cubic": 4,
                 "logarithmic": 2, "log_quadratic": 3, "exponential": 3}
        for model in MODELS["F090W"]:
            with self.subTest(band="F090W", model=model):
                coefficients = np.arange(sizes[model], dtype=float) + .25
                # F090W returns the vector; it has no separate curvature field.
                fit = {"coefficients": coefficients, "intercept": coefficients[0],
                       "slope_at_center": 0.}
                self.assertEqual(json.loads(_coefficient_json("F090W", model, fit)),
                                 coefficients.tolist())
        for model in MODELS["F150W"]:
            with self.subTest(band="F150W", model=model):
                slope = 0. if model == "constant" else 2.
                fit = {"intercept": -3., "slope": slope}
                expected = [-3., slope]
                if model in ("quadratic", "broken"):
                    fit["curvature" if model == "quadratic" else "slope_change"] = .7
                    expected.append(.7)
                self.assertEqual(json.loads(_coefficient_json("F150W", model, fit)), expected)

    def test_published_sample_fit_and_all_held_out_predictions(self):
        for band,model in ADOPTED.items():
            with self.subTest(band=band):
                sample = _full_sample(ROOT,band,original_rings(band))
                engine = _PublishedFit(ROOT,band,sample)
                expected = _read(ROOT,band,"go3055_color_model_comparison" if band=="F150W"
                                 else "go3055_f090w_color_model_comparison").set_index("model").loc[model]
                result = engine.fit(sample,model)
                self.assertAlmostEqual(result["intercept"], expected["intercept" if band=="F150W" else "intercept_mag"],places=5)
                self.assertAlmostEqual(result["sigma_int"], expected["sigma_int" if band=="F150W" else "sigma_int_mag"],places=5)
                distances = _read(ROOT,band,"go3055_distance_predictions_full_errors" if band=="F150W"
                                  else "go3055_f090w_distances_all_models")
                distances = distances.loc[distances.model.eq(model)].set_index("galaxy")
                for idx,g in enumerate(sample.galaxy):
                    pred = _loo(engine,sample,band,model,idx,errors=False)
                    self.assertAlmostEqual(pred["mu"],distances.loc[g,"mu_sbf_loo" if band=="F150W" else "mu_sbf"],places=5)
                # The full number of draws, including the original galaxy seed.
                r = _loo(engine,sample,band,model,0)
                expected_err = distances.loc[r["galaxy"],"sigma_mu_sbf_absolute" if band=="F150W" else "sigma_mu_total"]
                self.assertAlmostEqual(r["mu_err"], expected_err,delta=.0005)
                terms = ["spectrum","psf","Pr","sky","extinction_loo","color","intrinsic","calibration","common"]
                self.assertAlmostEqual(r["mu_err"]**2,sum(r["var_"+name] for name in terms),places=14)

    def test_weights_change_color_and_error(self):
        rings=original_rings("F150W")
        base=_full_sample(ROOT,"F150W",rings)
        rings.loc[rings.ring.eq("outer"),"sigma_weight"] *= 2
        other=_full_sample(ROOT,"F150W",rings)
        self.assertTrue((other.weight_inner > base.weight_inner).all())
        self.assertGreater(np.max(np.abs(other.color-base.color)), .001)
        with self.assertRaises(ValueError):
            _full_sample(ROOT,"F150W",rings.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
