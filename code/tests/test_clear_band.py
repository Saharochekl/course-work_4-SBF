"""Small synthetic checks for unlimited Q, paired reference reuse and publication."""
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hardmask import clear_band as cb
from hardmask.measure import (ADOPTED, CLEAR_PRECISION_TOL_MAG, SpectralConfig,
                              _archival_unlimited, _fits, measure_band, radial_plan, window_and_field)
from scipy.ndimage import gaussian_filter


def fixture_table(name, branches):
    rings = ("inner", "outer")
    models = cb.MODELS["F150W"]
    values = {"galaxy": cb.GALAXIES, "ring": rings, "requested_kmin": (.01, .03, .04),
              "k": range(79), "psf_id": range(5), "model": models}
    keys = cb.TABLE_KEYS[name]
    rows = []
    for branch in branches:
        for item in product(*(values[k] for k in keys)):
            row = dict(zip(keys, item), branch=branch, band="F150W")
            if name == "rings":
                row.update(n_use=10 if branch=="new" else 12, source_key=row["galaxy"]+"id",
                           n_excluded_low=int(branch=="new"), n_excluded_high=int(branch=="new"),
                           Pr=.1, measurement_ok=True)
            if name == "galaxies":
                row["model"] = "constant"
            if name == "spectra":
                row.update(Pk_count=10, E=.3)
            rows.append(row)
    return pd.DataFrame(rows)


class ClearBandTest(unittest.TestCase):
    def test_bitwise_common_prethreshold_q32_and_independent_archive_q64(self):
        raw = np.array([-.7, 1.7, 9.0, np.nan, -20.0], dtype="f4")
        model = np.array([3., 3., 3., np.nan, 3.], dtype="f4")
        w = np.isfinite(raw)
        q, use, low, high = window_and_field(raw, model, w, -.75, .75, "clear")
        expected = np.zeros_like(raw)
        expected[w] = raw[w] / np.sqrt(model[w])
        self.assertEqual(q.dtype, np.float32)
        np.testing.assert_array_equal(use, w)
        self.assertEqual(q.tobytes(), expected.tobytes())
        old_open,_,_,_ = window_and_field(raw,model,w,-1000.,1000.,"old")
        new_raw,_,_,_ = window_and_field(raw,model,w,-.75,.75,"new")
        self.assertEqual(q.tobytes(), old_open.tobytes())
        self.assertEqual(q.tobytes(), new_raw.tobytes())
        self.assertEqual((low, high), (1, 2))
        archive = _archival_unlimited(raw,model,w)
        self.assertEqual(archive.dtype, np.float64)
        np.testing.assert_array_equal(archive[w],raw[w].astype(float)/np.sqrt(model[w].astype(float)))
        self.assertNotEqual(float(q[0]), archive[0])
        for lower, upper in ((-1000,1000),(-.01,.01)):
            q2,w2,_,_ = window_and_field(raw,model,w,lower,upper,"clear")
            np.testing.assert_array_equal(q, q2)
            np.testing.assert_array_equal(use, w2)

    def test_reference_lineage_and_duplicate_keys(self):
        paired = fixture_table("rings", ("old","new"))
        clear = fixture_table("rings", ("clear",))
        clear.loc[0,"source_key"] = "different"
        with self.assertRaisesRegex(ValueError, "source key"):
            cb._merge_table(paired,clear,"rings","F150W")
        clear = fixture_table("rings", ("clear",))
        clear.iloc[1] = clear.iloc[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cb._merge_table(paired,clear,"rings","F150W")

    def test_synthetic_archive_clear_fft_and_no_winsor_closure(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/"archive"
            source = archive/"F090W/final"
            batch = source/"batch"
            aggregate = batch/"aggregates"
            for path in (aggregate,source/"cache/inputs",source/"cache/expectation"):
                path.mkdir(parents=True)
            cfg = SpectralConfig()
            galaxy = "synthetic galaxy"
            limits = dict(lower=-.4,upper=.4,sigma=3.5)
            meta = dict(galaxy=galaxy,psf_ids=["test"],source_key="src",normalized_full=limits,
                        ab_zeropoint_per_pixel=27.,production_rows=[],rings={})
            run = dict(galaxy=galaxy,status="ok",source_key="src",candidate_branch=ADOPTED,
                       candidate_limits=limits,compact_cache="in.npz",expectation_cache="E.npz",
                       config={key:getattr(cfg,key) for key in ("k_bins","kmins","kmax","e_realizations",
                                                               "random_seed","min_modes_per_bin")})
            (batch/"synthetic_galaxy_result.json").write_text(json.dumps(run))
            ez = dict(metadata_json=json.dumps(dict(k_bins=cfg.k_bins,seed=cfg.random_seed,
                      realizations=cfg.e_realizations,min_count=cfg.min_modes_per_bin,
                      psf_ids=meta["psf_ids"],source_key="src")))
            inputs, clipping, fitted = {}, [], []
            rng = np.random.default_rng(42)
            for ring in ("inner","outer"):
                shape = (96,100)
                w = rng.random(shape) > .04
                model = rng.uniform(2,10,shape).astype("f4")
                raw = (gaussian_filter(rng.normal(size=shape),.9)*np.sqrt(model)).astype("f4")
                raw[~w] = np.nan
                for k,v in (("raw",raw),("model",model),("window",w)):
                    inputs[f"{ring}_{k}"] = v
                plan = radial_plan(shape,cfg.k_bins)
                profiles = np.exp(-(2*np.pi*.9*plan["k"])**2)[None,:]
                ez[f"{ring}_E"], ez[f"{ring}_k"] = profiles,plan["k"]
                prod = dict(region=f"circular_{ring}_lit",Pr=.001,Pr_gc=.0003,Pr_background=.0007)
                meta["production_rows"].append(prod)
                q = np.zeros(shape)
                q[w] = raw[w].astype(float)/np.sqrt(model[w].astype(float))
                mean,_,_,_,_,rows,_ = _fits(q,w,profiles,["test"],plan,prod["Pr"],meta,cfg)
                q32 = raw[w]/np.sqrt(model[w])
                for branch in ("no_winsor",ADOPTED):
                    clipping.append(dict(galaxy=galaxy,ring=ring,branch=branch,n_use=w.sum(),
                                         changed_pixels=0 if branch=="no_winsor" else np.count_nonzero(
                                             (q32<limits["lower"]) | (q32>limits["upper"])), subtracted_mean=mean))
                for r in rows:
                    fitted.append(dict(r,galaxy=galaxy,ring=ring,branch="no_winsor",
                                       sigma_measurement=r["sigma_weight_mag"]))
            inputs["metadata_json"] = json.dumps(meta)
            np.savez(source/"cache/inputs/in.npz",**inputs)
            np.savez(source/"cache/expectation/E.npz",**ez)
            for name,rows in (("clipping",clipping),("fit_summary",fitted)):
                pd.DataFrame(rows).to_csv(aggregate/f"all_galaxies_{name}.csv",index=False)
            tdir = root/"materials/baseline/F090W/analysis/tables"
            tdir.mkdir(parents=True)
            pd.DataFrame([dict(galaxy=galaxy,background_systematic_MJy_sr=.02)]).to_csv(
                tdir/"go3055_f090w_master.csv",index=False)
            out = root/"result"
            with patch("hardmask.measure._new_expectation",side_effect=AssertionError):
                result = measure_band(root,"F090W",out,archive,clear_only=True)
            self.assertEqual(list(result.branch), ["clear","clear"])
            np.testing.assert_array_equal(result.n_use,result.n_old)
            np.testing.assert_array_equal(result.Pr,np.full(2,.001))
            self.assertEqual(result.n_excluded_low.sum()+result.n_excluded_high.sum(),0)
            audit = pd.read_csv(out/"clear_archive_closure.csv")
            self.assertEqual(len(audit),6)
            self.assertTrue(audit.passed.all())
            self.assertLess(audit.delta_mbar.abs().max(),1e-12)
            self.assertTrue((audit.tolerance32_64_mbar == CLEAR_PRECISION_TOL_MAG).all())
            self.assertGreater(audit.delta32_64_mbar.abs().max(),0.)
            self.assertLess(audit.delta32_64_mbar.abs().max(),CLEAR_PRECISION_TOL_MAG)
            self.assertTrue(np.isfinite(audit[["delta32_64_mean","delta32_64_P0","delta32_64_sigma_weight",
                                               "delta32_64_inverse_variance_weight"]].to_numpy()).all())
            adopted_audit = audit[audit.requested_kmin.eq(.04)].set_index("ring")
            for ring,r in result.set_index("ring").iterrows():
                archived = next(v for v in fitted if v["ring"]==ring and v["requested_kmin"]==.04)
                self.assertAlmostEqual(r.mbar,archived["mbar"]+adopted_audit.loc[ring,"delta32_64_mbar"],places=12)
            self.assertFalse((out/"expectation").exists())
            def perturb_science(*args):
                q, w, low, high = window_and_field(*args)
                return 1.01*q, w, low, high
            with patch("hardmask.measure.window_and_field",side_effect=perturb_science), \
                    self.assertRaisesRegex(ValueError,"clear32/64 mbar"):
                measure_band(root,"F090W",root/"failed",archive,clear_only=True)
            self.assertFalse((root/"failed"/"rings.csv").exists())

    def test_stage_publish_and_reuse(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root/"runs"/"hard-mask"
            ref = reference/"F150W"
            ref.mkdir(parents=True)
            (ref/"measured.json").write_text(json.dumps(dict(band="F150W", targets=list(cb.GALAXIES),
                                                          id="ref1", mode="old+new")))
            (ref/"calibrated.json").write_text(json.dumps(dict(band="F150W", measurement_id="ref1",
                                                            calibrated_utc="date")))
            pd.DataFrame({"passed":[True]}).to_csv(ref/"calibration_closure.csv",index=False)
            for name in cb.TABLE_KEYS:
                fixture_table(name,cb.OLD_NEW).to_csv(ref/f"{name}.csv",index=False)
            def measure(root,band,stage,archive,workers,clear_only):
                self.assertTrue(clear_only)
                for name in cb.MEASURED:
                    fixture_table(name,("clear",)).to_csv(stage/f"{name}.csv",index=False)
                closure = fixture_table("frequency_windows",("clear",)).assign(passed=True)
                closure.to_csv(stage/"clear_archive_closure.csv",index=False)
                return fixture_table("rings",("clear",))
            def calibrate(root,band,frame,branches):
                self.assertEqual(branches, ("clear",))
                self.assertEqual(set(frame.branch), {"clear"})
                return tuple(fixture_table(name,branches) for name in cb.CALIBRATED)
            args = root, root/"archive", reference, root/"runs"/"comparison", "F150W"
            original = cb._reference_state(ref, "F150W")
            with patch.object(cb,"measure_band",side_effect=measure) as measure_call, \
                    patch.object(cb,"calibrate_rows",side_effect=calibrate) as cal_call:
                first = cb.run_band(*args)
                second = cb.run_band(*args)
                self.assertEqual(first,second)
                self.assertEqual(measure_call.call_count,1)
                self.assertEqual(cal_call.call_count,1)
                marks = [json.loads((first/(name+".json")).read_text()) for name in ("measured","calibrated")]
                self.assertEqual(marks[0]["id"],marks[1]["measurement_id"])
                self.assertEqual(len(pd.read_csv(first/"rings.csv")),84)
                self.assertEqual(original,cb._reference_state(ref,"F150W"))
                with (first/"rings.csv").open("a") as f:
                    f.write("\n")
                with self.assertRaisesRegex(ValueError,"checksum"):
                    cb.run_band(*args)
            broken = args[:3]+(root/"runs"/"broken", "F150W")
            with patch.object(cb,"measure_band",side_effect=ValueError("archive closure")):
                with self.assertRaisesRegex(ValueError, "archive closure"):
                    cb.run_band(*broken)
                self.assertFalse((broken[3]/"F150W").exists())


if __name__ == "__main__":
    unittest.main()
