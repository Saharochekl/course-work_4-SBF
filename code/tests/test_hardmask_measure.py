"""Pixel semantics, PSF cache isolation and a real fit on a small injected field."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.fft import fft2
from scipy.ndimage import gaussian_filter

from hardmask.measure import ADOPTED, _fits, _new_expectation, measure_band, window_and_field
from sbf.spectra import SpectralConfig
from sbf.spectrum_math import radial_plan


class HardMaskTest(unittest.TestCase):
    def test_strict_limits_old_new_and_ties(self):
        # The last raw outlier belongs to a masked source. It cannot change N_use.
        original_q = np.array([[-3, -2, -1, 0, 1, 2, 3, 80]], dtype="f4")
        model = np.full(original_q.shape, 4.)
        valid = np.ones(original_q.shape, bool)
        valid[0,-1] = False
        raw = original_q * np.sqrt(model)
        old, w0, nlo, nhi = window_and_field(raw, model, valid, -2., 2., "old")
        new, w1, mlo, mhi = window_and_field(raw, model, valid, -2., 2., "new")
        self.assertEqual((nlo,nhi,mlo,mhi), (1,1,1,1))
        np.testing.assert_array_equal(w0, valid)
        np.testing.assert_array_equal(old[w0], [-2,-2,-1,0,1,2,2])
        np.testing.assert_array_equal(w1[0], [False,True,True,True,True,True,False,False])
        np.testing.assert_array_equal(new[w1], original_q[w1])

    def test_masked_forward_model_cache_identity_and_fit(self):
        rng = np.random.default_rng(42)
        size = 96
        delta = np.zeros((9,9))
        delta[4,4] = 1.
        psf = gaussian_filter(delta, .9)
        psf /= psf.sum()
        yy,xx=np.ogrid[:size,:size]
        window = (xx-48)**2+(yy-48)**2<43**2
        field = gaussian_filter(rng.normal(size=window.shape), .9, mode="wrap")
        field[50,51], field[55,52] = 9., -9.
        q, keep, lo, hi = window_and_field(field, np.ones_like(field), window, -2., 2., "new")
        self.assertEqual((lo,hi), (1,1))
        config = SpectralConfig(k_bins=50,e_realizations=3,min_fit_bins=5,min_field_waves=1)
        plan = radial_plan(q.shape, config.k_bins)
        with TemporaryDirectory() as d:
            path = Path(d)
            e_old = _new_expectation(window,[psf],plan,config,path,"source")
            e_new = _new_expectation(keep,[psf],plan,config,path,"source")
            self.assertEqual(len(list(path.glob("*.npz"))),2)
            self.assertFalse(np.array_equal(e_new,e_old))
            with patch("hardmask.measure.monte_carlo_expectation", side_effect=AssertionError):
                np.testing.assert_array_equal(_new_expectation(keep,[psf],plan,config,path,"source"),e_new)
            avg, pk, error, count, per_psf, windows, main = _fits(
                q, keep, e_new, ["p"], plan, 1e-5,
                {"ab_zeropoint_per_pixel":28.0,"galaxy":"fixture"},config)
            self.assertAlmostEqual(avg,float(np.mean(q[keep].astype(float))))
            self.assertEqual(len(windows),3)
            self.assertEqual(len(per_psf),3)
            self.assertGreater(main["P0"], 0)
            self.assertAlmostEqual(main["mbar"],28-2.5*np.log10(main["P0"]-1e-5))
            # Direct independent DFT of the chosen field and its first radial bin.
            image = np.zeros(keep.shape)
            image[keep] = q[keep].astype(float) - avg
            fft_power = abs(fft2(image))**2 / keep.sum()
            np.testing.assert_allclose(pk[4],fft_power.ravel()[plan["ids"]==4].mean())

    def test_complete_branch_writes_matching_window_and_rescaled_pr(self):
        # A compact artificial archive exercises the full I/O, closure gates,
        # common-input control and independent E(k) on the new window.
        with TemporaryDirectory() as d:
            root = Path(d)
            archive = root/"frozen"/"runs"
            stage = archive/"F150W"/"spectra"
            local = root/"runs"/"F150W"/"spectra"/"cache"
            for sub in ("inputs","expectation"):
                (local/sub).mkdir(parents=True)
            (stage/"batch/aggregates").mkdir(parents=True)
            tdir = root/"materials/baseline/F150W/analysis/tables"
            tdir.mkdir(parents=True)
            cfg = SpectralConfig(e_realizations=3)
            gal, key = "NGC 9900", "synthetic-control"
            settings = dict(kmins=cfg.kmins,kmax=cfg.kmax,k_bins=cfg.k_bins,e_realizations=3,
                            random_seed=cfg.random_seed,min_modes_per_bin=cfg.min_modes_per_bin)
            limits = dict(lower=-1., upper=1., sigma=3.5)
            meta = dict(galaxy=gal,source_key=key,psf_ids=["psf"],normalized_full=limits,
                        ab_zeropoint_per_pixel=27.,production_rows=[],rings={})
            run = dict(galaxy=gal,status="ok",source_key=key,compact_cache="in.npz",
                       expectation_cache="exp.npz",config=settings,candidate_limits=limits,
                       candidate_branch=ADOPTED)
            (stage/"batch/NGC_9900_result.json").write_text(json.dumps(run))
            e_meta = dict(k_bins=cfg.k_bins,realizations=3,seed=cfg.random_seed,
                          min_count=cfg.min_modes_per_bin,source_key=key,psf_ids=["psf"])
            ez = dict(metadata_json=json.dumps(e_meta))
            delta = np.zeros((9,9)); delta[4,4]=1
            psfs = np.asarray([gaussian_filter(delta,.9).astype("f4")])
            az = dict(psfs=psfs)
            ma = dict(galaxy=gal,background_systematic_MJy_sr=.005)
            refrows, cliprows = [], []
            rng = np.random.default_rng(42)
            for ring,scale in [("inner",2.),("outer",1.)]:
                shape = (100,103)
                xy = np.indices(shape)[1]
                model = (scale + xy/100).astype("f4")
                w = xy<100
                field = gaussian_filter(rng.normal(size=shape),.9)*.35
                field[2,2],field[3,3] = 50.,-50.
                raw = (field*np.sqrt(model)).astype("f4")
                for k,v in [("raw",raw),("model",model),("window",w.astype("u1"))]:
                    az[ring+"_"+k]=v
                prod=dict(region=f"circular_{ring}_lit",Pr=1e-4,Pr_gc=1e-5,Pr_background=9e-5)
                meta["production_rows"].append(prod)
                meta["rings"][ring]={"crop":[0,100,0,103]}
                plan=radial_plan(shape,cfg.k_bins)
                e=_new_expectation(w,psfs,plan,cfg,root/"reference_profiles",key)
                ez[ring+"_E"],ez[ring+"_k"]=e,plan["k"]
                q,_,lo,hi=window_and_field(raw,model,w,-1,1,"old")
                avg,_,_,_,_,rows,adopted=_fits(q,w,e,["psf"],plan,prod["Pr"],meta,cfg)
                for row in rows:
                    refrows.append(dict(row, galaxy=gal,ring=ring,branch=ADOPTED,
                                        sigma_measurement=row["sigma_weight_mag"]))
                cliprows.append(dict(galaxy=gal,ring=ring,branch=ADOPTED,n_use=w.sum(),
                                     changed_pixels=lo+hi,subtracted_mean=avg))
                ma["adopted_"+ring+"_mbar"]=adopted["mbar"]
            az["metadata_json"]=json.dumps(meta)
            np.savez_compressed(local/"inputs/in.npz",**az)
            np.savez_compressed(local/"expectation/exp.npz",**ez)
            for rows,name in [(refrows,"fit_summary"),(cliprows,"clipping")]:
                pd.DataFrame(rows).to_csv(stage/f"batch/aggregates/all_galaxies_{name}.csv",index=False)
            pd.DataFrame([ma]).to_csv(tdir/"go3055_master_measurements.csv",index=False)
            out=root/"comparison"
            frame=measure_band(root,"F150W",out,archive)
            self.assertEqual(len(frame),4)
            for ring in ("inner","outer"):
                a,b=(frame[(frame.ring==ring)&(frame.branch==branch)].iloc[0] for branch in ("old","new"))
                self.assertEqual(a.n_use-b.n_use,2)
                self.assertEqual(b.n_excluded_low,b.n_excluded_high)
                self.assertAlmostEqual(b.Pr,a.Pr*b.mean_inverse_model/a.mean_inverse_model)
                self.assertNotEqual(b.Pr,a.Pr)
                with np.load(out/f"windows/F150W_NGC_9900_{ring}.npz") as f:
                    self.assertEqual(f["window"].sum(),b.n_use)
            for name in ("spectra","psf_fits","frequency_windows","rings"):
                self.assertEqual(set(pd.read_csv(out/f"{name}.csv").branch),{"new","old"})


if __name__ == "__main__":
    unittest.main()
