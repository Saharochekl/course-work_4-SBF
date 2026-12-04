"""Fixture-level QA for independent original amplitudes and the three-treatment figures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pandas as pd

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from hardmask import clear_diagnostics as diag


class ClearDiagnosticTests(unittest.TestCase):
    def test_ring_display_uses_identical_float32_input_and_effective_support(self):
        raw=np.array([[.4,88,1.3,1e3],[-1e3,0.,.6,1.]],"float32")
        model=np.full_like(raw,1.7)
        mask=np.ones_like(raw,bool); mask[0,1]=False
        x,y,v,stats=diag._ring_views(raw,model,mask,dict(lower=-5.,upper=5.),(2,4,0,4),step=1)
        q=(raw[mask]/np.sqrt(model[mask])).astype(float)
        self.assertEqual((x,y),(0,2)); self.assertEqual(stats["clear"][1],7)
        self.assertEqual(stats["old"][1],7); self.assertEqual(stats["new"][1],5)
        np.testing.assert_array_equal(v["clear"][mask],q-q.mean())
        self.assertEqual(stats["clear"][0],q.mean())
        self.assertNotEqual(float(q[0]),raw[mask][0]/np.sqrt(float(model[mask][0])))
        self.assertTrue(np.isnan(v["old"][0,1]))
        self.assertTrue(np.isnan(v["new"][0,3]))
        self.assertNotEqual(v["clear"][0,3],v["old"][0,3])

    def test_vector_guides_accept_only_two_confirmed_35_pairs(self):
        groups=[]
        for y in [20,300]:
            for x,ds in [(100,1),(150,4),(160,1),(300,1),(320,4),(350,1)]:
                groups.append(f'<path d="M {x} {y} L {x} {y+120}" stroke-dasharray="{ds} 1" transform="matrix(1,0,0,-1,0,600)"/>')
        svg='<svg xmlns="http://www.w3.org/2000/svg">' + ''.join(groups) + '</svg>'
        pos = diag._guide_positions(svg)
        for b in diag.BANDS:
            np.testing.assert_array_equal(pos[b],[100,150,160,300,320,350])
        with self.assertRaises(ValueError):
            diag._guide_positions(svg.replace('stroke-dasharray="4 1"','stroke-dasharray="1 1"',1))

    def test_trial_reference_validates_the_unmodified_archived_control(self):
        trial=np.arange(32)
        p=.9+.01*np.sin(trial)
        base=pd.DataFrame(dict(trial=trial,P0_true=.9,P0_recovered=p,P1_recovered=.08,
                               mbar_error_mag=-2.5*np.log10(p/.9)))
        with tempfile.TemporaryDirectory() as work:
            root=Path(work); reference=root/"reference"; (reference/"figures").mkdir(parents=True)
            frozen=root/"materials/baseline/F150W/analysis/tables"; frozen.mkdir(parents=True)
            base.to_csv(frozen/"go3055_synthetic_fft_trials.csv",index=False)
            tbl=pd.concat([base.assign(branch=b,n_use=n) for b,n in [("paper_fft",100),("old",100),("new",99)]])
            csv=reference/"figures/FigA9.csv"; tbl.to_csv(csv,index=False)
            data=diag._trial_table(root,reference)
            self.assertEqual(len(data.query("branch == 'clear'")),32)
            tbl.loc[(tbl.branch=="paper_fft")&(tbl.trial==3),"P0_recovered"]+=.01
            tbl.to_csv(csv,index=False)
            with self.assertRaisesRegex(ValueError,"trial-level disagreement"):
                diag._trial_table(root,reference)

    def test_three_branch_coordinate_tables_and_figure_smoke(self):
        @contextmanager
        def compact(*a):
            raw=np.arange(64,dtype=np.float32).reshape(8,8)-30
            model=np.full_like(raw,2); w=np.ones(raw.shape,bool)
            w[-1,-1]=False
            lim=dict(lower=-18.,upper=18.); geo={r:dict(crop=[8*i,8*i+8,0,8]) for i,r in enumerate(diag.RINGS)}
            z=dict(metadata_json=np.array(json.dumps(dict(normalized_full=lim,rings=geo,source_key="toy"))),
                   psfs=np.full((5,5,5),.04))
            for r in diag.RINGS:
                for k,v in dict(raw=raw,model=model,window=w).items(): z[f"{r}_{k}"]=v
            yield z
        with tempfile.TemporaryDirectory() as tmp, patch.object(diag,"inputs",compact):
            tmp=Path(tmp); figures=tmp/"plots"; figures.mkdir(); gal="NGC 1380"
            for band in diag.BANDS:
                d=tmp/band; d.mkdir()
                rings=[]; spectra=[]; fits=[]
                for i,b in enumerate(diag.BRANCHES):
                    for j,r in enumerate(diag.RINGS):
                        with compact() as z:
                            q,w,lo,hi=diag.window_and_field(z[r+"_raw"],z[r+"_model"],z[r+"_window"],-18.,18.,b)
                            rings.append(dict(galaxy=gal,band=band,branch=b,ring=r,n_use=w.sum(),n_old=63,
                                subtracted_mean=q[w].mean(dtype=float),source_key="toy",mbar=29+i+j/8,
                                n_tail_low=lo,n_tail_high=hi,sigma_weight=.05))
                        for k in [.05,.1,.15,.2]:
                            spectra.append(dict(galaxy=gal,band=band,ring=r,branch=b,k=k,Pk=1.1-k+i/20,
                                                Pk_error=.01+i/100,model=1.05-k/2))
                        for t,psf in enumerate(["nominal","field0","field1","field2","field3"]):
                            fits.append(dict(galaxy=gal,band=band,branch=b,ring=r,psf_id=psf,mbar=29+i+j/8+t/40,requested_kmin=.04))
                for stem,frame in [("rings",rings),("psf_fits",fits),("spectra",spectra)]:
                    df=pd.DataFrame(frame)
                    if stem!="spectra":
                        # Exercise the entire 14-site montage and PSF completeness.
                        df=pd.concat([df.assign(galaxy=g) for g in diag.GALAXIES],ignore_index=True)
                    df.to_csv(d/(stem+".csv"),index=False)
                self.assertTrue(diag.spectrum(tmp,figures,band).is_file())
                self.assertTrue(diag.psf_check(CODE.parent,tmp,tmp,figures,band).is_file())
            for band in diag.BANDS:
                self.assertTrue(diag.montage(tmp,tmp,tmp,figures,band).is_file())
            self.assertTrue(diag.tail_shift(tmp,figures).is_file())
            data=pd.read_csv(figures/"FigA3.csv")
            self.assertTrue(data[data.branch=="clear"].delta.eq(0.).all())
            self.assertTrue(data.tail_pct.gt(0.).all())
            self.assertTrue(data.groupby(["band","galaxy","ring"]).tail_pct.nunique().eq(1).all())
            self.assertEqual(set(pd.read_csv(figures/"FigA7.csv").branch),set(diag.BRANCHES))
            edges=np.linspace(-6.,6.,151)
            c=np.rint(500*np.exp(-.5*((edges[1:]+edges[:-1])/2)**2))
            h=pd.concat([pd.DataFrame(dict(band=band,branch=b,lower=edges[:-1],upper=edges[1:],count=c,
                                     clip_lo=-3.5,clip_hi=3.5,guide_s3_lo=-3.,guide_s3_hi=3.,
                                     guide_s4_lo=-4.,guide_s4_hi=4.)) for band in diag.BANDS for b in diag.BRANCHES])
            with patch.object(diag,"_histogram_table",return_value=h):
                for n,g in diag.HISTOGRAMS.items():
                    self.assertTrue(diag.histogram(None,None,figures,n,g).is_file())
            p=.9+.01*np.sin(np.arange(32))
            trials=pd.concat([pd.DataFrame(dict(branch=b,P0_recovered=p+i/1000,mbar_error_mag=-2.5*np.log10((p+i/1000)/.9)))
                              for i,b in enumerate(diag.BRANCHES)])
            with patch.object(diag,"_trial_table",return_value=trials):
                self.assertTrue(diag.synthetic(None,None,figures).is_file())
            self.assertEqual(len(list(figures.glob("*.pdf"))),11)


if __name__=="__main__":
    unittest.main()
