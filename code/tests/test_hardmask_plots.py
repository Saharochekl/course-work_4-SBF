"""Numerical and rendering smoke tests using disposable paired fixtures."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from hardmask import plots


def fixture(root, dest):
    """Public galaxy IDs with deliberately artificial measurements, solely for plot QA."""
    data = root / "materials/baseline/F150W/analysis/tables"
    ids = pd.read_csv(data / "go3055_master_measurements.csv").galaxy
    for ib, band in enumerate(("F150W", "F090W")):
        rows = []
        for i, g in enumerate(ids):
            for j, branch in enumerate(("old", "new")):
                # Avoid degenerate x ranges in the five- and eight-object overlaps.
                mu = 30.65 + .06*i + .2*np.sin(i)
                M = -3.4+.8*ib+.009*i+.01*np.sin(i+j)
                row = dict(galaxy=g, branch=branch, color=.49+.003*i+.001*j,
                           color_err=.003, Mbar=M, Mbar_err=.04,
                           mbar0=M+mu, mbar_err=.025, mbar_internal_err=.021,
                           mu=mu+.05*np.cos(i+.3*j),
                           mu_trgb=mu, mu_trgb_err=.025, mu_err=.08, mu_ind_err=.05,
                           mu_validation_err=.07)
                for k, (_, c) in enumerate(plots.MEASUREMENT+plots.DISTANCE):
                    row[c] = (.007 + .0002*i+.001*j+.00015*k)**2
                rows.append(row)
        path=dest/band
        path.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(path/"galaxies.csv",index=False)
        pd.DataFrame([
            dict(model=m,branch=b,a=-3.3+.8*ib+.03*j,b=j+.5 if m=="linear" else 0,
                 pivot=.52,sigma_int=.04+.01*j)
            for m in ("constant","linear") for j,b in enumerate(plots.BRANCHES)
        ]).to_csv(path/"fits.csv",index=False)


class HardmaskComparisonTest(unittest.TestCase):
    def test_published_panels_on_frozen_coordinates(self):
        # A second set of old points checks the data transform, independent of
        # the mock red displacements used for the PDF smoke test.
        root=CODE.parent
        frames=[]
        for band in ("F150W","F090W"):
            p=root/f"materials/baseline/{band}/analysis/tables"
            is150=band=="F150W"
            d=pd.read_csv(p/("go3055_master_measurements.csv" if is150 else "go3055_f090w_master.csv"))
            l=pd.read_csv(p/("go3055_distance_predictions_full_errors.csv" if is150 else
                             "go3055_f090w_distances_all_models.csv"))
            l=l[l.model.eq("constant" if is150 else "linear")].set_index("galaxy").loc[d.galaxy]
            d=d.assign(Mbar=d["Mbar_"+band],Mbar_err=d["sigma_Mbar_internal" if is150 else "sigma_Mbar_F090W"],
                       color=d.color_F090W_F150W, color_err=d["sigma_color_total" if is150 else "sigma_color_adopted_mag"],
                       mbar0=d["mbar_F150W" if is150 else "mbar_F090W_0"],
                       mbar_internal_err=d.sigma_mbar_internal,
                       mu=l["mu_sbf_loo" if is150 else "mu_sbf"].values,
                       mu_err=l["sigma_mu_sbf_absolute" if is150 else "sigma_mu_total"].values)
            frames.append(pd.concat([d.assign(branch=b) for b in plots.BRANCHES]))
        ref8 = pd.DataFrame(plots._same8(root,*frames).records)
        dispersions = ref8[(ref8.kind=="fit") & (ref8.branch=="old")].sigma
        # Values printed on all six original same8_colour_j25.pdf panels.
        np.testing.assert_array_equal(np.round(dispersions,3),[.070,.025,.099,.100,.064,.043])
        overlaps=pd.read_csv(root/"materials/baseline/F150W/analysis/tables/go3055_current_f150w_vs_jensen2015_f160w.csv").set_index("galaxy")
        for band,frame in zip(("F150W","F090W"),frames):
            records=pd.DataFrame(plots._f160(root,band,frame).records)
            rows=records[(records.kind=="point") & (records.branch=="old")]
            self.assertEqual(len(rows),15)
            v=rows.loc[rows.panel=="Fluctuation colour"].set_index("galaxy").sort_index()
            np.testing.assert_allclose(v.x,overlaps.loc[v.index].g475_z850)
            if band=="F150W":
                r=overlaps.loc[v.index]
                np.testing.assert_allclose(v.y,r.m150_minus_m160)
                np.testing.assert_allclose(v.sy,r.sigma_m150_minus_m160)
                a=rows.loc[rows.panel=="LOO distance comparison"].set_index("galaxy").loc[v.index]
                np.testing.assert_allclose(a.sy,r.sigma_mu_sbf_absolute)
        cross=pd.DataFrame(plots._cross(*frames).records)
        rows=cross[(cross.kind=="point") & (cross.branch=="old") & (cross.panel=="Fluctuation colour")]
        self.assertEqual(len(rows),14)
        a,b=[f.loc[f.branch.eq("old")].set_index("galaxy").loc[rows.galaxy] for f in frames]
        np.testing.assert_allclose(rows.y,b.mbar0-a.mbar0)
        np.testing.assert_allclose(rows.sy,np.hypot(a.mbar_internal_err,b.mbar_internal_err))

    def test_scatter_and_ols(self):
        x=np.array([0,1,2,3],float)
        d0=pd.DataFrame(dict(galaxy=list("dcab"),x=x,y=x+[1,1,-1,1],branch="old"))
        d=pd.concat([d0.assign(branch="new",y=d0.y+.5).iloc[::-1],d0],ignore_index=True)
        plate,axes=plots.Plate.create((3,3))
        plots._fit(plate,axes[0,0],"fit",d,"x","y")
        plots._xy(plate,axes[0,0],"fit",d,"x","y")
        fits=pd.DataFrame([r for r in plate.records if r['kind']=='fit']).set_index("branch")
        self.assertAlmostEqual(fits.loc['new','a']-fits.loc['old','a'], .5)
        self.assertAlmostEqual(fits.loc['old','sigma'], np.sqrt(2.8/2))
        arrows=[t for t in axes[0,0].texts if getattr(t,"arrow_patch",None) is not None]
        self.assertEqual(len(arrows),4)
        for arrow in arrows:
            self.assertAlmostEqual(arrow.xy[1]-arrow.xyann[1],.5)

    def test_paired_taxonomy_and_render(self):
        root=CODE.parent
        with tempfile.TemporaryDirectory() as temp:
            results=Path(temp)/"data"; out=Path(temp)/"figures"
            fixture(root,results)
            files=plots.render_plots(root,results,out)
            names={f.stem for f in files}
            self.assertEqual(names,{"Fig02","Fig03","Fig04","Fig05","Fig06","Fig07","Fig08",
                                    "Fig10","Fig11","Fig12","Fig13","Fig14","FigB1","FigB2","FigB3"})
            self.assertTrue(all(f.stat().st_size>1000 for f in files))
            variance=pd.read_csv(out/"Fig13.csv")
            self.assertEqual(len(variance), 2*14*5)
            self.assertEqual(variance.iloc[0].branch,"new")
            self.assertEqual(variance.component_color.unique().tolist(),
                             ["#4c92c3","#9e9e9e","#ff963f","#55ad55","#9a73c1"])
            plate=plots._budget("F090W",pd.read_csv(results/"F090W/galaxies.csv"),True)
            names=plate.fig.axes[0].get_yticklabels()
            self.assertEqual(len(names),28)
            for new,old in zip(names[::2],names[1::2]):
                self.assertEqual(new.get_text(),old.get_text())
                self.assertEqual((new.get_color(),old.get_color()),("red","blue"))
            same8=pd.read_csv(out/"Fig04.csv")
            self.assertEqual((same8.kind=='point').sum(), 6*8*2)
            validation=pd.read_csv(out/"Fig05.csv")
            self.assertEqual(validation.panel.nunique(),4)
            unchanged=same8[(same8.panel=='F110W vs g_z_ps_0') & (same8.kind=='point')]
            a,b=[unchanged.loc[unchanged.branch==k].set_index("galaxy") for k in plots.BRANCHES]
            np.testing.assert_array_equal(a[["x","y"]],b[["x","y"]])

    def test_mismatched_names_fail(self):
        with self.assertRaisesRegex(ValueError,"identities"):
            plots._validate(pd.DataFrame({"galaxy":["A","B"],"branch":["old","new"]}))


if __name__ == "__main__":
    unittest.main()
