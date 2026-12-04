"""Use artificial galaxies, catalogues and fits for the three-branch plot contract."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.text import Annotation

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from hardmask import clear_plots, plots


def fixture(base):
    root=base/"project"; results=base/"results"
    ids=[f"NGC {x}" for x in range(1001,1015)]
    x=np.arange(len(ids))
    for band,k in (("F150W",0),("F090W",1)):
        d=results/band
        d.mkdir(parents=True)
        frames=[]
        for j,b in enumerate(plots.THREE):
            perturb=.015*(j-1)*np.cos(.2+x)
            ref=31+.23*np.sin(x)+x/35
            absolute=-3.45+.13*np.cos(.85*x)+x/65 + perturb + k
            fr=pd.DataFrame(dict(galaxy=ids,branch=b,Mbar=absolute,Mbar_err=.04,
                mbar0=absolute+ref, mbar_internal_err=.02, color=.4+x*.009+perturb*.1,
                color_err=.006, mu=ref+.072*np.cos(.88*x)+perturb,mu_err=.1,
                mu_trgb=ref,mu_trgb_err=.025,mu_validation_err=.07,mu_ind_err=.06))
            for n,(_,col) in enumerate(plots.MEASUREMENT+plots.DISTANCE):
                fr[col]=((.007+n*.003)*(1+.2*j+.05*x))**2
            frames.append(fr)
        pd.concat(frames,ignore_index=True).to_csv(d/"galaxies.csv",index=False)
        pd.DataFrame([dict(branch=b,model=m,pivot=.42,a=-3.4+j*.02+k,b=0. if m=="constant" else 1+j*.1,
                            sigma_int=.06+j*.008) for j,b in enumerate(plots.THREE)
                       for m in ("constant","linear")]).to_csv(d/"fits.csv",index=False)
    bas=root/"materials/baseline/F150W/analysis/tables"; bas.mkdir(parents=True)
    lib=root/"code/legacy/reference"; lib.mkdir(parents=True)
    pd.DataFrame(dict(galaxy=ids[:8])).to_csv(bas/"go3055_color_pairs_vs_jensen.csv",index=False)
    pd.DataFrame(dict(galaxy=ids[:8],g_z_ps_0=1.1+x[:8]*.02,sigma_g_z_ps_0=.008,
                      m110_0=29+x[:8]*.07,sigma_m110_0=.016,mu_cluster=31.1+x[:8]*.01,
                      sigma_mu_cluster=.035)).to_csv(lib/"jensen2025_paper3_f110w_calibration.csv",index=False)
    q=x[:5]
    pd.DataFrame(dict(galaxy=ids[:5],m160_ab=28.1+.05*q,sigma_m160_ab=.02,g475_z850=1.16+.02*q,
                      sigma_g475_z850=.01,Mbar_F160W_individual=-3+.025*q,
                      sigma_Mbar_F160W_individual=.04,mu_F160W_jensen2015=30.9+.08*q,
                      sigma_mu_F160W_jensen2015=.10)).to_csv(
                          bas/"go3055_current_f150w_vs_jensen2015_f160w.csv",index=False)
    return root,results


class ClearPlotsTest(unittest.TestCase):
    def test_style_and_sample(self):
        x=np.arange(4,dtype=float)
        d=pd.concat([pd.DataFrame(dict(galaxy=list("dcab"),x=x,y=x+.1*np.sin(x+j)+.09*j,
                                        branch=b)) for j,b in enumerate(plots.THREE)],ignore_index=True)
        p,axs=plots.Plate.create((3,3)); ax=axs[0,0]
        plots._fit(p,ax,"test",d,"x","y",branches=plots.THREE)
        fits=ax.lines[::3]; edges=ax.lines[1::3]
        for b,line,edge,fill in zip(plots.THREE,fits,edges,ax.collections):
            expected=to_rgba(plots.DOT[b])[:3]
            self.assertEqual(to_rgba(line.get_color())[:3],expected)
            self.assertEqual(to_rgba(edge.get_color())[:3],expected)
            self.assertEqual(edge.get_linestyle(),"--")
            np.testing.assert_array_equal(fill.get_facecolor()[0,:3],expected)
        plots._xy(p,ax,"test",d,"x","y",branches=plots.THREE)
        self.assertFalse(any(isinstance(t,Annotation) and t.arrow_patch for t in ax.texts))
        markers=[line for line in ax.lines if line.get_marker()=="o"]
        self.assertEqual([line.get_color() for line in markers],["blue","red","black"])
        self.assertEqual({r["branch"] for r in p.records},set(plots.THREE))
        with self.assertRaisesRegex(ValueError,"identities"):
            plots._validate(d.iloc[:-1],plots.THREE)
        with self.assertRaises(ValueError):
            plots._validate(d[d.branch.ne("clear")],plots.THREE)
        # A three-way render leaves the legacy two-branch style untouched.
        pair,axes=plots.Plate.create((3,3))
        pair_input=d[d.branch.ne("clear")]
        plots._fit(pair,axes[0,0],"paired",pair_input,"x","y")
        self.assertEqual([line.get_color() for line in axes[0,0].lines[::3]],["black","green"])
        plots._xy(pair,axes[0,0],"paired",pair_input,"x","y")
        self.assertEqual(sum(isinstance(t,Annotation) and t.arrow_patch is not None
                             for t in axes[0,0].texts),4)

    def test_render_15_and_triple_budgets(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); root,res=fixture(p)
            files=clear_plots.render_plots(root,res,p/"figs")
            self.assertEqual({x.stem for x in files},
                             {f"Fig{i:02}" for i in (*range(2,9),*range(10,15))}
                             | {"FigB1","FigB2","FigB3"})
            for path in files:
                csv=pd.read_csv(path.with_suffix(".csv"))
                for _,panel in csv.groupby(["panel","kind"]):
                    self.assertEqual(set(panel.branch),set(plots.THREE),str(path))
            for i,n in ((7,5),(8,9),(13,5),(14,9)):
                csv=pd.read_csv(p/"figs"/f"Fig{i:02}.csv")
                self.assertEqual(len(csv),14*3*n)
                self.assertEqual(csv.branch.unique().tolist(),["clear","new","old"])
                self.assertEqual(csv.name_color.unique().tolist(),["black","red","blue"])
                for c,series in csv.groupby("component"):
                    self.assertEqual(set(series.component_color),{plots.BUDGET_COLOR[c]})
            data=pd.read_csv(res/"F150W/galaxies.csv")
            budget=plots._budget("F150W",data,True,plots.THREE)
            labels=budget.fig.axes[0].get_yticklabels()
            self.assertEqual(len(labels),42)
            for black,red,blue in zip(labels[::3],labels[1::3],labels[2::3]):
                self.assertEqual([black.get_color(),red.get_color(),blue.get_color()],
                                 ["black","red","blue"])
                self.assertEqual(black.get_text(),red.get_text())
                self.assertEqual(red.get_text(),blue.get_text())
            rms=plots._residuals("F150W",data,plots.THREE).fig.axes[0].get_title()
            self.assertTrue(all(b in rms for b in plots.THREE))


if __name__=="__main__":
    unittest.main()
