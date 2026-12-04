"""GO-3055 article figures from calibrated galaxy and literature tables.

The old/new join key is the galaxy name. Every PDF has a CSV with the exact
plotted coordinates/errors (or variance components) and fitted-line parameters.
Fig04 uses the F150W-weighted JWST colour for all three rows, as in the draft.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_agg import FigureCanvasAgg


DOT = {"old": "blue", "new": "red", "clear": "black"}
LINE = {"old": "black", "new": "green"}
FILL = {"old": "grey", "new": "lightgreen"}
BRANCHES = ("old", "new")
THREE = (*BRANCHES, "clear")
NAMES = {"old": "Old: winsorised", "new": "New: hard mask", "clear": "Clear: original amplitudes"}
MEASUREMENT = [
    ("Power spectrum", "var_spectrum"), ("Background", "var_sky"), ("PSF", "var_psf"),
    (r"Unresolved sources $P_r$", "var_Pr"), ("Foreground extinction", "var_extinction"),
]
DISTANCE = MEASUREMENT[:-1] + [
    ("Foreground extinction", "var_extinction_loo"), ("Color", "var_color"),
    ("Intrinsic scatter", "var_intrinsic"), ("Finite calibration", "var_calibration"),
    ("Shared TRGB scale", "var_common"),
]
# Identical solid RGB fills to build_go3055_article_figures.COMPONENT_COLORS
# and to the extended draft's four PDFs. Processing is encoded by label colour.
BUDGET_COLOR = dict(var_spectrum="#4c92c3", var_sky="#9e9e9e", var_psf="#ff963f",
                    var_Pr="#55ad55", var_extinction="#9a73c1",
                    var_extinction_loo="#9a73c1", var_color="#e377c2",
                    var_intrinsic="#f2c14e", var_calibration="#17a589", var_common="#8c564b")


@dataclass
class Plate:
    fig: Figure
    records: list = field(default_factory=list)
    labels: list = field(default_factory=list)

    @classmethod
    def create(cls, size, rows=1, cols=1, **kw):
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
        grid = fig.subplots(rows, cols, squeeze=False, **kw)
        return cls(fig), grid

    def save(self, directory, stem):
        # Re-evaluate the positions after layout. Greedy label placement keeps
        # co-located points legible without shifting a measured coordinate.
        self.fig.canvas.draw()
        for ax, labels in self.labels:
            pts = ax.transData.transform(np.array([(x, y) for _, x, y in labels]))
            boxes = []
            px = self.fig.dpi / 72
            for idx, (name, x, y) in enumerate(labels):
                tag = str(name).replace("NGC ", "")
                w, h = len(tag) * 4.5 * px, 9.5 * px
                offsets = [(7, 5), (7, -11), (-w/px-6, 5), (-w/px-6, -11),
                           (2, 15), (3, -19), (12, 1), (-w/px-11, 0)]
                best = None
                for j, (dx, dy) in enumerate(offsets):
                    left, bottom = pts[idx] + [dx*px, dy*px]
                    box = (left, bottom, left+w, bottom+h)
                    overlaps = sum(min(box[2], b[2]) > max(box[0], b[0])
                                   and min(box[3], b[3]) > max(box[1], b[1]) for b in boxes)
                    hits = np.sum((pts[:,0] > left-2) & (pts[:,0] < left+w+2)
                                  & (pts[:,1] > bottom-2) & (pts[:,1] < bottom+h+2))
                    inside = ax.bbox.contains(left, bottom) and ax.bbox.contains(left+w, bottom+h)
                    score = 20*overlaps + 6*hits + 50*(not inside) + 0.07*j
                    if best is None or score < best[0]:
                        best = (score, dx, dy, box)
                boxes.append(best[3])
                ax.annotate(tag, (x, y), xytext=(best[1], best[2]), textcoords="offset points",
                            fontsize=7.1, color="0.22", clip_on=True, annotation_clip=True,
                            zorder=8, in_layout=False)
        dest = directory / (stem + ".pdf")
        self.fig.savefig(dest)
        pd.DataFrame.from_records(self.records).to_csv(dest.with_suffix(".csv"), index=False)
        self.fig.clear()
        return dest


def _validate(frame, branches=BRANCHES):
    if set(frame["branch"]) != set(branches) or frame.duplicated(["branch", "galaxy"]).any():
        raise ValueError(f"Expected one row per galaxy for each of {', '.join(branches)}")
    names = [set(frame.loc[frame.branch.eq(b), "galaxy"]) for b in branches]
    if any(n != names[0] for n in names[1:]):
        raise ValueError("Galaxy identities differ between branches")


def _legend(ax, fits=False, equality=False, intrinsic=False, branches=BRANCHES):
    triple = "clear" in branches
    handles = [Line2D([], [], marker="o", mec=DOT[b], mfc=("none" if triple else "white") if b=="old" else DOT[b],
                      ls="", label=NAMES[b]) for b in branches]
    if fits:
        spread = r"$\sigma_{\rm int}$" if intrinsic else r"$s_{\rm res}$"
        if triple:
            # One fit key; its colour is already specified by the series key.
            handles.append(Line2D([], [], color=".4", lw=1.6, label=f"Fit ± {spread}"))
        else:
            handles += [Line2D([], [], color=LINE[b], lw=1.6,
                               label=f"{b.title()} fit ± {spread}") for b in branches]
    if equality:
        handles.append(Line2D([], [], color="0.4", ls="-.", lw=1, label="Equality"))
    ax.legend(handles=handles, loc="best", fontsize=8, ncol=2, framealpha=.92)


def _xy(plate, ax, panel, data, x, y, sx=None, sy=None, labels=True, branches=BRANCHES):
    _validate(data, branches)
    triple = "clear" in branches
    curves = {}
    for level, b in enumerate(branches):
        d = data.loc[data.branch.eq(b)].set_index("galaxy").sort_index()
        cols = [c for c in (x, y, sx, sy) if c]
        if not np.isfinite(d[cols].to_numpy(float)).all():
            raise ValueError(f"{panel}/{b}: non-finite plot inputs")
        ax.errorbar(d[x], d[y], xerr=d[sx] if sx else None, yerr=d[sy] if sy else None,
                    color=DOT[b], ecolor=DOT[b], fmt="o",
                    ms=(7.4,5.1,2.7)[level] if triple else (5.8,3.8)[level],
                    mfc=("none" if triple else "white") if b=="old" else DOT[b],
                    elinewidth=.7, capsize=1.5, alpha=.87, zorder=4+level)
        for g, rr in d.iterrows():
            plate.records.append(dict(panel=panel, kind="point", branch=b, galaxy=g,
                                      x=rr[x], y=rr[y], sx=rr[sx] if sx else None,
                                      sy=rr[sy] if sy else None))
        curves[b] = d
    if not triple:
        for g in curves["new"].index:
            prev, cur = [curves[b].loc[g, [x, y]].to_numpy(float) for b in branches]
            if np.array_equal(prev, cur):
                continue
            ax.annotate("", xy=cur, xytext=prev,
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=.65,
                                        mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)
    if labels:
        plate.labels.append((ax, [(g, r[x], r[y]) for g, r in curves["new"].iterrows()]))
    ax.minorticks_on()
    ax.margins(x=.12, y=.15)


def _fit(plate, ax, panel, data, x, y, rows=None, branches=BRANCHES):
    """Original calibrated fit (sigma_int) or descriptive OLS (s_res with n-2)."""
    lo, hi = data[x].min(), data[x].max()
    grid = np.linspace(lo-.04*(hi-lo), hi+.04*(hi-lo), 180)
    triple = "clear" in branches
    for level, b in enumerate(branches):
        d = data[data.branch.eq(b)]
        if rows is not None:
            row = rows[rows.branch.eq(b)]
            if len(row) != 1:
                raise ValueError(f"{panel}: expected one {b} fit")
            a, slope, pivot, s = row.iloc[0][["a","b","pivot","sigma_int"]].to_numpy(float)
            what = "intrinsic"
        else:
            xs, ys = d[x].to_numpy(float), d[y].to_numpy(float)
            pivot = np.median(xs)
            X = np.column_stack([np.ones(len(xs)), xs-pivot])
            if len(d) <= 2 or np.linalg.matrix_rank(X) < 2:
                raise ValueError(f"{panel}: need three or more points spanning x for OLS")
            (a,slope), *_ = np.linalg.lstsq(X,ys,rcond=None)
            s = np.sqrt(np.sum((ys-(a+slope*(xs-pivot)))**2)/(len(d)-2))
            what = "OLS residual"
        if not np.isfinite([a,slope,pivot,s]).all() or s < 0:
            raise ValueError(f"{panel}: invalid {b} fit")
        line = a + slope*(grid-pivot)
        plate.records.append(dict(panel=panel, kind="fit", branch=b, a=a, b=slope,
                                  pivot=pivot, sigma=s, sigma_kind=what, n=len(d)))
        fill_color = DOT[b] if triple else FILL[b]
        line_color = DOT[b] if triple else LINE[b]
        ax.fill_between(grid, line-s, line+s, color=fill_color,
                        alpha=.095 if triple else .24, lw=0, zorder=0)
        # Width difference also identifies coincident literature-only fits.
        fit_lw = (2.9,1.9,.95)[level] if triple else (2,1.15)[level]
        ax.plot(grid,line,color=line_color,lw=fit_lw,zorder=2)
        for sign in (-1,1):
            ax.plot(grid,line+sign*s,color=line_color,lw=.78,ls="--",zorder=1)


def _calibration(band, d, fits, model, branches=BRANCHES):
    plate, axes = Plate.create((8.5, 6.7)); ax=axes[0,0]
    _fit(plate, ax, "calibration", d, "color", "Mbar", fits[fits.model.eq(model)],branches)
    _xy(plate, ax, "calibration", d, "color", "Mbar", "color_err", "Mbar_err",branches=branches)
    ax.set(title=f"{band}: {model} calibration", xlabel=r"$(F090W-F150W)_0$ [mag]",
           ylabel=rf"$\overline{{M}}_{{{band[1:4]},0}}$ [mag]")
    ax.invert_yaxis(); _legend(ax, fits=True, intrinsic=True,branches=branches)
    return plate


def _equality(ax, d, x, y, sx, sy):
    low = min((d[x]-d[sx]).min(), (d[y]-d[sy]).min())
    high = max((d[x]+d[sx]).max(), (d[y]+d[sy]).max())
    pad = max(.035*(high-low), .02); low-=pad; high+=pad
    ax.plot([low,high],[low,high], ls="-.", color=".35", lw=1.0, zorder=1)
    ax.set(xlim=(low,high),ylim=(low,high))


def _recovery(tables, compact=False, branches=BRANCHES):
    """Fig05: two columns and validation residual panels. Fig11: F090W identity panel."""
    bands = list(tables)
    if compact:
        plate,axes=Plate.create((7.3,6.6))
    else:
        plate,axes=Plate.create((13.2,8.5), 2, 2, sharex="col", sharey="row",
                                gridspec_kw={"height_ratios":[2.1,1]})
        combined = pd.concat(tables.values(), ignore_index=True)
        lower = min((combined.mu_trgb-combined.mu_trgb_err).min(),
                    (combined.mu-combined.mu_ind_err).min())-.12
        upper = max((combined.mu_trgb+combined.mu_trgb_err).max(),
                    (combined.mu+combined.mu_ind_err).max())+.12
        r_limit = (abs(combined.mu-combined.mu_trgb)+combined.mu_validation_err).max()+.06
    for j,band in enumerate(bands):
        ax=axes[0,j]; d=tables[band].assign(delta=lambda d:d.mu-d.mu_trgb)
        tag=band+" validation"
        _xy(plate,ax,tag,d,"mu_trgb","mu","mu_trgb_err","mu_ind_err",branches=branches)
        # An identity test; both fitted descriptive relations are separate from equality.
        _fit(plate,ax,tag,d,"mu_trgb","mu",branches=branches)
        _equality(ax,d,"mu_trgb","mu","mu_trgb_err","mu_ind_err")
        ax.set(title=band+" LOO distance recovery",ylabel=r"$\mu_{\rm SBF,LOO}$ [mag]")
        _legend(ax, fits=True, equality=True,branches=branches)
        if compact:
            ax.set_xlabel(r"$\mu_{\rm TRGB}$ [mag]"); ax.set_aspect("equal",adjustable="box")
        else:
            ax.set(xlim=(lower,upper), ylim=(lower,upper))
            ax=axes[1,j]
            _xy(plate,ax,band+" residual",d,"mu_trgb","delta","mu_trgb_err","mu_validation_err",branches=branches)
            ax.axhline(0,color=".35",ls="-.",lw=1)
            ax.set(xlabel=r"$\mu_{\rm TRGB}$ [mag]",ylabel=r"$\Delta\mu$ [mag]",
                   ylim=(-r_limit,r_limit))
    return plate


def _residuals(band, data, branches=BRANCHES):
    plate,axes=Plate.create((8.1,6.4)); ax=axes[0,0]
    d=data.assign(delta=lambda d:d.mu-d.mu_trgb)
    names=d[d.branch.eq("old")].sort_values("delta",ascending=False).galaxy.to_list()
    d=d.assign(rank=d.galaxy.map(dict(zip(names,range(len(names))))))
    _xy(plate,ax,"LOO residual",d,"delta","rank","mu_validation_err",None,False,branches=branches)
    ax.axvline(0,color=".4",ls="-.",lw=1); ax.set_yticks(range(len(names)),names); ax.invert_yaxis()
    rms=[np.sqrt(np.mean(d.loc[d.branch.eq(b),"delta"]**2)) for b in branches]
    rms_text = (", ".join(f"{b} {r:.3f}" for b,r in zip(branches,rms))
                if "clear" in branches else f"{rms[0]:.3f} → {rms[1]:.3f}")
    ax.set(title=f"{band}: LOO residuals (RMS {rms_text} mag)",
           xlabel=r"$\mu_{\rm SBF,LOO}-\mu_{\rm TRGB}$ [mag]")
    _legend(ax, branches=branches)
    return plate


def _budget(band,data,distance,branches=BRANCHES):
    components=DISTANCE if distance else MEASUREMENT
    cols=[c for _,c in components]
    if not np.isfinite(data[cols].to_numpy()).all() or np.any(data[cols].to_numpy()<0):
        raise ValueError("Each variance contribution must be finite and nonnegative")
    _validate(data, branches)
    d=data.assign(total=data[cols].sum(axis=1))
    names=d[d.branch.eq("old")].sort_values("total",ascending=False).galaxy.to_list()
    triple = "clear" in branches
    order = ("clear","new","old") if triple else ("new","old")
    offsets = np.array([-.31,0.,.31]) if triple else np.array([-.21,.21])
    plate,axes=Plate.create((9.3,12.7 if triple else 9.3)); ax=axes[0,0]; pos=np.arange(len(names))
    kind="distance" if distance else "measurement"
    for branch, offset in zip(order, offsets):
        rows=d[d.branch.eq(branch)].set_index("galaxy").loc[names]
        left=np.zeros(len(rows))
        for label,col in components:
            vals=rows[col].to_numpy(float)
            ax.barh(pos+offset,vals,left=left,height=.27 if triple else .37,color=BUDGET_COLOR[col],
                    edgecolor="none",lw=0)
            left+=vals
            for g,v in zip(names,vals):
                plate.records.append(dict(panel=kind,kind="variance",branch=branch,galaxy=g,
                                          component=col,variance=v,component_color=BUDGET_COLOR[col],
                                          name_color=DOT[branch]))
    ax.set_yticks((pos[:,None]+offsets).ravel(),np.repeat(names,len(order)))
    for label,branch in zip(ax.get_yticklabels(), order*len(names)):
        label.set_color(DOT[branch]); label.set_fontsize(9)
    ax.tick_params(axis="y",length=0); ax.invert_yaxis()
    ax.set_title(f"{band}: {kind} error budget",pad=23)
    ax.set_xlabel(r"Variance [mag$^2$]")
    if triple:
        for x,b,cap in zip((.20,.50,.80), order, ("Upper: ","Middle: ","Lower: ")):
            ax.text(x,1.008,cap+NAMES[b],ha="center",va="bottom",fontsize=9,
                    color=DOT[b],transform=ax.transAxes)
    else:
        ax.text(.49,1.008,"Red name: new (hard mask)",ha="right",va="bottom",fontsize=9,
                color=DOT["new"],transform=ax.transAxes)
        ax.text(.51,1.008,"Blue name: old (winsorised)",ha="left",va="bottom",fontsize=9,
                color=DOT["old"],transform=ax.transAxes)
    ax.set_axisbelow(True); ax.xaxis.grid(True, color=".93", lw=.65)
    handles=[Patch(facecolor=BUDGET_COLOR[col],edgecolor="none",label=label)
             for label,col in components]
    ax.legend(handles=handles,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.075),
              ncol=4,fontsize=8)
    return plate


def render_budgets(results, figures):
    """Replot only 07, 08, 13 and 14 from the two existing calibration tables."""
    results,figures = map(Path,(results,figures))
    frames = {band: pd.read_csv(results/band/"galaxies.csv") for band in ("F150W","F090W")}
    figures.mkdir(parents=True,exist_ok=True)
    files=[]
    for band,start in (("F150W",7),("F090W",13)):
        for distance in (False,True):
            files.append(_budget(band,frames[band],distance).save(figures,f"Fig{start+int(distance):02d}"))
    return files


def _same8(root,d150,d090,branches=BRANCHES):
    # Published common JWST abscissa in this diagnostic uses F150W weights (all rows).
    ext=pd.read_csv(root/"code/legacy/reference/jensen2025_paper3_f110w_calibration.csv")
    cols=pd.read_csv(root/"materials/baseline/F150W/analysis/tables/go3055_color_pairs_vs_jensen.csv")
    ext=cols[["galaxy"]].merge(ext,on="galaxy",validate="one_to_one")
    joint=d150[["branch","galaxy","color","color_err","Mbar","Mbar_err"]].merge(
        d090[["branch","galaxy","Mbar","Mbar_err"]],on=["branch","galaxy"],
        suffixes=("_150","_090"),validate="one_to_one").merge(ext,on="galaxy",validate="many_to_one")
    if joint.galaxy.nunique()!=8:
        raise ValueError("Fig04 requires the eight common J25 galaxies")
    joint["Mbar_110"]=joint.m110_0-joint.mu_cluster
    joint["Mbar_err_110"]=np.hypot(joint.sigma_m110_0,joint.sigma_mu_cluster)
    plate,axes=Plate.create((12,12.8),3,2,sharex="col")
    for i,band in enumerate(("090","150","110")):
        for j,(x,sx) in enumerate((("color","color_err"),("g_z_ps_0","sigma_g_z_ps_0"))):
            ax=axes[i,j]; panel=f"F{band}W vs {x}"
            _fit(plate,ax,panel,joint,x,"Mbar_"+band,branches=branches)
            _xy(plate,ax,panel,joint,x,"Mbar_"+band,sx,"Mbar_err_"+band,branches=branches)
            if i==0: ax.set_title(("JWST colour","J25 optical colour")[j])
            if i==2: ax.set_xlabel((r"$(F090W-F150W)_0$ [mag]",r"$(g-z)_{\rm PS,0}$ [mag]")[j])
            if j==0: ax.set_ylabel(rf"$\overline{{M}}_{{{band}}}$ [mag]")
            ax.invert_yaxis()
    _legend(axes[0,0],fits=True,branches=branches); return plate


def _f160(root,band,d,branches=BRANCHES):
    ref=pd.read_csv(root/"materials/baseline/F150W/analysis/tables/go3055_current_f150w_vs_jensen2015_f160w.csv")
    cols=["galaxy","m160_ab","sigma_m160_ab","g475_z850","sigma_g475_z850","Mbar_F160W_individual",
          "sigma_Mbar_F160W_individual","mu_F160W_jensen2015","sigma_mu_F160W_jensen2015"]
    t=d.merge(ref[cols],on="galaxy",validate="many_to_one")
    if t.galaxy.nunique()!=5: raise ValueError("The F160W diagnostics require the five J15 overlaps")
    # The archive F160 comparison uses the image-only uncertainty of mbar,
    # before the foreground-extinction term; the absolute Mbar panel uses its
    # calibration-point error and the distance panel its absolute uncertainty.
    t["fluct_color"]=t.mbar0-t.m160_ab; t["sfluct_color"]=np.hypot(t.mbar_internal_err,t.sigma_m160_ab)
    plate,axes=Plate.create((15,5.2),1,3)
    panels=[
        ("Fluctuation colour","g475_z850","fluct_color","sigma_g475_z850","sfluct_color",
         r"$(g_{475}-z_{850})_0$",rf"$\bar m_{{{band[1:4]}}}-\bar m_{{160}}$"),
        ("Shared TRGB anchors","Mbar_F160W_individual","Mbar","sigma_Mbar_F160W_individual","Mbar_err",
         r"$\overline{M}_{160}$",rf"$\overline{{M}}_{{{band[1:4]}}}$"),
        ("LOO distance comparison","mu_F160W_jensen2015","mu","sigma_mu_F160W_jensen2015","mu_err",
         r"$\mu_{160,\rm J15}$",rf"$\mu_{{{band[1:4]},\rm LOO}}$"),
    ]
    for j,(name,x,y,sx,sy,xlab,ylab) in enumerate(panels):
        ax=axes[0,j]; _fit(plate,ax,name,t,x,y,branches=branches); _xy(plate,ax,name,t,x,y,sx,sy,branches=branches)
        if j==1: ax.invert_xaxis(); ax.invert_yaxis()
        if j==2: _equality(ax,t,x,y,sx,sy); ax.set_aspect("equal",adjustable="box")
        if "clear" in branches:
            ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set(xlabel=xlab+" [mag]",ylabel=ylab+" [mag]",title=name)
    _legend(axes[0,0],fits=True,branches=branches)
    return plate


def _cross(d150,d090,branches=BRANCHES):
    d=d150.merge(d090,on=["galaxy","branch"],suffixes=("_150","_090"),validate="one_to_one")
    d["fluct_color"]=d.mbar0_090-d.mbar0_150
    d["sfluct_color"]=np.hypot(d.mbar_internal_err_090,d.mbar_internal_err_150)
    plate,axes=Plate.create((11.8,5.7),1,2)
    for ax,(panel,x,y,sx,sy,xlab,ylab) in zip(axes.flat,[
            ("Shared TRGB anchors","Mbar_150","Mbar_090","Mbar_err_150","Mbar_err_090",
             r"$\overline{M}_{150,0}$",r"$\overline{M}_{090,0}$"),
            ("Fluctuation colour","color_150","fluct_color","color_err_150","sfluct_color",
             r"$(F090W-F150W)_0$",r"$\bar m_{090,0}-\bar m_{150,0}$")]):
        _fit(plate,ax,panel,d,x,y,branches=branches); _xy(plate,ax,panel,d,x,y,sx,sy,branches=branches)
        ax.set(title=panel,xlabel=xlab+" [mag]",ylabel=ylab+" [mag]"); ax.invert_yaxis()
    axes[0,0].invert_xaxis(); _legend(axes[0,0],fits=True,branches=branches)
    return plate


def render_plots(root, results, figures):
    """Render all calibrated bands present. Joint plates require both band tables."""
    return _render_plots(root,results,figures,BRANCHES)


def _render_plots(root, results, figures, branches):
    root,results,figures=map(Path,(root,results,figures))
    tables={}; made=[]
    for band,ids in (("F150W",("02","03","06","07","08","B1")),
                     ("F090W",("10","11","12","13","14","B2"))):
        path=results/band
        if not (path/"galaxies.csv").is_file(): continue
        d=pd.read_csv(path/"galaxies.csv"); fits=pd.read_csv(path/"fits.csv")
        _validate(d,branches); tables[band]=d
        figures.mkdir(parents=True,exist_ok=True)
        builders=[lambda:_calibration(band,d,fits,"constant" if band=="F150W" else "linear",branches),
                  (lambda:_calibration(band,d,fits,"linear",branches)) if band=="F150W" else
                  (lambda:_recovery({band:d},compact=True,branches=branches)),
                  lambda:_residuals(band,d,branches),lambda:_budget(band,d,False,branches),
                  lambda:_budget(band,d,True,branches),lambda:_f160(root,band,d,branches)]
        for ident,builder in zip(ids,builders):
            made.append(builder().save(figures,"Fig"+ident))
    if len(tables)==2:
        a,b=tables["F150W"],tables["F090W"]
        for ident,plate in [("04",_same8(root,a,b,branches)),("05",_recovery(tables,branches=branches)),("B3",_cross(a,b,branches))]:
            made.append(plate.save(figures,"Fig"+ident))
    return made
