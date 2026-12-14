"""Rebuild the five short-paper figures from the frozen GO-3055 CSVs.

Run: astro_env/bin/python code/hardmask/article_figures.py
This is a plotting step; all measurement, fit and bootstrap results are inputs.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "runs/clear-comparison/jobs/20261204T182519989878Z"
MEASURE = ROOT / "runs/hard-mask-3p5"
OUT = ROOT / "texts/paper_work/materials/pasa/short/hard_mask_3p5"
BANDS = ("F150W", "F090W")
STYLE = {"Fornax": ("#c13433", "s"), "Virgo": ("#2862a2", "o"), "Other": ("#676767", "^")}
COMP = {"var_spectrum": ("Spectrum", "#4c92c3"), "var_sky": ("Sky", "#9e9e9e"),
        "var_psf": ("PSF", "#ff963f"), "var_Pr": (r"Unresolved $P_r$", "#55ad55"),
        "var_extinction": ("Extinction", "#9a73c1"),
        "var_extinction_loo": ("Extinction", "#9a73c1"), "var_color": ("Colour", "#e377c2"),
        "var_intrinsic": ("Intrinsic scatter", "#f2c14e"),
        "var_calibration": ("Finite calibration", "#17a589"), "var_common": ("TRGB scale", "#8c564b")}
LABEL_X = r"$(F090W-F150W)_0$ [mag]"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": .65,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def new(path):
    rows = pd.read_csv(path)
    return rows.loc[rows.branch.eq("new")].copy()


def env_key():
    return [Line2D([], [], lw=0, marker=m, markersize=5, color=c,
                   label="Virgo region" if g == "Virgo" else g) for g, (c, m) in STYLE.items()]


def points(ax, rows, x, y, sx, sy):
    for group, (c, m) in STYLE.items():
        p = rows.loc[rows.environment.eq(group)]
        ax.errorbar(p[x], p[y], xerr=p[sx], yerr=p[sy], fmt=m, ms=4, color=c,
                    ecolor=c, elinewidth=.65, capsize=1.6, capthick=.65, zorder=3)
    return (ax, rows[["galaxy", x, y]].to_numpy())


def labels(ax, rows, renderer):
    # Place in display coordinates, so the plotted points and bars stay fixed.
    # Penalise overlap with other labels, nearby points and the axis frame.
    xy = ax.transData.transform(np.asarray(rows[:, 1:], dtype=float))
    boxes = []
    for i, (name, x, y) in enumerate(rows):
        # Try short offsets first; distant labels get a thin leader.
        candidates = [(dx, dy) for d in (1, 1.8, 2.8, 4)
                      for dx, dy in [(5*d, 5*d), (-5*d,5*d), (5*d,-5*d), (-5*d,-5*d),
                                     (9*d,0), (-9*d,0), (0,8*d), (0,-8*d)]]
        tag = str(name).replace("NGC ", "")
        trial = ax.annotate(tag, (x, y), xytext=(0, 0), textcoords="offset points",
                            color="#272727", fontsize=7, zorder=5, va="center")
        best = None
        for dx, dy in candidates:
            trial.set_position((dx,dy)); trial.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
            b = trial.get_window_extent(renderer).padded(1.0)
            overlap = sum(max(0,min(b.x1,c.x1)-max(b.x0,c.x0)) *
                          max(0,min(b.y1,c.y1)-max(b.y0,c.y0)) for c in boxes)
            hits = sum(b.padded(3).contains(*p) for p in xy)
            outside = not (ax.bbox.contains(b.x0,b.y0) and ax.bbox.contains(b.x1,b.y1))
            score = 1e5*outside + 150*hits + 5*overlap + np.hypot(dx,dy)
            if best is None or score < best[0]:
                best = (score, dx, dy, trial.get_ha(), Bbox.from_extents(*b.extents))
        _, dx, dy, ha, b = best
        trial.set_position((dx,dy)); trial.set_ha(ha); boxes.append(b)
        trial.set_bbox(dict(boxstyle="square,pad=0.035",edgecolor="none",facecolor="white",alpha=.72))
        if np.hypot(dx,dy) > 12:
            ax.annotate("", (x,y), xytext=(dx,dy), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-",lw=.4,color=".55",shrinkA=2,shrinkB=3))


def save(fig, name, groups=()):
    fig.canvas.draw()
    for ax, rows in groups:
        labels(ax, rows, fig.canvas.get_renderer())
    fig.savefig(OUT / (name+".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def calibrations(data, fits):
    fig, axes = plt.subplots(1,2,figsize=(8,3.55))
    fig.subplots_adjust(left=.085,right=.988,bottom=.28,top=.90,wspace=.31)
    groups = []
    for ax, band in zip(axes, BANDS):
        d = data[band]; groups.append(points(ax,d,"color","Mbar","color_err","Mbar_err"))
        x = np.linspace(d.color.min()-.013,d.color.max()+.013,120)
        for model in ("constant","linear"):
            r = fits[band].loc[model]
            line = r.a + r.b*(x-r.pivot)
            if bool(r.adopted):
                ax.fill_between(x,line-r.sigma_int,line+r.sigma_int,color=".90",lw=0)
            ax.plot(x,line,"-" if r.adopted else "--",color=".16",lw=1.05)
        ax.invert_yaxis(); ax.margins(x=.03,y=.12)
        ax.set(title=band,xlabel=LABEL_X,ylabel=rf"$\overline{{M}}_{{{band[1:4]},0}}$ [mag]")
    key = env_key()+[Line2D([],[],color=".16",label="Adopted"),Line2D([],[],ls="--",color=".16",label="Alternative"),
                     Patch(facecolor=".90",label=r"Adopted $\pm\sigma_{\rm int}$")]
    fig.legend(handles=key,ncol=6,loc="lower center",fontsize=8,frameon=False,columnspacing=1.2)
    save(fig,"calibration",groups)


def same8(data):
    source = new(JOB/"report/figures/Fig04.csv")
    env = data["F150W"].set_index("galaxy").environment
    fig, axes = plt.subplots(3,2,figsize=(8,7.4),sharex="col",sharey="row")
    fig.subplots_adjust(left=.091,right=.985,bottom=.09,top=.945,hspace=.22,wspace=.14)
    groups = []
    for i,band in enumerate(("F090W","F150W","F110W")):
        for j,col in enumerate(("color","g_z_ps_0")):
            ax = axes[i,j]; panel = source.loc[source.panel.eq(f"{band} vs {col}")]
            d = panel.loc[panel.kind.eq("point")].copy()
            d["environment"] = d.galaxy.map(env); assert len(d)==d.galaxy.nunique()==8 and d.environment.notna().all()
            r = panel.loc[panel.kind.eq("fit")].squeeze()
            np.testing.assert_allclose(np.sqrt(np.sum((d.y-(r.a+r.b*(d.x-r.pivot)))**2)/6), r.sigma)
            x = np.linspace(d.x.min(),d.x.max(),100); line = r.a+r.b*(x-r.pivot)
            ax.fill_between(x,line-r.sigma,line+r.sigma,color=".90",lw=0)
            ax.plot(x,line,color=".20",lw=.9)
            groups.append(points(ax,d,"x","y","sx","sy")); ax.margins(x=.16,y=.14)
            if j==0:
                ax.invert_yaxis(); ax.set_ylabel(rf"$\overline{{M}}_{{{band[1:4]}}}$ [mag]")
            ax.set_title(rf"{band}  ·  $s_{{\rm res}}={r.sigma:.3f}$ mag",fontsize=9)
            if i==2: ax.set_xlabel((LABEL_X,r"$(g-z)_{\rm PS,0}$ [mag]")[j])
    save(fig,"same8_colour_j25",groups)


def budgets(data, distance):
    fig, axes = plt.subplots(1,2,figsize=(8,4.35),sharey=True,sharex=True)
    fig.subplots_adjust(left=.105,right=.985,bottom=.22 if distance else .18,top=.92,wspace=.15)
    first = ("var_spectrum","var_sky","var_psf","var_Pr")
    cols = first+(("var_extinction_loo","var_color","var_intrinsic","var_calibration","var_common")
                  if distance else ("var_extinction",))
    order = data["F150W"].assign(total=data["F150W"][list(cols)].sum(axis=1)).sort_values("total",ascending=False).galaxy
    y = np.arange(len(order)); axes[0].invert_yaxis()
    for ax, band, ident in zip(axes,BANDS,("08","14") if distance else ("07","13")):
        d = data[band].set_index("galaxy").loc[order]
        src = new(JOB/f"report/figures/Fig{ident}.csv").pivot(index="galaxy",columns="component",values="variance").loc[order]
        np.testing.assert_allclose(d[list(cols)],src[list(cols)],atol=2e-12)
        left = np.zeros(len(y))
        for col in cols:
            ax.barh(y,d[col],left=left,color=COMP[col][1],height=.75); left+=d[col].values
        np.testing.assert_allclose(left,d["mu_err" if distance else "mbar_err"]**2,atol=2e-12)
        ax.set(title=band,xlabel=r"Variance [mag$^2$]")
        ax.grid(axis="x",color=".91",linewidth=.45); ax.set_axisbelow(True); ax.tick_params(axis="y",length=0)
    axes[0].set_yticks(y,order,fontsize=8)
    fig.legend(handles=[Patch(facecolor=COMP[c][1],label=COMP[c][0]) for c in cols],
               ncol=5,loc="lower center",fontsize=8,frameon=False,columnspacing=1.4)
    save(fig,"distance_variance" if distance else "measurement_variance")


def recovery(data):
    fig, axes = plt.subplots(2,2,figsize=(8,5.75),sharex="col",sharey="row",
                            gridspec_kw={"height_ratios":[1.45,1]})
    fig.subplots_adjust(left=.092,right=.985,bottom=.10,top=.95,hspace=.12,wspace=.14)
    groups = []
    both = pd.concat(data.values())
    lo = min((both.mu_trgb-both.mu_trgb_err).min(),(both.mu-both.mu_ind_err).min())-.09
    hi = max((both.mu_trgb+both.mu_trgb_err).max(),(both.mu+both.mu_ind_err).max())+.09
    extent = (abs(both.residual)+both.mu_validation_err).max()*1.13
    for j, band in enumerate(BANDS):
        ax, res = axes[:,j]; d = data[band]
        np.testing.assert_allclose(d.residual,d.mu-d.mu_trgb,atol=2e-13)
        groups.append(points(ax,d,"mu_trgb","mu","mu_trgb_err","mu_ind_err"))
        groups.append(points(res,d,"mu_trgb","residual","mu_trgb_err","mu_validation_err"))
        ax.plot([lo,hi],[lo,hi],color=".2",lw=.9); ax.set(title=band,xlim=(lo,hi),ylim=(lo,hi))
        res.axhline(0,color=".33",lw=.9); res.set(xlabel=r"$\mu_{\rm TRGB}$ [mag]",ylim=(-extent,extent))
    axes[0,0].set_ylabel(r"$\widehat\mu_{\rm SBF}^{\rm LOO}$ [mag]"); axes[1,0].set_ylabel(r"$\Delta\mu$ [mag]")
    save(fig,"distance_recovery_residuals",groups)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    data={b:new(MEASURE/b/"galaxies.csv") for b in BANDS}
    fits={b:new(MEASURE/b/"fits.csv").set_index("model") for b in BANDS}
    for band,d in data.items():
        assert d.galaxy.nunique()==len(d)==14
        archive=new(JOB/band/"galaxies.csv").set_index("galaxy").loc[d.galaxy]
        cols=d.select_dtypes(include="number").columns
        np.testing.assert_allclose(d.loc[:,cols],archive.loc[:,cols],equal_nan=True,atol=2e-12)
        otherfits=new(JOB/band/"fits.csv").set_index("model").loc[fits[band].index]
        for col in ("a","b","pivot","sigma_int"):
            np.testing.assert_allclose(fits[band][col],otherfits[col],atol=2e-12)
    calibrations(data,fits); budgets(data,False); same8(data); recovery(data); budgets(data,True)
