"""Three-treatment diagnostics for the GO-3055 draft. The paired report stays immutable.

The original Q row of the archival *full-field* histograms describes unmodified
amplitudes in float64. Its role as a diagnostic reference is explicit in the
legend and CSV; the three science treatments start from identical float32 Q.
The FFT-only simulation named its unmodified treatment paper_fft. All galaxy
spectra and PSF fits come from the current three-branch result directory.
"""
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .diagnostics import inputs, save
from .inputs import BANDS, GALAXIES, manifest
from .measure import window_and_field


BRANCHES = ("old", "new", "clear")
COLOR = dict(old="blue", new="red", clear="black")
STYLE = dict(old="-", new="--", clear=":")
MARKER = dict(old="o", new="s", clear="x")
RINGS = ("inner", "outer")
HISTOGRAMS = {4: "NGC 3379", 5: "NGC 1380", 6: "NGC 4486"}


def _reference(root, reference):
    pair = Path(root) / "runs/hard-mask-3p5"
    if reference is None:
        reference = json.loads((pair / "latest_report.json").read_text())["path"]
    reference = Path(reference)
    pair = reference.parent.parent  # reference/reports/<run>, including relocated runs
    m = json.loads((reference / "manifest.json").read_text())
    if not m.get("complete") or set(m["bands"]) != set(BANDS):
        raise ValueError(f"{reference}: expected a completed two-band reference")
    for band in BANDS:
        current = json.loads((pair / band / "calibrated.json").read_text())
        if m["runs"][band] != current:
            raise ValueError(f"{reference}: {band} reference run identity mismatch")
    return reference


def _check_keys(frame, groups, keys, label):
    actual = pd.MultiIndex.from_frame(frame[list(groups)])
    expected = pd.MultiIndex.from_product(keys, names=groups)
    if (not actual.is_unique or len(actual) != len(expected)
            or len(expected.difference(actual))):
        raise ValueError(f"{label}: missing, duplicate or unexpected keys")


def _check_finite(frame, columns, label):
    if not np.isfinite(frame[list(columns)].to_numpy(float)).all():
        raise ValueError(f"{label}: non-finite data")


def _guide_positions(svg):
    """Recover six full-height vertical strokes/panel in display coordinates.

    The historical A4–A6 recipe drew dotted 3σ/4σ and dashed 3.5σ thresholds.
    Any ambiguity in grouping, orientation, or style is a hard preflight error.
    """
    panels = {}
    num = r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
    for path in ElementTree.fromstring(svg).findall(".//{*}path"):
        style = dict(v.split(":",1) for v in path.get("style","").split(";") if ":" in v)
        dash = path.get("stroke-dasharray",style.get("stroke-dasharray",""))
        ds = re.findall(num,dash)
        d = re.fullmatch(rf"\s*M\s*({num})[\s,]+({num})\s*L\s*({num})[\s,]+({num})\s*",path.get("d",""))
        if not ds or not d:
            continue
        x,y,x1,y1=map(float,d.groups())
        if abs(x-x1)>1.e-4 or abs(y-y1)<80:
            continue
        tf=path.get("transform","")
        if not tf.startswith("matrix("):
            raise ValueError("Histogram guide: expected vector transformation matrix")
        sx,rot1,rot2,sy,tx,ty=map(float,re.findall(num,tf))
        if rot1 or rot2:
            raise ValueError("Histogram guide: rotated coordinate system")
        panel=(round(min(sy*y+ty,sy*y1+ty),2),round(max(sy*y+ty,sy*y1+ty),2))
        panels.setdefault(panel,[]).append((sx*x+tx,float(ds[0])))
    if len(panels)!=2:
        raise ValueError("Expected two histogram panels in reference PDF")
    result = {}
    for b,(_,paths) in zip(BANDS,sorted(panels.items()),strict=True):
        if len(paths)!=6:
            raise ValueError(f"{b}: expected six distinct vertical threshold guides")
        pos,dash=np.array(sorted(paths)).T
        if (not np.all(np.diff(pos)>0) or not np.array_equal(np.flatnonzero(dash==dash.max()),[1,4])
                or not np.array_equal(np.flatnonzero(dash==dash.min()),[0,2,3,5])):
            raise ValueError(f"{b}: ambiguous threshold guide ordering/styles")
        result[b]=pos
    return result


def _histogram_table(reference, archive, number, galaxy):
    data = pd.read_csv(reference / "figures" / f"FigA{number}.csv")
    data["branch"] = data.branch.replace({"original Q": "clear"})
    counts = data.groupby(["band", "branch"]).size()
    _check_keys(counts.reset_index(), ["band","branch"], [BANDS,BRANCHES], galaxy)
    _check_finite(data, ["lower", "upper", "count"], galaxy)
    if not counts.eq(150).all() or not (data["count"] >= 0).all() or not (data["count"] % 1 == 0).all():
        raise ValueError(f"{galaxy}: expected 150 nonnegative integer bins per histogram")
    # Display-only coordinates recovered from the original full-resolution
    # vector plot. No pixel selection or science statistic uses the 3/4σ guides.
    pdf=reference / "figures" / f"FigA{number}.pdf"
    guide=_guide_positions(subprocess.check_output(["pdftocairo","-svg",str(pdf),"-"]))
    for band in BANDS:
        source = manifest(archive, band, galaxy)["full_normalized_residual"]
        lim = source["clip_limits"]
        # Histograms used common equal-width bins and accumulated both tails
        # into edge bins. The retained count and the two edges identify the field.
        nvalid = int(source["n_valid"])
        target = np.linspace(lim["median"]-6*lim["scale"],lim["median"]+6*lim["scale"],151)
        for b in BRANCHES:
            x = data[(data.band==band)&(data.branch==b)].sort_values("lower")
            n = nvalid - (int(source["n_clipped"]) if b=="new" else 0)
            if (int(x["count"].sum()) != n or not np.allclose(x.lower,target[:-1],rtol=0,atol=2e-7)
                    or not np.allclose(x.upper,target[1:],rtol=0,atol=2e-7)):
                raise ValueError(f"FigA{number}: archived {galaxy} {band} {b} histogram disagrees with source")
        use = data.band==band
        data.loc[use,"clip_lo"],data.loc[use,"clip_hi"] = lim["lower"],lim["upper"]
        pos=guide[band]
        limits=lim["lower"]+(pos-pos[1])/(pos[4]-pos[1])*(lim["upper"]-lim["lower"])
        for i,k in ((0,"s4_lo"),(2,"s3_lo"),(3,"s3_hi"),(5,"s4_hi")):
            data.loc[use,"guide_"+k]=limits[i]
    return data.assign(galaxy=galaxy,
                       Q_arithmetic=data.branch.map(dict(clear="float64",old="float32",new="float32")),
                       input_role=data.branch.map(dict(clear="archived original Q distribution",
                                                        old="winsorised field",new="retained field")))


def _trial_table(root, reference):
    data = pd.read_csv(reference / "figures/FigA9.csv")
    data["branch"] = data.branch.replace({"paper_fft":"clear"})
    _check_keys(data, ["trial","branch"], [range(32),BRANCHES], "A9 toy")
    _check_finite(data, ["P0_recovered","P1_recovered","P0_true","mbar_error_mag","n_use"], "A9 toy")
    ref = pd.read_csv(root / "materials/baseline/F150W/analysis/tables/go3055_synthetic_fft_trials.csv").set_index("trial").sort_index()
    q = data[data.branch=="clear"].set_index("trial").sort_index()
    columns = ["P0_true","P0_recovered","P1_recovered","mbar_error_mag"]
    if not q.index.equals(ref.index) or not np.allclose(q[columns],ref[columns],rtol=0,atol=2e-6):
        raise ValueError("A9 clear: trial-level disagreement with the published FFT control")
    n = data.pivot(index="trial",columns="branch",values="n_use")
    if not (n.old.eq(n.clear) & n.new.gt(0) & n.new.le(n.clear)).all():
        raise ValueError("A9: inconsistent support across synthetic treatments")
    return data


def check_inputs(root, archive, reference=None):
    """Read-only preflight for the complete diagnostic package, including offline figures."""
    root, archive = Path(root), Path(archive)
    reference = _reference(root, reference)
    for band in BANDS:
        stamp = _size_table(root,band)
        _check_finite(stamp, ["shift"], band)
        for g in GALAXIES:
            record = manifest(archive,band,g)
            with inputs(root,archive,band,g) as z:
                m = json.loads(z["metadata_json"].item())
                keys = {f"{r}_{field}" for r in RINGS for field in ("raw","model","window")}
                if (m["source_key"] != record["source_key"] or len(m["psf_ids"])!=5
                        or not (keys|{"psfs"}) <= set(z.files)):
                    raise ValueError(f"{g} {band}: incomplete or stale compact inputs")
    for i,g in HISTOGRAMS.items():
        _histogram_table(reference,archive,i,g)
    _trial_table(root,reference)


def _ring_views(raw, model, window, limits, crop, step=4):
    """One exact mean per W and a common global pixel lattice for the display."""
    y0,y1,x0,x1 = crop
    sy,sx = -y0%step, -x0%step
    views, stats = {}, {}
    for b in BRANCHES:
        q,use,_,_ = window_and_field(raw,model,window,limits["lower"],limits["upper"],b)
        mean = float(q[use].mean(dtype=float))
        view = q[sy::step,sx::step].astype(float) - mean
        view[~use[sy::step,sx::step]] = np.nan
        views[b] = view
        stats[b] = (mean,int(use.sum()))
    return (x0+sx)//step,(y0+sy)//step,views,stats


def montage(root,archive,results,figures,band):
    fig,axes = plt.subplots(7,6,figsize=(15,17),layout="constrained")
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("#232333")
    truth = pd.read_csv(results/band/"rings.csv").set_index(["galaxy","ring","branch"])
    records=[]
    for j,g in enumerate(GALAXIES):
        with inputs(root,archive,band,g) as z:
            m = json.loads(z["metadata_json"].item())
            parts=[]
            for ring in RINGS:
                x,y,views,stats = _ring_views(*(z[f"{ring}_{s}"] for s in ("raw","model","window")),
                                               m["normalized_full"],m["rings"][ring]["crop"])
                for b,(mean,n) in stats.items():
                    row = truth.loc[g,ring,b]
                    if (n != row.n_use or row.source_key!=m["source_key"]
                            or not np.isclose(mean,row.subtracted_mean,rtol=0,atol=2e-7)):
                        raise ValueError(f"{band} {g} {ring} {b}: montage FFT support or mean differs")
                    records.append(dict(band=band,galaxy=g,ring=ring,branch=b,n_use=n,mean=mean))
                parts.append((x,y,views))
        x0=min(x for x,y,v in parts); y0=min(y for x,y,v in parts)
        nx=max(x+v["clear"].shape[1] for x,y,v in parts)-x0
        ny=max(y+v["clear"].shape[0] for x,y,v in parts)-y0
        vmax=np.percentile(np.concatenate([np.abs(v["clear"][np.isfinite(v["clear"])]) for x,y,v in parts]),99.3)
        for k,b in enumerate(BRANCHES):
            ax=axes[j//2, (j%2)*3+k]
            merged=np.full((ny,nx),np.nan)
            for x,y,v in parts:
                s=v[b]; view=merged[y-y0:y-y0+s.shape[0],x-x0:x-x0+s.shape[1]]
                np.copyto(view,s,where=np.isfinite(s))
            ax.imshow(merged,origin="lower",cmap=gray,vmin=-vmax,vmax=vmax,interpolation="nearest")
            ax.set(xticks=[],yticks=[]); ax.set_title(f"{g} · {b}",color=COLOR[b],fontsize=8)
    fig.suptitle(f"{band}: mean-subtracted inner and outer annuli · same coordinates and stretch in each triplet")
    stem="Fig01" if band=="F150W" else "Fig09"
    pd.DataFrame(records).to_csv(figures/(stem+".csv"),index=False)
    return save(fig,figures/(stem+".pdf"))


def _size_table(root,band):
    is150=band=="F150W"
    p=root/"materials/baseline"/band/"analysis/tables"
    s=pd.read_csv(p/("go3055_psf_129_vs_257_sensitivity.csv" if is150 else "go3055_f090w_psf_129_vs_257.csv"))
    s=s.rename(columns={("delta_mbar_mag" if is150 else "delta_mbar_129_minus_257_mag"):"shift"})
    _check_keys(s,["galaxy"],[("NGC 1380","NGC 3379","NGC 1399")],"stamp size")
    return s


def psf_check(root,archive,results,figures,band):
    radii=np.array([1,2,3,5,10,20,32,48,64]); growth=[]
    for g in GALAXIES:
        with inputs(root,archive,band,g) as z:
            for psf in z["psfs"]:
                y,x=np.indices(psf.shape)
                r=np.hypot(y-(psf.shape[0]-1)/2,x-(psf.shape[1]-1)/2)
                growth.append([psf[r<=d].sum(dtype=float)/psf.sum(dtype=float) for d in radii])
    size=_size_table(root,band)
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    ax[0].fill_between(radii,np.min(growth,axis=0),np.max(growth,axis=0),color="0.8")
    ax[0].plot(radii,np.median(growth,axis=0),".-",color="0.35")
    ax[0].set(xscale="log",xlabel="PSF radius [pixel]",ylabel="Enclosed fraction",title="70 shared PSFs")
    ax[1].bar(size.galaxy,size["shift"],color="0.55")
    ax[1].set(title="Shared 129–257 stamp test",ylabel="Magnitude shift [mag]"); ax[1].tick_params(axis="x",rotation=25)
    f=pd.read_csv(results/band/"psf_fits.csv")
    f=f[np.isclose(f.requested_kmin,.04)].copy()
    rings=pd.read_csv(results/band/"rings.csv")
    _check_keys(rings,["galaxy","branch","ring"],[GALAXIES,BRANCHES,RINGS],band)
    vals=[]
    for g in GALAXIES:
        for b in BRANCHES:
            w=rings[(rings.galaxy==g)&(rings.branch==b)].set_index("ring").loc[list(RINGS),"sigma_weight"].to_numpy()**-2
            group=f[(f.galaxy==g)&(f.branch==b)]
            p=group.pivot(index="psf_id",columns="ring",values="mbar")[list(RINGS)]
            _check_finite(p,RINGS,f"{band} {g} {b}")
            v=p@(w/w.sum()); nom=v[~v.index.str.contains("field")]
            if len(nom)!=1 or len(v)!=5: raise ValueError(f"{g}: expected one nominal and four field PSFs")
            vals.extend((g,b,i,m-nom.iloc[0]) for i,m in v.items() if "field" in i)
    shifts=pd.DataFrame(vals,columns=["galaxy","branch","psf_id","delta"])
    _check_finite(shifts,["delta"],band)
    bins=np.histogram_bin_edges(shifts.delta,bins=12)
    for b in BRANCHES:
        ax[2].hist(shifts.loc[shifts.branch==b,"delta"],bins=bins,histtype="step",ls=STYLE[b],lw=1.6,color=COLOR[b],label=b)
    ax[2].set(xlabel="Shift from nominal PSF [mag]",ylabel="Count",title="Detector position"); ax[2].legend()
    stem="FigA1" if band=="F150W" else "FigA2"; shifts.to_csv(figures/(stem+".csv"),index=False)
    return save(fig,figures/(stem+".pdf"))


def spectrum(results,figures,band):
    data=pd.read_csv(results/band/"spectra.csv")
    data=data[(data.galaxy=="NGC 1380")&data.k.between(.04,.25)&data.branch.isin(BRANCHES)].copy()
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex="col",layout="constrained",gridspec_kw={"height_ratios":[3,1]})
    for j,r in enumerate(RINGS):
        a,bottom=axes[:,j]; slab=data[data.ring==r]
        _check_keys(slab,["branch","k"],[BRANCHES,sorted(slab.k.unique())],f"{band} {r}")
        _check_finite(slab,["Pk","Pk_error","model"],f"{band} {r}")
        if len(slab)<6 or not slab.Pk_error.gt(0).all(): raise ValueError(f"{band} {r}: invalid spectrum")
        for branch in BRANCHES:
            f=slab[slab.branch==branch].sort_values("k"); c=COLOR[branch]
            a.errorbar(f.k,f.Pk,yerr=f.Pk_error,fmt=MARKER[branch],mfc="none",color=c,elinewidth=.45,ms=3,label=branch)
            a.plot(f.k,f.model,color=c,ls=STYLE[branch],lw=1.1)
            sd=float(np.std((f.Pk-f.model).to_numpy(),ddof=1))
            data.loc[f.index,"residual_sd"]=sd
            a.fill_between(f.k,f.model-sd,f.model+sd,color=c,alpha=.065)
            for sign in (-1,1):
                a.plot(f.k,f.model+sign*sd,color=c,ls="--",lw=.48,alpha=.75)
            bottom.plot(f.k,(f.Pk-f.model)/f.Pk_error,marker=MARKER[branch],mfc="none",ls=STYLE[branch],ms=2,lw=.7,color=c)
        a.set(title=f"NGC 1380 · {r}",ylabel="Power"); bottom.set(xlabel="k [pixel⁻¹]",ylabel="Residual / SEM")
        bottom.axhline(0,color="0.5",lw=.6)
    axes[0,0].legend(fontsize=8); fig.suptitle(f"{band} · bands: ±1 residual SD over fitted k")
    stem="FigA7" if band=="F150W" else "FigA8"; data.to_csv(figures/(stem+".csv"),index=False)
    return save(fig,figures/(stem+".pdf"))


def tail_shift(results,figures):
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    frames=[]
    for i,band in enumerate(BANDS):
        f=pd.read_csv(results/band/"rings.csv")
        _check_keys(f,["galaxy","ring","branch"],[GALAXIES,RINGS,BRANCHES],band)
        _check_finite(f,["mbar","n_tail_low","n_tail_high","n_old"],band)
        clear=f[f.branch=="clear"][["galaxy","ring","mbar"]].rename(columns={"mbar":"clear_mbar"})
        f=f.merge(clear,on=["galaxy","ring"],validate="many_to_one")
        f["delta"]=f.mbar-f.clear_mbar
        # Abscissa describes the same original 3.5σ threshold diagnostic in all
        # three treatments, including clear (which keeps those amplitudes).
        ref=f[f.branch=="old"].set_index(["galaxy","ring"])
        pct=100.*(ref.n_tail_low+ref.n_tail_high)/ref.n_old
        f=f.merge(pct.rename("tail_pct"),on=["galaxy","ring"],validate="many_to_one")
        frames.append(f[["galaxy","band","ring","branch","tail_pct","delta","mbar","clear_mbar"]])
        for j,r in enumerate(RINGS):
            ax=axes[i,j]
            for b in BRANCHES:
                z=f[(f.branch==b)&(f.ring==r)]
                ax.scatter(z.tail_pct,z.delta,s=17,color=COLOR[b],marker=MARKER[b],label=b)
                if b=="new":
                    for row in z.itertuples():
                        ax.annotate(row.galaxy.split()[-1],(row.tail_pct,row.delta),xytext=(2,2),textcoords="offset points",fontsize=6)
            ax.axhline(0,color="0.6",lw=.6,zorder=0)
            ax.set(title=f"{band} · {r}",xlabel="Original pixels beyond the common 3.5σ limits [%]",ylabel="Δ magnitude vs clear [mag]")
    axes[0,0].legend(fontsize=7)
    pd.concat(frames).to_csv(figures/"FigA3.csv",index=False)
    return save(fig,figures/"FigA3.pdf")


def histogram(reference,archive,figures,number,galaxy):
    data=_histogram_table(reference,archive,number,galaxy)
    fig,axes=plt.subplots(2,1,figsize=(8,7),layout="constrained")
    for ax,band in zip(axes,BANDS):
        for b in BRANCHES:
            d=data[(data.band==band)&(data.branch==b)].sort_values("lower")
            label={"clear":"clear reference: archived original Q (float64)",
                   "old":"old (float32)", "new":"new (float32)"}[b]
            ax.stairs(d["count"],np.r_[d.lower.to_numpy(),d.upper.iloc[-1]],color=COLOR[b],ls=STYLE[b],lw=1.4,label=label)
        for ls,cols in [(":",("guide_s3_lo","guide_s3_hi","guide_s4_lo","guide_s4_hi")),("--",("clip_lo","clip_hi"))]:
            for col in cols:
                ax.axvline(d[col].iloc[0],color="0.45",ls=ls,lw=.8)
        ax.legend(); ax.set(title=f"{galaxy} · {band}: full field · verticals: 3σ, 3.5σ (dashed), 4σ",
                            xlabel="Normalised residual [√(MJy/sr)]",ylabel="Pixels",yscale="symlog")
    data.to_csv(figures/f"FigA{number}.csv",index=False)
    return save(fig,figures/f"FigA{number}.pdf")


def synthetic(root,reference,figures):
    data=_trial_table(root,reference)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,col,title,truth in zip(axes,["P0_recovered","mbar_error_mag"],["Recovered P₀","Magnitude error [mag]"],[.9,0.]):
        edges=np.histogram_bin_edges(data[col],bins=10)
        for b in BRANCHES:
            ax.hist(data.loc[data.branch==b,col],bins=edges,histtype="step",color=COLOR[b],ls=STYLE[b],label=b,lw=1.6)
        ax.axvline(truth,color="0.5",ls="-.",label="Injected",lw=1)
        ax.set(xlabel=title,ylabel="Trials"); ax.legend(fontsize=8)
    data.to_csv(figures/"FigA9.csv",index=False)
    return save(fig,figures/"FigA9.pdf")


def render_diagnostics(root,archive,results,figures,bands,cache,*,reference=None):
    """Render independent branch comparisons; cache arg retained for report API compatibility."""
    root,archive,results,figures=map(Path,(root,archive,results,figures))
    reference=_reference(root,reference)
    paths=[]
    for band in bands:
        for fn,args in [(montage,(root,archive,results,figures,band)),(spectrum,(results,figures,band)),
                        (psf_check,(root,archive,results,figures,band))]:
            print(f"Diagnostics: {band} {fn.__name__}",flush=True)
            paths.append(fn(*args))
    if "F150W" in bands: paths.append(synthetic(root,reference,figures))
    if set(bands)==set(BANDS):
        paths.append(tail_shift(results,figures))
        for i,g in HISTOGRAMS.items():
            paths.append(histogram(reference,archive,figures,i,g))
    return paths
