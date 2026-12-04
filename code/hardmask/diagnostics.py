"""Camera/ring diagnostics of the extended draft (1, 9 and A1–A9)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
import matplotlib
matplotlib.use("Agg", force=True)
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

from .inputs import BANDS, GALAXIES, STAGE, cache_file, manifest, relocated
from .measure import window_and_field
from .synthetic import synthetic_trials

C = {"old":"blue", "new":"red"}
L = {"old":"black", "new":"green"}
FC = {"old":"gray", "new":"lightgreen"}
RINGS = ("inner","outer")


def save(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight")
    plt.close(fig)
    return path


def inputs(root, archive, band, galaxy):
    record = manifest(archive, band, galaxy)
    return np.load(cache_file(root,archive,band,record),allow_pickle=False)


def montage(root, archive, band, figures):
    fig, grid = plt.subplots(7,4,figsize=(10,16),layout="constrained")
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("black")
    for j,g in enumerate(GALAXIES):
        source=manifest(archive,band,g,source=True)
        hdr=fits.getheader(relocated(archive,source["model_full_fits"]))
        cx,cy=hdr["SBFXCEN"],hdr["SBFYCEN"]
        scale=source["science_pixel_scale_arcsec"]
        with inputs(root,archive,band,g) as z:
            m=json.loads(z["metadata_json"].item()); lim=m["normalized_full"]
            parts=[]
            for ring in RINGS:
                y0,y1,x0,x1=m["rings"][ring]["crop"]
                raw,model,w=(z[ring+"_"+k] for k in ("raw","model","window"))
                views=[]
                for b in C:
                    q,use,_,_=window_and_field(raw,model,w,lim["lower"],lim["upper"],b)
                    avg=q[use].mean(dtype=float)
                    # Downsample only the display, after computing the full-measurement mean.
                    ys,xs=(-y0)%4,(-x0)%4
                    show=q[ys::4,xs::4].astype(float)-avg
                    show[~use[ys::4,xs::4]]=np.nan
                    views.append(show)
                parts.append(((x0+xs)//4,(y0+ys)//4,views))
        x0=min(x for x,y,v in parts); y0=min(y for x,y,v in parts)
        nx=max(x+v[0].shape[1] for x,y,v in parts)-x0
        ny=max(y+v[0].shape[0] for x,y,v in parts)-y0
        vmax=np.percentile(np.concatenate([np.abs(v[0][np.isfinite(v[0])]) for x,y,v in parts]),99.3)
        for t,b in enumerate(C):
            ax=grid[j//2, (j%2)*2+t]
            view=np.full((ny,nx),np.nan)
            for x,y,v in parts:
                arr=v[t]; cut=view[y-y0:y-y0+arr.shape[0],x-x0:x-x0+arr.shape[1]]
                np.copyto(cut,arr,where=np.isfinite(arr))
            ax.imshow(view,origin="lower",cmap=gray,vmin=-vmax,vmax=vmax,interpolation="nearest")
            center=(cx/4-x0,cy/4-y0)
            for rad,col in zip((8.2,16.4,32.8),("cyan","orange","red")):
                ax.add_patch(Circle(center,rad/(4*scale),fill=False,edgecolor=col,lw=.45))
            span=35/(4*scale)
            ax.set(xlim=(center[0]-span,center[0]+span),ylim=(center[1]-span,center[1]+span),xticks=[],yticks=[])
            ax.set_facecolor("black"); ax.set_title(f"{g} · {b}",color=C[b],fontsize=8)
    fig.suptitle(f"{band}: mean-subtracted Fourier input (shared stretch in each pair)")
    return save(fig,figures/("Fig01.pdf" if band=="F150W" else "Fig09.pdf"))


def psf_check(root,archive,results,figures,band):
    radii=np.array([1,2,3,5,10,20,32,48,64]); growth=[]
    for g in GALAXIES:
        with inputs(root,archive,band,g) as z:
            for psf in z["psfs"]:
                y,x=np.indices(psf.shape)
                r=np.hypot(y-(psf.shape[0]-1)/2,x-(psf.shape[1]-1)/2)
                growth.append([psf[r<=d].sum(dtype=float)/psf.sum(dtype=float) for d in radii])
    # Draft's stamp-size test fits one PSF power profile to another. It is
    # intrinsically independent of the galaxy residual and analysis mask.
    f150=band=="F150W"
    sizefile="go3055_psf_129_vs_257_sensitivity.csv" if f150 else "go3055_f090w_psf_129_vs_257.csv"
    size=pd.read_csv(root/"materials/baseline"/band/"analysis/tables"/sizefile)
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    ax[0].fill_between(radii,np.min(growth,axis=0),np.max(growth,axis=0),color="0.8")
    ax[0].plot(radii,np.median(growth,axis=0),"k.-")
    ax[0].set(xscale="log",xlabel="PSF radius [pixel]",ylabel="Enclosed fraction",title="70 shared PSFs")
    ax[1].bar(size.galaxy,size["delta_mbar_mag" if f150 else "delta_mbar_129_minus_257_mag"],color="0.55")
    ax[1].set(title="Shared 129–257 stamp test",ylabel="Magnitude shift [mag]"); ax[1].tick_params(axis="x",rotation=25)
    fits_=pd.read_csv(results/band/"psf_fits.csv")
    fits_=fits_[np.isclose(fits_.requested_kmin,.04)].copy()
    rings=pd.read_csv(results/band/"rings.csv")
    vals=[]
    for (g,b),f in fits_.groupby(["galaxy","branch"]):
        w=rings[(rings.galaxy==g)&(rings.branch==b)].set_index("ring").loc[list(RINGS),"sigma_weight"].to_numpy()**-2
        p=f.pivot(index="psf_id",columns="ring",values="mbar")[list(RINGS)]
        v=p@(w/w.sum()); nom=v[~v.index.str.contains("field")]
        if len(nom)!=1 or len(v)!=5: raise ValueError(f"{g}: expected one nominal and four field PSFs")
        vals.extend((g,b,i,m-nom.iloc[0]) for i,m in v.items() if "field" in i)
    v=pd.DataFrame(vals,columns=["galaxy","branch","psf_id","delta"])
    bins=np.histogram_bin_edges(v.delta,bins=12)
    for b,col in C.items(): ax[2].hist(v.loc[v.branch==b,"delta"],bins=bins,histtype="step",lw=1.6,color=col,label=b)
    ax[2].set(xlabel="Shift from nominal PSF [mag]",ylabel="Count",title="Detector position"); ax[2].legend()
    name="FigA1" if f150 else "FigA2"; v.to_csv(figures/(name+".csv"),index=False)
    return save(fig,figures/(name+".pdf"))


def spectrum(results,figures,band):
    data=pd.read_csv(results/band/"spectra.csv")
    data=data[(data.galaxy=="NGC 1380") & data.k.between(.04,.25)]
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex="col",layout="constrained",gridspec_kw={"height_ratios":[3,1]})
    for j,r in enumerate(RINGS):
        a,bottom=axes[:,j]
        curves={}
        for branch in ("no_winsor","old","new"):
            f=data[(data.ring==r)&(data.branch==branch)].sort_values("k")
            if f.empty: raise ValueError(f"{band} {r}: missing {branch} spectrum")
            color=C.get(branch,"0.65"); line=L.get(branch,"0.6")
            a.errorbar(f.k,f.Pk,yerr=f.Pk_error,fmt=".",color=color,elinewidth=.5,ms=4,label=branch)
            a.plot(f.k,f.model,color=line,lw=1)
            if branch in C:
                # Descriptive one-sigma residual scatter over the fitted k range,
                # not an independently fitted confidence interval for P0.
                sd=float(np.std((f.Pk-f.model).to_numpy(),ddof=1))
                lo,hi=f.model.to_numpy()-sd,f.model.to_numpy()+sd
                a.fill_between(f.k,lo,hi,color=FC[branch],alpha=.22)
                a.plot(f.k,lo,ls="--",color=line,lw=.6)
                a.plot(f.k,hi,ls="--",color=line,lw=.6)
            bottom.plot(f.k,(f.Pk-f.model)/f.Pk_error,".-",ms=2,color=color)
            curves[branch]=f
        for old,new in zip(curves["old"].itertuples(),curves["new"].itertuples(),strict=True):
            if old.k!=new.k: raise ValueError("Spectrum frequency bins differ")
            a.annotate("",xy=(new.k,new.Pk),xytext=(old.k,old.Pk),arrowprops=dict(arrowstyle="->",color="black",lw=.4,mutation_scale=5))
        a.set(title=f"NGC 1380 · {r}",ylabel="Power"); bottom.set(xlabel="k [pixel⁻¹]",ylabel="Residual / SEM")
        bottom.axhline(0,color="0.5",lw=.6)
    axes[0,0].legend(fontsize=8); fig.suptitle(f"{band} · bands: ±1 residual SD over fitted k")
    return save(fig,figures/("FigA7.pdf" if band=="F150W" else "FigA8.pdf"))


def tail_shift(archive,results,figures):
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    frames=[]
    for i,band in enumerate(BANDS):
        rings=pd.read_csv(results/band/"rings.csv")
        ref=pd.read_csv(archive/band/STAGE[band]/"batch/aggregates/all_galaxies_fit_summary.csv")
        ref=ref[(ref.branch=="no_winsor") & np.isclose(ref.requested_kmin,.04)][["galaxy","ring","mbar"]].rename(columns={"mbar":"unlimited"})
        f=rings.merge(ref,on=["galaxy","ring"],validate="many_to_one")
        if len(f)!=56: raise ValueError(f"{band}: incomplete A3 sample")
        f["delta"]=f.mbar-f.unlimited; f["affected_pct"]=100*(f.n_tail_low+f.n_tail_high)/f.n_old
        frames.append(f[["galaxy","band","ring","branch","affected_pct","delta"]])
        for j,r in enumerate(RINGS):
            ax=axes[i,j]
            for g,rows in f[f.ring==r].groupby("galaxy"):
                pair=rows.set_index("branch")
                a=pair.loc["old"]; b=pair.loc["new"]
                ax.annotate("",xy=(b.affected_pct,b.delta),xytext=(a.affected_pct,a.delta),arrowprops=dict(arrowstyle="->",color="black",lw=.65))
                for key in C:
                    z=pair.loc[key]; ax.plot(z.affected_pct,z.delta,"o",ms=3,color=C[key])
                ax.annotate(g.split()[-1],(b.affected_pct,b.delta),xytext=(2,2),textcoords="offset points",fontsize=6)
            ax.axhline(0,color="0.6",lw=.6); ax.set(title=f"{band} · {r}",xlabel="Pixels beyond threshold [%]",ylabel="Δ magnitude vs unlimited [mag]")
    pd.concat(frames).to_csv(figures/"FigA3.csv",index=False)
    fig.suptitle("Blue: winsorised     Red: excluded")
    return save(fig,figures/"FigA3.pdf")


def full_histogram(root,archive,figures,g,num):
    fig,axes=plt.subplots(2,1,figsize=(8,7),layout="constrained")
    records=[]
    for ax,band in zip(axes,BANDS):
        s=manifest(archive,band,g,source=True)
        with inputs(root,archive,band,g) as z: lim=json.loads(z["metadata_json"].item())["normalized_full"]
        maskpath=relocated(archive,s["out_dir"])/(s["stem"]+"_sbf_catalog_mask_mcut.fits")
        with fits.open(maskpath) as mask, fits.open(relocated(archive,s["model_full_fits"])) as mod, fits.open(relocated(archive,s["signal_path"])) as sci:
            model=mod[0].data; image=sci["SCI"].data
            good=(mask[0].data==0)&np.isfinite(image)&np.isfinite(model)&(model>0)
            m=model[good].astype(float)
            raw=(image[good].astype(float)-s["signal_background_scalar"]-m).astype("float32")
            q=raw/np.sqrt(m)
        lo,hi=lim["lower"],lim["upper"]
        _,center,std=sigma_clipped_stats(q,sigma=3.5,maxiters=5)
        if len(q)!=lim["n_pixels"] or not np.allclose([center-3.5*std,center+3.5*std],[lo,hi],rtol=0,atol=2e-7):
            raise ValueError(f"{band} {g}: full-field limits differ from the measurement cache")
        edges=np.linspace(center-6*std,center+6*std,151)
        # Match the saved float32 image arithmetic for membership in both branches.
        q32=raw/np.sqrt(m.astype("float32")); keep=(q32>=lo)&(q32<=hi)
        for name,val,col in (("original Q",q,"0.55"),("old",np.clip(q32,lo,hi),"blue"),("new",q32[keep],"red")):
            counts=np.histogram(np.clip(val,edges[0],edges[-1]),bins=edges)[0]
            ax.stairs(counts,edges,color=col,lw=1.1,label=name)
            records.extend((band,name,float(a),float(b),int(n)) for a,b,n in zip(edges[:-1],edges[1:],counts))
        for sig in (3.,3.5,4.):
            _,med,sd=sigma_clipped_stats(q,sigma=sig,maxiters=5)
            for v in (med-sig*sd,med+sig*sd): ax.axvline(v,color="0.35",ls="--" if sig==3.5 else ":",lw=.6)
        ax.set(title=f"{g} · {band}: {100*(~keep).mean():.3f}% outside 3.5σ",xlabel="Normalised residual [√(MJy/sr)]",ylabel="Pixels",yscale="symlog")
        ax.legend()
    pd.DataFrame(records,columns=["band","branch","lower","upper","count"]).to_csv(figures/f"FigA{num}.csv",index=False)
    return save(fig,figures/f"FigA{num}.pdf")


def synthetic(root,archive,figures,cache):
    with inputs(root,archive,"F150W","NGC 3379") as z: psf=z["psfs"][0]
    ref=root/"materials/baseline/F150W/analysis/tables/go3055_synthetic_fft_trials.csv"
    trials=synthetic_trials(psf,ref,cache)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,col,title,truth in zip(axes,["P0_recovered","mbar_error_mag"],["Recovered P₀","Magnitude error [mag]"],[.9,0]):
        edges=np.histogram_bin_edges(trials[col],bins=10)
        for b,c in (("paper_fft","0.5"),*C.items()):
            ax.hist(trials.loc[trials.branch==b,col],bins=edges,histtype="step",color=c,label=b,lw=1.5)
        ax.axvline(truth,color="k",ls="--"); ax.set(xlabel=title,ylabel="Trials"); ax.legend(fontsize=8)
    trials.to_csv(figures/"FigA9.csv",index=False)
    return save(fig,figures/"FigA9.pdf")


def render_diagnostics(root,archive,results,figures,bands,cache):
    paths=[]
    for b in bands:
        for fn,args in [(montage,(root,archive,b,figures)),(spectrum,(results,figures,b)),(psf_check,(root,archive,results,figures,b))]:
            print(f"Diagnostics: {b} {fn.__name__}",flush=True)
            paths.append(fn(*args))
    if "F150W" in bands: paths.append(synthetic(root,archive,figures,cache))
    if set(bands)==set(BANDS):
        paths.append(tail_shift(archive,results,figures))
        for n,g in enumerate(("NGC 3379","NGC 1380","NGC 4486"),4):
            print(f"Full-frame histogram: {g}",flush=True)
            paths.append(full_histogram(root,archive,figures,g,n))
    return paths
