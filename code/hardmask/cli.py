"""CLI shared by the two GO-3055 entry points. No side effects on import."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import tempfile

from .inputs import BANDS, GALAXIES, cache_file, manifest, relocated, STAGE

ROOT=Path(__file__).resolve().parents[2]
PUBLIC_IDS={f"Fig{i:02}" for i in range(1,15)} | {f"FigA{i}" for i in range(1,10)} | {f"FigB{i}" for i in range(1,4)}


def default_archive(root):
    hdd=Path("/Volumes/saharochek/Science_work/runs")
    if hdd.is_dir(): return hdd
    return root.parents[1]/"science_works/SBF_new-gen/materials/article_archive/prior_project_snapshot/runs"


def check_inputs(root,archive,band,targets):
    for g in targets:
        r=manifest(archive,band,g)
        if r.get("candidate_branch")!="normalized_full_3p5" or r["candidate_limits"]["sigma"]!=3.5:
            raise ValueError(f"{g}: source branch differs from frozen article")
        for kind in ("inputs","expectation"): cache_file(root,archive,band,r,kind)
    for name in ("all_galaxies_fit_summary.csv","all_galaxies_clipping.csv"):
        if not (archive/band/STAGE[band]/"batch/aggregates"/name).is_file():
            raise FileNotFoundError(name)
    print(f"{band}: {len(targets)} result manifests + {2*len(targets)} input/expectation files found.")
    print("Archive (read only):",archive,flush=True)


def check_figure_inputs(archive, bands):
    """Fail before long calculations when the complete figure inputs are offline."""
    for band in bands:
        for g in GALAXIES:
            s=manifest(archive,band,g,source=True)
            paths=[relocated(archive,s["model_full_fits"])]
            if len(bands)==2 and g in ("NGC 3379","NGC 1380","NGC 4486"):
                paths += [relocated(archive,s["signal_path"]),
                          relocated(archive,s["out_dir"])/(s["stem"]+"_sbf_catalog_mask_mcut.fits")]
            for p in paths:
                if not p.is_file():
                    raise FileNotFoundError(f"Figure input: {p}. Mount HDD / pass --archive, "
                                            "or run --stage measure and --stage calibrate first.")


def write_json(path,doc):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


@contextmanager
def locked(base):
    base.mkdir(parents=True,exist_ok=True)
    with (base/".pipeline.lock").open("a+") as stream:
        print(f"Waiting for exclusive campaign access: {base}",flush=True)
        fcntl.flock(stream,fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(stream,fcntl.LOCK_UN)


def report(root,archive,results):
    from .plots import render_plots
    from .diagnostics import render_diagnostics
    from .distance_tables import distance_tables
    ready=[]
    for b in BANDS:
        bd=results/b
        if (bd/"calibrated.json").is_file() and (bd/"measured.json").is_file():
            calibration=json.loads((bd/"calibrated.json").read_text())
            measurement=json.loads((bd/"measured.json").read_text())
            if calibration["measurement_id"]!=measurement["id"]:
                raise RuntimeError(f"{b}: calibration is stale; repeat --stage calibrate")
            ready.append(b)
        elif (bd/"galaxies.csv").is_file():
            raise RuntimeError(f"{b}: stale or interrupted processing; complete this band before reporting")
    if not ready: raise ValueError("Report requires a complete 14-galaxy calibration in at least one band.")
    check_figure_inputs(archive,ready)
    tag=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    reports=results/"reports"; reports.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-",dir=reports) as temp:
        dest=Path(temp)/"report"; figs=dest/"figures"; figs.mkdir(parents=True)
        files=render_plots(root,results,figs)
        files+=render_diagnostics(root,archive,results,figs,ready,results/"diagnostic_cache")
        actual={p.stem for p in files}
        if len(ready)==2:
            wanted=PUBLIC_IDS
            distance_tables(root,results,dest/"tables")
        elif ready[0]=="F150W":
            wanted={"Fig"+x for x in ("01","02","03","06","07","08","B1","A1","A7","A9")}
        else:
            wanted={"Fig"+x for x in ("09","10","11","12","13","14","B2","A2","A8")}
        if actual!=wanted or len(files)!=len(actual) or any(p.stat().st_size==0 for p in files):
            raise RuntimeError(f"Figure inventory mismatch: got {sorted(actual)}, expected {sorted(wanted)}")
        doc=dict(bands=ready,complete=len(ready)==2,figures=sorted(actual),
                 tables=[10,11] if len(ready)==2 else [],generated_utc=tag,
                 runs={b:json.loads((results/b/"calibrated.json").read_text()) for b in ready})
        write_json(dest/"manifest.json",doc)
        final=reports/("_".join(ready)+"_"+tag);dest.rename(final)
    write_json(results/"latest_report.json",dict(path=str(final),**doc))
    print(f"Report: {final} ({len(actual)}/26 figures).",flush=True)
    if len(ready)==1: print("Joint figures and tables 10/11 will be added after the other band.")
    return final


def main(band, argv=None):
    if band not in BANDS: raise ValueError(band)
    p=argparse.ArgumentParser(description=f"GO-3055 {band}: reproduce winsorisation and measure hard exclusion")
    p.add_argument("--stage",choices=["all","preflight","control","measure","calibrate","report"],default="all",
        help="all: measure current filter, calibrate, then render all available bands")
    p.add_argument("--archive",type=Path,default=None,help="read-only runs/ directory containing F150W and F090W")
    p.add_argument("--output",type=Path,default=ROOT/"runs/hard-mask-3p5",help="separate campaign output on the Mac")
    p.add_argument("--workers",type=int,default=1,help="FFT workers (1 is conservative); galaxies run sequentially")
    p.add_argument("--galaxy",action="append",choices=GALAXIES,help="pilot for preflight/control/measure; repeatable")
    a=p.parse_args(argv)
    if a.workers<1: p.error("--workers must be at least one")
    if a.galaxy and a.stage not in ("control","measure","preflight"):
        p.error("A single galaxy is a pilot; select --stage measure, control or preflight")
    root=ROOT; archive=(a.archive or default_archive(root)).expanduser().resolve()
    out=a.output.expanduser().resolve()
    # Restrict generated products to a dedicated directory and protect BOTH frozen inputs and code.
    sources=[root/"materials",root/"texts",root/"code",root/"data",root/"astro_env",root/".git",
             root/"runs/F090W",root/"runs/F150W",archive]
    if any(out==d.resolve() or out.is_relative_to(d.resolve()) or d.resolve().is_relative_to(out) for d in sources):
        p.error(f"Output overlaps source data or project: {out}")
    targets=list(dict.fromkeys(a.galaxy or GALAXIES))
    if a.stage in ("preflight","control","measure","all"): check_inputs(root,archive,band,targets)
    if a.stage=="preflight": return
    os.environ.setdefault("MPLCONFIGDIR",str(out/".matplotlib"))
    os.environ.setdefault("MPLBACKEND","Agg")
    with locked(out):
        if a.stage=="all":
            check_figure_inputs(archive,[b for b in BANDS if b==band or (out/b/"calibrated.json").exists()])
        sub=out
        if a.galaxy: sub=out/"pilots"/("_".join(g.split()[-1] for g in sorted(targets)))
        bd=(sub/"verification/control"/band) if a.stage=="control" else (sub/band)
        bd.mkdir(parents=True,exist_ok=True)
        if a.stage in ("all","measure","control"):
            from .measure import measure_band
            # A failed rerun must never certify old files from a previous launch.
            for flag in ("measured.json","calibrated.json"): (bd/flag).unlink(missing_ok=True)
            measure_band(root,band,bd,archive,galaxies=targets,workers=a.workers,check_only=a.stage=="control")
            rid=datetime.now(timezone.utc).isoformat()
            write_json(bd/("control.json" if a.stage=="control" else "measured.json"),
                dict(id=rid,band=band,targets=targets,archive=str(archive),rule="Q within c ± 3.5 s, inclusive",
                     mode="old-only" if a.stage=="control" else "old+new",workers=a.workers))
            print("Measurement tables:",bd,flush=True)
        if a.stage in ("all","calibrate"):
            from .calibrate import calibrate_band
            path=bd/"measured.json"
            if not path.is_file(): raise ValueError(f"Missing completed measurement: {path}")
            info=json.loads(path.read_text())
            if set(info["targets"])!=set(GALAXIES) or info["mode"]!="old+new":
                raise ValueError("Calibration requires the paired observations of all 14 galaxies.")
            (bd/"calibrated.json").unlink(missing_ok=True)
            calibrate_band(root,band,bd)
            write_json(bd/"calibrated.json",dict(band=band,measurement_id=info["id"],calibrated_utc=datetime.now(timezone.utc).isoformat()))
            print("Calibration tables:",bd,flush=True)
        if a.stage in ("all","report"): report(root,archive,out)

