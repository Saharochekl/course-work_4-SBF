"""Concurrent two-filter clear run and a single, transactional three-treatment report."""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import traceback

from .cli import ROOT, PUBLIC_IDS, check_inputs as check_band_inputs, default_archive, write_json
from .inputs import BANDS, GALAXIES, read_json

PDF_NAME = "GO3055_clear_comparison.pdf"
CAMPAIGN = ROOT/"runs"/"clear-comparison"
REFERENCE = ROOT/"runs"/"hard-mask-3p5"


def numeric_environment():
    # Applied before numpy/scipy are first imported in the parent and spawned children.
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"


@contextmanager
def lock_file(path, *, shared=False):
    mode = "rb" if shared else "a+b"
    with path.open(mode) as stream:
        try:
            fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another campaign is using {path}; retry once it has finished.") from exc
        yield


def preflight(root, archive, reference):
    from .clear_diagnostics import check_inputs as check_diagnostics
    for tool in ("xelatex", "pdfinfo", "pdftotext", "pdftocairo"):
        if not shutil.which(tool):
            raise FileNotFoundError(f"Missing PDF tool: {tool}")
    source = read_json(reference/"latest_report.json")
    # Prefer the directory recorded by the campaign; allow relocation of the entire project.
    prior_report = reference/"reports"/Path(source["path"]).name
    manifest = read_json(prior_report/"manifest.json")
    if (not manifest["complete"] or set(manifest["bands"]) != set(BANDS)
            or set(manifest["figures"]) != PUBLIC_IDS or set(manifest["tables"]) != {10,11}):
        raise ValueError(f"{prior_report}: expected the completed two-band reference report")
    for band in BANDS:
        check_band_inputs(root,archive,band,GALAXIES)
        ref = reference/band
        m, c = read_json(ref/"measured.json"), read_json(ref/"calibrated.json")
        if (m["mode"] != "old+new" or set(m["targets"]) != set(GALAXIES)
                or m["id"] != c["measurement_id"] or c != manifest["runs"][band]):
            raise ValueError(f"{band}: reference measurements/calibration/report are out of sync")
        for stem in ("rings","spectra","frequency_windows","psf_fits","galaxies","loo_models","fits","calibration_closure"):
            if not (ref/(stem+".csv")).is_file():
                raise FileNotFoundError(ref/(stem+".csv"))
    check_diagnostics(root, archive, prior_report)
    return prior_report, manifest["runs"]


class _Log:
    def __init__(self, file, console, label):
        self.file, self.console, self.label = file, console, label
        self.partial = ""

    def write(self, text):
        self.file.write(text)
        self.file.flush()
        self.partial += text
        while "\n" in self.partial:
            line, self.partial = self.partial.split("\n",1)
            self.console.write(f"[{self.label}] {line}\n")
            self.console.flush()
        return len(text)

    def flush(self):
        self.file.flush()
        self.console.flush()


def worker(root,archive,reference,job,band,fft_workers):
    # The parent handles Ctrl-C, then terminates and joins both children.
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    os.environ["MPLCONFIGDIR"] = str(job/".mpl"/band)
    numeric_environment()
    with (job/"logs"/(band+".log")).open("a",encoding="utf-8") as file:
        stdout = _Log(file,sys.stdout,band)
        stderr = _Log(file,sys.stderr,band)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                from .clear_band import run_band
                print(f"Start {datetime.now(timezone.utc).isoformat()}",flush=True)
                run_band(root,archive,reference,job,band,workers=fft_workers)
                print("Band complete.",flush=True)
            except Exception:
                traceback.print_exc()
                raise SystemExit(1)


def run_parallel(root,archive,reference,job,fft_workers,*,target=worker):
    """Two independent processes; join before the first call to the report renderer."""
    ctx = mp.get_context("spawn")
    procs = []
    try:
        for band in BANDS:
            p = ctx.Process(name=band,target=target,args=(root,archive,reference,job,band,fft_workers))
            p.start()
            procs.append(p)
            print(f"{band}: PID {p.pid}; log: {job/'logs'/(band+'.log')}",flush=True)
        for p in procs:
            p.join()
        failed = {p.name:p.exitcode for p in procs if p.exitcode != 0}
        if failed:
            raise RuntimeError(f"Band failure(s): {failed}. Logs: {job/'logs'}")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join()


def publish(job,root,archive,reference_report,reference_runs):
    from .clear_plots import render_plots
    from .clear_diagnostics import render_diagnostics
    from .clear_pdf import build_pdf, verify_pdf
    from .distance_tables import distance_tables
    states = {}
    for band in BANDS:
        m, c = read_json(job/band/"measured.json"), read_json(job/band/"calibrated.json")
        if (m["mode"] != "old+new+clear" or m["id"] != c["measurement_id"]
                or c["reference_measurement_id"] != reference_runs[band]["measurement_id"]):
            raise RuntimeError(f"{band}: three-treatment run markers disagree")
        states[band] = c
    report = job/"report"
    if report.exists():
        manifest = read_json(report/"manifest.json")
        if manifest["runs"] != states or not manifest["complete"]:
            raise ValueError(f"Existing report is stale: {report}")
        verify_pdf(report/PDF_NAME, report/"tables")
        return report/PDF_NAME
    with tempfile.TemporaryDirectory(prefix=".report-",dir=job) as work:
        dest=Path(work)/"report"
        figs=dest/"figures"; figs.mkdir(parents=True)
        made=render_plots(root,job,figs)
        made+=render_diagnostics(root,archive,job,figs,BANDS,job/"diagnostic_cache",reference=reference_report)
        if ({p.stem for p in made} != PUBLIC_IDS or len(made) != len(PUBLIC_IDS)
                or any(not p.is_file() or not p.stat().st_size for p in made)):
            raise ValueError("Incomplete figure inventory; see generated figure diagnostics.")
        distance_tables(root,job,dest/"tables",with_clear=True)
        build_pdf(dest)
        write_json(dest/"manifest.json",dict(complete=True,bands=list(BANDS),branches=["old","new","clear"],
                   figures=sorted(PUBLIC_IDS),tables=[10,11],runs=states,reference_runs=reference_runs))
        dest.rename(report)
    return report/PDF_NAME


def main(argv=None):
    p=argparse.ArgumentParser(description="GO-3055: run F150W + F090W clear in parallel; publish one 3-mode atlas")
    p.add_argument("--archive",type=Path,help="read-only archive runs directory (default: mounted HDD or local snapshot)")
    p.add_argument("--fft-workers",type=int,default=1,help="FFT threads in EACH of the two band processes")
    opts=p.add_mutually_exclusive_group()
    opts.add_argument("--check",action="store_true",help="verify local inputs and report dependencies only")
    opts.add_argument("--resume",action="store_true",help="continue the latest job; verify and reuse completed bands")
    a=p.parse_args(argv)
    if a.fft_workers<1: p.error("--fft-workers must be positive")
    numeric_environment()
    archive=(a.archive or default_archive(ROOT)).expanduser().resolve()
    reference=REFERENCE
    # Matplotlib can create a font cache on import even during the read-only preflight.
    with tempfile.TemporaryDirectory(prefix="sbf-clear-mpl-") as mpl, lock_file(reference/".pipeline.lock",shared=True):
        os.environ["MPLCONFIGDIR"] = mpl
        ref_report, ref_runs = preflight(ROOT,archive,reference)
        if a.check:
            print("Ready: F150W + F090W, reference tables and offline report inputs. No measurements started.")
            return
        CAMPAIGN.mkdir(parents=True,exist_ok=True)
        with lock_file(CAMPAIGN/".launch.lock"):
            jobs=CAMPAIGN/"jobs"; jobs.mkdir(exist_ok=True)
            job_info=dict(reference_runs=ref_runs,reference_report=ref_report.name)
            if a.resume:
                marker=CAMPAIGN/"last_job.json"
                if not marker.exists(): p.error("No job to resume; start without --resume")
                job=jobs/read_json(marker)["job"]
                if read_json(job/"job.json")!=job_info:
                    p.error("Reference data changed since the previous launch. Start a fresh run.")
            else:
                job=jobs/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                job.mkdir()
                write_json(job/"job.json",job_info)
                write_json(CAMPAIGN/"last_job.json",dict(job=job.name))
            (job/"logs").mkdir(exist_ok=True)
            print(f"Run: {job}",flush=True)
            run_parallel(ROOT,archive,reference,job,a.fft_workers)
            print("Both bands complete; building 26 figures and tables 10/11.",flush=True)
            pdf=publish(job,ROOT,archive,ref_report,ref_runs)
            latest=CAMPAIGN/".latest-pdf.tmp"
            latest.unlink(missing_ok=True)
            latest.symlink_to(pdf.relative_to(CAMPAIGN))
            latest.replace(CAMPAIGN/PDF_NAME)
            write_json(CAMPAIGN/"latest_report.json",dict(complete=True,path=str(pdf.parent),pdf=str(pdf),job=job.name))
            print(f"PDF: {CAMPAIGN/PDF_NAME}\nRun products: {job}",flush=True)

