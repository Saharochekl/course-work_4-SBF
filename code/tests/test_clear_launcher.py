"""Two-process rendezvous and 28-page typesetting checks. No science stages are invoked."""
from pathlib import Path
import csv
import os
import shutil
import sys
import tempfile
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def rendezvous(root,archive,reference,job,band,workers):
    other = "F090W" if band=="F150W" else "F150W"
    (job/band).write_text(str(os.getpid()))
    start=time.monotonic()
    while not (job/other).exists():
        if time.monotonic()-start>8:
            raise TimeoutError("Other filter did not start concurrently")
        time.sleep(.025)


def fail_one(root,archive,reference,job,band,workers):
    if band=="F090W":
        raise SystemExit(42)
    (job/"good").touch()


def example(root):
    from hardmask.inputs import BANDS, GALAXIES
    from hardmask.distance_tables import OLD, distance_tables
    from hardmask.assemble_pdf import FIGURES
    import math
    import pandas as pd
    from matplotlib.figure import Figure
    def values(i,j):
        mu=30+i*.041+j*.017
        err=.065+i*.001+j*.0003
        d=10**((mu-25)/5)
        return dict(mu=mu,mu_err=err,D=d,D_err=math.log(10)/5*d*err)
    results, dest = root/"test-inputs",root/"report"
    path=root/"materials/baseline/F150W/analysis/tables"
    path.mkdir(parents=True)
    records=[]
    for i,g in enumerate(GALAXIES):
        for j,(col,method) in enumerate(OLD.items()):
            v=values(i,j)
            if j in (1,2) and i%3==2:
                continue
            records.append(dict(galaxy=g,method=method,mu_mag=v["mu"],sigma_mu_total_mag=v["mu_err"],
                                distance_mpc=v["D"],sigma_distance_total_mpc=v["D_err"]))
    pd.DataFrame(records).to_csv(path/"go3055_final_distances_error_components.csv",index=False)
    for band in BANDS:
        rows=[dict(galaxy=g,branch=b,**values(i,list(OLD).index(band)+k)) for i,g in enumerate(GALAXIES)
              for k,b in enumerate(("old","new","clear"))]
        bd=results/band; bd.mkdir(parents=True)
        pd.DataFrame(rows[::-1]).to_csv(bd/"galaxies.csv",index=False)
    distance_tables(root,results,dest/"tables",with_clear=True)
    figs=dest/"figures"; figs.mkdir()
    fig=Figure(figsize=(3,1.3)); ax=fig.subplots()
    for i,c in enumerate(["blue","red","black"]):
        ax.plot([0,1],[i,i+.2],color=c)
    ax.set_title("SYNTHETIC LAYOUT FIXTURE")
    fig.savefig(figs/"Fig01.pdf")
    for k,_ in FIGURES[1:]:
        shutil.copyfile(figs/"Fig01.pdf",figs/("Fig"+k+".pdf"))
    return dest


class ClearLauncherTests(unittest.TestCase):
    def test_worker_overlap(self):
        from hardmask.clear_cli import run_parallel
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            run_parallel(d,d,d,d,1,target=rendezvous)
            self.assertNotEqual((d/"F090W").read_text(),(d/"F150W").read_text())

    def test_worker_failure_blocks_report(self):
        from hardmask.clear_cli import run_parallel
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            with self.assertRaisesRegex(RuntimeError,"F090W.*42"):
                run_parallel(d,d,d,d,1,target=fail_one)
            self.assertTrue((d/"good").exists())

    @unittest.skipUnless(all(shutil.which(x) for x in ("pdfinfo","pdftotext","xelatex")), "PDF tools required")
    def test_three_arm_tables_inside_pdf(self):
        from hardmask.clear_pdf import build_pdf, verify_pdf
        from hardmask.distance_tables import CLEAR_COLUMNS
        with tempfile.TemporaryDirectory() as t:
            dest=example(Path(t))
            pdf=build_pdf(dest)
            tab=dest/"tables"/"Table10.csv"
            with tab.open() as f:
                reader=csv.reader(f)
                self.assertEqual(tuple(next(reader)),CLEAR_COLUMNS)
                entries=list(reader)
            self.assertTrue(all(len(row)==10 for row in entries))
            self.assertEqual(entries[2][2:4],["",""])
            # Alter a displayed value to establish that readback catches a mismatched PDF.
            tab.write_text(tab.read_text().replace(entries[0][-1],"0 ± 0",1))
            with self.assertRaisesRegex(ValueError,"PDF cells differ"):
                verify_pdf(pdf,dest/"tables")

