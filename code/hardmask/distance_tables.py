"""Tables 10/11: preserve the published five columns, append both new LOO fits."""
from pathlib import Path
import numpy as np
import pandas as pd

from .inputs import GALAXIES

OLD = {"TRGB":"trgb_paper4","F110W":"jensen_paper3_f110w","F160W":"jensen2015_f160w",
       "F150W":"this_work_f150w","F090W":"this_work_f090w"}
NEW = ("F090W", "F150W")


def rounded(value, error):
    if pd.isna(value) and pd.isna(error): return ""
    if not (np.isfinite(value) and np.isfinite(error) and error > 0):
        raise ValueError(f"Invalid value and uncertainty: {value}, {error}")
    digits = 1-int(np.floor(np.log10(error)))
    # Handle rounding across a power of ten (e.g. 0.0999 → 0.10).
    rounded_error=round(float(error),digits)
    digits=1-int(np.floor(np.log10(rounded_error)))
    places=max(0,digits)
    return f"{round(float(value),digits):.{places}f} ± {round(float(error),digits):.{places}f}"


CLEAR_COLUMNS = ("Galaxy", "TRGB", "F110W", "F160W", "F150W", "F150W 3.5s", "F150W_clear",
                 "F090W", "F090W 3.5s", "F090W_clear")


def distance_tables(root, results, dest, *, with_clear=False):
    src=Path(root)/"materials/baseline/F150W/analysis/tables/go3055_final_distances_error_components.csv"
    frozen=pd.read_csv(src).set_index(["galaxy","method"],verify_integrity=True)
    cats={}
    for b in NEW:
        f=pd.read_csv(Path(results)/b/"galaxies.csv").set_index(["galaxy","branch"],verify_integrity=True)
        branches = ("old", "new", "clear") if with_clear else ("old", "new")
        if set(f.index)!={(g,br) for g in GALAXIES for br in branches}:
            raise ValueError(f"{b}: expected 14 complete LOO results per branch {branches}")
        if with_clear:
            d = 10**((f.mu.to_numpy()-25)/5)
            if not (np.allclose(f.D,d,rtol=1e-10) and
                    np.allclose(f.D_err,np.log(10)/5*d*f.mu_err,rtol=1e-10)):
                raise ValueError(f"{b}: distance and modulus columns disagree")
        cats[b]=f
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    artifacts=[]
    for number,unit,vc,ec,x,e in [(10,"Mpc","distance_mpc","sigma_distance_total_mpc","D","D_err"),
                                  (11,"mag","mu_mag","sigma_mu_total_mag","mu","mu_err")]:
        records=[]; full=[]
        for g in GALAXIES:
            row={"Galaxy":g}; vals={}
            for name,key in OLD.items():
                pair=((np.nan,np.nan) if (g,key) not in frozen.index else
                      tuple(frozen.loc[(g,key),[vc,ec]].astype(float)))
                vals[name]=pair
            for b in NEW:
                old=cats[b].loc[(g,"old"),[x,e]].to_numpy(dtype=float)
                if not np.allclose(old,vals[b],atol=2e-5,rtol=0):
                    raise ValueError(f"Table {number} {g} {b}: original result does not close")
                vals[b+" 3.5s"]=tuple(cats[b].loc[(g,"new"),[x,e]].astype(float))
                if with_clear:
                    vals[b+"_clear"]=tuple(cats[b].loc[(g,"clear"),[x,e]].astype(float))
            if with_clear:
                vals = {name: vals[name] for name in CLEAR_COLUMNS[1:]}
            for name,(value,error) in vals.items():
                row[name]=rounded(value,error)
                full.append(dict(galaxy=g,column=name,value=value,sigma=error,unit=unit))
            records.append(row)
        tab=pd.DataFrame(records)
        prefix=dest/f"Table{number}"
        tab.to_csv(prefix.with_suffix(".csv"),index=False)
        pd.DataFrame(full).to_csv(dest/f"Table{number}_unrounded.csv",index=False)
        sep=r" \\"
        lines=[r"\begin{tabular}{l"+"r"*(len(tab.columns)-1)+"}",r"\hline",
               " & ".join(c.replace("_",r"\_") for c in tab.columns)+sep,r"\hline"]
        for row in records:
            lines.append(" & ".join([row["Galaxy"].replace(" ","~")]+[
                "$"+row[c].replace(" ± ",r"\pm ")+"$" if row[c] else r"\ldots" for c in tab.columns[1:]])+sep)
        prefix.with_suffix(".tex").write_text("\n".join(lines+[r"\hline",r"\end{tabular}",""]),encoding="utf-8")
        artifacts.append(prefix.with_suffix(".csv"))
    return artifacts
