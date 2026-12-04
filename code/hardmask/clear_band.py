"""Extend one completed hard-mask comparison with the archived no_winsor estimator."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .calibrate import ADOPTED, MODELS, calibrate_rows
from .inputs import BANDS, GALAXIES, read_json
from .measure import measure_band


VERSION = "clear-common-q32-original-window-v2"
TABLE_KEYS = {
    "rings": ("galaxy", "ring"),
    "frequency_windows": ("galaxy", "ring", "requested_kmin"),
    "psf_fits": ("galaxy", "ring", "requested_kmin", "psf_id"),
    "spectra": ("galaxy", "ring", "k"),
    "galaxies": ("galaxy",),
    "fits": ("model",),
    "loo_models": ("galaxy", "model"),
}
MEASURED = ("rings", "frequency_windows", "psf_fits", "spectra")
CALIBRATED = ("galaxies", "fits", "loo_models")
OLD_NEW = ("old", "new")


def _csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reference_state(ref, band):
    m, c = (read_json(ref / name) for name in ("measured.json", "calibrated.json"))
    if not (m.get("id") and c.get("calibrated_utc") and m["id"] == c.get("measurement_id")
            and m.get("band") == c.get("band") == band and m.get("mode") == "old+new"
            and sorted(m.get("targets", [])) == sorted(GALAXIES)):
        raise ValueError(f"{band}: incomplete or stale reference measurement/calibration")
    closure = _csv(ref / "calibration_closure.csv")
    if closure.empty or not closure["passed"].eq(True).all():
        raise ValueError(f"{band}: reference calibration closure failed")
    return {"band": band, "reference": str(ref.resolve()), "measurement_id": m["id"],
            "calibrated_utc": c["calibrated_utc"], "reference_hashes": {
                name: _sha(ref / name) for name in [*(f"{key}.csv" for key in TABLE_KEYS),
                "calibration_closure.csv", "measured.json", "calibrated.json"]}}


def _part(frame, table, band, branches):
    """Validate identities; omit the two duplicate diagnostic no_winsor spectra."""
    allowed = set(branches)
    if table == "spectra" and "old" in allowed:
        allowed.add("no_winsor")
    if set(frame["branch"]) - allowed or not frame["band"].eq(band).all():
        raise ValueError(f"{band}/{table}: unexpected band or branch")
    frame = frame[frame["branch"].isin(branches)]
    keys = list(TABLE_KEYS[table])
    if (set(frame["branch"]) != set(branches) or frame[keys].isna().any().any()
            or frame.duplicated(["branch", *keys]).any()):
        raise ValueError(f"{band}/{table}: missing or duplicate key")
    if "galaxy" in keys and set(frame["galaxy"]) != set(GALAXIES):
        raise ValueError(f"{band}/{table}: missing expected targets")
    if "ring" in keys and set(frame["ring"]) != {"inner", "outer"}:
        raise ValueError(f"{band}/{table}: wrong annuli")
    n = {"rings": 28, "frequency_windows": 84, "psf_fits": 420, "spectra": 28*79,
         "galaxies": 14, "fits": len(MODELS[band]), "loo_models": 14*len(MODELS[band])}[table]
    if not frame.groupby("branch").size().eq(n).all():
        raise ValueError(f"{band}/{table}: expected {n} rows per branch")
    if table in ("fits", "loo_models") and set(frame["model"]) != set(MODELS[band]):
        raise ValueError(f"{band}/{table}: unexpected calibration model list")
    if table == "galaxies" and not frame["model"].eq(ADOPTED[band]).all():
        raise ValueError(f"{band}/{table}: unexpected adopted model")
    return frame


def _merge_table(paired, clear, table, band):
    if set(paired.columns) != set(clear.columns):
        raise ValueError(f"{band}/{table}: schemas differ")
    combined = pd.concat([_part(paired, table, band, OLD_NEW),
                          _part(clear, table, band, ("clear",))], ignore_index=True)
    keys = list(TABLE_KEYS[table])
    arms = [combined[combined.branch.eq(key)].set_index(keys).sort_index()
            for key in ("old", "new", "clear")]
    if not all(arm.index.equals(arms[0].index) for arm in arms[1:]):
        raise ValueError(f"{band}/{table}: unmatched keys across branches")
    if table == "rings":
        old, new, unlimited = arms
        if (old["source_key"].isna().any()
                or not old.groupby(level="galaxy").source_key.nunique().eq(1).all()
                or not old["source_key"].equals(new["source_key"])
                or not old["source_key"].equals(unlimited["source_key"])
                or not old["n_use"].equals(unlimited["n_use"])
                or not unlimited[["n_excluded_low", "n_excluded_high"]].eq(0).all().all()
                or not combined.measurement_ok.eq(True).all()
                or not np.allclose(old["Pr"], unlimited["Pr"], rtol=2e-12, atol=1e-15)):
            raise ValueError(f"{band}: clear must share the original source key, window and P_r")
    if table == "spectra":
        if (not arms[0].Pk_count.equals(arms[2].Pk_count)
                or not np.allclose(arms[0].E, arms[2].E, rtol=2e-14, atol=1e-15, equal_nan=True)):
            raise ValueError(f"{band}: clear/old Fourier support or PSF expectation differs")
    return combined


def _validate_reuse(bd, state, archive):
    m, c = (read_json(bd / name) for name in ("measured.json", "calibrated.json"))
    if (m.get("version") != VERSION or m.get("reference_state") != state
            or m.get("archive") != str(archive)
            or not m.get("id") or m["id"] != c.get("measurement_id")):
        raise ValueError(f"{bd}: stale result; select a fresh comparison output directory")
    for names, marker in ((MEASURED + ("clear_archive_closure",), m), (CALIBRATED, c)):
        for name in names:
            if _sha(bd / f"{name}.csv") != marker["sha256"][name]:
                raise ValueError(f"{bd}/{name}.csv: checksum mismatch")


def run_band(root, archive, reference, results, band, workers=1):
    """Publish old/new/clear CSVs after full archive closure and clear-only calibration.

    Existing validated comparisons are reused; previous campaigns and the
    article archive are always inputs. This function owns only results/band.
    """
    root, archive, reference, results = (Path(p).resolve() for p in (root, archive, reference, results))
    if band not in BANDS or workers < 1:
        raise ValueError("Invalid band or FFT worker count")
    for p in (archive, reference, root/"materials", root/"code", root/"texts", root/"data",
              root/"runs/F150W", root/"runs/F090W", root/"astro_env", root/".git"):
        if results.is_relative_to(p) or p.is_relative_to(results):
            raise ValueError(f"Comparison output overlaps source: {p}")
    ref, bd = reference / band, results / band
    state = _reference_state(ref, band)
    if bd.exists():
        _validate_reuse(bd, state, archive)
        print(f"{band}: completed comparison verified", flush=True)
        return bd
    results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{band}-", dir=results) as tmp:
        stage = Path(tmp) / band
        stage.mkdir()
        clear = measure_band(root, band, stage, archive, workers=workers, clear_only=True)
        def save(table, frame):
            merged = _merge_table(_csv(ref / f"{table}.csv"), frame, table, band)
            merged.to_csv(stage / f"{table}.csv", index=False)
        for name in MEASURED:
            save(name, _csv(stage / f"{name}.csv"))
        closure = _csv(stage/"clear_archive_closure.csv")
        closure_keys = ["galaxy","ring","requested_kmin"]
        expected = _csv(stage/"frequency_windows.csv").query("branch == 'clear'")
        if (len(closure) != len(expected) or not closure["passed"].eq(True).all()
                or not closure.set_index(closure_keys).sort_index().index.equals(
                    expected.set_index(closure_keys).sort_index().index)):
            raise ValueError(f"{band}: incomplete clear/no_winsor closure")
        start = datetime.now(timezone.utc).isoformat()
        measured = dict(id=start, version=VERSION, band=band, targets=list(GALAXIES),
            mode="old+new+clear", archive=str(archive), reference_state=state,
            rule="clear: common pre-threshold Q32 on original annulus; float64 FFT, archived E(k) and P_r",
            archive_closure="Independent archival Q64 no_winsor and science Q32-Q64 audit; 28 annuli x 3 frequency windows",
            workers=workers,
            sha256={k: _sha(stage/f"{k}.csv") for k in (*MEASURED, "clear_archive_closure")})
        (stage/"measured.json").write_text(json.dumps(measured, indent=2)+"\n")
        gal, fits, loos = calibrate_rows(root, band, clear, ("clear",))
        for name, frame in zip(CALIBRATED, (gal, fits, loos), strict=True):
            save(name, frame)
        if state != _reference_state(ref, band):
            raise RuntimeError(f"{band}: reference changed during comparison")
        calibrated = dict(band=band, version=VERSION, measurement_id=start,
            reference_measurement_id=state["measurement_id"], calibrated_utc=datetime.now(timezone.utc).isoformat(),
            sha256={k: _sha(stage/f"{k}.csv") for k in CALIBRATED})
        (stage/"calibrated.json").write_text(json.dumps(calibrated, indent=2)+"\n")
        stage.rename(bd)
    return bd
