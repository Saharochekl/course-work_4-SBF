"""Resolve read-only campaign inputs after moving the original runs to an external drive."""
import json
from pathlib import Path

BANDS = ("F150W", "F090W")
GALAXIES = tuple("NGC " + s for s in "1380 1399 1404 1549 3379 4374 4406 4472 4486 4552 4621 4636 4649 4697".split())
STAGE = {"F150W": "spectra", "F090W": "final"}
SOURCE = {"F150W": "source/batch", "F090W": "source_batch"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def manifest(archive, band, galaxy, *, source=False):
    stage = SOURCE[band] if source else STAGE[band] + "/batch"
    p = Path(archive) / band / stage / (galaxy.replace(" ", "_") + "_result.json")
    record = read_json(p)
    if record.get("galaxy") != galaxy or record.get("status") != "ok":
        raise ValueError(f"{p}: invalid source result for {galaxy}")
    return record


def relocated(archive, text):
    # Released manifests store paths from the original machine. Never follow an
    # arbitrary absolute path in the JSON; select only the active data/runs root.
    tokens = Path(text).parts
    for part, parent in (("runs", Path(archive)), ("data", Path(archive).parent / "data")):
        if part in tokens:
            return parent.joinpath(*tokens[tokens.index(part) + 1:])
    raise ValueError(f"Unrecognised campaign path: {text}")


def cache_file(root, archive, band, record, kind="inputs"):
    field = {"inputs": "compact_cache", "expectation": "expectation_cache"}[kind]
    name = Path(record[field]).name
    sub = Path(band) / STAGE[band] / "cache" / kind / name
    for parent in (Path(root) / "runs", Path(archive)):
        path = parent / sub
        if path.is_file():
            return path
    raise FileNotFoundError(f"{name}: expected under runs/{sub.parent} or {archive}/{sub.parent}")

