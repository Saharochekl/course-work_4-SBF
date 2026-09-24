# Frozen results used by the manuscripts

This is a byte-preserving snapshot of the existing F150W/F090W analysis tables
and the retained F150W recovery products. It replaces manuscript inputs under
`runs/`, which is now a local output directory rather than a release input.

No SBF measurements, fits, table values or figures were recomputed during the
release restructuring. These files document the earlier pipeline; they are
not outputs from the refactored command-line processor.

The scientific manuscripts read their table inputs from this directory.
New processing writes to `runs/` and does not refresh this frozen snapshot.
Update the publication tables only after a deliberate scientific comparison.
