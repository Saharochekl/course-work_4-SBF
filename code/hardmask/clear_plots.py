"""Three-way comparison using already calibrated old, hard-mask and clear measurements."""
from .plots import THREE, _render_plots


def render_plots(root, results, figures):
    """Write all 15 applicable single/joint science figures and their plotted CSVs.

    The three branches must contain the same galaxy IDs in each completed
    band's galaxies.csv. Fits are read separately per branch. No remeasurement
    or calibration is performed during rendering.
    """
    return _render_plots(root, results, figures, THREE)
