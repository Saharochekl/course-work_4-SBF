#!/usr/bin/env python3
"""Рисунок модулей и остатков / Distance moduli and residuals for the article.

Read the completed baseline tables; preserve their measurements and errors.
Run from code/: py legacy/figures/build_distance_recovery_residuals.py
"""

from pathlib import Path

import matplotlib

# This file exports figures directly; its renderer also works without a GUI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "texts/paper_work/materials/pasa/short/distance_recovery_residuals.pdf"
PREVIEW = ROOT / "texts/paper_work/build/review_2026-10-24/distance_recovery_residuals.png"
# PASA's 515-TeX-point text width gives final-size labels at the journal width.
WIDTH = 515 / 72.27
# Environment colours and shapes follow the other manuscript figures.
GROUPS = {
    "Fornax": ("#d62728", "s"),
    "Virgo region": ("#2463c5", "o"),
    "Other": ("#62626b", "^"),
}


def read_distances():
    """Читаем принятые LOO-модели / Load the adopted saved LOO predictions."""
    base = ROOT / "materials/baseline"
    sources = {
        "F150W": base / "F150W/analysis/tables/go3055_leave_one_out_distances.csv",
        "F090W": base / "F090W/analysis/tables/go3055_f090w_distance_error_budget.csv",
    }
    frames = {}
    for band, path in sources.items():
        frame = pd.read_csv(path)
        model = "constant" if band == "F150W" else "linear"
        frame = frame.loc[frame.model.eq(model)].copy()
        frame = frame.rename(columns={
            "mu_sbf_loo": "mu_sbf",
            "sigma_mu_sbf_internal": "sigma_internal",
            "sigma_mu_internal": "sigma_internal",
            "sigma_validation_residual_internal": "sigma_validation",
            "sigma_delta_validation": "sigma_validation",
        })
        frame["environment"] = frame.environment.replace({"Virgo": "Virgo region"})
        # These checks protect the figure's sample and residual-sign convention.
        assert len(frame) == 14 and frame.galaxy.is_unique
        assert frame.environment.isin(GROUPS).all()
        np.testing.assert_allclose(
            frame.mu_sbf - frame.mu_trgb, frame.delta_mu_sbf_minus_trgb, atol=1e-12
        )
        frames[band] = frame.sort_values("mu_trgb")
    assert set(frames["F150W"].galaxy) == set(frames["F090W"].galaxy)
    return sources, frames


def draw_points(ax, frame, value, error):
    """Показываем данные с сохранёнными ошибками / Plot the saved error bars."""
    for group, (colour, marker) in GROUPS.items():
        part = frame.loc[frame.environment.eq(group)]
        ax.errorbar(
            part.mu_trgb, part[value], xerr=part.sigma_mu_trgb, yerr=part[error],
            fmt=marker, ms=4.7, color=colour, mec="white", mew=0.35,
            capsize=2, elinewidth=0.8, zorder=4,
        )
    ax.grid(color="0.91", linewidth=0.45)
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)


def label_galaxies(fig, ax, frame, value):
    """Разводим подписи в экранных координатах / Place labels around the points."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    positions = ax.transData.transform(frame[["mu_trgb", value]].to_numpy())
    # Point-sized boxes protect data markers; text boxes protect earlier labels.
    occupied = [Bbox.from_bounds(x - 5, y - 5, 10, 10) for x, y in positions]
    offsets = [
        (sx * dx, sy * dy)
        for dx, dy in ((5, 5), (5, 13), (18, 5), (18, 16), (5, 27), (34, 5), (34, 24), (5, 40))
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1))
    ]
    for row in frame.itertuples(index=False):
        label = ax.annotate(
            row.galaxy.removeprefix("NGC "), (row.mu_trgb, getattr(row, value)),
            xytext=(5, 5), textcoords="offset points", fontsize=8, zorder=6,
            bbox={"fc": "white", "ec": "none", "alpha": 0.88, "pad": 0.3},
            arrowprops={"arrowstyle": "-", "color": "0.60", "lw": 0.45},
        )
        candidates = []
        for dx, dy in offsets:
            label.set_position((dx, dy))
            label.set_ha("left" if dx > 0 else "right")
            label.set_va("bottom" if dy > 0 else "top")
            label.update_positions(renderer)
            box = Text.get_window_extent(label, renderer).expanded(1.07, 1.12)
            outside = not (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1))
            collisions = sum(box.overlaps(other) for other in occupied)
            candidates.append((10000 * outside + 1000 * collisions + np.hypot(dx, dy), dx, dy, box))
        _, dx, dy, box = min(candidates, key=lambda item: item[0])
        label.set_position((dx, dy))
        label.set_ha("left" if dx > 0 else "right")
        label.set_va("bottom" if dy > 0 else "top")
        occupied.append(box)


def build_figure(frames):
    """Сверху модули, снизу разности / Compare moduli and their signed residuals."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 10, "axes.linewidth": 0.8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 6.1), sharex="col", sharey="row",
        gridspec_kw={"height_ratios": [1.2, 1]},
    )
    # Common limits and ticks let the two filters be compared at equal scale.
    all_points = pd.concat(frames.values())
    lower = min((all_points.mu_trgb - all_points.sigma_mu_trgb).min(),
                (all_points.mu_sbf - all_points.sigma_internal).min()) - 0.12
    upper = max((all_points.mu_trgb + all_points.sigma_mu_trgb).max(),
                (all_points.mu_sbf + all_points.sigma_internal).max()) + 0.12
    residual_limit = (all_points.delta_mu_sbf_minus_trgb.abs() + all_points.sigma_validation).max() + 0.06
    for column, (band, frame) in enumerate(frames.items()):
        top, bottom = axes[:, column]
        draw_points(top, frame, "mu_sbf", "sigma_internal")
        top.plot([lower, upper], [lower, upper], "--", color="0.35", lw=0.9, zorder=2)
        model = "constant calibration" if band == "F150W" else "linear calibration"
        top.set(title=f"{band}: {model}", xlim=(lower, upper), ylim=(lower, upper))
        top.yaxis.set_major_locator(MultipleLocator(0.4))
        top.yaxis.set_minor_locator(MultipleLocator(0.1))
        draw_points(bottom, frame, "delta_mu_sbf_minus_trgb", "sigma_validation")
        bottom.axhline(0, color="0.35", ls="--", lw=0.9, zorder=2)
        bottom.set(ylim=(-residual_limit, residual_limit), xlabel=r"$\mu_{\rm TRGB}$ [mag]")
        bottom.xaxis.set_major_locator(MultipleLocator(0.4))
        bottom.xaxis.set_minor_locator(MultipleLocator(0.1))
        bottom.yaxis.set_major_locator(MultipleLocator(0.1))
        bottom.yaxis.set_minor_locator(MultipleLocator(0.05))
    axes[0, 0].set_ylabel(r"$\mu_{\rm SBF}^{\rm LOO}$ [mag]")
    axes[1, 0].set_ylabel(r"$\mu_{\rm SBF}^{\rm LOO}-\mu_{\rm TRGB}$ [mag]")
    handles = [Line2D([], [], color=colour, marker=marker, ls="", ms=4.7, label=group)
               for group, (colour, marker) in GROUPS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.94, bottom=0.11, wspace=0.10, hspace=0.07)
    for column, frame in enumerate(frames.values()):
        label_galaxies(fig, axes[0, column], frame, "mu_sbf")
        label_galaxies(fig, axes[1, column], frame, "delta_mu_sbf_minus_trgb")
    return fig


def main():
    """Сохраняем только рисунок и превью / Write the figure and its review preview."""
    sources, frames = read_distances()
    original_bytes = {path: path.read_bytes() for path in sources.values()}
    figure = build_figure(frames)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT)
    figure.savefig(PREVIEW, dpi=200)
    plt.close(figure)
    assert all(path.read_bytes() == content for path, content in original_bytes.items())
    print(OUTPUT.relative_to(ROOT))
    print(PREVIEW.relative_to(ROOT))


if __name__ == "__main__":
    main()
