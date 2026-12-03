"""Losslessly crop current scientific residual montages; no resampling."""

from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
SOURCES = {
    "f150w": (
        "runs/F150W/analysis/figures/go3055_final_working_residuals.png",
        {
            "ngc1380": (29, 321, 812, 1104),
            "ngc3379": (29, 1207, 812, 1990),
            "ngc4486": (29, 2094, 812, 2877),
        },
    ),
    "f090w": (
        "runs/F090W/analysis/figures/go3055_f090w_final_working_residuals.png",
        {
            "ngc1380": (29, 320, 816, 1107),
            "ngc3379": (29, 1207, 816, 1994),
            "ngc4486": (29, 2094, 816, 2881),
        },
    ),
}

for band, (source, regions) in SOURCES.items():
    with Image.open(ROOT / source) as montage:
        for galaxy, box in regions.items():
            crop = montage.crop(box)
            target = OUT / f"resid_{galaxy}_{band}.png"
            crop.save(target)
            with Image.open(target) as saved:
                assert saved.size == crop.size
                assert saved.tobytes() == crop.tobytes()
            print(f"{target.relative_to(ROOT)}: {crop.width}x{crop.height}; {box}")
