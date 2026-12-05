"""Rebuild the inspection PNGs from sdzig P6 output. Requires Pillow."""
import argparse
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    for stem in ("hd_eagle_512", "final_sample"):
        with Image.open(root / f"{stem}.ppm") as image:
            image.save(root / f"{stem}.png")

    grid = Image.new("RGB", (1024, 1024))
    for index, stem in enumerate(("p1_elephant", "p2_car", "p3_mountain", "final_sample")):
        with Image.open(root / f"{stem}.ppm") as image:
            grid.paste(image.resize((512, 512), Image.Resampling.BICUBIC),
                       (index % 2 * 512, index // 2 * 512))
    grid.save(root / "sample_grid.png")


if __name__ == "__main__":
    main()
