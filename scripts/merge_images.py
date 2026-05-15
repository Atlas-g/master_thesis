"""Merge three pose images horizontally."""

import argparse
from pathlib import Path
from typing import List

from PIL import Image


def merge_three_pngs(img_paths: List[Path], output_path: Path) -> None:
    if len(img_paths) != 3:
        raise ValueError("Exactly 3 image paths are required.")

    imgs = [Image.open(path).convert("RGBA") for path in img_paths]
    total_width = sum(image.width for image in imgs)
    max_height = max(image.height for image in imgs)
    merged = Image.new("RGBA", (total_width, max_height), (0, 0, 0, 0))

    x_offset = 0
    for image in imgs:
        merged.paste(image, (x_offset, 0))
        x_offset += image.width

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(output_path)
    print(f"Saved merged image to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge exactly three PNG images side by side.")
    parser.add_argument("images", nargs=3, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    merge_three_pngs(args.images, args.out)


if __name__ == "__main__":
    main()
