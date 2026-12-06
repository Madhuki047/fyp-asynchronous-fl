"""Audit exact image duplicates within and across official PneumoniaMNIST splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def image_hashes(images: np.ndarray) -> list[str]:
    return [hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest() for image in images]


def audit(path: Path) -> dict:
    archive = np.load(path)
    hashes = {name: image_hashes(archive[f"{name}_images"]) for name in ("train", "val", "test")}
    within = {name: len(values) - len(set(values)) for name, values in hashes.items()}
    cross = {}
    names = list(hashes)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = set(hashes[left]).intersection(hashes[right])
            cross[f"{left}_vs_{right}"] = {"duplicate_images": len(overlap), "hashes": sorted(overlap)}
    return {
        "archive": str(path),
        "split_sizes": {name: len(values) for name, values in hashes.items()},
        "within_split_exact_duplicate_counts": within,
        "cross_split_exact_duplicates": cross,
        "method": "SHA-256 of raw contiguous image bytes; labels are not included in the image identity",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/medmnist/pneumoniamnist.npz"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "within_split_exact_duplicate_counts": result["within_split_exact_duplicate_counts"],
        "cross_split_duplicate_counts": {key: value["duplicate_images"] for key, value in result["cross_split_exact_duplicates"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()

