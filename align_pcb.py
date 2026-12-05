"""Align rotated PCB images with their original images.

The rotated dataset is expected to use this layout:
    data/images/<defect>/<image>.jpg
    data/rotation/<defect>_rotation/<image>.jpg

Aligned images are written to output/aligned/<defect> and comparison images
are written to output/aligned_diff/<defect>.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument(
        "--defect",
        action="append",
        help="Only process this defect category; repeat for multiple categories.",
    )
    parser.add_argument(
        "--max-features", type=int, default=5000, help="Maximum ORB features per image."
    )
    return parser.parse_args()


def image_files(folder: Path) -> dict[str, Path]:
    return {
        path.stem: path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def estimate_transform(reference: np.ndarray, moving: np.ndarray, max_features: int) -> tuple[np.ndarray, int]:
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    moving_gray = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=max_features)
    reference_keypoints, reference_descriptors = orb.detectAndCompute(reference_gray, None)
    moving_keypoints, moving_descriptors = orb.detectAndCompute(moving_gray, None)
    if reference_descriptors is None or moving_descriptors is None:
        raise ValueError("could not find enough visual features")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(moving_descriptors, reference_descriptors, k=2)
    good_matches = [first for first, second in pairs if first.distance < 0.75 * second.distance]
    if len(good_matches) < 6:
        raise ValueError(f"only {len(good_matches)} reliable feature matches found")

    moving_points = np.float32([moving_keypoints[m.queryIdx].pt for m in good_matches])
    reference_points = np.float32([reference_keypoints[m.trainIdx].pt for m in good_matches])
    transform, inlier_mask = cv2.estimateAffinePartial2D(
        moving_points,
        reference_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=3000,
        confidence=0.99,
    )
    if transform is None or inlier_mask is None:
        raise ValueError("could not estimate an affine transform")

    inliers = int(inlier_mask.ravel().sum())
    if inliers < 6:
        raise ValueError(f"only {inliers} inlier matches found")
    return transform, inliers


def align_image(reference: np.ndarray, moving: np.ndarray, max_features: int) -> tuple[np.ndarray, int]:
    transform, inliers = estimate_transform(reference, moving, max_features)
    height, width = reference.shape[:2]
    aligned = cv2.warpAffine(
        moving,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return aligned, inliers


def write_difference(reference: np.ndarray, aligned: np.ndarray, path: Path) -> None:
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(reference_gray, aligned_gray)
    difference = cv2.normalize(difference, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(str(path), difference)


def process_category(
    category: str,
    data_root: Path,
    output_root: Path,
    max_features: int,
) -> list[dict[str, object]]:
    reference_dir = data_root / "images" / category
    moving_dir = data_root / "rotation" / f"{category}_rotation"
    references = image_files(reference_dir)
    moving_images = image_files(moving_dir)
    aligned_dir = output_root / "aligned" / category
    difference_dir = output_root / "aligned_diff" / category
    aligned_dir.mkdir(parents=True, exist_ok=True)
    difference_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    for stem, moving_path in sorted(moving_images.items()):
        result: dict[str, object] = {"category": category, "image": stem, "status": "failed"}
        reference_path = references.get(stem)
        if reference_path is None:
            result["error"] = "matching original image not found"
        else:
            reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
            moving = cv2.imread(str(moving_path), cv2.IMREAD_COLOR)
            if reference is None or moving is None:
                result["error"] = "image could not be read"
            else:
                try:
                    aligned, inliers = align_image(reference, moving, max_features)
                    output_path = aligned_dir / f"{stem}.png"
                    difference_path = difference_dir / f"{stem}_diff.png"
                    cv2.imwrite(str(output_path), aligned)
                    write_difference(reference, aligned, difference_path)
                    result.update(
                        status="aligned",
                        inliers=inliers,
                        output=str(output_path),
                        difference=str(difference_path),
                    )
                except ValueError as error:
                    result["error"] = str(error)
        results.append(result)
    return results


def main() -> None:
    args = parse_args()
    rotation_root = args.data_root / "rotation"
    categories = args.defect or sorted(
        path.name.removesuffix("_rotation")
        for path in rotation_root.glob("*_rotation")
        if path.is_dir()
    )
    if not categories:
        raise SystemExit(f"No rotation folders found in {rotation_root}")

    all_results = []
    for category in categories:
        all_results.extend(
            process_category(category, args.data_root, args.output_root, args.max_features)
        )

    report_path = args.output_root / "alignment_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    aligned_count = sum(result["status"] == "aligned" for result in all_results)
    print(f"Aligned {aligned_count}/{len(all_results)} images")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
