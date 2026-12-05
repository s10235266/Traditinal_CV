"""Align rotated PCB targets to clean templates, detect defects, and map boxes back."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

from align_pcb import estimate_transform
from find_defect import (
    calculate_xor,
    classify_colors,
    clean_difference,
    draw_defects,
    extract_defects,
)
from run_all_tests import (
    box_iou,
    draw_ground_truth,
    evaluate_centers_inside_ground_truth,
    evaluate_detections,
    load_ground_truth_boxes,
)


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BOARD_ID_PATTERN = re.compile(r"^(\d{2})_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "output" / "aligned_detection_temp")
    parser.add_argument(
        "--category",
        action="append",
        help="Only process this defect category; repeat for multiple categories.",
    )
    parser.add_argument("--limit", type=int, help="Maximum number of images, for a quick test.")
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="IoU threshold used to count true positives (default: 0.5).",
    )
    parser.add_argument(
        "--edge-margin",
        type=int,
        default=1,
        help=(
            "Ignore detections whose boxes enter this many pixels from the aligned "
            "image edge; 0 disables edge filtering (default: 0)."
        ),
    )
    return parser.parse_args()


def transform_box(box: dict, inverse_transform: np.ndarray, image_shape: tuple[int, ...]) -> dict:
    """Map all four aligned-box corners to an axis-aligned box on the input image."""
    x, y = box["x"], box["y"]
    right, bottom = x + box["width"], y + box["height"]
    corners = np.array(
        [[[x, y], [right, y], [right, bottom], [x, bottom]]], dtype=np.float32
    )
    mapped = cv2.transform(corners, inverse_transform)[0]
    height, width = image_shape[:2]
    left = max(0, int(np.floor(mapped[:, 0].min())))
    top = max(0, int(np.floor(mapped[:, 1].min())))
    right = min(width, int(np.ceil(mapped[:, 0].max())))
    bottom = min(height, int(np.ceil(mapped[:, 1].max())))
    if right <= left or bottom <= top:
        return {**box, "x": left, "y": top, "width": 0, "height": 0}
    return {
        **box,
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
        "aligned_box": {key: box[key] for key in ("x", "y", "width", "height")},
    }


def draw_boxes(
    image: np.ndarray,
    boxes: list[dict],
    color: tuple[int, int, int],
    prefix: str,
    iou_values: list[float] | None = None,
) -> np.ndarray:
    result = image.copy()
    for index, box in enumerate(boxes, start=1):
        x, y = int(box["x"]), int(box["y"])
        right = x + int(box["width"])
        bottom = y + int(box["height"])
        cv2.rectangle(result, (x, y), (right, bottom), color, 2)
        label = f"{prefix} {index}"
        if iou_values is not None:
            label += f" IoU={iou_values[index - 1]:.2f}"
        text_y = bottom + 18 if bottom + 18 < result.shape[0] else max(y - 5, 16)
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            result,
            (x, text_y - text_height - baseline),
            (x + text_width, text_y + baseline),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            result,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return result


def write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def filter_edge_detections(
    boxes: list[dict], image_width: int, image_height: int, edge_margin: int
) -> tuple[list[dict], list[dict]]:
    if edge_margin < 0:
        raise ValueError("edge_margin must not be negative")
    if edge_margin == 0:
        return boxes, []

    accepted = []
    ignored = []
    for box in boxes:
        near_edge = (
            box["x"] < edge_margin
            or box["y"] < edge_margin
            or box["x"] + box["width"] > image_width - edge_margin
            or box["y"] + box["height"] > image_height - edge_margin
        )
        (ignored if near_edge else accepted).append(box)
    return accepted, ignored


def process_image(
    template_path: Path,
    target_path: Path,
    annotation_path: Path,
    output_dir: Path,
    max_features: int,
    iou_threshold: float,
    edge_margin: int,
) -> dict:
    template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    target = cv2.imread(str(target_path), cv2.IMREAD_COLOR)
    if template is None or target is None:
        raise ValueError("Template or target image could not be read")

    transform, inliers = estimate_transform(template, target, max_features)
    template_height, template_width = template.shape[:2]
    aligned = cv2.warpAffine(
        target,
        transform,
        (template_width, template_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_pixels = cv2.warpAffine(
        np.full(target.shape[:2], 255, dtype=np.uint8),
        transform,
        (template_width, template_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0

    difference = calculate_xor(classify_colors(template), classify_colors(aligned))
    difference[~valid_pixels] = 0
    cleaned_difference = clean_difference(difference)
    cleaned_difference[~valid_pixels] = 0
    raw_boxes = extract_defects(cleaned_difference)
    aligned_boxes = []
    for box in raw_boxes:
        left = max(0, box["x"])
        top = max(0, box["y"])
        right = min(template_width, box["x"] + box["width"])
        bottom = min(template_height, box["y"] + box["height"])
        if right > left and bottom > top:
            aligned_boxes.append(
                {
                    **box,
                    "x": left,
                    "y": top,
                    "width": right - left,
                    "height": bottom - top,
                }
            )

    aligned_boxes, ignored_edge_boxes = filter_edge_detections(
        aligned_boxes, template_width, template_height, edge_margin
    )

    inverse_transform = cv2.invertAffineTransform(transform)
    original_boxes = [
        transform_box(box, inverse_transform, target.shape)
        for box in aligned_boxes
    ]
    original_boxes = [box for box in original_boxes if box["width"] > 0 and box["height"] > 0]

    ground_truth = load_ground_truth_boxes(annotation_path)
    iou_metrics = evaluate_detections(aligned_boxes, ground_truth, iou_threshold)
    center_metrics = evaluate_centers_inside_ground_truth(aligned_boxes, ground_truth)
    original_ground_truth = [
        transform_box(box, inverse_transform, target.shape)
        for box in ground_truth
    ]
    original_ground_truth = [
        box for box in original_ground_truth if box["width"] > 0 and box["height"] > 0
    ]
    aligned_ious = [
        max((box_iou(box, truth) for truth in ground_truth), default=0.0)
        for box in aligned_boxes
    ]
    original_ious = [
        max((box_iou(box, truth) for truth in original_ground_truth), default=0.0)
        for box in original_boxes
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_result = draw_ground_truth(aligned, ground_truth)
    aligned_result = draw_boxes(
        aligned_result, aligned_boxes, (0, 0, 255), "Defect", aligned_ious
    )
    original_result = draw_ground_truth(target, original_ground_truth)
    original_result = draw_boxes(
        original_result, original_boxes, (0, 0, 255), "Defect", original_ious
    )
    write_image(output_dir / "aligned_target.png", aligned)
    write_image(output_dir / "difference.png", cleaned_difference)
    write_image(output_dir / "aligned_detections.png", aligned_result)
    write_image(output_dir / "original_detections.png", original_result)

    return {
        "status": "ok",
        "template": str(template_path),
        "target": str(target_path),
        "annotation": str(annotation_path),
        "output_dir": str(output_dir),
        "inliers": inliers,
        "transform_target_to_template": transform.tolist(),
        "detections": len(original_boxes),
        "ignored_edge_detections": len(ignored_edge_boxes),
        "edge_margin": edge_margin,
        "ignored_edge_boxes": ignored_edge_boxes,
        "ground_truth_count": len(ground_truth),
        "iou_metrics": iou_metrics,
        "center_in_gt_metrics": center_metrics,
        "aligned_boxes": aligned_boxes,
        "aligned_best_iou_per_detection": aligned_ious,
        "original_image_boxes": original_boxes,
        "original_best_iou_per_detection": original_ious,
        "ground_truth_boxes_aligned": ground_truth,
        "ground_truth_boxes_original": original_ground_truth,
    }


def aggregate_metrics(results: list[dict], metric_name: str) -> dict:
    successful = [
        result
        for result in results
        if result["status"] == "ok" and metric_name in result
    ]
    metric_values = [result[metric_name] for result in successful]
    tp = sum(metrics["TP"] for metrics in metric_values)
    fp = sum(metrics["FP"] for metrics in metric_values)
    fn = sum(metrics["FN"] for metrics in metric_values)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "evaluated_cases": len(successful),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def write_metrics_csv(path: Path, overall: dict, by_category: dict, iou_threshold: float) -> None:
    fields = (
        "scope",
        "matching_rule",
        "iou_threshold",
        "evaluated_cases",
        "TP",
        "FP",
        "FN",
        "TN",
        "precision",
        "recall",
        "f1",
    )
    rows = []
    for rule_name, metrics in overall.items():
        rows.append(("overall", rule_name, metrics))
    for category, metrics_by_rule in sorted(by_category.items()):
        for rule_name, metrics in metrics_by_rule.items():
            rows.append((category, rule_name, metrics))

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for scope, rule_name, metrics in rows:
            writer.writerow(
                {
                    "scope": scope,
                    "matching_rule": rule_name,
                    "iou_threshold": iou_threshold if rule_name == "IoU" else "N/A",
                    **metrics,
                    "TN": "N/A",
                }
            )


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    rotation_root = data_root / "rotation"
    template_dir = data_root / "PCB_USED"
    categories = args.category or sorted(
        path.name.removesuffix("_rotation")
        for path in rotation_root.glob("*_rotation")
        if path.is_dir()
    )
    if not categories:
        raise SystemExit(f"No *_rotation directories found under {rotation_root}")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer")
    if args.edge_margin < 0:
        raise SystemExit("--edge-margin must not be negative")
    if not 0 <= args.iou_threshold <= 1:
        raise SystemExit("--iou-threshold must be between 0 and 1")

    targets = []
    for category in categories:
        category_dir = rotation_root / f"{category}_rotation"
        if not category_dir.is_dir():
            raise SystemExit(f"Rotation category not found: {category_dir}")
        targets.extend(
            (category, path)
            for path in sorted(category_dir.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    if args.limit is not None:
        targets = targets[: args.limit]

    results = []
    for index, (category, target_path) in enumerate(targets, start=1):
        match = BOARD_ID_PATTERN.match(target_path.stem)
        result = {"category": category, "image": target_path.name, "status": "failed"}
        if match is None:
            result["error"] = "Target filename must start with a two-digit board ID and underscore"
        else:
            template_candidates = [
                path for path in template_dir.glob(f"{match.group(1)}.*")
                if path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if not template_candidates:
                result["error"] = f"No clean template found for board {match.group(1)}"
            else:
                output_dir = output_root / category / target_path.stem
                annotation_path = data_root / "Annotations" / category / f"{target_path.stem}.xml"
                try:
                    result.update(
                        process_image(
                            template_candidates[0],
                            target_path,
                            annotation_path,
                            output_dir,
                            args.max_features,
                            args.iou_threshold,
                            args.edge_margin,
                        )
                    )
                except Exception as error:
                    result["error"] = str(error)

        results.append(result)
        if result["status"] == "ok":
            print(
                f"[{index}/{len(targets)}] {category}/{target_path.name}: "
                f"{result['detections']} detections, "
                f"{result['ignored_edge_detections']} ignored at edge, "
                f"{result['inliers']} alignment inliers; "
                f"IoU TP/FP/FN={result['iou_metrics']['TP']}/"
                f"{result['iou_metrics']['FP']}/{result['iou_metrics']['FN']}; "
                f"center-in-GT TP/FP/FN={result['center_in_gt_metrics']['TP']}/"
                f"{result['center_in_gt_metrics']['FP']}/"
                f"{result['center_in_gt_metrics']['FN']}"
            )
        else:
            print(f"[{index}/{len(targets)}] {category}/{target_path.name}: {result['error']}")

    output_root.mkdir(parents=True, exist_ok=True)
    successes = sum(result["status"] == "ok" for result in results)
    overall_metrics = {
        "IoU": aggregate_metrics(results, "iou_metrics"),
        "center_inside_GT": aggregate_metrics(results, "center_in_gt_metrics"),
    }
    categories_present = sorted({result["category"] for result in results})
    category_metrics = {
        category: {
            "IoU": aggregate_metrics(
                [result for result in results if result["category"] == category],
                "iou_metrics",
            ),
            "center_inside_GT": aggregate_metrics(
                [result for result in results if result["category"] == category],
                "center_in_gt_metrics",
            ),
        }
        for category in categories_present
    }
    report_path = output_root / "detection_report.json"
    report_path.write_text(
        json.dumps(
            {
                "total_cases": len(results),
                "successful_cases": successes,
                "failed_cases": len(results) - successes,
                "iou_threshold": args.iou_threshold,
                "edge_margin": args.edge_margin,
                "metrics": overall_metrics,
                "metrics_by_category": category_metrics,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics_path = output_root / "confusion_metrics.csv"
    write_metrics_csv(metrics_path, overall_metrics, category_metrics, args.iou_threshold)
    print(
        f"IoU@{args.iou_threshold:.2f}: "
        f"TP={overall_metrics['IoU']['TP']} FP={overall_metrics['IoU']['FP']} "
        f"FN={overall_metrics['IoU']['FN']} "
        f"precision={overall_metrics['IoU']['precision']:.4f} "
        f"recall={overall_metrics['IoU']['recall']:.4f}"
    )
    print(
        "Center inside GT: "
        f"TP={overall_metrics['center_inside_GT']['TP']} "
        f"FP={overall_metrics['center_inside_GT']['FP']} "
        f"FN={overall_metrics['center_inside_GT']['FN']} "
        f"precision={overall_metrics['center_inside_GT']['precision']:.4f} "
        f"recall={overall_metrics['center_inside_GT']['recall']:.4f}"
    )
    print("\nMetrics by defect type:")
    for category, metrics_by_rule in category_metrics.items():
        iou = metrics_by_rule["IoU"]
        center = metrics_by_rule["center_inside_GT"]
        print(
            f"{category}: "
            f"IoU@{args.iou_threshold:.2f} P={iou['precision']:.4f} "
            f"R={iou['recall']:.4f} TP/FP/FN={iou['TP']}/{iou['FP']}/{iou['FN']}; "
            f"center-in-GT P={center['precision']:.4f} "
            f"R={center['recall']:.4f} TP/FP/FN="
            f"{center['TP']}/{center['FP']}/{center['FN']}"
        )
    print(
        f"Finished: {successes}/{len(results)} succeeded. "
        f"Report: {report_path}; metrics: {metrics_path}"
    )
    return 0 if successes == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
