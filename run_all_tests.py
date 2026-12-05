"""Run PCB defect comparison on every image under data/images."""

from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

from find_defect import (
    calculate_xor,
    classify_colors,
    clean_difference,
    draw_defects,
    extract_defects,
    labels_to_mask,
)


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BOARD_ID_PATTERN = re.compile(r"^(\d{2})_")
METRIC_COLUMNS = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare every PCB defect image with its numbered clean reference."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data",
        help="Dataset folder containing images/ and PCB_USED/ (default: ./data).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "output" / "all_tests",
        help="Where per-case images and summary.json are written.",
    )
    parser.add_argument(
        "--category",
        action="append",
        help="Only run this category; may be supplied more than once.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run at most this many images total (useful for a quick check).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Minimum box IoU for a detection to count as a true positive (default: 0.5).",
    )
    parser.add_argument(
        "--min-defect-area",
        type=int,
        default=5,
        help="Minimum difference-component area in pixels to retain (default: 5).",
    )
    return parser.parse_args()


def load_references(reference_dir: Path) -> dict[str, Path]:
    return {
        path.stem.lower(): path
        for path in reference_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def write_image(path: Path, image) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write output image: {path}")


def draw_ground_truth(image, boxes: list[dict]):
    result = image.copy()
    for box in boxes:
        x = int(round(box["x"]))
        y = int(round(box["y"]))
        right = int(round(box["x"] + box["width"]))
        bottom = int(round(box["y"] + box["height"]))
        cv2.rectangle(result, (x, y), (right, bottom), (255, 255, 255), 2)

        label = f"GT: {box['class']}"
        text_y = max(y - 6, 16)
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        cv2.rectangle(
            result,
            (x, text_y - text_height - baseline),
            (x + text_width, text_y + baseline),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(
            result,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return result


def load_ground_truth_boxes(annotation_path: Path) -> list[dict]:
    root = ET.parse(annotation_path).getroot()
    boxes = []
    for object_element in root.findall("object"):
        box = object_element.find("bndbox")
        if box is None:
            raise ValueError(f"Object without bndbox in {annotation_path}")

        # VOC coordinates are 1-based and inclusive; convert to zero-based,
        # half-open xywh coordinates to match OpenCV connected-component boxes.
        xmin = float(box.findtext("xmin")) - 1
        ymin = float(box.findtext("ymin")) - 1
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid bounding box in {annotation_path}")
        boxes.append(
            {
                "class": object_element.findtext("name", default="defect"),
                "x": xmin,
                "y": ymin,
                "width": xmax - xmin,
                "height": ymax - ymin,
            }
        )
    return boxes


def box_iou(first: dict, second: dict) -> float:
    left = max(first["x"], second["x"])
    top = max(first["y"], second["y"])
    right = min(first["x"] + first["width"], second["x"] + second["width"])
    bottom = min(first["y"] + first["height"], second["y"] + second["height"])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = first["width"] * first["height"]
    second_area = second["width"] * second["height"]
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def calculate_metrics(true_positives: int, false_positives: int, false_negatives: int) -> dict:
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": true_positives,
        "FP": false_positives,
        "FN": false_negatives,
        # Object-detection datasets have no finite background TN count.
        "TN": None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_detections(predictions: list[dict], ground_truth: list[dict], iou_threshold: float) -> dict:
    candidate_matches = [
        (box_iou(prediction, truth), prediction_index, truth_index)
        for prediction_index, prediction in enumerate(predictions)
        for truth_index, truth in enumerate(ground_truth)
    ]
    candidate_matches.sort(reverse=True)

    matched_predictions = set()
    matched_ground_truth = set()
    matches = []
    for iou, prediction_index, truth_index in candidate_matches:
        if iou < iou_threshold:
            break
        if prediction_index in matched_predictions or truth_index in matched_ground_truth:
            continue
        matched_predictions.add(prediction_index)
        matched_ground_truth.add(truth_index)
        matches.append(
            {
                "prediction_index": prediction_index,
                "ground_truth_index": truth_index,
                "iou": iou,
            }
        )

    metrics = calculate_metrics(
        true_positives=len(matches),
        false_positives=len(predictions) - len(matches),
        false_negatives=len(ground_truth) - len(matches),
    )
    return {**metrics, "iou_threshold": iou_threshold, "matches": matches}


def evaluate_centers_inside_ground_truth(
    predictions: list[dict], ground_truth: list[dict]
) -> dict:
    """Count a detection when its box center lies inside a GT box, one-to-one."""
    candidate_matches = []
    for prediction_index, prediction in enumerate(predictions):
        center_x = prediction["x"] + prediction["width"] / 2
        center_y = prediction["y"] + prediction["height"] / 2
        for truth_index, truth in enumerate(ground_truth):
            if not (
                truth["x"] <= center_x < truth["x"] + truth["width"]
                and truth["y"] <= center_y < truth["y"] + truth["height"]
            ):
                continue
            truth_center_x = truth["x"] + truth["width"] / 2
            truth_center_y = truth["y"] + truth["height"] / 2
            normalized_distance = (
                ((center_x - truth_center_x) / truth["width"]) ** 2
                + ((center_y - truth_center_y) / truth["height"]) ** 2
            )
            candidate_matches.append(
                (normalized_distance, prediction_index, truth_index)
            )

    candidate_matches.sort()
    matched_predictions = set()
    matched_ground_truth = set()
    matches = []
    for distance, prediction_index, truth_index in candidate_matches:
        if prediction_index in matched_predictions or truth_index in matched_ground_truth:
            continue
        matched_predictions.add(prediction_index)
        matched_ground_truth.add(truth_index)
        matches.append(
            {
                "prediction_index": prediction_index,
                "ground_truth_index": truth_index,
                "normalized_center_distance": distance ** 0.5,
            }
        )

    metrics = calculate_metrics(
        true_positives=len(matches),
        false_positives=len(predictions) - len(matches),
        false_negatives=len(ground_truth) - len(matches),
    )
    return {**metrics, "matching_rule": "prediction box center inside GT box", "matches": matches}


def process_case(
    reference_path: Path,
    test_path: Path,
    annotation_path: Path,
    case_output: Path,
    iou_threshold: float,
    min_defect_area: int,
) -> dict:
    
    reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
    test = cv2.imread(str(test_path), cv2.IMREAD_COLOR)
    if reference is None:
        raise ValueError(f"Could not read reference image: {reference_path}")
    if test is None:
        raise ValueError(f"Could not read test image: {test_path}")
    if reference.shape != test.shape:
        raise ValueError(
            f"Image sizes differ: reference {reference.shape}, test {test.shape}"
        )

    reference_labels = classify_colors(reference)
    test_labels = classify_colors(test)
    difference = calculate_xor(reference_labels, test_labels)
    cleaned_difference = clean_difference(difference)
    defects = extract_defects(cleaned_difference, min_area=min_defect_area)
    ground_truth = load_ground_truth_boxes(annotation_path)
    evaluation = evaluate_detections(defects, ground_truth, iou_threshold)
    center_evaluation = evaluate_centers_inside_ground_truth(defects, ground_truth)

    case_output.mkdir(parents=True, exist_ok=True)
    write_image(
        case_output / "reference_colors.png",
        labels_to_mask(reference_labels, show_counts=False),
    )
    write_image(
        case_output / "test_colors.png",
        labels_to_mask(test_labels, show_counts=False),
    )
    write_image(case_output / "difference_raw.png", difference)
    write_image(case_output / "difference_clean.png", cleaned_difference)
    annotated_image = draw_ground_truth(test, ground_truth)
    annotated_image = draw_defects(annotated_image, defects)
    write_image(case_output / "defect_result.png", annotated_image)

    return {
        "status": "ok",
        "reference": str(reference_path),
        "test_image": str(test_path),
        "output_dir": str(case_output),
        "defect_count": len(defects),
        "min_defect_area": min_defect_area,
        "defects": defects,
        "annotation": str(annotation_path),
        "ground_truth_count": len(ground_truth),
        "evaluation": evaluation,
        "center_in_gt_evaluation": center_evaluation,
        "label_pixel_counts": {
            "dark_green": int((test_labels == 0).sum()),
            "light_green": int((test_labels == 1).sum()),
            "other": int((test_labels == 2).sum()),
        },
    }


def aggregate_metrics(results: list[dict]) -> dict:
    evaluated_results = [
        result for result in results if result["status"] == "ok" and "evaluation" in result
    ]
    return {
        "evaluated_cases": len(evaluated_results),
        **calculate_metrics(
            true_positives=sum(result["evaluation"]["TP"] for result in evaluated_results),
            false_positives=sum(result["evaluation"]["FP"] for result in evaluated_results),
            false_negatives=sum(result["evaluation"]["FN"] for result in evaluated_results),
        ),
    }


def aggregate_center_metrics(results: list[dict]) -> dict:
    evaluated_results = [
        result
        for result in results
        if result["status"] == "ok" and "center_in_gt_evaluation" in result
    ]
    return {
        "evaluated_cases": len(evaluated_results),
        "matching_rule": "prediction box center inside GT box",
        **calculate_metrics(
            true_positives=sum(
                result["center_in_gt_evaluation"]["TP"] for result in evaluated_results
            ),
            false_positives=sum(
                result["center_in_gt_evaluation"]["FP"] for result in evaluated_results
            ),
            false_negatives=sum(
                result["center_in_gt_evaluation"]["FN"] for result in evaluated_results
            ),
        ),
    }


def write_metrics_csv(
    path: Path,
    overall_metrics: dict,
    category_metrics: dict,
    center_metrics: dict,
    center_category_metrics: dict,
) -> None:
    rows = [("overall", "IoU", overall_metrics)]
    rows.extend((category, "IoU", metrics) for category, metrics in sorted(category_metrics.items()))
    rows.append(("overall", "center inside GT", center_metrics))
    rows.extend(
        (category, "center inside GT", metrics)
        for category, metrics in sorted(center_category_metrics.items())
    )
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        for scope, matching_rule, metrics in rows:
            writer.writerow(
                {
                    "scope": scope,
                    "matching_rule": matching_rule,
                    "iou_threshold": metrics.get("iou_threshold", "N/A"),
                    **metrics,
                    "TN": "N/A",
                }
            )


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    images_root = data_root / "images"
    references = load_references(data_root / "PCB_USED")

    if not images_root.is_dir():
        raise SystemExit(f"Image folder not found: {images_root}")
    if not references:
        raise SystemExit(f"No clean reference images found in {data_root / 'PCB_USED'}")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer")
    if args.min_defect_area < 1:
        raise SystemExit("--min-defect-area must be at least 1")
    if not 0 <= args.iou_threshold <= 1:
        raise SystemExit("--iou-threshold must be between 0 and 1")

    categories = sorted(
        path for path in images_root.iterdir() if path.is_dir()
    )
    if args.category:
        requested = set(args.category)
        known = {path.name for path in categories}
        unknown = requested - known
        if unknown:
            raise SystemExit(f"Unknown category: {', '.join(sorted(unknown))}")
        categories = [path for path in categories if path.name in requested]

    cases = [
        (category, image_path)
        for category in categories
        for image_path in sorted(category.iterdir())
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit(f"No test images found under {images_root}")

    results = []
    for index, (category, test_path) in enumerate(cases, start=1):
        match = BOARD_ID_PATTERN.match(test_path.stem)
        case_name = test_path.stem
        result = {
            "category": category.name,
            "case": case_name,
            "status": "error",
        }
        if match is None:
            result["error"] = "Filename does not start with a board ID and underscore"
        else:
            board_id = match.group(1)
            reference_path = references.get(board_id.lower())
            if reference_path is None:
                result["error"] = f"Clean reference {board_id} not found"
            else:
                case_output = output_root / category.name / case_name
                annotation_path = data_root / "Annotations" / category.name / f"{case_name}.xml"
                try:
                    result.update(
                        process_case(
                            reference_path,
                            test_path,
                            annotation_path,
                            case_output,
                            args.iou_threshold,
                            args.min_defect_area,
                        )
                    )
                except Exception as error:
                    result["error"] = str(error)

        results.append(result)
        if result["status"] == "ok":
            print(
                f"[{index}/{len(cases)}] {category.name}/{case_name}: "
                f"{result['defect_count']} predictions; "
                f"IoU@{args.iou_threshold:.2f} TP={result['evaluation']['TP']} "
                f"FP={result['evaluation']['FP']} "
                f"FN={result['evaluation']['FN']}; "
                f"center-in-GT TP={result['center_in_gt_evaluation']['TP']} "
                f"FP={result['center_in_gt_evaluation']['FP']} "
                f"FN={result['center_in_gt_evaluation']['FN']}"
            )
        else:
            print(
                f"[{index}/{len(cases)}] {category.name}/{case_name}: "
                f"ERROR - {result['error']}"
            )

    output_root.mkdir(parents=True, exist_ok=True)
    overall_metrics = aggregate_metrics(results)
    category_metrics = {
        category: aggregate_metrics(
            [result for result in results if result["category"] == category]
        )
        for category in sorted({result["category"] for result in results})
    }
    center_metrics = aggregate_center_metrics(results)
    center_category_metrics = {
        category: aggregate_center_metrics(
            [result for result in results if result["category"] == category]
        )
        for category in sorted({result["category"] for result in results})
    }

    report_path = output_root / "summary.json"
    report_path.write_text(
        json.dumps(
            {
                "total_cases": len(results),
                "successful_cases": sum(row["status"] == "ok" for row in results),
                "failed_cases": sum(row["status"] != "ok" for row in results),
                "iou_threshold": args.iou_threshold,
                "min_defect_area": args.min_defect_area,
                "confusion_metrics": overall_metrics,
                "metrics_by_category": category_metrics,
                "center_in_gt_metrics": center_metrics,
                "center_in_gt_metrics_by_category": center_category_metrics,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics_csv_path = output_root / "confusion_metrics.csv"
    write_metrics_csv(
        metrics_csv_path,
        overall_metrics,
        category_metrics,
        center_metrics,
        center_category_metrics,
    )

    successful = sum(row["status"] == "ok" for row in results)
    print(
        "\nObject-detection confusion summary "
        f"(IoU >= {args.iou_threshold:.2f}; TN is not defined):"
    )
    print(
        f"TP={overall_metrics['TP']}  FP={overall_metrics['FP']}  "
        f"FN={overall_metrics['FN']}  "
        f"Precision={overall_metrics['precision']:.4f}  "
        f"Recall={overall_metrics['recall']:.4f}  "
        f"F1={overall_metrics['f1']:.4f}"
    )
    print("Supplementary center-inside-GT confusion summary:")
    print(
        f"TP={center_metrics['TP']}  FP={center_metrics['FP']}  "
        f"FN={center_metrics['FN']}  "
        f"Precision={center_metrics['precision']:.4f}  "
        f"Recall={center_metrics['recall']:.4f}  "
        f"F1={center_metrics['f1']:.4f}"
    )
    print(
        f"\nFinished: {successful}/{len(results)} succeeded; "
        f"report: {report_path}; metrics: {metrics_csv_path}"
    )
    return 0 if successful == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
