# Traditional CV PCB Defect Detection

Traditional computer-vision pipeline for PCB alignment and defect detection using ORB feature matching, HSV color-label quantization, XOR differencing, morphological filtering, and connected-component analysis.

## Pipeline Overview

1. **Alignment (`align_pcb.py` / `detect_aligned.py`)**: Detects ORB keypoints on the clean PCB template and a rotated target image, matches descriptors with a Hamming `BFMatcher` (ratio test `0.75`), and estimates a 2D similarity/affine transform via `cv2.estimateAffinePartial2D` (RANSAC).
2. **Color Quantization (`find_defect.py`)**: Classifies pixels in HSV space into three semantic labels: `dark green` (`V <= 80`), `light green` (`V > 80`), and `other`.
3. **Differencing & Filtering (`find_defect.py`)**: Computes pixel-wise label XOR between the template and aligned target, applies `5x5` morphological opening and closing, and extracts connected components with area `>= 5` pixels.
4. **Back-Projection & Evaluation (`detect_aligned.py`)**: Maps detected bounding boxes back onto the original rotated image using the inverse affine transform and evaluates IoU and center-inside-GT metrics against XML annotations.

## Project Files

- `align_pcb.py` — Aligns rotated images in `data/rotation/<defect>_rotation/` to `data/images/<defect>/`.
- `find_defect.py` — Single-pair HSV classification, XOR differencing, morphology, and connected-component extraction.
- `detect_aligned.py` — End-to-end rotated PCB alignment, defect detection, box back-projection, and evaluation.
- `run_all_tests.py` — Batch defect detection and evaluation for aligned/unrotated images under `data/images/`.
- `demo.py` — Runnable single-sample demo using the bundled files in `examples/demo_data/`.
- `Dockerfile` & `requirements.txt` — Python 3.11 + OpenCV runtime environment.

## Setup

Install dependencies locally:

```bash
pip install -r requirements.txt
```

Or build the Docker image:

```bash
docker build -t pcb_alignment_cv .
```

Place your dataset under `data/` with the following structure:

```text
data/
├── PCB_USED/                  # Clean reference templates (e.g., 01.JPG)
├── images/<category>/         # Unrotated defect images
├── rotation/<category>_rotation/  # Rotated target images (e.g., 01_missing_hole_01.jpg)
└── Annotations/<category>/    # Pascal VOC XML ground-truth boxes
```

## Example Demo

A ready-to-run single-sample demo is bundled in `examples/demo_data/` (`01.JPG` template, `01_missing_hole_01.jpg` rotated target, and `01_missing_hole_01.xml` annotation). Run it without needing the full dataset:

```bash
python demo.py
```

(Or equivalently: `python detect_aligned.py --data-root examples/demo_data --output-root output/demo`.)

This generates `aligned_target.png`, `difference.png`, `aligned_detections.png`, `original_detections.png`, `detection_report.json`, and `confusion_metrics.csv` under `output/demo/`.

For `01_missing_hole_01.jpg`, the pipeline finds **2,742** RANSAC alignment inliers and detects all **3** missing-hole defects (`TP=3, FP=0, FN=0` at `IoU >= 0.3`), mapped back onto the rotated board (red boxes = predicted defects, white boxes = ground truth):

![Missing hole detection example](examples/01_missing_hole_01_detections.png)
