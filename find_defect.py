import cv2
import numpy as np


# ============================================================
# Configuration
# ============================================================

REFERENCE_PATH = "01_test.JPG"
TEST_PATH = "01_missing_hole_01.png"

# HSV green range
LOWER_GREEN = np.array([35, 40, 40])
UPPER_GREEN = np.array([85, 255, 255])

# Split green pixels by HSV brightness (V). The sample images have green-pixel
# V values around 41-101, so this separates their darker and lighter shades.
DARK_GREEN_MAX_VALUE = 80

LABEL_DARK_GREEN = 0
LABEL_LIGHT_GREEN = 1
LABEL_OTHER = 2

# BGR display colors: dark green, bright light green, and orange for other.
LABEL_COLORS = {
    LABEL_DARK_GREEN: (0, 90, 0),
    LABEL_LIGHT_GREEN: (80, 255, 80),
    LABEL_OTHER: (0, 165, 255),
}

# Morphology
OPEN_KERNEL_SIZE = 5
CLOSE_KERNEL_SIZE = 5

# Remove connected components smaller than this area
MIN_DEFECT_AREA = 5


# ============================================================
# Step 1: Assign explicit dark-green, light-green, and other labels
# ============================================================
def classify_colors(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN) > 0

    labels = np.full(image.shape[:2], LABEL_OTHER, dtype=np.uint8)
    dark_green = green_mask & (hsv[:, :, 2] <= DARK_GREEN_MAX_VALUE)
    light_green = green_mask & (hsv[:, :, 2] > DARK_GREEN_MAX_VALUE)
    labels[dark_green] = LABEL_DARK_GREEN
    labels[light_green] = LABEL_LIGHT_GREEN
    return labels

# ============================================================
# Step 2: Convert labels to an easy-to-read color mask
# ============================================================

def labels_to_mask(labels, show_counts=True):
    mask = np.zeros((*labels.shape, 3), dtype=np.uint8)
    label_names = {
        LABEL_DARK_GREEN: "Dark green",
        LABEL_LIGHT_GREEN: "Light green",
        LABEL_OTHER: "Other",
    }

    for label, color in LABEL_COLORS.items():
        count = int(np.count_nonzero(labels == label))
        if show_counts:
            print(f"{label_names[label]}: {count} pixels")
        mask[labels == label] = color

    if show_counts:
        print()
    return mask


# ============================================================
# Step 3: XOR difference
# ============================================================

def calculate_xor(labels_ref, labels_test):

    # Both images use the same HSV thresholds and semantic label IDs.

    diff = (labels_ref != labels_test).astype(np.uint8) * 255

    return diff


# ============================================================
# Step 6: Morphological filtering
# ============================================================

def clean_difference(diff):

    open_kernel = np.ones(
        (OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE),
        np.uint8
    )

    close_kernel = np.ones(
        (CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE),
        np.uint8
    )

    # Remove isolated noise
    diff = cv2.morphologyEx(
        diff,
        cv2.MORPH_OPEN,
        open_kernel
    )

    # Connect nearby defect pixels
    diff = cv2.morphologyEx(
        diff,
        cv2.MORPH_CLOSE,
        close_kernel
    )

    return diff


# ============================================================
# Step 7: Connected Components
# ============================================================

def extract_defects(diff, box_width=20, min_area=MIN_DEFECT_AREA):

    
    num_labels, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(
            diff,
            connectivity=8
        )

    defects = []

    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT] - box_width
        y = stats[i, cv2.CC_STAT_TOP] - box_width

        w = stats[i, cv2.CC_STAT_WIDTH] + 2 * box_width
        h = stats[i, cv2.CC_STAT_HEIGHT] + 2 * box_width

        area = stats[i, cv2.CC_STAT_AREA]

        cx, cy = centroids[i]

        if area < min_area:
            continue

        defects.append({
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area),
            "center": (float(cx), float(cy))
        })

    return defects


# ============================================================
# Step 8: Draw defect bounding boxes
# ============================================================

def draw_defects(image, defects):

    result = image.copy()

    for defect in defects:

        x = defect["x"]
        y = defect["y"]

        w = defect["width"]
        h = defect["height"]

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        text = f"Area: {defect['area']}"

        cv2.putText(
            result,
            text,
            (x, max(y - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

    return result


# ============================================================
# Main
# ============================================================

def main():

    print("Loading images...")

    reference = cv2.imread(REFERENCE_PATH)
    test = cv2.imread(TEST_PATH)

    if reference is None:
        raise FileNotFoundError(
            f"Cannot read {REFERENCE_PATH}"
        )

    if test is None:
        raise FileNotFoundError(
            f"Cannot read {TEST_PATH}"
        )

    # --------------------------------------------------------
    # Check image size
    # --------------------------------------------------------

    if reference.shape != test.shape:

        raise ValueError(
            f"Image sizes are different:\n"
            f"Reference: {reference.shape}\n"
            f"Test: {test.shape}"
        )

    print("Image size:", reference.shape)

    # --------------------------------------------------------
    # HSV color labels
    # --------------------------------------------------------

    print("Classifying dark green, light green, and other pixels...")
    print(f"Dark/light V threshold: {DARK_GREEN_MAX_VALUE}")
    reference_labels = classify_colors(reference)
    test_labels = classify_colors(test)

    reference_mask = labels_to_mask(reference_labels)
    test_mask = labels_to_mask(test_labels)

    cv2.imwrite("05_reference_colors.png", reference_mask)
    cv2.imwrite("06_test_colors.png", test_mask)

    # --------------------------------------------------------
    # XOR
    # --------------------------------------------------------

    print("Calculating XOR difference...")

    diff = calculate_xor(
        reference_labels,
        test_labels
    )

    cv2.imwrite(
        "07_xor_raw.png",
        diff
    )

    # --------------------------------------------------------
    # Morphology
    # --------------------------------------------------------

    print("Cleaning difference...")

    diff_clean = clean_difference(diff)

    cv2.imwrite(
        "08_xor_clean.png",
        diff_clean
    )

    # --------------------------------------------------------
    # Connected Components
    # --------------------------------------------------------

    defects = extract_defects(
        diff_clean
    )

    print("\nDetected defects:")
    print("--------------------")

    for i, defect in enumerate(defects):

        print(
            f"Defect {i + 1}: "
            f"area={defect['area']}, "
            f"bbox=({defect['x']}, "
            f"{defect['y']}, "
            f"{defect['width']}, "
            f"{defect['height']}), "
            f"center={defect['center']}"
        )

    print(
        f"\nTotal defects: {len(defects)}"
    )

    # --------------------------------------------------------
    # Draw results
    # --------------------------------------------------------

    result = draw_defects(
        test,
        defects
    )

    cv2.imwrite(
        "09_defect_result.png",
        result
    )

    print("\nDone!")
    print("Output:")
    print("  05_reference_colors.png")
    print("  06_test_colors.png")
    print("  07_xor_raw.png")
    print("  08_xor_clean.png")
    print("  09_defect_result.png")


if __name__ == "__main__":
    main()