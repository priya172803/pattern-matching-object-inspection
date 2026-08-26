import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageTk
import json
import time
import subprocess
import sys


# ============================================================
# CUSTOMER UI - PATTERN MATCHING / COUNTING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = DATA_DIR / "model"

SUPPORTED_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
)

test_image = None
test_image_path = None
result_photo = None

# Performance cache: loaded once and reused for every inspection.
cached_master_pattern = None
cached_descriptors = None
cached_keypoints = None
cached_orb = None

# Filter settings saved by Developer UI.
cached_filter_settings = None


def get_filter_settings():
    """Load preprocessing settings saved by Developer UI."""
    global cached_filter_settings

    if cached_filter_settings is not None:
        return cached_filter_settings

    settings_path = MODEL_DIR / "training_info.json"
    config_path = MODEL_DIR / "pattern_config.json"

    settings = {}

    # training_info.json is the primary source.
    try:
        if settings_path.exists():
            with open(settings_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            settings = info.get("filters", {}) or {}
    except (OSError, json.JSONDecodeError):
        settings = {}

    # Fall back to pattern_config.json if needed.
    if not settings:
        try:
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                settings = (
                    config.get("pattern", {}).get("filters", {})
                    or config.get("filters", {})
                    or {}
                )
        except (OSError, json.JSONDecodeError):
            settings = {}

    cached_filter_settings = settings
    return settings


def apply_saved_filters(image):
    """Apply the single preprocessing filter selected during Developer training."""
    if image is None:
        return None

    settings = get_filter_settings()

    if len(image.shape) == 3:
        result = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        result = image.copy()

    selected = None
    for name in (
        "gaussian",
        "median",
        "bilateral",
        "clahe",
        "threshold",
        "adaptive_threshold",
        "sharpen",
        "canny",
    ):
        if settings.get(name, False):
            selected = name
            break

    if selected == "gaussian":
        k = max(3, int(settings.get("gaussian_kernel", 3)))
        if k % 2 == 0:
            k += 1
        result = cv2.GaussianBlur(result, (k, k), 0)

    elif selected == "median":
        k = max(3, int(settings.get("median_kernel", 3)))
        if k % 2 == 0:
            k += 1
        result = cv2.medianBlur(result, k)

    elif selected == "bilateral":
        result = cv2.bilateralFilter(result, 7, 50, 50)

    elif selected == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=float(settings.get("clahe_clip", 2.0)),
            tileGridSize=(8, 8)
        )
        result = clahe.apply(result)

    elif selected == "threshold":
        _, result = cv2.threshold(
            result,
            int(settings.get("threshold_value", 127)),
            255,
            cv2.THRESH_BINARY
        )

    elif selected == "adaptive_threshold":
        result = cv2.adaptiveThreshold(
            result,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

    elif selected == "sharpen":
        kernel = np.array(
            [[0, -1, 0],
             [-1, 5, -1],
             [0, -1, 0]],
            dtype=np.float32
        )
        result = cv2.filter2D(result, -1, kernel)

    elif selected == "canny":
        result = cv2.Canny(
            result,
            int(settings.get("canny_low", 50)),
            int(settings.get("canny_high", 150))
        )

    return result


# Additional customer inspection state.
number_to_find = 1
inspection_folder = None
folder_image_files = []
folder_index = 0
folder_running = False
folder_after_id = None
folder_processed_count = 0
folder_total_objects = 0
samples_tested = 0
total_objects_detected = 0
samples_tested_var = None
total_objects_var = None
folder_status_var = None
folder_progress_var = None
stop_button = None
folder_button = None
next_image_button = None
continuous_button = None


# ============================================================
# MODEL CHECK
# ============================================================

def model_files_ready():
    required = [
        "master_pattern.png",
        "descriptors.npy",
        "keypoints.npy",
        "training_info.json"
    ]

    return all((MODEL_DIR / name).exists() for name in required)


def recreate_keypoints(keypoint_data):
    keypoints = []

    for data in keypoint_data:
        kp = cv2.KeyPoint(
            float(data[0]),
            float(data[1]),
            float(data[2]),
            float(data[3]),
            float(data[4]),
            int(data[5]),
            int(data[6])
        )
        keypoints.append(kp)

    return keypoints


def drop_worst_inlier(matches, inlier_indices):
    if inlier_indices is None or len(inlier_indices) == 0:
        return matches

    worst_index = max(
        inlier_indices,
        key=lambda idx: matches[idx].distance
    )

    return [
        m for i, m in enumerate(matches)
        if i != worst_index
    ]


def get_cached_model():
    global cached_master_pattern
    global cached_descriptors
    global cached_keypoints

    if (
        cached_master_pattern is not None
        and cached_descriptors is not None
        and cached_keypoints is not None
    ):
        return (
            cached_master_pattern,
            cached_descriptors,
            cached_keypoints
        )

    cached_master_pattern = cv2.imread(
        str(MODEL_DIR / "master_pattern.png"),
        cv2.IMREAD_GRAYSCALE
    )

    cached_descriptors = np.load(
        str(MODEL_DIR / "descriptors.npy")
    )

    trained_keypoint_data = np.load(
        str(MODEL_DIR / "keypoints.npy")
    )

    cached_keypoints = recreate_keypoints(
        trained_keypoint_data
    )

    return (
        cached_master_pattern,
        cached_descriptors,
        cached_keypoints
    )


def get_cached_orb():
    global cached_orb

    if cached_orb is None:
        cached_orb = cv2.ORB_create(
            nfeatures=4000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=12,
            patchSize=31,
            fastThreshold=10
        )

    return cached_orb


# ============================================================
# LOAD TEST IMAGE
# ============================================================

def load_test_image():
    global test_image, test_image_path

    path = filedialog.askopenfilename(
        title="Select Test Image",
        filetypes=[
            (
                "Image Files",
                "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"
            ),
            ("All Files", "*.*")
        ]
    )

    if not path:
        return

    image = cv2.imread(path)

    if image is None:
        messagebox.showerror(
            "Test Image",
            "Could not read the selected image."
        )
        return

    test_image = image
    test_image_path = path

    show_image(
        image,
        Path(path).name
    )

    status_var.set(
        f"Test image loaded: {Path(path).name}"
    )


# ============================================================
# DISPLAY IMAGE
# ============================================================

def show_image(image, filename="", count=None):
    global result_photo

    if image is None:
        return

    display = image.copy()

    panel.update_idletasks()

    panel_w = max(500, panel.winfo_width() - 20)
    panel_h = max(400, panel.winfo_height() - 20)

    h, w = display.shape[:2]

    scale = min(
        panel_w / float(w),
        panel_h / float(h)
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    interpolation = (
        cv2.INTER_CUBIC
        if scale > 1
        else cv2.INTER_AREA
    )

    resized = cv2.resize(
        display,
        (new_w, new_h),
        interpolation=interpolation
    )

    canvas = np.zeros(
        (panel_h, panel_w, 3),
        dtype=np.uint8
    )

    x0 = max(0, (panel_w - new_w) // 2)
    y0 = max(0, (panel_h - new_h) // 2)

    x1 = min(panel_w, x0 + new_w)
    y1 = min(panel_h, y0 + new_h)

    canvas[
        y0:y1,
        x0:x1
    ] = resized[
        :y1-y0,
        :x1-x0
    ]

    if count is not None:
        expected = max(1, int(number_to_find))
        result_text = "OK" if int(count) == expected else "NG"
        result_color = (
            (40, 200, 80)
            if result_text == "OK"
            else (40, 40, 230)
        )

        cv2.rectangle(
            canvas,
            (0, 0),
            (300, 105),
            (18, 27, 39),
            -1
        )

        cv2.putText(
            canvas,
            f"COUNT: {int(count)}",
            (18, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            f"RESULT: {result_text}",
            (18, 87),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            result_color,
            3,
            cv2.LINE_AA
        )

    rgb = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    result_photo = ImageTk.PhotoImage(
        Image.fromarray(rgb)
    )

    image_label.configure(
        image=result_photo,
        text=""
    )

    image_label.image = result_photo


# ============================================================
# PATTERN MATCHING / COUNTING
# ============================================================

def inspect_image():
    if test_image is None:
        messagebox.showwarning(
            "Inspection",
            "Load a test image first."
        )
        return

    if not model_files_ready():
        messagebox.showerror(
            "Model Not Found",
            "No trained pattern was found.\n\n"
            "Train the master pattern in Developer UI first."
        )
        return

    start_time = time.perf_counter()

    try:
        (
            master_pattern,
            trained_descriptors,
            trained_keypoints
        ) = get_cached_model()

        if master_pattern is None:
            raise RuntimeError(
                "Could not load the trained master pattern."
            )

        if (
            trained_descriptors is None
            or len(trained_descriptors) == 0
        ):
            raise RuntimeError(
                "The trained descriptors are empty."
            )

        # Use the same preprocessing selected for Developer training.
        test_gray = apply_saved_filters(test_image)

        # Same test-image ORB settings used by the existing
        # pattern-matching implementation.
        orb = get_cached_orb()

        test_keypoints, test_descriptors = (
            orb.detectAndCompute(
                test_gray,
                None
            )
        )

        if (
            test_descriptors is None
            or len(test_keypoints) < 10
        ):
            elapsed = time.perf_counter() - start_time

            result = test_image.copy()

            cv2.putText(
                result,
                "NO USABLE FEATURES",
                (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
                cv2.LINE_AA
            )

            show_image(
                result,
                Path(test_image_path).name,
                count=0
            )

            count_var.set("0")
            time_var.set(
                f"Processing time: {elapsed:.3f} sec"
            )
            status_var.set(
                "No usable features found in the test image."
            )
            return

        # ====================================================
        # FEATURE MATCHING
        # ====================================================

        matcher = cv2.BFMatcher(
            cv2.NORM_HAMMING
        )

        knn_matches = matcher.knnMatch(
            test_descriptors,
            trained_descriptors,
            k=2
        )

        good_matches = []

        for pair in knn_matches:
            if len(pair) < 2:
                continue

            m, n = pair

            if m.distance < 0.78 * n.distance:
                good_matches.append(
                    cv2.DMatch(
                        _queryIdx=m.trainIdx,
                        _trainIdx=m.queryIdx,
                        _imgIdx=0,
                        _distance=m.distance
                    )
                )

        # Existing implementation uses six strong matches
        # as the minimum candidate requirement.
        MIN_INLIERS = 6

        result = test_image.copy()

        if len(good_matches) < MIN_INLIERS:
            elapsed = time.perf_counter() - start_time

            cv2.putText(
                result,
                "PATTERN NOT FOUND",
                (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
                cv2.LINE_AA
            )

            show_image(
                result,
                Path(test_image_path).name,
                count=0
            )

            count_var.set("0")
            time_var.set(
                f"Processing time: {elapsed:.3f} sec"
            )
            status_var.set(
                f"Count: 0 | Good matches: {len(good_matches)}"
            )
            return

        # ====================================================
        # MULTIPLE OBJECT DETECTION
        # ====================================================

        remaining_matches = good_matches.copy()
        detections = []

        max_searches = max(
            8,
            min(
                30,
                len(good_matches) // 3 + 3
            )
        )

        pattern_height, pattern_width = (
            master_pattern.shape
        )

        master_area = float(
            max(
                pattern_width * pattern_height,
                1
            )
        )

        image_height, image_width = (
            test_gray.shape[:2]
        )

        image_area = float(
            max(
                image_width * image_height,
                1
            )
        )

        for _ in range(max_searches):

            if len(remaining_matches) < MIN_INLIERS:
                break

            source_points = np.float32([
                trained_keypoints[m.queryIdx].pt
                for m in remaining_matches
            ]).reshape(-1, 1, 2)

            destination_points = np.float32([
                test_keypoints[m.trainIdx].pt
                for m in remaining_matches
            ]).reshape(-1, 1, 2)

            if len(source_points) < 4:
                break

            homography, inlier_mask = cv2.findHomography(
                source_points,
                destination_points,
                cv2.RANSAC,
                4.0
            )

            if (
                homography is None
                or inlier_mask is None
            ):
                if len(remaining_matches) > MIN_INLIERS:
                    worst_index = max(
                        range(len(remaining_matches)),
                        key=lambda i:
                            remaining_matches[i].distance
                    )

                    remaining_matches.pop(
                        worst_index
                    )
                    continue

                break

            inlier_mask = inlier_mask.ravel()

            inlier_indices = np.where(
                inlier_mask == 1
            )[0]

            if len(inlier_indices) < MIN_INLIERS:
                if len(remaining_matches) > MIN_INLIERS:
                    remaining_matches = (
                        drop_worst_inlier(
                            remaining_matches,
                            inlier_indices
                        )
                    )
                    continue

                break

            # Project trained master pattern into test image.
            pattern_corners = np.float32([
                [0, 0],
                [pattern_width - 1, 0],
                [pattern_width - 1, pattern_height - 1],
                [0, pattern_height - 1]
            ]).reshape(-1, 1, 2)

            try:
                detected_corners = (
                    cv2.perspectiveTransform(
                        pattern_corners,
                        homography
                    )
                )
            except cv2.error:
                remaining_matches = [
                    m
                    for i, m in enumerate(
                        remaining_matches
                    )
                    if i not in inlier_indices
                ]
                continue

            polygon = (
                detected_corners
                .reshape(-1, 2)
                .astype(np.float32)
            )

            # =================================================
            # GEOMETRY VALIDATION
            # =================================================

            if not cv2.isContourConvex(
                polygon.reshape(-1, 1, 2)
            ):
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            side_lengths = []

            for j in range(4):
                p1 = polygon[j]
                p2 = polygon[(j + 1) % 4]

                side_lengths.append(
                    float(
                        np.linalg.norm(
                            p2 - p1
                        )
                    )
                )

            min_side = min(side_lengths)
            max_side = max(side_lengths)

            if min_side < 12:
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            if (
                max_side
                / max(min_side, 1e-6)
                > 5.5
            ):
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            opposite_ratio = max(
                side_lengths[0]
                / max(side_lengths[2], 1e-6),

                side_lengths[2]
                / max(side_lengths[0], 1e-6),

                side_lengths[1]
                / max(side_lengths[3], 1e-6),

                side_lengths[3]
                / max(side_lengths[1], 1e-6)
            )

            if opposite_ratio > 4.5:
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            polygon_area = abs(
                cv2.contourArea(polygon)
            )

            if polygon_area < max(
                350.0,
                0.0015 * image_area
            ):
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            if polygon_area > 0.80 * image_area:
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            x, y, w, h = cv2.boundingRect(
                polygon.astype(np.int32)
            )

            if w <= 0 or h <= 0:
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            aspect_ratio = w / float(h)

            if (
                aspect_ratio < 0.22
                or aspect_ratio > 4.5
            ):
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            # =================================================
            # INLIER DISTRIBUTION
            # =================================================

            src_inlier_pts = source_points[
                inlier_indices
            ].reshape(-1, 2)

            dst_inlier_pts = destination_points[
                inlier_indices
            ].reshape(-1, 2)

            src_x_range = np.ptp(
                src_inlier_pts[:, 0]
            )

            src_y_range = np.ptp(
                src_inlier_pts[:, 1]
            )

            dst_x_range = np.ptp(
                dst_inlier_pts[:, 0]
            )

            dst_y_range = np.ptp(
                dst_inlier_pts[:, 1]
            )

            source_spread = (
                src_x_range * src_y_range
            ) / master_area

            destination_spread = (
                dst_x_range * dst_y_range
            ) / image_area

            if (
                source_spread < 0.002
                or destination_spread < 0.0003
            ):
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )
                continue

            # =================================================
            # DUPLICATE CHECK
            # =================================================

            new_area = polygon_area
            new_center = np.mean(
                polygon,
                axis=0
            )

            new_diag = float(
                np.hypot(w, h)
            )

            is_duplicate = False

            for existing in detections:

                existing_polygon = (
                    existing["polygon"]
                    .astype(np.float32)
                )

                existing_area = abs(
                    cv2.contourArea(
                        existing_polygon
                    )
                )

                existing_center = np.mean(
                    existing_polygon,
                    axis=0
                )

                ex_x, ex_y, ex_w, ex_h = (
                    cv2.boundingRect(
                        existing_polygon.astype(
                            np.int32
                        )
                    )
                )

                existing_diag = float(
                    np.hypot(ex_w, ex_h)
                )

                center_distance = float(
                    np.linalg.norm(
                        new_center
                        - existing_center
                    )
                )

                duplicate_distance_limit = (
                    0.55
                    * min(
                        new_diag,
                        existing_diag
                    )
                )

                if center_distance < max(
                    35.0,
                    duplicate_distance_limit
                ):
                    is_duplicate = True
                    break

                try:
                    intersection_area, _ = (
                        cv2.intersectConvexConvex(
                            polygon,
                            existing_polygon
                        )
                    )

                    smaller_area = min(
                        new_area,
                        existing_area
                    )

                    larger_area = max(
                        new_area,
                        existing_area
                    )

                    if smaller_area > 0:

                        overlap_small = (
                            intersection_area
                            / smaller_area
                        )

                        overlap_large = (
                            intersection_area
                            / larger_area
                        )

                        if (
                            overlap_small > 0.28
                            or overlap_large > 0.18
                        ):
                            is_duplicate = True
                            break

                except cv2.error:
                    pass

            # =================================================
            # ACCEPT DETECTION
            # =================================================

            # Customer UI is a counting system.
            # There is intentionally NO rejection percentage.
            # A detection is accepted when the existing
            # geometry/matching checks pass.

            if not is_duplicate:
                detections.append({
                    "polygon": polygon,
                    "inliers": len(inlier_indices)
                })

            # Remove matches belonging to this candidate.
            if not is_duplicate:
                remaining_matches = [
                    m
                    for i, m in enumerate(
                        remaining_matches
                    )
                    if i not in inlier_indices
                ]
            else:
                remaining_matches = drop_worst_inlier(
                    remaining_matches,
                    inlier_indices
                )

        # ====================================================
        # DRAW COUNT RESULT
        # ====================================================

        for number, detection in enumerate(
            detections,
            start=1
        ):
            polygon = detection["polygon"]

            cv2.polylines(
                result,
                [polygon.astype(np.int32)],
                True,
                (0, 255, 0),
                3
            )

            center_x = int(
                np.mean(polygon[:, 0])
            )

            center_y = int(
                np.mean(polygon[:, 1])
            )

            cv2.putText(
                result,
                str(number),
                (center_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
                cv2.LINE_AA
            )

        count = len(detections)

        # Count overlay.
        cv2.rectangle(
            result,
            (0, 0),
            (280, 65),
            (18, 27, 39),
            -1
        )

        cv2.putText(
            result,
            f"COUNT: {count}",
            (18, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (40, 200, 80),
            3,
            cv2.LINE_AA
        )

        elapsed = time.perf_counter() - start_time

        show_image(
            result,
            Path(test_image_path).name,
            count=count
        )

        count_var.set(str(count))

        time_var.set(
            f"Processing time: {elapsed:.3f} sec"
        )

        status_var.set(
            f"Inspection complete | {count} object(s) detected"
        )

    except Exception as exc:
        messagebox.showerror(
            "Inspection Error",
            str(exc)
        )

        status_var.set(
            "Inspection failed."
        )


# ============================================================
# FOLDER INSPECTION
# ============================================================

def _update_customer_totals():
    if samples_tested_var is not None:
        samples_tested_var.set(
            f"Samples Tested: {samples_tested}"
        )
    if total_objects_var is not None:
        total_objects_var.set(
            f"Total Objects Detected: {total_objects_detected}"
        )


def select_test_folder():
    global inspection_folder, folder_image_files, folder_index
    global folder_processed_count, folder_total_objects
    global samples_tested, total_objects_detected

    path = filedialog.askdirectory(
        title="Select Test Image Folder"
    )

    if not path:
        return

    files = [
        str(p)
        for p in sorted(Path(path).iterdir())
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        messagebox.showwarning(
            "Folder Inspection",
            "No supported image files were found in the selected folder."
        )
        return

    inspection_folder = path
    folder_image_files = files
    folder_index = 0
    folder_processed_count = 0
    folder_total_objects = 0
    samples_tested = 0
    total_objects_detected = 0

    _update_customer_totals()

    if folder_status_var is not None:
        folder_status_var.set(
            f"{len(files)} image(s) ready."
        )

    if folder_progress_var is not None:
        folder_progress_var.set(
            f"0 / {len(files)} processed"
        )

    status_var.set(
        f"Test folder loaded: {Path(path).name}"
    )


def run_next_folder_image():
    global folder_index, folder_processed_count
    global folder_total_objects, samples_tested
    global total_objects_detected

    if not folder_image_files:
        messagebox.showwarning(
            "Folder Inspection",
            "Select a test-image folder first."
        )
        return

    if not model_files_ready():
        messagebox.showerror(
            "Model Not Found",
            "Train the pattern in Developer UI first."
        )
        return

    if folder_index >= len(folder_image_files):
        status_var.set("All folder images have been processed.")
        if folder_status_var is not None:
            folder_status_var.set("All images completed.")
        return

    path = folder_image_files[folder_index]
    folder_index += 1

    # Use the existing inspection function exactly as the single-image workflow.
    global test_image, test_image_path
    image = cv2.imread(path)

    if image is None:
        status_var.set(
            f"Could not read: {Path(path).name}"
        )
        count = 0
    else:
        test_image = image
        test_image_path = path
        inspect_image()
        try:
            count = int(count_var.get())
        except (ValueError, TypeError):
            count = 0

    folder_processed_count += 1
    folder_total_objects += count
    samples_tested += 1
    total_objects_detected += count
    _update_customer_totals()

    if folder_progress_var is not None:
        folder_progress_var.set(
            f"{folder_processed_count} / {len(folder_image_files)} processed"
        )

    if folder_status_var is not None:
        folder_status_var.set(
            f"Current: {Path(path).name}"
        )

    if folder_index >= len(folder_image_files):
        status_var.set(
            f"Last image processed | {folder_total_objects} total object(s)"
        )
        if folder_status_var is not None:
            folder_status_var.set("All images completed.")


def start_continuous_run():
    global folder_running

    if not folder_image_files:
        messagebox.showwarning(
            "Continuous Inspection",
            "Select a test-image folder first."
        )
        return

    if not model_files_ready():
        messagebox.showerror(
            "Model Not Found",
            "Train the pattern in Developer UI first."
        )
        return

    if folder_running:
        return

    folder_running = True

    if folder_button is not None:
        folder_button.config(state="disabled")
    if next_image_button is not None:
        next_image_button.config(state="disabled")
    if continuous_button is not None:
        continuous_button.config(state="disabled")
    if stop_button is not None:
        stop_button.config(state="normal")

    status_var.set(
        "CONTINUOUS RUNNING — press STOP to stop."
    )
    continuous_step()


def continuous_step():
    global folder_index, folder_after_id
    global folder_processed_count, folder_total_objects
    global samples_tested, total_objects_detected

    if not folder_running:
        return

    if folder_index >= len(folder_image_files):
        folder_index = 0

    path = folder_image_files[folder_index]
    folder_index += 1

    global test_image, test_image_path
    image = cv2.imread(path)

    if image is None:
        count = 0
    else:
        test_image = image
        test_image_path = path
        inspect_image()
        try:
            count = int(count_var.get())
        except (ValueError, TypeError):
            count = 0

    folder_processed_count += 1
    folder_total_objects += count
    samples_tested += 1
    total_objects_detected += count
    _update_customer_totals()

    if folder_progress_var is not None:
        folder_progress_var.set(
            f"Current {folder_index}/{len(folder_image_files)} | "
            f"{folder_processed_count} processed total"
        )

    if folder_status_var is not None:
        folder_status_var.set(
            f"Running: {Path(path).name}"
        )

    if folder_running:
        folder_after_id = root.after(
            100,
            continuous_step
        )


def stop_continuous():
    global folder_running, folder_after_id

    folder_running = False

    if folder_after_id is not None:
        try:
            root.after_cancel(folder_after_id)
        except tk.TclError:
            pass
        folder_after_id = None

    if folder_button is not None:
        folder_button.config(state="normal")
    if next_image_button is not None:
        next_image_button.config(state="normal")
    if continuous_button is not None:
        continuous_button.config(state="normal")
    if stop_button is not None:
        stop_button.config(state="disabled")

    status_var.set(
        f"STOPPED | {folder_processed_count} image(s) processed | "
        f"{folder_total_objects} total object(s) detected."
    )

    if folder_status_var is not None:
        folder_status_var.set("Continuous run stopped.")


# ============================================================
# NUMBER TO FIND
# ============================================================

def set_number_to_find(value):
    global number_to_find

    try:
        number_to_find = int(float(value))
    except (ValueError, TypeError):
        number_to_find = 1

    number_to_find = max(
        1,
        min(999, number_to_find)
    )

    number_to_find_var.set(number_to_find)
    number_to_find_text.set(str(number_to_find))

    expected_count_var.set(
        f"Expected: {number_to_find}"
    )


def number_entry_changed(event=None):
    set_number_to_find(
        number_to_find_text.get()
    )


# ============================================================
# BACK TO LOGIN
# ============================================================

def back_to_login():
    login_candidates = [
        BASE_DIR / "login.py",
        BASE_DIR / "Login.py",
        BASE_DIR / "login_ui.py"
    ]

    login_file = next(
        (p for p in login_candidates if p.exists()),
        None
    )

    if login_file is None:
        messagebox.showerror(
            "Login",
            "Could not find the login Python file in the application folder."
        )
        return

    try:
        subprocess.Popen(
            [sys.executable, str(login_file)],
            cwd=str(BASE_DIR)
        )
        root.destroy()
    except Exception as exc:
        messagebox.showerror(
            "Login",
            f"Could not open the login page.\n\n{exc}"
        )


# ============================================================
# CLEAR RESULT
# ============================================================

def clear_result():
    global test_image, test_image_path

    test_image = None
    test_image_path = None

    image_label.configure(
        image="",
        text="No Test Image Loaded"
    )

    image_label.image = None

    count_var.set("0")
    time_var.set("Processing time: --")
    status_var.set(
        "Customer interface ready."
    )


# ============================================================
# CUSTOMER WINDOW
# ============================================================

root = tk.Tk()

root.title(
    "Pattern Matching System - Customer"
)

root.geometry(
    "1250x780"
)

root.minsize(
    950,
    650
)

root.configure(
    bg="#eef2f6"
)


# ============================================================
# HEADER
# ============================================================

header = tk.Frame(
    root,
    bg="#16212b",
    height=75
)

header.pack(
    fill="x"
)

header.pack_propagate(False)

# ------------------------------------------------------------
# COMPANY LOGO
# ------------------------------------------------------------
# Keep the logo in the same folder as customer_ui.py:
# Saatvik_Solutions_Logo.png
logo_photo = None
logo_path = BASE_DIR / "Saatvik_Solutions_Logo.png"

if logo_path.exists():
    try:
        logo_image = Image.open(logo_path).convert("RGBA")
        logo_image.thumbnail((145, 54), Image.LANCZOS)
        logo_photo = ImageTk.PhotoImage(logo_image)

        logo_label = tk.Label(
            header,
            image=logo_photo,
            bg="#16212b",
            bd=0
        )
        logo_label.pack(
            side="left",
            padx=(18, 8)
        )

    except Exception:
        logo_photo = None

tk.Label(
    header,
    text="PATTERN MATCHING SYSTEM",
    bg="#16212b",
    fg="white",
    font=("Arial", 20, "bold")
).pack(
    side="left",
    padx=25
)

tk.Button(
    header,
    text="←",
    command=back_to_login,
    bg="#16212b",
    fg="white",
    activebackground="#253746",
    activeforeground="white",
    relief="flat",
    bd=0,
    font=("Arial", 20, "bold"),
    cursor="hand2"
).pack(
    side="right",
    padx=(0, 8)
)

tk.Label(
    header,
    text="CUSTOMER",
    bg="#16212b",
    fg="#65c18c",
    font=("Arial", 11, "bold")
).pack(
    side="right",
    padx=25
)


# ============================================================
# MAIN
# ============================================================

main = tk.Frame(
    root,
    bg="#eef2f6"
)

main.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=20
)


# ============================================================
# IMAGE PANEL
# ============================================================

left = tk.Frame(
    main,
    bg="white",
    highlightthickness=1,
    highlightbackground="#d6dde5"
)

left.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(0, 10)
)

tk.Label(
    left,
    text="INSPECTION IMAGE",
    bg="white",
    fg="#17212b",
    font=("Arial", 13, "bold")
).pack(
    anchor="w",
    padx=15,
    pady=(15, 10)
)

panel = tk.Frame(
    left,
    bg="#e8edf2"
)

panel.pack(
    fill="both",
    expand=True,
    padx=15,
    pady=(0, 15)
)

image_label = tk.Label(
    panel,
    text="No Test Image Loaded",
    bg="#e8edf2",
    fg="#65717d",
    font=("Arial", 14)
)

image_label.pack(
    fill="both",
    expand=True
)


# ============================================================
# RIGHT CONTROLS
# ============================================================

right_outer = tk.Frame(
    main,
    bg="#eef2f6",
    width=320
)

right_outer.pack(
    side="right",
    fill="y"
)

right_outer.pack_propagate(False)

right_canvas = tk.Canvas(
    right_outer,
    bg="white",
    highlightthickness=0
)

right_scrollbar = tk.Scrollbar(
    right_outer,
    orient="vertical",
    command=right_canvas.yview
)

right_canvas.configure(
    yscrollcommand=right_scrollbar.set
)

right_scrollbar.pack(
    side="right",
    fill="y"
)

right_canvas.pack(
    side="left",
    fill="both",
    expand=True
)

right = tk.Frame(
    right_canvas,
    bg="white"
)

right_window = right_canvas.create_window(
    (0, 0),
    window=right,
    anchor="nw"
)


def update_right_scroll(event=None):
    right_canvas.configure(
        scrollregion=right_canvas.bbox("all")
    )


def resize_right(event):
    right_canvas.itemconfigure(
        right_window,
        width=event.width
    )


right.bind("<Configure>", update_right_scroll)
right_canvas.bind("<Configure>", resize_right)


def _right_mousewheel(event):
    if event.delta:
        right_canvas.yview_scroll(
            int(-event.delta / 120),
            "units"
        )


def _right_mousewheel_up(event):
    right_canvas.yview_scroll(
        -3,
        "units"
    )


def _right_mousewheel_down(event):
    right_canvas.yview_scroll(
        3,
        "units"
    )


right_canvas.bind(
    "<MouseWheel>",
    _right_mousewheel
)

right.bind(
    "<MouseWheel>",
    _right_mousewheel
)

right_canvas.bind(
    "<Button-4>",
    _right_mousewheel_up
)

right_canvas.bind(
    "<Button-5>",
    _right_mousewheel_down
)

right.bind(
    "<Button-4>",
    _right_mousewheel_up
)

right.bind(
    "<Button-5>",
    _right_mousewheel_down
)

tk.Label(
    right,
    text="CUSTOMER CONTROLS",
    bg="white",
    fg="#17212b",
    font=("Arial", 13, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(20, 15)
)


def make_button(text, command):
    return tk.Button(
        right,
        text=text,
        command=command,
        bg="#1467b3",
        fg="white",
        activebackground="#0f5594",
        activeforeground="white",
        relief="flat",
        font=("Arial", 10, "bold"),
        cursor="hand2",
        pady=11
    )


make_button(
    "Load Test Image",
    load_test_image
).pack(
    fill="x",
    padx=20,
    pady=5
)

make_button(
    "Inspect / Count",
    inspect_image
).pack(
    fill="x",
    padx=20,
    pady=5
)

make_button(
    "Clear",
    clear_result
).pack(
    fill="x",
    padx=20,
    pady=5
)


# ============================================================
# NUMBER TO FIND / FOLDER INSPECTION
# ============================================================

tk.Label(
    right,
    text="NUMBER TO FIND",
    bg="white",
    fg="#17212b",
    font=("Arial", 11, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(22, 8)
)

number_to_find_var = tk.IntVar(value=1)
number_to_find_text = tk.StringVar(value="1")
expected_count_var = tk.StringVar(value="Expected: 1")

number_row = tk.Frame(
    right,
    bg="white"
)

number_row.pack(
    fill="x",
    padx=20,
    pady=(0, 5)
)

number_slider = tk.Scale(
    number_row,
    from_=1,
    to=50,
    resolution=1,
    orient="horizontal",
    variable=number_to_find_var,
    command=set_number_to_find,
    showvalue=False,
    highlightthickness=0,
    bg="white",
    troughcolor="#d6dde5",
    activebackground="#1467b3"
)

number_slider.pack(
    side="left",
    fill="x",
    expand=True
)

number_entry = tk.Entry(
    number_row,
    textvariable=number_to_find_text,
    width=7,
    justify="center",
    font=("Arial", 11),
    relief="solid",
    bd=1
)

number_entry.pack(
    side="right",
    padx=(8, 0),
    ipady=4
)

number_entry.bind(
    "<Return>",
    number_entry_changed
)

number_entry.bind(
    "<FocusOut>",
    number_entry_changed
)

tk.Label(
    right,
    textvariable=expected_count_var,
    bg="white",
    fg="#65717d",
    font=("Arial", 8, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(0, 8)
)

tk.Label(
    right,
    text="FOLDER INSPECTION",
    bg="white",
    fg="#17212b",
    font=("Arial", 11, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(18, 8)
)

folder_button = make_button(
    "Select Test Image Folder",
    select_test_folder
)

folder_button.pack(
    fill="x",
    padx=20,
    pady=4
)

next_image_button = make_button(
    "Run Next Image",
    run_next_folder_image
)

next_image_button.pack(
    fill="x",
    padx=20,
    pady=4
)

continuous_button = make_button(
    "Run Continuously",
    start_continuous_run
)

continuous_button.pack(
    fill="x",
    padx=20,
    pady=4
)

stop_button = tk.Button(
    right,
    text="STOP",
    command=stop_continuous,
    bg="#c62828",
    fg="white",
    activebackground="#a61f1f",
    activeforeground="white",
    relief="flat",
    font=("Arial", 10, "bold"),
    cursor="hand2",
    pady=11
)

stop_button.pack(
    fill="x",
    padx=20,
    pady=4
)

stop_button.config(
    state="disabled"
)

folder_status_var = tk.StringVar(
    value="No folder selected."
)

tk.Label(
    right,
    textvariable=folder_status_var,
    bg="white",
    fg="#65717d",
    font=("Arial", 9),
    wraplength=260,
    justify="left"
).pack(
    anchor="w",
    padx=20,
    pady=(8, 2)
)

folder_progress_var = tk.StringVar(
    value="0 / 0 processed"
)

tk.Label(
    right,
    textvariable=folder_progress_var,
    bg="white",
    fg="#1467b3",
    font=("Arial", 9, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(0, 4)
)

samples_tested_var = tk.StringVar(
    value="Samples Tested: 0"
)

tk.Label(
    right,
    textvariable=samples_tested_var,
    bg="white",
    fg="#1467b3",
    font=("Arial", 9, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(0, 3)
)

total_objects_var = tk.StringVar(
    value="Total Objects Detected: 0"
)

tk.Label(
    right,
    textvariable=total_objects_var,
    bg="white",
    fg="#159447",
    font=("Arial", 9, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(0, 10)
)


# ============================================================
# RESULT CARD
# ============================================================

result_card = tk.Frame(
    right,
    bg="#f4f7fa",
    highlightthickness=1,
    highlightbackground="#d6dde5"
)

result_card.pack(
    fill="x",
    padx=20,
    pady=25
)

tk.Label(
    result_card,
    text="DETECTED COUNT",
    bg="#f4f7fa",
    fg="#65717d",
    font=("Arial", 10, "bold")
).pack(
    pady=(15, 2)
)

count_var = tk.StringVar(value="0")

tk.Label(
    result_card,
    textvariable=count_var,
    bg="#f4f7fa",
    fg="#1467b3",
    font=("Arial", 34, "bold")
).pack(
    pady=(0, 15)
)


# ============================================================
# MODEL STATUS
# ============================================================

model_status = (
    "TRAINED MODEL AVAILABLE"
    if model_files_ready()
    else "NO TRAINED MODEL FOUND"
)

model_color = (
    "#159447"
    if model_files_ready()
    else "#d62828"
)

tk.Label(
    right,
    text=model_status,
    bg="white",
    fg=model_color,
    font=("Arial", 9, "bold")
).pack(
    pady=(0, 10)
)

time_var = tk.StringVar(
    value="Processing time: --"
)

tk.Label(
    right,
    textvariable=time_var,
    bg="white",
    fg="#65717d",
    font=("Arial", 9)
).pack(
    pady=5
)


# ============================================================
# STATUS BAR
# ============================================================

status_bar = tk.Frame(
    root,
    bg="white",
    height=45
)

status_bar.pack(
    fill="x",
    side="bottom"
)

status_bar.pack_propagate(False)

status_var = tk.StringVar(
    value="Customer interface ready."
)

tk.Label(
    status_bar,
    textvariable=status_var,
    bg="white",
    fg="#65717d",
    font=("Arial", 9)
).pack(
    side="left",
    padx=20
)


# ============================================================
# START
# ============================================================

root.mainloop()