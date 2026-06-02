import argparse
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

_LOWE_RATIO = 0.75
_MIN_MATCH_COUNT = 10
_RANSAC_THRESHOLD = 5.0
_FLANN_INDEX_KDTREE = 1
_FLANN_TREES = 5
_FLANN_CHECKS = 50
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"})

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align images using feature matching")
    parser.add_argument("--reference", required=True, help="Path to the reference image")
    parser.add_argument("--input", required=True, help="Path to the input images directory")
    parser.add_argument("--output", required=True, help="Path to save aligned images")
    parser.add_argument(
        "--white-balance",
        action="store_true",
        help="White-balance each image against the reference (Reinhard LAB transfer)",
    )
    parser.add_argument(
        "--detect-scale",
        type=float,
        default=0.5,
        dest="detect_scale",
        metavar="SCALE",
        help="Downscale factor for keypoint detection (0 < s <= 1.0; default 0.5, use 1.0 for full resolution)",
    )
    parser.add_argument(
        "--features",
        choices=("sift", "orb"),
        default="sift",
        help="Feature detector/descriptor to use (default: sift)",
    )
    return parser.parse_args()


def white_balance(reference_img: np.ndarray, target_img: np.ndarray) -> np.ndarray:
    ref_lab = cv2.cvtColor(reference_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    result = tgt_lab.copy()
    # Only adjust A and B (chrominance). Touching L (luminance) shifts exposure and causes washout.
    for ch in range(1, 3):
        ref_mean = ref_lab[:, :, ch].mean()
        ref_std = ref_lab[:, :, ch].std()
        tgt_mean = tgt_lab[:, :, ch].mean()
        tgt_std = tgt_lab[:, :, ch].std()
        if tgt_std < 1e-6:
            result[:, :, ch] = ref_mean
        else:
            result[:, :, ch] = (tgt_lab[:, :, ch] - tgt_mean) * (ref_std / tgt_std) + ref_mean
    result = np.clip(result, 0, 255).astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


def align_images(
    reference_img: np.ndarray,
    target_img: np.ndarray,
    detect_scale: float = 1.0,
    features: str = "sift",
) -> np.ndarray | None:
    gray_ref = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    gray_target = cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY)

    if detect_scale < 1.0:
        detect_ref = cv2.resize(gray_ref, None, fx=detect_scale, fy=detect_scale)
        detect_target = cv2.resize(gray_target, None, fx=detect_scale, fy=detect_scale)
    else:
        detect_ref = gray_ref
        detect_target = gray_target

    if features == "orb":
        detector = cv2.ORB_create()
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    else:
        detector = cv2.SIFT_create()
        index_params = {"algorithm": _FLANN_INDEX_KDTREE, "trees": _FLANN_TREES}
        search_params = {"checks": _FLANN_CHECKS}
        matcher = cv2.FlannBasedMatcher(index_params, search_params)

    keypoints_ref, descriptors_ref = detector.detectAndCompute(detect_ref, None)
    keypoints_target, descriptors_target = detector.detectAndCompute(detect_target, None)

    if descriptors_ref is None or descriptors_target is None:
        logger.warning("No keypoints found; skipping alignment.")
        return None

    raw_matches = matcher.knnMatch(descriptors_ref, descriptors_target, k=2)

    good_matches = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < _LOWE_RATIO * n.distance:
                good_matches.append(m)

    if len(good_matches) < _MIN_MATCH_COUNT:
        logger.warning(
            "Insufficient matches (%d found, %d required); skipping alignment.",
            len(good_matches),
            _MIN_MATCH_COUNT,
        )
        return None

    inv_scale = 1.0 / detect_scale if detect_scale < 1.0 else 1.0
    src_pts = np.float32([keypoints_target[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2) * inv_scale
    dst_pts = np.float32([keypoints_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2) * inv_scale

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, _RANSAC_THRESHOLD)
    if H is None:
        logger.warning("Homography estimation failed; skipping alignment.")
        return None

    h, w = reference_img.shape[:2]
    return cv2.warpPerspective(target_img, H, (w, h))


def main() -> None:
    args = parse_args()

    reference_img = cv2.imread(args.reference)
    if reference_img is None:
        logger.error("Could not load reference image: %s", args.reference)
        sys.exit(1)

    Path(args.output).mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        f for f in os.listdir(args.input)
        if Path(f).suffix.lower() in _IMAGE_EXTENSIONS
    )

    # Keep the original reference for white balance; alignment reference is updated each iteration.
    wb_reference = reference_img

    for filename in tqdm(image_files, desc="Aligning", unit="img", dynamic_ncols=True):
        target_img = cv2.imread(os.path.join(args.input, filename))
        if target_img is None:
            logger.warning("Could not load %s; skipping.", filename)
            continue

        if args.white_balance:
            target_img = white_balance(wb_reference, target_img)

        aligned_img = align_images(reference_img, target_img, args.detect_scale, args.features)

        if aligned_img is None:
            # Alignment failed: advance the chain reference so the next frame aligns to this
            # frame's position, but do not write it to output.
            reference_img = target_img
            continue

        output_path = Path(args.output) / filename
        if not cv2.imwrite(str(output_path), aligned_img):
            logger.warning("Could not write %s; skipping.", filename)
            continue

        logger.info("Saved: %s", output_path)
        # Each aligned result becomes the reference for the next image to maintain cumulative drift correction.
        reference_img = aligned_img


if __name__ == "__main__":
    main()
