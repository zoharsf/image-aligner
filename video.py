import argparse
import logging
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import imageio.v3 as iio
import numpy as np
from tqdm import tqdm

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"})
_DEFAULT_DURATION = 1.0
_MP4_FOURCC = "avc1"  # H.264 in MP4 container; mp4v produces MPEG-4 Part 2 which QuickTime/Preview/browsers reject.

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class _WidthSpec(NamedTuple):
    mode: str   # "pixels" or "percent"
    value: float


def _positive_float(value: str) -> float:
    f = float(value)
    if f <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value!r}")
    return f


def _nonneg_float(value: str) -> float:
    f = float(value)
    if f < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value!r}")
    return f


def _parse_width(value: str) -> _WidthSpec:
    if value.endswith("%"):
        try:
            pct = float(value[:-1])
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid width: {value!r}")
        if pct <= 0:
            raise argparse.ArgumentTypeError(f"percentage must be > 0, got {value!r}")
        return _WidthSpec("percent", pct / 100.0)
    else:
        try:
            w = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid width: {value!r}")
        if w <= 0:
            raise argparse.ArgumentTypeError(f"width must be > 0, got {value!r}")
        return _WidthSpec("pixels", float(w))


def _compute_size(orig_h: int, orig_w: int, width_spec: _WidthSpec | None) -> tuple[int, int]:
    if width_spec is None:
        return (orig_h, orig_w)
    if width_spec.mode == "pixels":
        w = int(width_spec.value)
        h = round(w * orig_h / orig_w)
    else:
        w = round(orig_w * width_spec.value)
        h = round(orig_h * width_spec.value)
    # Ensure even dimensions for H.264 encoder compatibility.
    w += w % 2
    h += h % 2
    return (h, w)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an MP4 video or animated GIF from a directory of images"
    )
    parser.add_argument("--input", required=True, type=Path, help="Directory of images to encode")
    parser.add_argument("--output", required=True, type=Path, help="Output file path")
    parser.add_argument("--format", required=True, choices=("mp4", "gif"), help="Output format")
    parser.add_argument(
        "--duration",
        type=_positive_float,
        default=_DEFAULT_DURATION,
        help="Seconds each image is shown (default: 1.0)",
    )
    parser.add_argument(
        "--end-hold",
        type=_nonneg_float,
        default=0.0,
        dest="end_hold",
        help="Extra seconds to hold the final frame (default: 0.0)",
    )
    parser.add_argument(
        "--width",
        type=_parse_width,
        default=None,
        help="Output width as pixels (e.g. 800) or percentage of source (e.g. 50%%); height derived from aspect ratio",
    )
    return parser.parse_args()


def _list_image_paths(input_dir: Path) -> list[Path]:
    return sorted(
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in _IMAGE_EXTENSIONS
    )


def _load_frame_bgr(path: Path, size: tuple[int, int]) -> np.ndarray | None:
    frame = cv2.imread(str(path))
    if frame is None:
        return None
    if frame.shape[:2] != size:
        h, w = size
        frame = cv2.resize(frame, (w, h))
    return frame


def _verify_output_nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def write_mp4(
    image_paths: list[Path],
    output_path: Path,
    duration: float,
    size: tuple[int, int],
    end_hold: float = 0.0,
) -> None:
    h, w = size
    fps = 1.0 / duration
    fourcc = cv2.VideoWriter_fourcc(*_MP4_FOURCC)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    last_frame = None
    try:
        for path in tqdm(image_paths, desc="Encoding", unit="frame", dynamic_ncols=True, leave=True):
            frame = _load_frame_bgr(path, size)
            if frame is None:
                logger.warning("Could not load %s; skipping.", path.name)
                continue
            writer.write(frame)
            last_frame = frame

        if last_frame is not None and end_hold > 0.0:
            extra = round(end_hold / duration)
            for _ in range(extra):
                writer.write(last_frame)
    finally:
        writer.release()

    if not _verify_output_nonempty(output_path):
        logger.error("Failed to write MP4 to %s (codec may be unavailable)", output_path)
        sys.exit(1)


def write_gif(
    image_paths: list[Path],
    output_path: Path,
    duration: float,
    size: tuple[int, int],
    end_hold: float = 0.0,
) -> None:
    frames = []
    for path in tqdm(image_paths, desc="Encoding", unit="frame", dynamic_ncols=True, leave=True):
        frame = _load_frame_bgr(path, size)
        if frame is None:
            logger.warning("Could not load %s; skipping.", path.name)
            continue
        # imageio expects RGB; cv2 gives BGR.
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if not frames:
        logger.error("No frames could be loaded from %s", image_paths[0].parent)
        sys.exit(1)

    per_frame_ms = int(duration * 1000)
    durations = [per_frame_ms] * len(frames)
    if end_hold > 0.0:
        durations[-1] += int(end_hold * 1000)

    iio.imwrite(str(output_path), frames, duration=durations, loop=0)


def main() -> None:
    args = parse_args()

    image_paths = _list_image_paths(args.input)
    if not image_paths:
        logger.error("No images found in %s", args.input)
        sys.exit(1)

    first_frame = cv2.imread(str(image_paths[0]))
    if first_frame is None:
        logger.error("Could not load first image: %s", image_paths[0])
        sys.exit(1)

    orig_h, orig_w = first_frame.shape[:2]
    size = _compute_size(orig_h, orig_w, args.width)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "mp4":
        write_mp4(image_paths, args.output, args.duration, size, args.end_hold)
    else:
        write_gif(image_paths, args.output, args.duration, size, args.end_hold)

    logger.info("Saved: %s", args.output)


if __name__ == "__main__":
    main()
