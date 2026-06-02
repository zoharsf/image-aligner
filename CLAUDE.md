# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Install dependencies:**
```bash
pip install opencv-python numpy imageio tqdm
```

**Run alignment:**
```bash
python3 main.py --reference <reference_image> --input <input_dir> --output <output_dir> \
  [--white-balance] [--detect-scale 0.5] [--features sift|orb]
```

**Render aligned frames as MP4 or GIF:**
```bash
python3 video.py --input <input_dir> --output <output_file> --format mp4|gif \
  [--duration <seconds_per_frame>] [--end-hold <seconds>] [--width <pixels_or_percent>]
```

**Run tests:**
```bash
python3 -m unittest test_main test_video
```

**Makefile targets:** `make run`, `make video`, `make all` (run then video), `make clean`.
Override variables: `WHITE_BALANCE=--white-balance DETECT_SCALE=0.5 FEATURES=sift WIDTH=800 END_HOLD=2.0`.

## Architecture

Two-script pipeline: `main.py` aligns a batch of images to a reference, and `video.py` consumes the aligned directory and emits a single MP4 or animated GIF for preview. The two scripts do not import each other; `video.py` is intentionally decoupled and can operate on any directory of same-sized images.

**Alignment pipeline (`main.py`):**
1. Load reference image and all images in the input directory
2. Optionally white-balance each target against the **original** reference (Reinhard LAB transfer — `--white-balance`)
3. For each image, optionally downscale for keypoint detection (`--detect-scale`, default 0.5; use 1.0 for full-res)
4. Detect features with SIFT (FLANN matcher) or ORB (BFMatcher/NORM_HAMMING) — `--features`
5. Match features with Lowe's ratio test (threshold: 0.75)
6. Compute homography via RANSAC (requires ≥10 good matches; falls back to unaligned image if insufficient)
7. Apply perspective warp at full resolution and write result to output directory
8. Use the just-aligned image as the reference for the next iteration (cumulative/chain alignment)

**Key functions in `main.py`:**
- `align_images(reference_img, target_img, detect_scale=1.0, features="sift")` — core feature-matching + homography logic
- `white_balance(reference_img, target_img)` — Reinhard LAB color transfer; always applied against the original reference, not the running chain reference
- `main()` — orchestrates file I/O and iterates through input directory

**Key functions in `video.py`:**
- `write_mp4(..., end_hold=0.0)` — encodes via `cv2.VideoWriter` (H.264/avc1); repeats the final frame to implement end-hold
- `write_gif(..., end_hold=0.0)` — encodes via `imageio.v3.imwrite`, BGR→RGB; passes a per-frame duration list so the last frame can linger
- `_load_frame_bgr(...)` — resizes mismatched frames to the target size
- `_parse_width(value)` — parses `--width` as pixels (`"800"`) or fraction (`"50%"`)
- `_compute_size(orig_h, orig_w, width_spec)` — derives (h, w) from width spec, enforcing even dimensions for H.264 compatibility

**Tests:** `test_main.py` and `test_video.py` use `unittest.mock` to patch `cv2` and `imageio` calls. `test.py` is empty and unused. `test_generator.py` is a helper that uses AppleScript/xdotool to trigger Copilot test generation — not part of the alignment or video logic.
