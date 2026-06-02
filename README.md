# image-aligner

Align a burst of images to a reference frame and render the result as an MP4 or animated GIF. Built for timelapse, astrophotography stacks, stop-motion, and any sequence where the camera drifts between shots.

---

## Pipeline

```mermaid
flowchart LR
    ref(["reference.jpg"])
    input(["input/*.jpg …"])
    main["main.py, align + warp"]
    aligned(["aligned/*.jpg …"])
    video["video.py, encode"]
    mp4(["preview.mp4"])
    gif(["preview.gif"])

    ref --> main
    input --> main
    main --> aligned
    aligned --> video
    video --> mp4
    video --> gif
```

The two scripts are independent: `video.py` works on any directory of same-sized images and has no knowledge of how they were aligned.

---

## Install

```bash
pip install opencv-python numpy imageio tqdm
```

---

## Quick start

```bash
# 1. Align
python3 main.py --reference frames/frame_000.jpg --input frames/ --output aligned/

# 2. Render
python3 video.py --input aligned/ --output preview.mp4 --format mp4 --duration 0.5

# Or both in one step
make all REFERENCE=frames/frame_000.jpg INPUT_DIR=frames/
```

---

## Alignment — `main.py`

### How chain alignment works

Each aligned frame becomes the reference for the next, rather than every frame being compared to the original. This corrects gradual drift: if frame 50 has drifted 30 px from frame 1, aligning it directly to frame 1 produces a larger, more distorted warp than aligning it to frame 49.

```
reference.jpg
      │
      ▼
frame_001 ──► [ SIFT → match → RANSAC → warp ] ──► aligned_001
                                                         │
      ┌──────────────────────────────────────────────────┘
      │  (aligned_001 becomes the new reference)
      ▼
frame_002 ──► [ SIFT → match → RANSAC → warp ] ──► aligned_002
                                                         │
      ┌──────────────────────────────────────────────────┘
      ▼
     ...
```

If any step fails — too few matches, RANSAC cannot converge, no keypoints — the frame is excluded from output, a warning is logged, and the chain advances to that frame's position so the next image aligns correctly.

### Per-image steps

1. Convert both images to grayscale (optionally at a reduced scale — see `--detect-scale`)
2. Detect keypoints and descriptors (SIFT or ORB)
3. Match descriptors with FLANN or BFMatcher
4. Filter matches with Lowe's ratio test (threshold 0.75)
5. Estimate a homography with RANSAC (requires ≥ 10 inliers)
6. Apply `warpPerspective` at **full resolution**

### Flags

```bash
python3 main.py \
  --reference <path>          # required — first reference frame
  --input     <dir>           # required — directory of input images
  --output    <dir>           # required — output directory (created if absent)
  --white-balance             # enable Reinhard LAB color transfer (see below)
  --detect-scale  0.5         # keypoint detection scale factor (default 0.5)
  --features      sift|orb    # feature detector (default sift)
```

---

### Feature: White balance  `--white-balance`

Matches the color distribution of each image to the **original** reference using Reinhard's LAB color transfer. Applied before alignment so fallback (unaligned) frames are also balanced.

```
For each channel c in { A, B }:   (L is left unchanged to preserve exposure)

  output[c] = ( target[c] − μ_t ) × ( σ_r / σ_t ) + μ_r

  μ = channel mean,  σ = channel standard deviation
  subscript r = reference,  t = target
```

The white-balance reference is always the original `--reference` image — it is never updated as the chain alignment reference is.

```bash
python3 main.py --reference ref.jpg --input frames/ --output aligned/ --white-balance
```

---

### Feature: Detection scale  `--detect-scale`

SIFT keypoint detection cost scales with pixel count. Downscaling images for detection and then scaling the matched coordinates back lets the warp still run at full resolution while cutting detection time significantly.

```
  full image                    detection image (--detect-scale 0.5)
  ┌──────────────────────┐      ┌───────────────┐
  │                      │      │               │
  │     4000 × 3000      │  ──► │  2000 × 1500  │   SIFT scans ~4× fewer pixels
  │                      │      │    · · · ·    │
  └──────────────────────┘      └───────────────┘
                                        │
                           coords × (1 / scale) = × 2
                                        │
                           warpPerspective at 4000 × 3000  ✓
```

| `--detect-scale` | Pixels scanned | Notes |
|:---:|:---:|---|
| `1.0` | 100 % | Exact original behaviour |
| `0.5` | 25 % | Default — 2–4× faster with minimal accuracy loss |
| `0.25` | 6 % | Useful for very high-resolution sources |

Use `--detect-scale 1.0` to restore the pre-optimisation behaviour.

Use `--features orb` for an additional speedup; ORB uses a binary descriptor with Hamming matching instead of FLANN.

---

## Rendering — `video.py`

### Flags

```bash
python3 video.py \
  --input    <dir>        # required — directory of aligned images
  --output   <path>       # required — output file path
  --format   mp4|gif      # required — output format
  --duration 1.0          # seconds each frame is shown (default 1.0)
  --end-hold 0.0          # extra seconds to hold the final frame (default 0)
  --width    <px|%>       # output width in pixels or % of source (default: source size)
```

---

### Feature: End-hold  `--end-hold`

Holds the final frame for a configurable duration before the video ends or the GIF loops.

```
  --duration 1.0  --end-hold 3.0

  ┌──────┬──────┬──────┬──────────────────────────────┐
  │  f1  │  f2  │  f3  │  f3  ·  ·  ·  ·  ·  ·  ·  │
  └──────┴──────┴──────┴──────────────────────────────┘
    1 s    1 s    1 s   ├──────── 3 s hold ───────────┤

  MP4: final frame repeated  round(end_hold / duration)  times
  GIF: last entry in the per-frame duration list is extended
```

```bash
python3 video.py --input aligned/ --output out.mp4 --format mp4 --duration 1.0 --end-hold 3.0
```

---

### Feature: Output resolution  `--width`

Scales the output while preserving the source aspect ratio. Accepts an absolute pixel width or a percentage of the source dimensions.

```
  source frame: 4000 × 3000

  --width 800                        --width 25%
  ┌──────────────────────┐           ┌─────┐
  │                      │           │     │
  │     4000 × 3000      │  ──►  800 │     │ 600      or ──►  1000 × 750
  │                      │           │     │
  └──────────────────────┘           └─────┘
                              aspect ratio preserved in both cases
```

Width and height are rounded up to the nearest even number so the H.264 encoder does not reject odd dimensions.

```bash
# Absolute width
python3 video.py --input aligned/ --output out.mp4 --format mp4 --width 800

# Percentage of source
python3 video.py --input aligned/ --output out.mp4 --format mp4 --width 50%
```

---

## Makefile

```bash
make run    # align only
make video  # render only
make all    # align then render
make clean  # remove aligned/
```

Override variables on the command line:

| Variable | Default | Description |
|---|---|---|
| `REFERENCE` | `reference.jpg` | Reference frame path |
| `INPUT_DIR` | `input_images` | Input directory |
| `OUTPUT_DIR` | `aligned_images` | Aligned output directory |
| `VIDEO_OUTPUT` | `preview.mp4` | Rendered output path |
| `VIDEO_FORMAT` | `mp4` | `mp4` or `gif` |
| `VIDEO_DURATION` | `1.0` | Seconds per frame |
| `WHITE_BALANCE` | _(off)_ | Set to `--white-balance` to enable |
| `DETECT_SCALE` | `0.5` | Detection downscale factor |
| `FEATURES` | `sift` | `sift` or `orb` |
| `WIDTH` | _(source size)_ | Output width, e.g. `800` or `50%` |
| `END_HOLD` | `0.0` | Seconds to hold final frame |

```bash
make all WHITE_BALANCE=--white-balance WIDTH=800 END_HOLD=3.0
```

---

## Tests

```bash
python3 -m unittest test_main test_video -v
```
