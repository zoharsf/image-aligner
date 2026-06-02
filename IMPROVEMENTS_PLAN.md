# Image Aligner — Feature & Performance Improvements

## Context

`image-aligner` is a two-script CLI: `main.py` aligns a batch of images to a
reference (SIFT + FLANN + RANSAC homography, chained so each aligned frame
becomes the reference for the next), and `video.py` renders an aligned
directory into an MP4 or GIF. The two scripts are intentionally decoupled and
do not import each other.

The user wants four capabilities plus two extras:

1. A configurable **end-hold**: let the final frame linger in the output for a
   configurable duration.
2. **Optional white balancing** of every image against the reference.
3. **Configurable output resolution** (pixels or percentage), preserving the
   reference aspect ratio.
4. **Faster** alignment, keeping the existing chain behavior.
5. Extras: **tqdm progress bars** and a **one-command pipeline**.

The goal is a richer, faster preview tool while preserving the existing
decoupled architecture, the unaligned-fallback safety net, and the
mock-based unittest style.

---

## Decisions (from clarification)

- Performance: speed up chain mode only — no parallelism / behavior change to
  the chaining semantics.
- White balance: Reinhard LAB transfer (match per-channel mean **and** std),
  always against the **original** reference (never the running chained one).
- Resolution: a single `--width` accepting pixels (`800`) or a percent of the
  source (`50%`); height derived from the first frame's aspect ratio.
- Extras included: tqdm progress bars, one-command pipeline.
- Extras excluded: configurable match thresholds, letterbox fallback.

---

## Changes

### `main.py` — white balance + speed

**White balance (`--white-balance`, default off)**

- Add `white_balance(reference_img, target_img) -> np.ndarray` implementing
  Reinhard color transfer: convert both to LAB (`cv2.COLOR_BGR2LAB`, float32),
  for each L/A/B channel shift target to reference mean and scale by
  `std_ref / std_target` (guard divide-by-zero), clip to [0,255], convert back
  to BGR.
- Keep the **original** reference image in a separate variable in `main()` so
  WB always references the untouched original even though the alignment
  reference (`reference_img`) is reassigned each iteration (line 109).
- Apply WB to the target **before** alignment so both the aligned result and
  the unaligned fallback are balanced.

**Speed (chain mode preserved)**

- Add `--detect-scale` (float, default `0.5`, `1.0` disables). Detect
  keypoints/descriptors on a downscaled grayscale copy
  (`cv2.resize(gray, None, fx=s, fy=s)`), then multiply matched `src_pts`/
  `dst_pts` by `1/s` before `findHomography` so the homography and
  `warpPerspective` still operate at full resolution. This is the main win
  (SIFT cost scales with pixel count). *Note: this changes the default
  alignment path; `--detect-scale 1.0` restores exact current behavior.*
- Add `--features {sift,orb}` (default `sift`). For `orb`, build features with
  `cv2.ORB_create()` and match with `cv2.BFMatcher(cv2.NORM_HAMMING)` (FLANN
  KDTree only works on float descriptors); keep the existing FLANN path for
  SIFT. Refactor `align_images` to take the detector + matcher (or a small
  enum) so the ratio-test / RANSAC logic stays shared.
- Refactor `align_images(reference_img, target_img, ...)` signature to accept
  the new options (detect scale, feature backend). Keep the
  insufficient-matches and failed-homography fallbacks unchanged.

**Progress + args**

- Wrap the `image_files` loop in `main()` with `tqdm`.
- Extend `parse_args()` with `--white-balance` (store_true), `--detect-scale`,
  `--features`.

### `video.py` — end-hold + resolution + progress

**End-hold (`--end-hold`, seconds, default 0.0)**

- GIF (`write_gif`): pass a **per-frame duration list** to `iio.imwrite`
  (`[per_frame_ms] * n` with the last entry `+= end_hold_ms`). imageio v3
  accepts a per-frame list.
- MP4 (`write_mp4`): write the final frame `round(end_hold / duration)` extra
  times after the main loop (frame repetition is how MP4 holds a still).

**Resolution (`--width`, pixels or `N%`)**

- Add a `_parse_width(value: str)` argparse type returning a tagged value:
  absolute pixels (int) or a fraction (float from `N%`).
- In `main()`, derive the target `size` from the first frame's aspect ratio:
  for pixels, `w = width`, `h = round(width * orig_h / orig_w)`; for percent,
  scale both dims by the fraction. Pass this `size` into the existing
  `_load_frame_bgr` resize path (no new resize code needed). Default (no
  `--width`) keeps the first-frame size as today.
- Ensure even dimensions for MP4 (round W/H to nearest even) since some H.264
  encoders reject odd dimensions.

**Progress + args**

- Wrap the frame loops in `write_mp4` / `write_gif` with `tqdm`.
- Extend `parse_args()` with `--end-hold` (`_positive_float`-style but allowing
  0) and `--width`.

### One-command pipeline — `Makefile`

- Add an `all` target that runs `run` then `video` as sequential subprocesses
  (preserves the no-import decoupling). Thread the new options through new
  variables: `WHITE_BALANCE`, `DETECT_SCALE`, `FEATURES`, `WIDTH`, `END_HOLD`.
- Existing `run` / `video` targets gain the new pass-through flags.

### Dependencies & docs

- Add `tqdm` to the install command in `CLAUDE.md` and (if present) any README.
- Update `CLAUDE.md` command/architecture sections to document the new flags,
  the WB-against-original-reference detail, and the detect-scale default
  behavior change.

---

## Tests (extend existing mock-based unittest suites)

`test_main.py`:
- `white_balance`: on small hand-built arrays, assert output channel mean/std
  approach the reference's; assert zero-std guard doesn't divide by zero.
- detect-scale: with a mocked detector, assert detection runs on a resized
  image and matched points are scaled back by `1/s` before `findHomography`.
- ORB path: assert `BFMatcher`/`NORM_HAMMING` is used when `--features orb`.
- `parse_args`: new flags parse and default correctly.

`test_video.py`:
- `_parse_width`: `"800"` -> pixels, `"50%"` -> fraction, invalid -> exits.
- size derivation preserves aspect ratio for both pixel and percent inputs;
  resulting MP4 dims are even.
- end-hold MP4: assert the writer gets the expected extra last-frame writes.
- end-hold GIF: assert `imwrite` receives a per-frame duration list with the
  last entry extended.
- `parse_args`: `--end-hold`, `--width` parse and default correctly.

---

## Verification

1. Install deps: `pip install opencv-python numpy imageio tqdm`.
2. Unit tests: `python3 -m unittest test_main test_video` (all pass).
3. End-to-end on a real image set:
   - `python3 main.py --reference ref.jpg --input in/ --output out/ --white-balance --detect-scale 0.5`
     — confirm progress bar, balanced colors, and that timing improves vs
     `--detect-scale 1.0`.
   - `python3 video.py --input out/ --output preview.mp4 --format mp4 --width 50% --end-hold 2.0`
     — confirm scaled resolution, ratio preserved, and the last frame holds ~2s.
   - Repeat with `--format gif --width 800` and verify the GIF's final frame
     lingers and dimensions match.
   - `make all WHITE_BALANCE=--white-balance WIDTH=800 END_HOLD=2.0` runs the
     full pipeline in one command.
