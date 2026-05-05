#!/usr/bin/env python3
"""
super8_to_video.py
------------------
Converts Super8 film strip scans to an MP4 video.

Pipeline per strip:
  1. Rotate 90° CCW — frames now stack top (earlier) to bottom (later),
     content already correctly oriented, no further rotation needed.
  2. Detect sprocket holes in the right-side column region to find
     frame row boundaries (sprocket centre = frame boundary per Super8 spec).
  3. Infer scan DPI from sprocket pitch (5.79mm per frame).
  4. Find column crop: left edge = past scanner bed, right edge = where
     the overexposed sprocket region begins.
  5. Crop each frame and save. Stitch into video.

Requirements:
    pip install Pillow numpy scipy opencv-python-headless
    brew install ffmpeg   (macOS)  |  sudo apt install ffmpeg  (Linux)

Usage:
    python3 super8_to_video.py --input ./scans --output film.mp4
    python3 super8_to_video.py --input ./scans --fps 18 --auto-levels --debug
    python3 super8_to_video.py --input ./scans --frames-dir ./preview
"""

import argparse
import datetime
import glob
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from scipy.signal import find_peaks


# ─────────────────────────────────────────────────────────────────────────────
# Frame extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_frames_from_strip(img_path, sprocket_brightness=220, debug=False):
    """
    Extract individual landscape Super8 frames from one horizontal strip scan.

    Returns a list of PIL Images in top-to-bottom order (earlier to later).
    """
    img = Image.open(img_path)
    orig_w, orig_h = img.size

    if debug:
        print(f"  {Path(img_path).name}: original {orig_w}w × {orig_h}h")

    # ── Step 1: rotate 90° CCW ────────────────────────────────────────────────
    # Frames now stack vertically. Content is already correctly oriented.
    # No further rotation is applied anywhere in the pipeline.
    rotated = img.rotate(90, expand=True)
    arr = np.array(rotated)
    h, w = arr.shape[:2]   # h = along film (tall), w = across film (1008px)

    if debug:
        print(f"  Rotated: {w}w × {h}h")

    # ── Step 2: detect sprocket holes ────────────────────────────────────────
    # Sprocket holes are on the RIGHT side of the rotated image (overexposed,
    # bright ~190-250). Isolate the right ~28% of columns and detect bright
    # peaks along the row axis.
    perf_col_start = int(w * 0.72)
    perf_col_end   = w

    perf_region = arr[:, perf_col_start:perf_col_end, :]
    perf_bright  = perf_region.mean(axis=(1, 2))
    smoothed     = np.convolve(perf_bright, np.ones(7) / 7, mode='same')

    peaks, _ = find_peaks(smoothed, height=sprocket_brightness, distance=400)

    if len(peaks) < 2:
        print(f"  WARNING: only {len(peaks)} sprocket hole(s) detected in {img_path}")
        print(f"  Try --sprocket-brightness {int(sprocket_brightness * 0.85):.0f}")
        return []

    # ── Step 3: infer DPI from sprocket pitch ─────────────────────────────────
    # Super8 frame pitch = 5.79mm centre-to-centre.
    FRAME_PITCH_MM = 5.79
    pitch_px = float(np.diff(peaks).mean())
    dpi      = pitch_px / (FRAME_PITCH_MM / 25.4)

    if debug:
        spacings = np.diff(peaks)
        print(f"  Sprocket holes: {len(peaks)}")
        print(f"  Row centres: {peaks.tolist()}")
        print(f"  Spacings (px): {spacings.tolist()}  mean={pitch_px:.1f}")
        print(f"  Inferred DPI: {dpi:.0f}")

    # ── Step 4: column crop ───────────────────────────────────────────────────
    # Use mid-frame rows (quarter-points between sprocket centres) to measure
    # column brightness without sprocket hole contamination.
    mid_rows = []
    for i in range(len(peaks) - 1):
        gap = peaks[i + 1] - peaks[i]
        mid_rows.append(peaks[i] + gap // 4)
        mid_rows.append(peaks[i] + 3 * gap // 4)

    col_brightness = arr[mid_rows, :, :].mean(axis=0).mean(axis=1)  # (w,)

    # Left edge: first column past the dark scanner bed
    col_left = 0
    for c in range(w):
        if col_brightness[c] > 100:
            col_left = c
            break

    # Right edge: first column where overexposed sprocket area begins (>183)
    col_right = w
    for c in range(w):
        if col_brightness[c] > 183:
            col_right = c
            break

    if debug:
        print(f"  Column crop: {col_left}–{col_right} ({col_right - col_left}px)")

    # ── Step 5: extract one frame per sprocket interval ───────────────────────
    # Super8 spec: frame boundary passes through the sprocket hole centre.
    # Each frame spans from peaks[i] to peaks[i+1].
    rotated_img = Image.fromarray(arr)
    frames = []
    min_height = int(0.5 * pitch_px)

    for i in range(len(peaks) - 1):
        row_start = int(peaks[i])
        row_end   = int(peaks[i + 1])

        if row_end - row_start < min_height:
            if debug:
                print(f"  Frame {i}: skipped (too short)")
            continue

        frame = rotated_img.crop((col_left, row_start, col_right, row_end))
        if frame.width == 0 or frame.height == 0:
            if debug:
                print(f"  Frame {i}: skipped (empty crop)")
            continue
        frames.append(frame)

        if debug:
            print(f"  Frame {i}: rows {row_start}–{row_end}, "
                  f"size={frame.size}, ratio={frame.width/frame.height:.3f}")

    return frames


# ─────────────────────────────────────────────────────────────────────────────
# Colour grading
# ─────────────────────────────────────────────────────────────────────────────

def auto_levels(frame):
    """Stretch histogram per channel (1st–99th percentile)."""
    a = np.array(frame).astype(float)
    out = np.zeros_like(a)
    for c in range(3):
        ch = a[:, :, c]
        lo, hi = np.percentile(ch, 1), np.percentile(ch, 99)
        out[:, :, c] = np.clip((ch - lo) / (hi - lo), 0, 1) * 255 if hi > lo else ch
    return Image.fromarray(out.astype(np.uint8))


def apply_film_look(frame, warmth=1.05, contrast=1.1, saturation=0.9):
    """Subtle Super8 look: warmth, gentle contrast, mild desaturation."""
    if warmth != 1.0:
        r, g, b = frame.split()
        r = r.point(lambda x: min(255, int(x * warmth)))
        frame = Image.merge('RGB', (r, g, b))
    if contrast   != 1.0: frame = ImageEnhance.Contrast(frame).enhance(contrast)
    if saturation != 1.0: frame = ImageEnhance.Color(frame).enhance(saturation)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# Video assembly
# ─────────────────────────────────────────────────────────────────────────────

def frames_to_video_ffmpeg(frames_dir, output_path, fps, output_width):
    import subprocess
    cmd = [
        'ffmpeg', '-y',
        '-framerate', str(fps),
        '-i', os.path.join(frames_dir, 'frame_%06d.jpg'),
        '-vf', f'scale={output_width}:-2',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
        '-pix_fmt', 'yuv420p',
        output_path
    ]
    print(f"  {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  ffmpeg error:\n{r.stderr[-500:]}")
        return False
    return True


def frames_to_video_opencv(frames_dir, output_path, fps, output_width):
    import cv2
    paths = sorted(glob.glob(os.path.join(frames_dir, 'frame_*.jpg')))
    if not paths:
        return False
    fst = cv2.imread(paths[0])
    oh, ow = fst.shape[:2]
    out_h = int(output_width * oh / ow)
    if out_h % 2: out_h += 1
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (output_width, out_h))
    for p in paths:
        writer.write(cv2.resize(cv2.imread(p), (output_width, out_h)))
    writer.release()
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Scratch & dust removal
# ─────────────────────────────────────────────────────────────────────────────

def remove_scratches_and_dust(frame_pil):
    """
    Detect and inpaint film scratches (vertical lines) and dust (small specks).

    Scratches: identified by high horizontal-to-vertical gradient anisotropy,
    then filtered to keep only tall/thin shapes (h>=40, w<=8, aspect>=6).
    Dust: small isolated blobs found via morphological top-hat/black-hat.
    Both are reconstructed using OpenCV's Telea inpainting algorithm.
    """
    img = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # ── Scratch mask ──────────────────────────────────────────────────────────
    gx    = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy    = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    abs_x = np.abs(gx)
    aniso = abs_x / (np.abs(gy) + 1.0)

    raw = ((aniso > 5) & (abs_x > 10)).astype(np.uint8) * 255

    # Thin horizontally → connect vertically → require minimum run length
    raw = cv2.erode(raw,  cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    raw = cv2.dilate(raw, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)), iterations=2)
    raw = cv2.erode(raw,  cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30)))

    scratch_mask = np.zeros_like(raw)
    for cnt in cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch >= 40 and cw <= 8 and (ch / max(cw, 1)) >= 6:
            scratch_mask[y:y+ch, max(0,x-1):min(w,x+cw+1)] = 255

    # ── Dust mask ─────────────────────────────────────────────────────────────
    ker      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    tophat   = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,   ker)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker)
    _, d1    = cv2.threshold(tophat,   25, 255, cv2.THRESH_BINARY)
    _, d2    = cv2.threshold(blackhat, 25, 255, cv2.THRESH_BINARY)
    dust_raw = cv2.bitwise_or(d1, d2)

    ker_sm   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dust_raw = cv2.dilate(cv2.erode(dust_raw, ker_sm), ker_sm)

    dust_mask = np.zeros_like(dust_raw)
    for cnt in cv2.findContours(dust_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if 4 < cv2.contourArea(cnt) < 150:
            cv2.drawContours(dust_mask, [cnt], -1, 255, cv2.FILLED)

    # ── Inpaint ───────────────────────────────────────────────────────────────
    mask   = cv2.bitwise_or(scratch_mask, dust_mask)
    result = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


# ─────────────────────────────────────────────────────────────────────────────
# Video stabilisation
# ─────────────────────────────────────────────────────────────────────────────

def _compute_transforms(cv_frames):
    """Lucas-Kanade optical flow → per-pair rigid transform (dx, dy, angle)."""
    transforms = []
    for i in range(len(cv_frames) - 1):
        prev = cv2.cvtColor(cv_frames[i],   cv2.COLOR_BGR2GRAY)
        curr = cv2.cvtColor(cv_frames[i+1], cv2.COLOR_BGR2GRAY)
        pts  = cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.01,
                                        minDistance=30, blockSize=3)
        if pts is None or len(pts) < 8:
            transforms.append((0.0, 0.0, 0.0)); continue

        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, pts, None)
        good_p = pts[status.ravel() == 1]
        good_n = nxt[status.ravel() == 1]
        if len(good_p) < 6:
            transforms.append((0.0, 0.0, 0.0)); continue

        M, _ = cv2.estimateAffinePartial2D(good_p, good_n,
                                            method=cv2.RANSAC,
                                            ransacReprojThreshold=3)
        if M is None:
            transforms.append((0.0, 0.0, 0.0)); continue

        transforms.append((M[0,2], M[1,2], np.arctan2(M[1,0], M[0,0])))
    return np.array(transforms)


def _smooth1d(arr, radius):
    k = np.ones(2 * radius + 1) / (2 * radius + 1)
    return np.convolve(np.pad(arr, radius, mode='edge'), k, mode='valid')


def stabilise_frames(pil_frames, smooth_radius=15):
    """
    Stabilise a list of PIL Images using Lucas-Kanade optical flow.

    Steps:
      1. Normalise frames to median size (variable heights from sprocket spacing).
      2. Compute frame-to-frame rigid transforms (translation + rotation).
      3. Build cumulative trajectory, smooth with a moving average window.
      4. Warp each frame by the corrective transform.
      5. Crop all frames to a common inner rectangle (removes black borders).

    Returns a list of stabilised PIL Images, all the same size.
    """
    if len(pil_frames) < 2:
        return pil_frames

    # Normalise to median size
    med_w = int(np.median([f.width  for f in pil_frames]))
    med_h = int(np.median([f.height for f in pil_frames]))
    cv_frames = [
        cv2.resize(cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR), (med_w, med_h))
        for f in pil_frames
    ]

    transforms = _compute_transforms(cv_frames)
    trajectory = np.cumsum(transforms, axis=0)
    radius     = min(smooth_radius, max(1, len(trajectory) // 2))
    smoothed   = np.column_stack([_smooth1d(trajectory[:, c], radius) for c in range(3)])
    corrections = smoothed - trajectory
    all_corr    = np.vstack([[0.0, 0.0, 0.0], corrections])

    h, w     = cv_frames[0].shape[:2]
    warped   = []
    max_dx   = max_dy = 0.0

    for frame, (dx, dy, da) in zip(cv_frames, all_corr):
        M = np.array([[np.cos(da), -np.sin(da), dx],
                      [np.sin(da),  np.cos(da), dy]], dtype=np.float32)
        warped.append(cv2.warpAffine(frame, M, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0))
        max_dx = max(max_dx, abs(dx))
        max_dy = max(max_dy, abs(dy))

    # Crop to safe inner rectangle
    px = int(np.ceil(max_dx)) + 2
    py = int(np.ceil(max_dy)) + 2
    result = [
        Image.fromarray(cv2.cvtColor(f[py:h-py, px:w-px], cv2.COLOR_BGR2RGB))
        for f in warped
    ]
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Convert Super8 film strip scans to video'
    )
    ap.add_argument('--input',  '-i', required=True,
                    help='Folder containing TIF/JPG strip scans')
    ap.add_argument('--output', '-o', default='super8_film.mp4')
    ap.add_argument('--fps',    type=float, default=18,
                    help='Frames per second (default 18 = Super8 silent)')
    ap.add_argument('--output-width', type=int, default=1920)
    ap.add_argument('--auto-levels',  action='store_true',
                    help='Per-channel auto levels colour correction')
    ap.add_argument('--film-look',    action='store_true',
                    help='Subtle Super8 look (warmth, contrast, desaturation)')
    ap.add_argument('--frames-dir',   default=None,
                    help='Save extracted frames here for inspection')
    ap.add_argument('--sprocket-brightness', type=float, default=220,
                    help='Min brightness for sprocket detection (default 220; '
                         'lower if frames are missed)')
    ap.add_argument('--debug', action='store_true',
                    help='Verbose per-strip output')
    ap.add_argument('--denoise-scratches', action='store_true',
                    help='Remove film scratches and dust via inpainting')
    ap.add_argument('--stabilize', action='store_true',
                    help='Stabilise jitter using optical flow')
    ap.add_argument('--stabilize-window', type=int, default=15,
                    help='Stabilisation smoothing window in frames (default 15)')
    args = ap.parse_args()

    # Find input files sorted by creation date, oldest first
    exts  = ['*.tif', '*.tiff', '*.TIF', '*.TIFF', '*.jpg', '*.JPG', '*.jpeg']
    files = list(set(f for e in exts for f in glob.glob(os.path.join(args.input, e))))
    files.sort(key=lambda f: getattr(os.stat(f), 'st_birthtime', os.stat(f).st_ctime))

    if not files:
        print(f"ERROR: no scans found in '{args.input}'"); sys.exit(1)

    print(f"Found {len(files)} strip scan(s), ordered by creation date:")
    for f in files:
        ts = getattr(os.stat(f), 'st_birthtime', os.stat(f).st_ctime)
        print(f"  {datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')}  "
              f"{Path(f).name}")

    all_frames = []
    for path in files:
        print(f"\nProcessing: {Path(path).name}")
        frames = extract_frames_from_strip(
            path,
            sprocket_brightness=args.sprocket_brightness,
            debug=args.debug
        )
        print(f"  → {len(frames)} frame(s)"
              + (f"  size={frames[0].size}" if frames else ""))
        all_frames.extend(frames)

    total = len(all_frames)
    if total == 0:
        print("ERROR: no frames extracted — run with --debug to diagnose")
        sys.exit(1)

    duration = total / args.fps
    print(f"\nTotal: {total} frames  ({duration:.1f}s at {args.fps} fps)")

    # ── Scratch & dust removal ────────────────────────────────────────────────
    if args.denoise_scratches:
        print("Removing scratches and dust...")
        for i in range(total):
            if i % 10 == 0: print(f"  {i}/{total}", end='\r')
            all_frames[i] = remove_scratches_and_dust(all_frames[i])
        print(f"  {total}/{total} done")

    # ── Stabilisation ─────────────────────────────────────────────────────────
    if args.stabilize:
        print(f"Stabilising ({total} frames, window={args.stabilize_window})...")
        all_frames = stabilise_frames(all_frames, smooth_radius=args.stabilize_window)
        total = len(all_frames)
        print(f"  Done → {total} frames at {all_frames[0].size}")

    # ── Colour correction ─────────────────────────────────────────────────────
    if args.auto_levels or args.film_look:
        print("Applying colour correction...")
        for i in range(total):
            if i % 20 == 0: print(f"  {i}/{total}", end='\r')
            if args.auto_levels: all_frames[i] = auto_levels(all_frames[i])
            if args.film_look:   all_frames[i] = apply_film_look(all_frames[i])
        print(f"  {total}/{total} done")

    keep = args.frames_dir is not None
    fdir = args.frames_dir or '/tmp/super8_frames'
    os.makedirs(fdir, exist_ok=True)
    print(f"Writing frames to: {fdir}")
    for i, fr in enumerate(all_frames):
        if fr.width == 0 or fr.height == 0:
            print(f"  Warning: skipping empty frame {i}")
            continue
        fr.save(os.path.join(fdir, f'frame_{i:06d}.jpg'), 'JPEG', quality=95)
    if keep:
        print(f"Frames saved to: {fdir}")

    print(f"\nAssembling: {args.output}")
    use_ffmpeg = False
    try:
        import subprocess
        use_ffmpeg = subprocess.run(['ffmpeg', '-version'],
                                    capture_output=True).returncode == 0
    except FileNotFoundError:
        pass

    if not use_ffmpeg:
        print("  (ffmpeg not found — using OpenCV; install ffmpeg for better quality)")
        print("    macOS: brew install ffmpeg  |  Linux: sudo apt install ffmpeg")

    ok = (frames_to_video_ffmpeg if use_ffmpeg else frames_to_video_opencv)(
        fdir, args.output, args.fps, args.output_width)

    if not keep:
        shutil.rmtree(fdir, ignore_errors=True)

    if ok:
        mb = os.path.getsize(args.output) / 1e6
        print(f"\nDone → {args.output}  ({mb:.1f} MB, {duration:.1f}s)")
    else:
        print("\nERROR: video assembly failed")
        sys.exit(1)


if __name__ == '__main__':
    main()
