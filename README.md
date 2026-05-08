# Super-Super8

A Python script that converts scanned Super 8 film strips into a digital MP4 video. It automatically detects individual frames using sprocket hole analysis, crops them to the correct aspect ratio, and optionally applies scratch removal, stabilisation, and colour correction.

Built for scans produced by a **Plustek OpticFilm 8100** (or similar 35mm flatbed scanners used for Super 8), where each scan is a horizontal strip containing multiple frames side by side.

---

## How it works

Each scan file is a landscape image containing a strip of Super 8 frames. The script:

1. **Rotates** the strip 90° CCW so frames stack top-to-bottom in chronological order
2. **Detects sprocket holes** — the bright perforations on the film edge — using peak detection on the column brightness profile
3. **Infers scan DPI** from the measured sprocket pitch (5.79 mm per frame, per SMPTE 195M spec)
4. **Crops each frame** to the exposed image area, removing scanner bed and sprocket borders
5. **Sorts strips** by file creation date (oldest first) to preserve the original filming order
6. **Assembles** all frames into an MP4 using ffmpeg (or OpenCV as fallback)

Optional post-processing steps can be applied before encoding: scratch and dust removal, video stabilisation, and colour correction.

---

## Requirements

### Python packages

```bash
pip install Pillow numpy scipy opencv-python-headless
```

### ffmpeg (recommended)

ffmpeg produces significantly better video quality than the OpenCV fallback. Install it once at the system level — outside the virtual environment.

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg
```

### Python version

Python 3.9 or later.

---

## Installation

```bash
# Clone the repo
git clone https://github.com/your-username/super8_to_video.git
cd super8_to_video

# Create and activate a virtual environment
python3 -m venv super8_env
source super8_env/bin/activate      # macOS / Linux
# super8_env\Scripts\activate       # Windows

# Install dependencies
pip install Pillow numpy scipy opencv-python-headless
```

---

## Usage

### Basic

```bash
python3 super8_to_video.py --input ./scans --output film.mp4
```

### With post-processing

```bash
# Full pipeline: scratch removal + stabilisation + colour correction
python3 super8_to_video.py \
    --input ./scans \
    --output film.mp4 \
    --denoise-scratches \
    --stabilize \
    --auto-levels
```

### Inspect frames before encoding

```bash
# Save extracted frames to a folder for review before committing to video
python3 super8_to_video.py \
    --input ./scans \
    --frames-dir ./preview_frames
```

---

## All options

| Flag | Default | Description |
|---|---|---|
| `--input`, `-i` | *(required)* | Folder containing the TIF/JPG strip scans |
| `--output`, `-o` | `super8_film.mp4` | Output video file path |
| `--fps` | `18` | Frames per second. Use `18` for silent Super 8, `24` for sound |
| `--output-width` | `1920` | Output video width in pixels. Height is calculated automatically |
| `--denoise-scratches` | off | Remove film scratches and dust via inpainting |
| `--stabilize` | off | Stabilise camera jitter using optical flow |
| `--stabilize-window` | `15` | Smoothing window radius in frames for stabilisation |
| `--auto-levels` | off | Per-channel histogram stretch (corrects exposure and colour cast) |
| `--film-look` | off | Subtle Super 8 aesthetic: slight warmth, contrast boost, mild desaturation |
| `--frames-dir` | *(temp)* | Save extracted frames to this folder instead of a temp directory |
| `--sprocket-brightness` | `220` | Minimum brightness threshold for sprocket hole detection. Lower this (try `180`) if frames are being missed |
| `--debug` | off | Print detailed per-strip diagnostic output |

---

## Input file requirements

- **Format**: TIF or JPG (TIF recommended for quality)
- **Orientation**: landscape — the strip runs horizontally with frames side by side
- **Sprocket position**: the script expects sprocket holes on the **right side** of the rotated image (i.e. the bottom edge of the original horizontal scan). This matches the default output of the Plustek OpticFilm 8100.
- **Naming**: files are sorted by **creation date** (oldest first), not by filename. This preserves the original filming order across multiple scan sessions. Name your files consistently (e.g. `strip_001.tif`, `strip_002.tif`) to make the order predictable on systems where creation date metadata may not be preserved.
- **Multiple strips**: place all strips for a single film in one folder. The script processes them in order and concatenates all frames into one video.

---

## Post-processing details

### Scratch and dust removal (`--denoise-scratches`)

Film transport scratches appear as thin vertical lines running through multiple frames. Dust appears as small isolated specks.

**Detection method:** Scratches are identified using gradient anisotropy — a vertical scratch has a strong horizontal gradient (across the line) and a weak vertical gradient (along it). The ratio of the two identifies scratch candidates. Morphological operations then filter the result to keep only shapes that are genuinely tall and thin (height ≥ 40 px, width ≤ 8 px, aspect ratio ≥ 6). Dust is found using top-hat and black-hat morphological transforms, keeping only small isolated blobs.

**Reconstruction:** Both are filled using OpenCV's Telea inpainting algorithm, which propagates texture and colour from the surrounding boundary inward.

**Limitation:** the automatic mask can produce false positives on strong high-contrast edges in the image content (e.g. a sharp horizon line). Results are best on footage with moderate scratch density. Very heavy scratching may need a tool with deep learning–based restoration (e.g. DaVinci Resolve's built-in film restoration).

### Stabilisation (`--stabilize`)

Super 8 cameras had a mechanical gate that introduced slight frame-to-frame jitter, most visible as a subtle vertical bounce.

**Method:** Lucas-Kanade sparse optical flow tracks up to 200 feature points between consecutive frames. A rigid affine transform (translation + rotation, no scale change) is estimated with RANSAC to reject moving objects and outliers. The per-frame transforms are accumulated into a motion trajectory, which is smoothed with a moving average of radius `--stabilize-window` frames. The difference between the raw and smoothed trajectory is the corrective warp applied to each frame. All frames are then cropped to a common inner rectangle to remove the black borders introduced by warping.

**Note:** stabilisation necessarily crops a few percent of the frame. The larger the jitter and the larger the smoothing window, the more is cropped. The amount depends on your footage; typical values are 2–5% on each side.

### Colour correction

`--auto-levels` stretches the histogram of each colour channel independently between the 1st and 99th percentile. This corrects the orange/yellow cast common in aged Super 8 film and brings the exposure to a consistent level across all frames.

`--film-look` applies a subtle aesthetic: a slight warm tone (+5% red channel), gentle contrast boost (+10%), and mild desaturation (−10%). This counteracts the tendency of auto-levels to produce an overly clinical look.

Both flags can be used together.

---

## Troubleshooting

**Frames are not being detected / too few frames extracted**

Run with `--debug` to see sprocket detection output. If fewer sprocket holes are found than expected, lower the detection threshold:

```bash
python3 super8_to_video.py --input ./scans --debug --sprocket-brightness 180
```

**The column crop looks wrong (film borders visible, or content cut off)**

The column crop is derived automatically from the brightness profile of the scan. If your scanner produces a different layout (e.g. sprocket holes on the left instead of the right), the crop may be incorrect. Run with `--debug` and check the reported `Column crop` values.

**The video plays at the wrong speed**

Super 8 silent film was shot at 18 fps. Some cameras ran at 24 fps (sound cameras) or other speeds. Adjust with `--fps`:

```bash
python3 super8_to_video.py --input ./scans --output film.mp4 --fps 24
```

**ffmpeg not found — using OpenCV fallback**

The OpenCV fallback produces lower quality video. Install ffmpeg for best results:

```bash
brew install ffmpeg        # macOS
sudo apt install ffmpeg    # Linux
```

**`ValueError: cannot write empty image`**

One of the extracted frames has zero dimensions, usually a partial frame at the edge of a strip. The script skips these automatically. If it still occurs, run with `--debug` to identify which strip is causing the issue.

---

## Technical notes

### Frame detection accuracy

Frame boundaries are placed at sprocket hole centres, which is the correct position per the Super 8 standard (SMPTE 195M). In practice, sprocket spacings vary slightly across a strip (typically ±10 px around the 527 px mean at 2300 DPI). This means individual frames will have slightly variable heights. The stabilisation step normalises all frames to the median size before processing.

### Scan DPI

The script does not require you to specify the scan DPI. It is inferred automatically from the measured sprocket pitch: since Super 8 frames are spaced exactly 5.79 mm apart, the pixel distance between sprocket centres divided by 5.79 mm gives the DPI. For a Plustek OpticFilm 8100 scan at its default setting this typically resolves to approximately 2300 DPI.

### File ordering

On macOS, files are sorted by `st_birthtime` (true creation time). On Linux, `st_ctime` is used instead, which is technically the metadata-change time but is effectively the creation time for freshly scanned files that have never been modified. If you copy or move your scan files before running the script, this timestamp may be reset — in that case, rename your files to ensure alphabetical order matches filming order.

---

## Suggested workflow

1. Scan your film strips at the highest resolution your scanner supports. Save as TIF.
2. Put all strips for one film in a dedicated folder.
3. Run a preview first to verify frame detection:
   ```bash
   python3 super8_to_video.py --input ./scans --frames-dir ./preview --debug
   ```
4. Review the frames in `./preview`. If borders or sprockets are visible, adjust `--sprocket-brightness`.
5. Run the full pipeline:
   ```bash
   python3 super8_to_video.py \
       --input ./scans \
       --output film.mp4 \
       --denoise-scratches \
       --stabilize \
       --auto-levels \
       --fps 18
   ```
6. For further colour grading, import the MP4 into DaVinci Resolve (free) or iMovie.

---

## License

MIT
