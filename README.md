# Auto-edit for GoPro MAX skate sessions

Finds **every trick** in your GoPro MAX `.360` clips and cuts each one into a short 16:9 clip (about 4 s) that follows you. Everything runs on your own PC and graphics card, with no internet or AI service, so it costs nothing to use.

There are two ways to use it:

- **Reviewed (recommended):** the tools find candidates and make picture sheets; each attempt is judged by eye (landed, fall, or simple fail / just rolling), and only landed tricks and falls are rendered, each with its own start and end. Session 46 part 2 went from 133 candidates to 25 landed tricks plus 2 falls, with everything kept being relevant.
- **Fully automatic:** `autoedit.bat` cuts a fixed ~4 s clip around every likely trick. It's faster but keeps failed attempts and plain rolling.

## Reviewed workflow

Run these with `%USERPROFILE%\autoreframe-env\Scripts\python.exe`, where `<clips>` is a folder of `.360` files. Regular GoPro HERO clips (`GH*.MP4` / `GX*.MP4`) in the same folder are handled too: the scan maps the wide-angle picture onto the same angle grid as the 360 clips (as an equidistant fisheye, 118° wide), so tracking, the trick model and the tail trim work the same way. Their rendered clips keep the camera's own full frame, with no reframing. Other `.mp4` files in the folder (your exports, joined videos) are ignored. On a fixed camera with the rider close by, the tracked review sheets can jump between people; whole-frame contact sheets are easier to judge there.

1. **Scan** (once per clip, about as long as the footage):
   `scan.py <clips>`
   Or start `watch_scan.py <clips>` while the files are still copying off the camera. It scans each file once its size stops changing, and exits 20 min after the last new file.
2. **Candidates and quick sheets:**
   `review_strips.py <clips> <review> --threshold 0.3`
   This writes `candidates.json` (number, clip, time, score) and `sheet_XX.jpg` (7 frames per candidate). Use it to drop the obvious non-tricks (walking, board flying away).
3. **Detail sheets** for the rest, from 3 s before to 7 s after each candidate in 0.5 s steps, with tight framing:
   `review_detail.py <clips> <review> <detail> 3,9,14,... -3:7:0.5`
   For each candidate, decide:
   - **Landed:** you ride away on the board for at least about 1 s.
   - **Fall:** you end up on the ground.
   - **Fail:** you step off or the board flies away. Keep these only when filling a video to a set length (step 6).
   - **Drop it:** no trick (just rolling, pushing, walking or handling the camera).

   When the same trick is landed several times in one recording (for example a bank trick over and over), keep only the **last** landed one; it's usually the best. The camera splits long recordings into chapters (`GS01xxxx`, then `GS02xxxx` with the same number), so treat those as one recording.

   Note where the trick really starts (before the pop or the approach onto the ledge) and end the clip about 2 s after the **last** landing. Check the ride-away for a second, back-to-back trick: `review_strips.py` uses `--gap 1.5` by default so back-to-back tricks get their own rows, but still check the ride-away.
4. **Write `jobs.json`** with start and end in source seconds, e.g. `[{"n": 24, "start": 92.6, "end": 99.8, "label": "landed"}]`, then render:
   `render_selected.py <clips> <review> <clips>\tricks_v1 <review>\jobs.json`
5. **Trim the ride-away tails and standing starts** the way you trim by hand:
   `trim_ends.py <clips> <review> <clips>\tricks_v1`
   Each clip ends once the rider has shrunk to below 25% of their size at the trick, but never sooner than 1 s after it. The rule (`end_rule.json`) was fitted to the LosslessCut trims of session 46 part 2, where it lands within 0.6 s of the hand cuts on average (0.9 s before). Falls and long grinds (over 7 s) keep their judged end. Add `--dry-run` to only print the new lengths. The rule can end a line too early when you keep going after the first landing (onto a hump or a second ledge); re-render those clips with a later `end` and skip the trim for them.

   Drops that start from **standing still** (off a ledge, or a drop-in from the coping) also lose the standing: the clip then starts about 1 s before you visibly crouch for the drop (1.7 s before your feet start to move in the scan; `start_rule.json`). When you're already moving at the clip start (rolling in, an ollie up onto the ledge, a grind), the start is kept. The rule matched the week 48 hand-judged trims within about 0.4 s. A trimmed clip is re-encoded and renamed to its new start (`GS016939_135.1s_landed.mp4` → `GS016939_136.5s_landed.mp4`), and a second run leaves it alone.
6. **Join** the clips into one video. Re-encode once while joining: after `trim_ends.py`'s stream-copy trims, a plain `-c copy` join leaves small timestamp glitches at a few seams.

   ```bash
   ls *.mp4 | sort | sed "s/.*/file '&'/" > list.txt
   ffmpeg -f concat -safe 0 -i list.txt -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k ../tricks.mp4
   ```

   **To a set length** (e.g. a song's length), render the fails too and let `fit_length.py` pick them:
   `fit_length.py <clips>\tricks_v1 350 <clips>\video.mp4`
   It keeps every landed trick and fall, adds fails spread across the session until the total fits, then trims a little off every kept fail's tail (in proportion to its length) to hit the length exactly, and joins with the re-encode. Spare fails go to `unused_fails\`; the trims are made on temporary copies, so your clips are left as they are and nothing is deleted. The join comes out at a constant frame rate: a plain concat join leaves a one-frame hole at some seams, and many players stall the sound there, which is easy to hear under music. Extra fail folders can be listed after the output to widen the pool. The real joined length is measured first (each seam loses a few ms), so the result is exact.
   `fit_length.py <clips>\tricks_v1 0 <clips>\landed_and_slams.mp4 --only landed,fall` just joins the chosen kinds without filling.
   Your own exports (e.g. a GoPro Player clip dropped into the folder, HEVC at 59.94 fps) are converted to a matching temporary copy for the join; the file itself is left as it is.

`examples/part2/` has the real `candidates.json` and `jobs.json` from session 46 part 2.

## Fully automatic

Drag a session folder (or some `.360` files) onto **autoedit.bat**, or run:

```bat
autoedit.bat "D:\Videos\skate\session"
```

The clips appear in a `tricks` folder next to the `.360` files, named `<clip>_<time>s_<score>.mp4`. A higher score means the trick is more likely one you'd keep. Delete the ones you don't want.

**Keep the laptop plugged in.** On battery, Windows slows the GPU and CPU down 2–3×.

## How it works

1. **Scan (once per clip):** the whole clip is checked at 10 frames per second for people and skateboards (YOLO on your GPU), plus motion and sound. The results are saved in `.autoreframe\` next to the clips, so later runs skip this step. It takes about as long as the clip itself.
2. **Find you:** only people standing on a skateboard count, so walkers and scooter riders are ignored.
3. **Find tricks:** every moment where you hit peak speed on the board is scored by a small model trained on **your own edits** (`model.json`). It looks at approach speed, whether you were on the board before and after, the landing sound, and similar signals.
4. **Cut:** each likely trick gets a clip from 1.9 s before to 2.3 s after the peak, matching how you cut your own edits.

## Accuracy (tested against your 69 hand-made edits)

Each clip was tested with a model that hadn't seen it:

| `--threshold` | Your tricks found | Extra clips (25 files) |
|---|---|---|
| 0.3 | 59 / 69 | 87 |
| **0.4 (default)** | **58 / 69** | **74** |
| 0.5 | 51 / 69 | 62 |
| 0.7 | 34 / 69 | 26 |

Most extra clips are other attempts at the same trick, which look almost identical to the one you kept.

## Options

| Option | What it does |
|---|---|
| `--threshold 0.5` | Fewer, surer clips (misses more). `0.3` gives more clips |
| `--before 2.5` / `--after 3` | More room before or after the trick |
| `--list` | Only print the trick times, don't render |
| `--fov 90` | Fixed zoom instead of auto zoom |
| `--tilt -8` | Aim lower (negative) or higher (positive) |
| `--smooth 0.6` | Smoother, slower camera moves |
| `--out D:\edits` | Put the clips somewhere else |

## Teaching it more

When you hand-edit more sessions in GoPro Player, keep the exports (they keep the GoPro timecode) and retrain:

```bat
%USERPROFILE%\autoreframe-env\Scripts\python.exe train_model.py "<folder with .360 files>" "<folder with your edits>" [more pairs...]
```

Edits are matched to their `.360` by file name (`GS016712 (2).mp4` → `GS016712.360`) and by timecode. The script prints how well the new model does, then saves `model.json`. More examples, especially of the kind of trick you keep, make it better.

## Files

- `autoedit.py`: the main script (scan, find tricks, render)
- `scan.py`: the one-time whole-clip scan
- `tricks.py`: trick finding and the model
- `train_model.py`: learns from your edits
- `review_strips.py`, `review_detail.py`: picture sheets for judging each attempt
- `watch_scan.py`: scans clips as they finish copying off the camera
- `trim_ends.py` + `end_rule.json`, `start_rule.json`: shortens ride-away tails and the standing start of drops like your hand trims
- `fit_length.py`: fills a video to an exact length with fails and joins it
- `render_selected.py`: renders the chosen candidates (`landed=1,4 fall=3` or a `jobs.json` with per-clip start and end)
- `autoreframe.py`: 360 → flat video rendering (GPU), plus the regular-clip source (`FlatSource`). Run on its own, it's the older "last N seconds" mode.
- `stickcam.py` + `gpmf.py`: selfie-stick sessions (below)
- `yolo11s.pt` isn't in the repo; ultralytics downloads it on first use.

## Selfie-stick sessions (stickcam)

For whole runs filmed on a selfie stick, `stickcam.py` cuts chosen stretches of the `.360` clips into flat 1080p59.94 videos. The horizon is levelled from the camera's own motion data (GPMF), and the view is aimed past the hand holding the stick at your body, so it follows you however the stick swings. Reframing runs on the graphics card (DirectML) and encoding on Intel Quick Sync, at about 90 fps. It runs in the repo's `.venv`:

```bat
..\.venv\Scripts\python stickcam.py "<clips>\edit.json"             :: render every output, then join "final"
..\.venv\Scripts\python stickcam.py "<clips>\edit.json" outro --join  :: render one output again, then re-join
```

`edit.json` lists each output's segments (clip, start and end in source seconds) and the order of the final video; the top of `stickcam.py` describes the format. Views: `stick` (riding, the default), the same with a custom aim (talking into a camera held at chest height), and `planted` (a camera left standing in the snow): with `"follow": true` the view finds you by what moves against the still background and pans and zooms with you, or you can give keyed directions and zooms by hand. An output can carry `"subs"`, an `.srt` burned in with the same look as `burn_subs.py`: edit the `.srt` and render that output again. `Viikko 51\edit.json` is a complete example, with `remake outro + final.bat` next to it.

## Setup (already done on this PC)

Python 3.12 and ffmpeg (winget), plus a Python environment in `%USERPROFILE%\autoreframe-env` with PyTorch (CUDA 12.8), ultralytics, opencv-python and numpy. To set it up on another PC:

```bat
winget install Python.Python.3.12 Gyan.FFmpeg
python -m venv %USERPROFILE%\autoreframe-env
%USERPROFILE%\autoreframe-env\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
%USERPROFILE%\autoreframe-env\Scripts\pip install ultralytics opencv-python numpy
```

`stickcam.py` uses a second environment, `.venv` in the repo folder (one level above `tool`):

```bat
python -m venv .venv
.venv\Scripts\pip install onnxruntime-directml onnx numpy opencv-python pillow
```

Updating the NVIDIA driver (to version 610 or newer) lets ffmpeg encode on the GPU too, which makes rendering faster.
