# Scroll Label Studio

A reusable version of Priyank's native-pixel `labeling-viewer-6000.html` editor, originally used for P.Herc. 1447. Keep the UI you like and supply a new scroll's crops and model probability maps as project data. The default crop size is **6000 × 6000**, with configurable native XY calibration, depth spacing, segment IDs, label rounds, and model families.

The original Region / Surface / Predictions / Labels / Ruler menus, layout, drawing behavior, and display defaults are retained. This repository contains the editor and data adapters. Rendering scroll surfaces, running model inference, and fine-tuning remain in your chosen external pipelines; the studio imports their outputs and exports masks for training. No GPU is needed to run the editor.

## Quick start

Use Python **3.10+** on macOS or Linux and a current desktop browser. The local service uses Unix file locks. Windows users can run it under WSL. There is no Node build step or CDN dependency.

```bash
gh repo clone priyankaranke/scroll-label-studio
cd scroll-label-studio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# A small synthetic project makes a fresh clone immediately usable.
python studio.py demo --project projects/demo
python studio.py serve --project projects/demo --port 8766 --open
```

Open `http://127.0.0.1:8766/labeling-viewer-6000.html`. If another viewer occupies 8766, choose `--port 8768`. Keep the server running while labeling. Open the HTTP URL, rather than double-clicking the HTML file. The demo is synthetic, not scientific evidence.

For real data, use one project directory per scroll. Projects, images, predictions, local caches, and edited labels are ignored by Git under `projects/`; the reusable source repo stays small.

## Prepare a scroll for labeling

An agent needs these inputs:

| Input | Contract |
| --- | --- |
| Native raw slices | Single-channel PNG, TIFF, or 2D NPY arrays; one file per depth layer, in the intended model order. |
| Source canvas shape | `[height, width]` of the entire segment before cropping. |
| Crop origin | Integer `x, y` in that source canvas. Crop size comes from the project. |
| Physical support | Binary papyrus/support image in the same input geometry; nonzero means valid. |
| Calibration | XY microns per native pixel and microns between supplied consecutive depth slices. |
| Model probabilities | Single-channel PNG/TIFF/NPY with an explicit encoding: `uint8`, `uint16`, or `float01`. |

Raw and inference inputs can be whole-segment arrays, which the importer crops exactly, or already cropped native arrays with `--pre-cropped`. In both cases, provide the original full-source shape and origin. The importer never resizes, rotates, flips, changes flattening, or reorders depth layers. Negative crop origins are supported using zero padding; padding always has zero physical support. IDs may contain letters, digits, `_`, or `-`, up to 96 characters.

### 1. Initialize a project

```bash
python studio.py init \
  --project projects/my-scroll \
  --id my-scroll --title 'My scroll' \
  --spacing 8.64 --depth-spacing 8.64
```

`--spacing` is required; 8.64 is only an example. `--depth-spacing` defaults to XY spacing and must be set separately when depth sampling differs. Use `--crop-size N` at initialization for a different square size. The 6000 default preserves the original working canvas.

### 2. Add a segment crop

Suppose the full native canvas is 16000 pixels high and 12000 wide, with a crop starting at `x=1200, y=4800`. The input directory below contains exactly the selected raw slices, named `07.tif` through `22.tif` in the desired depth order.

```bash
python studio.py add-crop \
  --project projects/my-scroll \
  --segment segment-001 --crop crop-01 \
  --source-shape 16000 12000 --xy 1200 4800 \
  --raw /path/to/segment-001/layers/*.tif \
  --support /path/to/segment-001/physical-mask.png
```

The shell expands the input files in filename order. Use zero-padded names and inspect that order; pass `--layers 07 08 ... 22` with the full actual list if filenames do not give the display names you want. Layer names are display labels; positions in the supplied list are the actual depth indices. Each crop of the same segment must use the same shape and ordered layer names.

For assets already cropped to 6000 × 6000, append `--pre-cropped` to the command. `--support` must then also be crop-sized. Crop width/height must match the project exactly. Different crops can overlap and share the segment's source-coordinate annotations.

Raw display inputs must be **uint8 grayscale**. For 16-bit or float CT, explicitly add `--raw-range LOW HIGH` to map the given intensity range to 0–255 for display. This changes intensities only, preserving every native XY sample. Keep the original CT and model input arrays in your rendering/training pipeline. Do not infer support from dark CT pixels. `--all-valid` is available only when you deliberately know every in-canvas pixel is valid physical support.

Repeat `add-crop` for more crops or segments. A registered crop's ID, geometry, and assets cannot be overwritten through the CLI. Use a new crop or project ID when geometry changes.

### 3. Register preferred model inference

```bash
python studio.py add-prediction \
  --project projects/my-scroll \
  --segment segment-001 --crop crop-01 \
  --family base-model-e09 --label 'Base model · epoch 9' \
  --model 'private-model/checkpoint-epoch9' \
  --file /path/to/probability.npy --encoding float01 \
  --pre-cropped --preferred
```

Omit `--pre-cropped` for full-source predictions. Use `--encoding uint8` for probabilities encoded as 0–255, `uint16` for 0–65535, and `float01` for [0, 1] arrays. Logits, RGB heatmaps, NaNs, and out-of-range values are rejected. Convert logits to probabilities upstream. Display probability maps are quantized to uint8; the original inference arrays remain the authoritative numerical output.

Use one stable family ID per model/checkpoint/inference version. Add that family to every desired crop; partial coverage is supported and shown in the menu. Each family has independent visibility, opacity, and floor controls. A model is unavailable only on crops without its prediction. `--preferred` controls the default selection on opening the viewer; a URL's `prediction` parameter can override it.

Shortcuts are assigned in registration order: `1` through `9`, then `0`. Supply `--shortcut DIGIT` on the first registration to pin a specific unused digit. Additional families remain available via the menu. Existing predictions cannot be silently replaced; register a new family ID to compare the next fine-tuned checkpoint.

### 4. Launch the labeling workspace

```bash
python studio.py serve --project projects/my-scroll --port 8766 --open
```

Direct region/model links work:

```text
http://127.0.0.1:8766/labeling-viewer-6000.html?segment=segment-001&crop=crop-01&prediction=base-model-e09
```

Stop the server with Ctrl+C before importing data, changing `project.json`, or switching label rounds. Restart it and reload the page afterward. If configuration changes while the server is running, the server refuses stale requests and asks for a restart. Use unique project IDs even across machines/projects that share a browser; draft recovery is isolated by project ID, label-set ID, and segment ID.

## Labeling controls

| Control | Behavior |
| --- | --- |
| Region | Select any segment and crop; previous/next and left/right arrows move between that segment's crops. |
| Surface | Maximum, minimum, or median depth composite; default max of indices 6–9 (named 13–16 for layers 07–22). Short stacks clamp to their last available layer. |
| Flicker | `V` cycles the selected slices at 1–6 Hz; physical span uses configured depth spacing. |
| Crackle visibility | Original, crackle scan, deep contrast, inverted crackle, fine-edge study; brightness, contrast, inversion and edge controls. Hold `\` for original CT. All are display-only. |
| Predictions | Combine any available models; Turbo overlay or B/W probability; independent opacity and floor. Keys `1`–`0` select/toggle configured models. |
| Ink | `I` or `B`; red; independent brush size, visibility, opacity, and erase. |
| Supervision | `S` or `N`; blue; marks areas whose background is supervised, while ink provides positive targets. |
| Verified background | `G`; green; marks confident non-ink independently of the other layers. |
| Tools | Draw, `E` erase selected layer, `P` pan, or hold Space to pan. `[` / `]` adjust brush size. `L` toggles current label visibility. |
| Undo/redo/save | Cmd/Ctrl+Z, Shift+Cmd/Ctrl+Z, Cmd/Ctrl+S. Autosave runs after a completed edit. Undo is limited to edits made in the current page session. |
| Zoom | Wheel, +/−, Fit (`F`), and 1:1. Drawing width is measured in native source pixels. |
| Ruler | Movable, rotatable, calibrated length; `R` rotates 90°. Uses the project's XY calibration. |
| Reference labels | Optional read-only violet historical overlay, with its own opacity and visibility. |

Brush sizes are remembered per layer/project/label set in browser storage. The original display defaults remain: 72 px brush, original CT, max composite, ink/supervision/background opacities of 82%/48%/65%, a 10 mm ruler, and a 5% prediction floor. Visual thresholds never change training labels.

## Save, export, fine-tune, repeat

Editable strokes are saved in **full-source native pixel coordinates**, shared by all crops of a segment. Browser local storage provides draft recovery; the project directory on disk is the durable working dataset. Saves use atomic replacement, a previous-version `.json.bak`, file locks, and revision checks. A stale browser cannot overwrite another editor's revision. Save before closing the browser; never rely on browser local storage as the only backup.

Use the Labels menu's export buttons, or export the saved annotations from the CLI:

```bash
python studio.py export --project projects/my-scroll --all
# Or: --segment segment-001
```

Exports are **native ROI masks**, matching each crop's exact bounds. Both UI export buttons produce the complete mask bundle. The tool does not allocate full-segment training masks, and export is explicit, rather than triggered by navigation.

For each crop, `labels/<label-set>/exports/<segment>/<crop>/` contains:

| File | Training meaning |
| --- | --- |
| `ink.png` | 255 = positive ink target; 0 = background or unknown, distinguished by `training_known`. |
| `supervision.png` | 255 = explicitly supervised areas plus ink positives. |
| `verified_background.png` | 255 = confident non-ink; 0 = unmarked/unknown. |
| `training_known.png` | 255 = include in loss; union of supervision, ink, and verified background, clipped to physical support and excluding conflicts. |
| `conflicts.png` | 255 = overlap between ink and verified background, requiring review. |

All masks are binary uint8 PNGs. Unmarked areas remain unknown. Physical support excludes padding and off-papyrus labels. Ink and verified background conflicts are exported for inspection and excluded from loss; review and correct them before training. Drawing or erasing one layer never silently resolves a conflict in another layer.

The segment's `dataset.json` names each ROI, its native source shape and origin, mask filenames/hashes, calibration, conflict counts, and saved annotation revision. A new edit removes this index so old mask files cannot be mistaken for a current dataset. Consume a present index whose `annotation_sha256` still matches the current saved annotation. Files from older exports can remain on disk and are not current without this index. Preserve this index with your dataset snapshot.

A training adapter should use:

```python
from pathlib import Path
import numpy as np
from PIL import Image

crop_dir = Path('labels/round-00/exports/segment-001/crop-01')
with Image.open(crop_dir / 'ink.png') as image:
    target = (np.asarray(image) != 0).astype(np.float32)
with Image.open(crop_dir / 'training_known.png') as image:
    known = np.asarray(image) != 0
# Compute the loss only where known=True, against target in {0,1}.
# Native model input crops must use the dataset.json source shape and crop_xywh.
```

Keep your validation/holdout split fixed across rounds. Split by original segment/scroll before generating overlapping crops so shared pixels cannot leak into validation. Retain original CT/model tensors, checkpoint identity, layer order, replay positives, and calibration in your external training pipeline. This repository does not change the canonical VC3D rendering or model geometry contracts.

After fine-tuning, register the new checkpoint's probability outputs with a new family ID, then start the next label round:

```bash
# After adding fine-tuned-v2 predictions with add-prediction:
python studio.py new-round \
  --project projects/my-scroll --label-set round-01 \
  --carry-labels --prediction fine-tuned-v2
python studio.py serve --project projects/my-scroll --port 8766 --open
```

`--carry-labels` copies editable annotations into the new round; previous rounds remain intact. Omit it to start empty. Model inference does not overwrite manual labels. Export the new round before the next training run.

## Existing annotations and historical overlays

Schema-2 annotations from the original viewer can be imported directly after matching the original source canvas and `review_shape_hw`. Use `--review-shape HEIGHT WIDTH` when adding the segment if its legacy review dimensions differ from the native canvas.

```bash
python studio.py import-labels \
  --project projects/my-scroll \
  --file /path/to/original/annotations/segment-001.json \
  --background-file /path/to/verified-background/annotations/segment-001.json
```

`--background-file` is optional and accepts the original separately saved verified-background strokes. The importer checks native geometry and refuses to replace existing annotations. Create a new label round to import another label set. Bitmaps without editable strokes belong in the read-only reference overlay:

```bash
python studio.py add-reference \
  --project projects/my-scroll --segment segment-001 --crop crop-01 \
  --file /path/to/native-violet-overlay.png --name 'Previously reviewed labels'
```

Reference images must be crop-sized RGBA PNGs, transparent outside labels, already colored as desired (violet matches the UI). They are shown for comparison and do not enter training exports.

## Project structure and configuration

```text
projects/my-scroll/
  project.json
  assets/raw/<segment>/<crop>/000.png, 001.png, ...
  assets/support/<segment>/<crop>.png
  assets/predictions/<family>/<segment>/<crop>.png
  assets/reference/<segment>/<crop>.png          # optional
  labels/<label-set>/annotations/<segment>.json
  labels/<label-set>/exports/<segment>/dataset.json
  labels/<label-set>/exports/<segment>/<crop>/*.png
  cache/                                      # regenerated composites and overlays
```

`project.json` is the data contract. `init` and the import commands author it; direct edits are useful for changing titles or defaults after stopping the server. The core fields are:

```json
{
  "schema_version": 1,
  "project_id": "my-scroll",
  "title": "My scroll",
  "label_set_id": "round-00",
  "microns_per_pixel": 8.64,
  "layer_spacing_microns": 8.64,
  "crop_shape_hw": [6000, 6000],
  "native_xy_preserved": true,
  "resampling": "none",
  "default_composite": {"start": 6, "end": 9, "method": "max"},
  "preferred_prediction": "base-model-e09",
  "prediction_families": [
    {"id": "base-model-e09", "label": "Base model · epoch 9", "model_id": "checkpoint-epoch9", "shortcut": "1", "source_encoding": "float01"}
  ],
  "segments": [
    {
      "id": "segment-001",
      "source_shape_hw": [16000, 12000],
      "review_shape_hw": [16000, 12000],
      "layer_names": ["07", "08", "09", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22"],
      "crops": [{"id": "crop-01", "crop_xywh": [1200, 4800, 6000, 6000], "papyrus_pixels": 36000000}]
    }
  ],
  "reference_label_name": "Reference labels",
  "reference_labels": []
}
```

`papyrus_pixels` is computed from the actual physical support image by `add-crop`; do not guess it. The all-valid value above is illustrative. Assets must be contained within the project directory. Changes in physical mapping, depth order, or crop geometry require a new project or segment identity, and fresh inference; never stretch existing labels to fit.

For remote agents, clone this source repo wherever the data lives, place prepared assets in a private project directory there, and transfer the complete project to the labeling machine (or run the local server remotely and forward its port). For example:

```bash
# Transfer a prepared private project using your existing authorized SSH access.
rsync -a remote-host:/private/path/my-scroll/ projects/my-scroll/

# Or run serve on the remote host and forward its loopback port.
ssh -N -L 8766:127.0.0.1:8766 remote-host
```

The HTTP server binds only to `127.0.0.1`, serves the editor and explicit crop APIs, and rejects cross-origin writes. It is a single-user workstation tool, not an authenticated internet service. GitHub stores the reusable code; there is no GitHub-hosted data upload service or automatic cloud sync. Back up project assets and `labels/` in your chosen private storage. `cache/` can be removed while the server is stopped.

## Prompt to give another agent

> Use the private repository `priyankaranke/scroll-label-studio` to prepare a labeling project for **[scroll]** using **[segments/ROIs]** and predictions from **[model/checkpoint]**. Read its README and reuse its existing editor and controls. Initialize a separate project with the correct native XY calibration and depth spacing. Stage the native raw slices in the intended model order, physical support masks, full source shapes, and source-coordinate crop origins. Import the preferred model's probabilities with the explicit encoding and a stable family ID. Import existing editable labels or historical overlays if supplied. Keep project data in private storage, start the local viewer or forward its loopback port, and give me a direct link to the first crop. For the next fine-tuning round, export the saved masks, keep unknowns excluded and holdouts fixed, register the new inference family, and carry the manual labels into a new round. Preserve the UI; change project data and configuration instead of rebuilding the interface.

## Verification and troubleshooting

Seven small contract checks exercise nonzero crop-origin alignment, exact depth compositing, independent erasing, physical support clipping, unknown/conflict handling, revision conflicts and backups, and round isolation:

```bash
python -m unittest discover -s tests -v
```

Browser verification also covers drawing, autosave, model selection, and export. These checks use tiny/synthetic arrays; they do not establish model accuracy or full-pipeline performance.

- **Missing dependencies:** activate `.venv` and install `requirements.txt` there.
- **Port in use:** choose a different `--port` and use that exact URL.
- **Project changed:** stop the server, restart it with the same `--project`, and reload.
- **Unavailable model here:** add that family's inference for the current crop, then restart/reload.
- **Save conflict:** preserve your browser draft; another editor saved a different revision. Do not overwrite it blindly. Use the draft download controls if recovery is needed, then have an agent reconcile source-coordinate strokes against the saved JSON.
- **Export stale/missing:** save and explicitly export again. Training requires the current `dataset.json`.
- **Conflicts:** inspect `conflicts.png`, then erase the incorrect ink or verified-background strokes and export again.
