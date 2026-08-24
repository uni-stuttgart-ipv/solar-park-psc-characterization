# PSC Module Shading and Degradation Characterization

This repository takes the per-module cutouts of a perovskite solar cell (PSC)
array produced by `solar-park-module-level-segmentation` and characterizes each module at pixel
level: relative irradiance (shading), a
4-class condition label (unshaded, shadow, reflection, obstruction), and an
independent degradation severity score. A multi-head U-Net is trained on the
synthetic composited labels plus a weak photometric self-reference signal,
and evaluated against a ground-truth annotated set.

---

## 1. Pipeline Position

    solar-park-module-level-segmentation   (per-module segmentation -> cutouts, masks, instances.json)
      -> solar-park-psc-characterization (this repo)   (per-pixel shading + degradation characterization)

This repo does not run standalone. It reads directly from a
`solar-park-module-level-segmentation` output tree: the SAM module cutouts
under `<segmentation-root>/results/sam/module_cutouts/` and the raw rectified frames
under `<segmentation-root>/raw/input_rect_rgba/`. Both must already exist, which means
Module Level Segmentation's own pipeline (`solar-park-module-level-segmentation`)
needs to have been run first, with its output organized at that exact path.
This is not a folder that ships with either repo - `results/` is untracked
in `solar-park-module-level-segmentation` itself, so you create it yourself
by running that pipeline and writing its output there. In this environment
the two repos sit as sibling folders (`../solar-park-module-level-segmentation`
relative to here), which the tooling assumes by default.

---

## 2. How It Works

1. **Ingest and canonicalize** - each module cutout is geometrically rotated,
   keystone-corrected, and warped onto a fixed-size canonical rectangle, since
   a shading grid cannot be defined on an axis-aligned bounding-box crop.
2. **Quality gate** - a deterministic, array-agnostic accept / review / reject
   decision per frame and per module, based on mask coverage, warp quality,
   sharpness, saturation, and Module Level Segmentation's own self-check flags.
3. **Photometric reference** - pixel values are linearized before any ratio is
   taken, a static in-scene region (wall or mounting rail) cancels the
   camera's per-frame auto-exposure gain, and each module keeps its own
   rolling brightness reference, binned by sun position and capture campaign.
4. **Label generation** - synthetic shadow/reflection/obstruction shapes are
   composited onto clean modules as the primary training signal; the
   photometric reference produces a secondary, low-weight "weak" label for
   real modules; a ground-truth annotated set (Roboflow export) is held out
   purely for evaluation.
5. **Splits** - train/val/test are contiguous time-blocks, never a random
   split, since consecutive frames are seconds to minutes apart and would
   otherwise leak across the boundary. One full capture campaign is held out
   entirely as an out-of-distribution test set.
6. **Model** - a 4-level U-Net with three heads off a shared decoder: a
   regression head for shading, a 4-class classification head, and an
   independent degradation-severity head.
7. **Training** - masked losses per head (background excluded via the valid
   mask, not via a class label), with class and head-level loss weights
   tuned to keep every head receiving meaningful gradient.
8. **Inference** - the trained checkpoint runs over every accepted and review
   module.
9. **Matrix output and QA overlay** - per-pixel shading and degradation are
   written at full native resolution, plus a lower-resolution average-pooled
   grid purely for a legible QA preview image. The true physical sub-cell
   count for this module type is not confirmed, so nothing claims one.
10. **Evaluation** - false-shading rate on clear-sky modules, which should be
    near zero; a high rate would mean the model is mistaking the camera's own
    specular reflection gradient for real shading. Also IoU and
    confusion-matrix metrics against the hand-annotated set, a held-out
    synthetic regression/classification check with exact ground truth, and a
    descriptive (not scored) summary of the out-of-distribution campaign.
11. **Baseline** - a no-ML shading estimate from the photometric reference
    signal alone, used as the bar the trained model must beat.

---

## 3. Repository Structure

    .
    |-- cli.py                 Local command-line entry point (all stages)
    |-- configs/
    |   |-- module_type.yaml   Canonical module geometry
    |   |-- site.yaml          Site coordinates and per-campaign settings
    |   |-- gate.yaml          Stage 2 quality-gate thresholds
    |   `-- train.yaml         Model architecture and training hyperparameters
    |-- src/
    |   |-- pipeline.py        Orchestration: wires the stages below to real files
    |   |-- campaigns.py       Capture-session resolution
    |   |-- ingest/            Stage 1: canonicalization
    |   |-- gate/              Stage 2: quality gate
    |   |-- photometry/        Stage 3: photometric reference
    |   |-- labels/            Stage 4: synthetic, weak, and degradation labels
    |   |-- data/              Stage 5: dataset and splits
    |   |-- model/             Stages 6-8: U-Net, training, inference
    |   |-- matrix/            Stage 9: grid partition and aggregation
    |   |-- qa/                Stage 9: QA overlay rendering
    |   |-- eval/              Stages 10-11: metrics, baseline, figure generation
    |   `-- io_utils.py        Local file I/O helpers
    |-- tools/                 Standalone calibration, diagnostic, and plotting scripts
    |-- tests/                 Unit tests (pytest)
    |-- sample_data/solar-park-module-level-segmentation/
    |                           Miniature Module Level Segmentation output tree (3 frames) for a quick first run
    `-- data/annotated/
                                to_label_manifest.json: record of which modules
                                were selected for hand-annotation.
                                coco_annotations.json: the Roboflow export -
                                the repository's only hand-labeled ground truth.

---

## 4. Prerequisites

- Python 3.7 or later
- pip
- A `solar-park-module-level-segmentation` output tree already produced (see section 1)
- A CUDA-capable GPU is strongly recommended for training; inference and the
  other stages run on CPU

---

## 5. Setup From Scratch

### 5.1 Clone the Repository

    git clone https://github.com/uni-stuttgart-ipv/solar-park-psc-characterization.git
    cd solar-park-psc-characterization

### 5.2 Create and Activate a Virtual Environment

Windows:

    python -m venv .venv
    .venv\Scripts\activate

Linux / macOS:

    python -m venv .venv
    source .venv/bin/activate

### 5.3 Install Dependencies

    pip install --upgrade pip
    pip install -r requirements.txt

There is no model checkpoint to download here, unlike `solar-park-module-level-segmentation`'s SAM
weights: this repo trains its own model from scratch (section 6.4), and a
checkpoint is only produced once a training run completes.

### 5.4 Try It With Sample Data

To verify the setup without needing a full `solar-park-module-level-segmentation`
output tree of your own, `sample_data/solar-park-module-level-segmentation/`
ships a miniature Module Level Segmentation output tree for 3 real frames
(36 modules total). These 3 frames have already been run through the
`solar-park-module-level-segmentation` pipeline - both the raw rectified
frames under `raw/input_rect_rgba/` and the resulting SAM cutouts, masks,
and JSON manifests under `results/sam/module_cutouts/` are included, laid
out exactly as a real `solar-park-module-level-segmentation` checkout would
be. There is no need to run Module Level Segmentation yourself to use this
sample data; it exists purely as a ready-made
`--solar-park-module-level-segmentation-root` target for the commands below.

    python cli.py stage1-2 --solar-park-module-level-segmentation-root sample_data/solar-park-module-level-segmentation
    python cli.py stage3-4 --solar-park-module-level-segmentation-root sample_data/solar-park-module-level-segmentation

Both commands run end to end against this sample tree and write real output
under `data/canonical/` and `data/synthetic/`. `make-splits` and `train` are
not meaningful on only 3 frames, since splitting by contiguous time-block
(section 2, stage 5) needs far more capture sessions than that to produce a
non-empty split - use your own full `solar-park-module-level-segmentation` output tree for those
stages onward.

---

## 6. Running the Pipeline

All commands are run from the repository root via `cli.py`, and each stage
writes its output under `data/` or `results/` (see section 7).

### 6.1 Stage 1-2: Canonicalize and Gate

    python cli.py stage1-2 --solar-park-module-level-segmentation-root <path-to-solar-park-module-level-segmentation>

Reads every frame's cutouts under the Module Level Segmentation output tree, canonicalizes each
module, runs the quality gate, and writes `data/canonical/{accepted,review,rejected}/`.

### 6.2 Stage 3-4: Photometric Reference and Label Prep

    python cli.py stage3-4 --solar-park-module-level-segmentation-root <path-to-solar-park-module-level-segmentation>

Builds the rolling photometric reference and writes `data/synthetic/reference_store.json`,
`clean_keys.json`, and `weak_manifest.json`.

### 6.3 Make Splits

    python cli.py make-splits

Writes `data/synthetic/splits.json` (contiguous time-block train/val/test,
plus the out-of-distribution campaign).

### 6.4 Train

    python cli.py train --device cuda

Runs the full training configuration from `configs/train.yaml`. Writes
`results/train/<run_id>/best.pt`, `history.json`, `config_snapshot.json`, and
a loss-curve figure. `--epochs`, `--batch-size`, and `--num-workers` can
override the config on the command line.

A shorter plumbing check is also available:

    python cli.py smoke-train

This is explicitly not a real training run - a couple of epochs over a small
sample, meant only to prove the training loop runs end to end. It is
documented in the code as producing a degenerate model and should not be used
to draw conclusions about model quality.

### 6.5 Infer

    python cli.py infer --checkpoint results/train/<run_id>/best.pt

Runs the checkpoint over every accepted and review module and writes
per-module shading and degradation matrices, maps, and QA overlays under
`results/<stem>/<panel_id>/` (section 7).

### 6.6 Evaluate

    python cli.py evaluate --checkpoint results/train/<run_id>/best.pt

Runs the full evaluation described in section 2 (stage 10) and writes
`results/evaluation_report.json`.

---

## 7. Output Format

**`data/canonical/<bucket>/<key>/`** (bucket is `accepted`, `review`, or
`rejected`), one folder per module:

    rgb.png          Canonical warped RGB image
    valid_mask.png    8-bit mask of pixels that belong to the module
    record.json       Gate outcome, quality metrics, and identifying fields

**`data/synthetic/`**: `reference_store.json` (the rolling photometric
reference), `clean_keys.json` (modules usable as synthetic-composite source
material), `weak_manifest.json` (modules with a weak shading label), and
`splits.json` (train/val/test/test-OOD module keys).

**`results/train/<run_id>/`**: `best.pt` (checkpoint), `history.json`
(per-epoch losses), `config_snapshot.json`, and `loss_curves.png`.

**`results/<stem>/<panel_id>/`**, written by `infer`:

    shading_matrix.png       uint8 0-100 (255 = masked), quantized for viewing
    shading_matrix.npy       float32 0.0-1.0 (NaN = masked), full-precision per-pixel values
    shading_map.png          uint8 0-255, raw/unmasked
    degradation_matrix.png   uint8 0-100 (255 = masked)
    degradation_matrix.npy   float32 0.0-1.0 (NaN = masked), full-precision per-pixel values
    degradation_map.png      uint8 0-255, raw/unmasked
    qa_overlay.png           heatmap with a legible preview grid and legend
    record.json               qc_status, timestamps, model and grid metadata

A pixel is masked (excluded from measurement) where it is classified as
reflection or obstruction, or falls outside the module. Both `.npy` files
are the full-resolution numeric output; the `.png` files are
quantized for display. `results/manifest.json` is the one run-level summary
file (checkpoint identity and processed count).

`results/evaluation_report.json`, written by `evaluate`, holds the false-shading
rate (model and baseline), the hand-annotated IoU/precision/recall/F1 (or a
pending status if no annotation export exists yet), the synthetic held-out
regression and classification metrics, the descriptive out-of-distribution
summary, and the degradation-head consistency check.

---

## 8. Utility Tools

All scripts below live in `tools/` and are run from the repository root.

- `tools/plot_training_history.py` - regenerates a training run's loss-curve
  figure from its existing `history.json`, without retraining.
- `tools/plot_stage1_before_after.py` - renders one real module's raw cutout
  next to its canonical warp, using the actual stage 1 code.
- `tools/plot_stage4_label_gallery.py` - renders one clean module against
  every synthetic label type produced for it.
- `tools/plot_stage8_qa_gallery.py` - renders several real modules' QA
  overlays side by side, using the actual inference and aggregation code.
- `tools/plot_stage10_evaluation.py` - renders every metric in an
  `evaluation_report.json` as one figure.
- `tools/export_for_annotation.py` - selects modules from the test split and
  exports them for hand-annotation in Roboflow.
- `tools/prepare_roboflow_upload.py` - stages exported modules into a format
  Roboflow's uploader accepts.
- `tools/check_synthetic_val_predictions.py` - dev-only diagnostic comparing
  a checkpoint's predictions against known synthetic ground truth.
- `tools/smoke_check_glare_fix.py` - dev-only diagnostic training run used to
  check a labeling or loss-weighting change before committing to a full run.
- `tools/calibrate_anchor_roi.py` - dev-only calibration helper for the
  photometric reference's in-scene anchor region. Its automated output is
  documented in `configs/site.yaml` as having disagreed with direct visual
  inspection on this dataset, so its recommendation should be checked by eye
  before being trusted.

---

## 9. Testing

    pytest tests/

The suite covers canonicalization, the quality gate, the photometric
reference, synthetic and weak label generation, dataset splitting, the model
and training loop, inference, matrix aggregation, the QA overlay, and
evaluation metrics, using synthetic fixtures throughout.

---

## 10. Troubleshooting

**`stage1-2` or `stage3-4` finds nothing to process.**
Confirm `--solar-park-module-level-segmentation-root` points at a real `solar-park-module-level-segmentation` checkout that has
already been run, with `results/sam/module_cutouts/` and
`raw/input_rect_rgba/` both present under it.

**`make-splits` or `train` raises an empty-split error.**
`configs/train.yaml`'s `splits.block_minutes` controls how capture sessions
are divided into time-blocks; too few blocks for the amount of data on disk
can produce an empty train, val, or test split. Re-run `stage1-2` and
`stage3-4` first if the canonical data on disk looks incomplete.

**`smoke-train` produces a model that predicts a constant value.**
This is expected and documented in the code - `smoke-train` exists only to
verify the training loop runs, not to produce a usable model. Use `train`
for anything meant to be evaluated.

**`train --device cuda` raises `CUDA is not available`.**
Run on a machine or Colab session with a GPU, or pass `--device cpu`
(functionally correct, but slow for the full training configuration).

**`evaluate`'s hand-annotated IoU is reported as pending.**
This metric requires `data/annotated/coco_annotations.json`, the Roboflow
export described in section 8. Until that file exists, the evaluation report
still returns every other metric normally.

**Regenerating a checkpoint's loss curves without retraining.**
Use `tools/plot_training_history.py` against that run's existing
`results/train/<run_id>/history.json`.
