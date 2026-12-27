# Cashew Kernel Defect Grader — Vision from Scratch

A complete computer-vision pipeline that grades cashew kernels on an
inspection tray into five classes — **whole white, scorched, shrivelled,
split/broken, insect-damaged** — and counts kernels per grade. Everything
is built from scratch with NumPy + matplotlib + stdlib: no OpenCV, no
scikit-learn, no PyTorch.

> **Synthetic data disclaimer.** Every tray image in this project is
> procedurally rendered by the code in `cashew_grader/renderer.py`. There
> are no photographs of real cashews and no external dataset. The metrics
> below measure how well the pipeline solves *this synthetic task* —
> including a deliberately harder dim/warm lighting-shift test — and are
> **not** evidence of accuracy on real packing-shed imagery. Real kernels
> overlap, touch, vary far more in colour, and arrive with shell fragments
> and dust; none of that is modelled here.

![Sample synthetic tray and segmentation overlay](docs/images/sample_tray_segmentation.png)

## Results (actual run, `results.json`)

Tray-disjoint splits (disjoint seed ranges, so no tray, background or
lighting draw is shared): 90 train / 30 validation / 40 test trays under
normal lighting, plus 40 lighting-shift trays (dim, warm lamp) that the
model never sees in training. 16 kernels per tray.

| Set | Model | Accuracy | Macro F1 | Count MAE / tray |
|---|---|---|---|---|
| Test (638 matched kernels) | **MLP** | **0.9937** | **0.9938** | **0.60** |
| Test | Colour-threshold rule baseline | 0.7727 | 0.7700 | 5.15 |
| Lighting shift (619 matched) | **MLP** | **0.9305** | **0.9204** | **2.13** |
| Lighting shift | Colour-threshold rule baseline | 0.6494 | 0.6312 | 7.48 |
| Validation (478 matched) | MLP | 0.9958 | 0.9962 | 0.33 |

Segmentation detection (matched to ground truth by centroid):

| Set | Truth kernels | Matched | Missed | False positives | Detection rate |
|---|---|---|---|---|---|
| Test | 640 | 638 | 2 | 16 | 0.9969 |
| Lighting shift | 640 | 619 | 21 | 18 | 0.9672 |

Per-grade MLP F1 on the test set: whole white 0.993, scorched 1.000,
shrivelled 1.000, split/broken 0.991, insect-damaged 0.985 (support
214 / 108 / 106 / 108 / 102). Under lighting shift the weakest grades are
scorched (F1 0.826 — dim warm light makes other grades look browned, so
scorched precision drops to 0.703 while recall stays 1.000) and
shrivelled (F1 0.866).

Honest reading: the synthetic grades are quite separable under normal
lighting, so near-99% test accuracy mostly says the features capture the
renderer's grade definitions. The informative numbers are the
lighting-shift drop (99.4% → 93.1%), the detection drop under shift
(99.7% → 96.7%), and the gap to the hand-written rule baseline
(77.3% test / 64.9% shift), which shows the MLP is using shape, hole and
texture cues the rules miss — especially shrivelled vs split, where the
baseline's F1 collapses.

![Confusion matrices](docs/images/confusion_matrix.png)

![Per-grade F1 and count error](docs/images/per_grade_f1_count_error.png)

## How it works

1. **Procedural tray renderer** (`renderer.py`) — kernels are crescent
   (kidney) shapes: an ellipse with an offset elliptical bite removed.
   Each grade modifies shape/colour/texture: scorched gets gaussian roast
   patches, shrivelled is smaller with a wavy edge and wrinkle stripes,
   split/broken is roughly half a crescent with a pale flat cut face,
   insect-damaged gets dark bore holes and tunnels. Trays vary in
   background colour, lighting gain/tint/gradient, pose, size and
   per-kernel colour jitter, with intentional class overlap (lightly
   browned scorched kernels, dull whole kernels, insect damage with only
   1–3 small holes). A `shift` regime renders dim, warm lighting.
2. **Segmentation from scratch** (`segmentation.py`) — tray background
   colour from the image border, RGB colour-distance map, Otsu threshold
   (implemented from scratch), binary opening/closing (closing bridges
   dark roast patches that would otherwise fragment a scorched kernel),
   then two-pass union-find connected components (8-connectivity).
3. **Features** (`features.py`) — 25 per kernel: shape (area, perimeter,
   compactness, extent, aspect, eccentricity, axis lengths), colour
   **relative to the tray background per channel** (`rel_r = mean_R/bg_R`
   — the background is lit by the same lamp, so these ratios cancel gain
   and tint; raw chromaticity is deliberately excluded because it shifts
   with lamp tint and the MLP leans on it), dark-pixel fractions, enclosed
   hole fraction (scanline fill), and gradient texture.
4. **MLP grader from scratch** (`mlp.py`) — standardisation, He init,
   64→32 ReLU hidden layers, softmax cross-entropy with class weights,
   Adam, mini-batches, L2 weight decay. Training loss fell from 0.634 to
   0.001 over 60 epochs on 1,438 matched training kernels.
5. **Rule baseline** (`baseline.py`) — a fixed colour/shape threshold
   decision list of the kind a packing shed might write first, benchmarked
   on exactly the same segmented kernels.
6. **Evaluation** (`evaluation.py`) — greedy centroid matching to ground
   truth, detection/miss/false-positive counts, per-grade
   precision/recall/F1, confusion matrices, and per-tray per-grade count
   MAE that includes misses and false positives.

## Run it

```bash
pip install -r requirements.txt

# Full experiment: render splits, train, evaluate, write results.json + figures
python -m cashew_grader.cli experiment

# Grade one freshly rendered synthetic tray (trains the model first)
python -m cashew_grader.cli grade --seed 123 --lighting normal
python -m cashew_grader.cli grade --seed 123 --lighting shift

# Tests (52 tests)
python -m pytest -q
```

## Project layout

```
cashew_grader/
  renderer.py      procedural synthetic tray renderer (5 grades, lighting regimes)
  segmentation.py  background distance, Otsu, morphology, union-find components
  features.py      25 shape / relative-colour / hole / texture features
  mlp.py           NumPy MLP (Adam, class weights) from scratch
  baseline.py      colour-threshold rule baseline
  evaluation.py    matching, detection, classification + count metrics
  experiment.py    end-to-end run -> results.json + docs/images/*.png
  cli.py           experiment / grade commands
tests/             52 pytest tests
docs/images/       figures from the actual experiment run
results.json       full metrics from the run quoted above
```

## Limitations

- Synthetic only — see the disclaimer at the top. No claim is made about
  real cashew imagery.
- Kernels never overlap or touch (jittered 4×4 grid), so connected
  components never has to split touching kernels — the hardest part of a
  real tray grader.
- One kernel size range, five clean grade definitions, no shell pieces,
  dust, moisture sheen or mixed-origin colour variation.
- The lighting-shift regime is a single dim/warm failure mode, not a
  sweep of real lamp spectra.
- Count MAE includes false-positive fragments (16 on the test set, mostly
  pieces of heavily scorched kernels); a fragment-merging step would help
  and is the obvious next improvement.

## License

MIT — see [LICENSE](LICENSE).
