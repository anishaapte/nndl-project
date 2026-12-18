# Bird, Dog, or Reptile? Hierarchical Image Classification - Team 8

COMS 4776 (Neural Networks & Deep Learning), Columbia University, Fall 2026 — final project.
Anisha Apte and Aadhi Aravind.

We label 64×64 images of birds, dogs and reptiles at two levels (superclass and subclass) and flag
images from **novel subclasses** and a **novel superclass** as "novel". One pipeline is applied to every
feature extractor: features → linear classifier → novelty scores → thresholds set by hiding known
classes. See the report for details.

**Version names.** The report calls our three leaderboard submissions Versions 1, 2 and 3. On the leaderboard
they are v1, v3 and v4, and the scripts keep those names: `version3.py` makes the report's Version 2 and
`version4.py` makes Version 3 (an internal variant took the name v2 and was never submitted).

## Repository layout

```
src/
  train_scratch.py      ResNet-18 training (from scratch, ImageNet fine-tune, frozen/linear probe, LP-FT,
                        and per-round training without hidden classes); saves features
  extract_features.py   frozen CLIP (ViT-B/32, ViT-L/14) and DINOv2 ViT-B/14 features (same file format)
  novelty.py            linear head, novelty scores, hidden-class calibration, test predictions
  make_rounds.py        writes the hidden classes of each calibration round (splits/rounds.json)
  check_duplicates.py   near-duplicate check between training and validation images
scripts/
  round_metrics.py      competition metrics on the hidden-class rounds (Table 3)
  version3.py           report's Version 2 (leaderboard v3): DINOv2 + CLIP features, class-balanced probe, strict superclass threshold
  version4.py           report's Version 3 (leaderboard v4, final): Version 2 + CLIP ViT-L/14 semantic gate on the novel-superclass decision
  gate_rounds.py        semantic-gate comparison on superclass and subclass-only rounds (Section 6)
  fig_pipeline.py       Figure 1
  fig_leak.py           Figure 2 (reads the novelty results before and after per-round re-training)
nndl_final.ipynb        one Colab notebook that runs every step below in order (saved with outputs)
logs/
  nndl_runs_training_log.ipynb   original ResNet training and per-round re-training of the scratch and
                                 fine-tuned ResNets (the other three are in nndl_final.ipynb, step 3b)
  nndl_novelty_log.ipynb         original novelty runs and Version 1 predictions
  training_summary.csv           every run: epochs, best epoch, validation accuracy, feature shapes
  history/                       per-epoch loss and accuracy for each ResNet run
splits/
  split.csv             train/val split used everywhere (stratified 85/15 by subclass, seed 0)
  rounds.json           hidden classes for the 6 calibration rounds
prompts/
  other.txt             the two fixed "other" prompts for CLIP (fish, insect), from our proposal
```

Data, features and checkpoints are not in the repo (see `.gitignore`).

## Setup

```bash
pip install -r requirements.txt   # torch, torchvision, numpy, pandas, pillow, transformers, scikit-learn, matplotlib
```

We ran everything on Google Colab with a single T4 GPU.

**Data.** Download the course dataset and unzip it, then unzip the two image archives inside it:

```
Released_Data_NNDL_2025/
  train_data.csv          image, superclass_index, subclass_index, description
  train_images/           6,288 images (0.jpg ...)
  test_images/            11,180 images (0.jpg ...)
  superclass_mapping.csv, subclass_mapping.csv
```

Below, `DATA=Released_Data_NNDL_2025` and `RUNS=runs` (any folder; we used Google Drive).
Every script writes `{train,val,test}_features.npy`, `{train,val,test}_index.csv` and `label_maps.json`
into its output folder, in the row order of `splits/split.csv`.

## Reproducing the results

**Easiest:** open `nndl_final.ipynb` in Colab (T4 GPU) and run all cells. Expensive steps (ResNet training,
feature extraction) are skipped when their outputs already exist; set `RETRAIN = True` to redo them. The cheap
steps (novelty evaluation, Versions 1–3, gate comparison, figures) always rerun and write to `$RUNS/final/`.
The last cell checks that the regenerated predictions match our submitted files.

Training output for the skipped steps is in `logs/` (`nndl_runs_training_log.ipynb` for the ResNet training,
`nndl_novelty_log.ipynb` for the original novelty runs and Version 1 predictions, `training_summary.csv` and
`history/` for per-run and per-epoch results). `nndl_final.ipynb` reproduces all results.

The same steps as shell commands:

### 1. Near-duplicate check (Section 4)

```bash
python src/check_duplicates.py --data_dir $DATA --split_csv splits/split.csv --out_dir $RUNS/dup_check
```

### 2. ResNet-18 feature extractors (Table 1)

```bash
S="--data_dir $DATA --split_csv splits/split.csv"
python src/train_scratch.py $S --out_dir $RUNS/r18_scratch          --epochs 100
python src/train_scratch.py $S --out_dir $RUNS/r18_scratch_augbasic --epochs 100 --aug basic
python src/train_scratch.py $S --out_dir $RUNS/r18_scratch_augnone  --epochs 100 --aug none
python src/train_scratch.py $S --out_dir $RUNS/r18_finetune --pretrained --epochs 30
python src/train_scratch.py $S --out_dir $RUNS/r18_linear   --pretrained --freeze_backbone --epochs 30
python src/train_scratch.py $S --out_dir $RUNS/r18_lpft     --pretrained --epochs 30 \
       --init_from $RUNS/r18_linear/best.pt
```

### 3. Per-round re-training without the hidden classes (removes the leak)

```bash
python src/make_rounds.py --data_dir $DATA --split_csv splits/split.csv --out splits/rounds.json   # already in the repo
for r in 0 1 2 3 4 5; do
  python src/train_scratch.py $S --rounds_json splits/rounds.json --round $r \
         --out_dir $RUNS/r18_scratch_round$r --epochs 100
  python src/train_scratch.py $S --rounds_json splits/rounds.json --round $r \
         --out_dir $RUNS/r18_finetune_round$r --pretrained --epochs 30
  python src/train_scratch.py $S --rounds_json splits/rounds.json --round $r \
         --out_dir $RUNS/r18_scratch_augbasic_round$r --aug basic --epochs 100
  python src/train_scratch.py $S --rounds_json splits/rounds.json --round $r \
         --out_dir $RUNS/r18_scratch_augnone_round$r --aug none --epochs 100
  # LP-FT: a linear probe without this round's hidden classes, then fine-tuning from it
  python src/train_scratch.py $S --rounds_json splits/rounds.json --round $r \
         --out_dir $RUNS/lp_for_lpft_round$r --pretrained --freeze_backbone --epochs 30
  python src/train_scratch.py $S --rounds_json splits/rounds.json --round $r \
         --out_dir $RUNS/r18_lpft_round$r --pretrained --init_from $RUNS/lp_for_lpft_round$r/best.pt --epochs 30
done
```

All five ResNets trained on our labels are retrained in every round (the frozen ImageNet ResNet does not need
it). `novelty.py` uses `$RUNS/<run>_round<r>/` automatically when it exists.

### 4. CLIP and DINOv2 features

```bash
python src/extract_features.py $S --model clip_b32   --other_prompts prompts/other.txt --out_dir $RUNS/clip_b32
python src/extract_features.py $S --model dinov2_b14 --out_dir $RUNS/dinov2_b14
python src/extract_features.py $S --model clip_l14   --other_prompts prompts/other.txt --out_dir $RUNS/clip_l14   # for Version 3
```

### 5. Novelty evaluation (Tables 1 and 2)

```bash
python src/novelty.py $S --runs_dir $RUNS --out_dir $RUNS/novelty --rounds 6 \
  --runs clip_b32 dinov2_b14 r18_scratch r18_finetune r18_linear r18_lpft r18_scratch_augbasic r18_scratch_augnone
```

Writes `results.csv` (means over rounds), `rounds.csv` (each round) and `calibration.json`.

### 5b. Leaky evaluation (Figure 2, "before")

The same evaluation for the five retrained ResNets, but on their shared features only (a runs folder without
the `_round<r>` folders), which is what we did before fixing the leak:

```bash
R18="r18_scratch r18_finetune r18_lpft r18_scratch_augbasic r18_scratch_augnone"
mkdir -p runs_leaky && for n in $R18; do ln -s $RUNS/$n runs_leaky/; done
python src/novelty.py $S --runs_dir runs_leaky --out_dir $RUNS/novelty_leaky --rounds 6 --runs $R18
```

### 6. Competition metrics on the rounds (Table 3)

```bash
python scripts/round_metrics.py . $DATA $RUNS $RUNS/novelty/calibration.json $RUNS/novelty/round_metrics.csv
```

### 7. Version 1 test predictions (DINOv2, energy for subclasses, kNN for superclasses)

```bash
python src/novelty.py $S --runs_dir $RUNS --runs dinov2_b14 --out_dir $RUNS/submission_dinov2_b14 --rounds 6 \
  --predict_run dinov2_b14 --sub_score energy --super_score knn
```

Writes `submission.csv` (labels) and `submission_probs.csv` (probabilities for the cross-entropy metrics).

### 8. Version 2 test predictions (leaderboard v3)

```bash
python scripts/version3.py . $RUNS/dinov2_b14 $RUNS/clip_b32 $RUNS/submission_v3 --data_dir $DATA
```

Prints a leave-one-round-out comparison of energy, kNN and energy+kNN for the novel-subclass decision, the
strict superclass threshold, and writes `submission_v3.csv`, `calibration_v3.json` and
`v3_super_known_argmax.npy` (needed by `version4.py`).

### 9. Version 3 test predictions (final model, leaderboard v4)

```bash
python scripts/version4.py . $RUNS/clip_l14 $RUNS/submission_v3 --data_dir $DATA --gate semantic --catch 0.95
```

Run `version3.py` first. Writes `submission_v4_semantic.csv` into `$RUNS/submission_v3/`. Subclass labels are
the same as Version 2; only the novel-superclass decision changes.

### 10. Semantic-gate comparison on the rounds (Section 6)

```bash
python scripts/gate_rounds.py . $DATA $RUNS/dinov2_b14 $RUNS/clip_b32 $RUNS/clip_l14 $RUNS/gate_rounds.csv
```

Compares kNN alone (Version 2) with kNN AND the semantic gate (CLIP B/32 or L/14, at 95/90/85% recall of hidden
superclasses) on the 6 superclass rounds and on 6 subclass-only rounds (20% of each superclass's subclasses
hidden, all three superclasses known, seed 1). Reports known images flagged, novel superclasses caught and
unfamiliar breeds flagged.

### 11. Figures

```bash
python scripts/fig_pipeline.py                                                   # Figure 1 -> fig_pipeline.pdf
python scripts/fig_leak.py $RUNS/novelty/results.csv $RUNS/novelty_leaky/results.csv   # Figure 2 -> fig_leak.pdf
```

## Full training settings

**ResNet-18 (`train_scratch.py`)**

| Setting | Value |
|---|---|
| Optimizer | SGD, Nesterov momentum 0.9, batch size 128 |
| Learning rate | 0.1 (from scratch, linear probe); 0.01 (fine-tune, LP-FT) |
| Schedule | linear warm-up (5 epochs, or 10% of epochs if fewer), then cosine decay |
| Weight decay | 5e-4, not applied to BatchNorm or bias parameters |
| Epochs | 100 (from scratch); 30 (ImageNet weights) |
| Input | from scratch: 64×64, 3×3 stride-1 first layer, no max-pool, per-channel normalisation from 1,000 training images; ImageNet weights: augmented at 64×64 then resized to 224×224, ImageNet normalisation |
| Augmentation (strong, default) | random resized crop (scale 0.5–1), horizontal flip, colour jitter (0.3, 0.3, 0.3, 0.05), random erasing (p = 0.25) |
| Augmentation (basic / none) | random crop with 4-pixel padding + horizontal flip / none |
| Label smoothing | none |
| Frozen backbone | BatchNorm kept in eval mode; only the final layer is trained |
| Model selection | epoch with the best validation subclass accuracy |
| Mixed precision | yes (CUDA AMP) |
| Seed | 0 |

**CLIP and DINOv2 (`extract_features.py`)** — `openai/clip-vit-base-patch32` and
`openai/clip-vit-large-patch14` (image embedding), and `facebook/dinov2-base` (class token after the final
layer norm), from Hugging Face. Images resized from
64×64 to 224×224 (bicubic), no augmentation, no crop.

**Novelty pipeline (`novelty.py`)**

| Setting | Value |
|---|---|
| Features | L2-normalised, then standardised per dimension |
| Linear head | cross-entropy + weight decay, L-BFGS (300 iterations) |
| Weight decay | chosen by validation accuracy from {1e-4, 3e-4, 1e-3, 3e-3, 1e-2} |
| Temperature | fitted on validation (cross-entropy) |
| Novelty scores | MSP, superclass MSP, energy, kNN (cosine, k = 5, bank = training features); CLIP also MCM and "other" prompts |
| Calibration rounds | 6; each hides one superclass (each twice) and 20% of the other superclasses' subclasses; seed 0 |
| p(novel) | 1-d logistic regression per score and level, balanced class weights, threshold 0.5 |
| Subclass level | only images of known superclasses (hidden subclasses vs seen) |
| Probability floor | 1e-4, then renormalised |

**Versions 2 and 3 (`scripts/version3.py`, `scripts/version4.py`)**

| Setting | Value |
|---|---|
| Features (Version 2) | DINOv2 ViT-B/14 and CLIP ViT-B/32, each L2-normalised, then concatenated |
| Linear head (Version 2) | as above, with class-balanced cross-entropy (weight 1 / class count) |
| Novel subclass (Versions 2, 3) | energy of the linear head, 1-d logistic regression on the rounds, threshold 0.5 |
| Novel superclass (Version 2) | kNN (k = 5) on the joined features; threshold = value at which 0.5% of known validation images are flagged in the rounds |
| Novel superclass (Version 3) | Version 2's kNN rule AND a CLIP ViT-L/14 semantic gate: −max cosine to each known superclass, where a superclass is the normalised mean of its subclass-name embeddings; threshold = value that keeps 95% recall of hidden superclasses in the rounds |
| Subclass-only rounds (Section 6 only) | 6 rounds, 20% of each superclass's subclasses hidden, all 3 superclasses known, seed 1 |
| Test-set information used | none: every threshold is set on the hidden-class rounds |
