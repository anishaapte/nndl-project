"""
Near-duplicate check: are validation images near-copies of training images?

Many images were generated from the same prompt template, so some validation images may be
almost identical to a training image of the same subclass. That would make validation accuracy
look better than it really is. For every validation image this script finds its closest training
image and reports how similar they are.

Two similarity measures:
  - pixel:   cosine similarity of 32x32 images (mean-centred per image). Catches copies and
             near-copies (same composition, same colours).
  - feature: cosine similarity of a model's saved 512-d features (optional, --features_dir).
             Catches images that look alike to the network even if pixels differ.

Outputs (in --out_dir):
  - nearest_pairs.csv        one row per validation image: its nearest training image, both
                             similarities, and whether the two share a subclass
  - closest_pairs.png        the 24 most similar val/train pairs side by side, to inspect by eye
  - summary printed to the screen, including (with --features_dir) validation accuracy with
    and without the most suspicious images

Example (in Colab):
  python src/check_duplicates.py --data_dir /content/Released_Data_NNDL_2025 \
      --split_csv splits/split.csv --features_dir "/content/drive/MyDrive/nndl project/runs/r18_scratch" \
      --out_dir "/content/drive/MyDrive/nndl project/runs/dup_check"
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split_csv", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--features_dir", default=None,
                   help="A run folder from train_scratch.py (uses its train/val features and val logits).")
    p.add_argument("--pixel_thresh", type=float, default=0.95,
                   help="Pixel similarity above this counts as a near-duplicate.")
    p.add_argument("--n_show", type=int, default=24)
    return p.parse_args()


def load_pixels(img_dir, names, size=32):
    """32x32 RGB, flattened, mean-centred and L2-normalised per image."""
    x = np.stack([np.asarray(Image.open(os.path.join(img_dir, n)).convert("RGB").resize((size, size)),
                             dtype=np.float32).ravel() for n in names])
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x


def nearest(val, train):
    """For each val row, the most similar train row (cosine; inputs are L2-normalised)."""
    sims = val @ train.T
    idx = sims.argmax(axis=1)
    return idx, sims[np.arange(len(val)), idx]


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def save_grid(pairs, img_dir, out_path, scale=2):
    """Each row of the grid: val image | nearest train image | similarity."""
    s = 64 * scale
    cols = 3
    rows = int(np.ceil(len(pairs) / cols))
    w_cell, h_cell = 2 * s + 10, s + 22
    grid = Image.new("RGB", (cols * w_cell + 10, rows * h_cell + 10), "white")
    draw = ImageDraw.Draw(grid)
    for k, (_, r) in enumerate(pairs.iterrows()):
        x0, y0 = 10 + (k % cols) * w_cell, 10 + (k // cols) * h_cell
        for j, name in enumerate([r.val_image, r.train_image]):
            im = Image.open(os.path.join(img_dir, name)).convert("RGB").resize((s, s), Image.NEAREST)
            grid.paste(im, (x0 + j * s, y0))
        same = "same sub" if r.same_subclass else "DIFF sub"
        draw.text((x0, y0 + s + 4), f"{r.val_image} vs {r.train_image}  px {r.pixel_sim:.3f}  {same}",
                  fill="black")
    grid.save(out_path)


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    img_dir = os.path.join(a.data_dir, "train_images")
    df = pd.read_csv(os.path.join(a.data_dir, "train_data.csv")).merge(pd.read_csv(a.split_csv), on="image")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split != "train"].reset_index(drop=True)
    print(f"train={len(tr)} val={len(va)}")

    # ---- pixel similarity
    px_tr, px_va = load_pixels(img_dir, tr.image), load_pixels(img_dir, va.image)
    px_idx, px_sim = nearest(px_va, px_tr)
    out = pd.DataFrame({
        "val_image": va.image, "train_image": tr.image.values[px_idx], "pixel_sim": px_sim,
        "val_subclass": va.subclass_index, "train_subclass": tr.subclass_index.values[px_idx],
    })
    out["same_subclass"] = out.val_subclass == out.train_subclass

    # baseline for comparison: how similar are random val/train pairs?
    rng = np.random.RandomState(0)
    rand_sim = (px_va[rng.randint(len(va), size=5000)] * px_tr[rng.randint(len(tr), size=5000)]).sum(1)

    # ---- feature similarity (optional)
    if a.features_dir:
        f_tr = l2norm(np.load(os.path.join(a.features_dir, "train_features.npy")))
        f_va = l2norm(np.load(os.path.join(a.features_dir, "val_features.npy")))
        i_tr = pd.read_csv(os.path.join(a.features_dir, "train_index.csv"))
        i_va = pd.read_csv(os.path.join(a.features_dir, "val_index.csv"))
        assert (i_tr.image.values == tr.image.values).all() and (i_va.image.values == va.image.values).all(), \
            "feature files were made with a different split"
        f_idx, f_sim = nearest(f_va, f_tr)
        out["feat_nearest_train"] = tr.image.values[f_idx]
        out["feat_sim"] = f_sim

    out.to_csv(os.path.join(a.out_dir, "nearest_pairs.csv"), index=False)

    # ---- summary
    q = np.percentile(out.pixel_sim, [50, 90, 99]).round(3)
    dup = out.pixel_sim > a.pixel_thresh
    print("\nPixel similarity of each val image to its nearest train image")
    print(f"  median {q[0]}, 90th pct {q[1]}, 99th pct {q[2]}, max {out.pixel_sim.max():.3f}")
    print(f"  random val/train pairs for comparison: median {np.median(rand_sim):.3f}")
    print(f"  nearest train image has the same subclass: {out.same_subclass.mean():.1%}")
    print(f"  near-duplicates (pixel sim > {a.pixel_thresh}): {dup.sum()} of {len(out)} "
          f"({dup.mean():.1%}); same subclass among them: "
          f"{out.same_subclass[dup].mean():.1%}" if dup.any() else
          f"  near-duplicates (pixel sim > {a.pixel_thresh}): 0 of {len(out)}")
    for t in (0.90, 0.95, 0.98):
        print(f"    pixel sim > {t}: {(out.pixel_sim > t).sum()}")

    if a.features_dir:
        logits = np.load(os.path.join(a.features_dir, "val_logits.npy"))
        maps = json.load(open(os.path.join(a.features_dir, "label_maps.json")))
        col_to_sub = np.array(maps["subclass_ids_by_column"])
        correct = col_to_sub[logits.argmax(1)] == va.subclass_index.values
        print(f"\nFeature similarity (from {os.path.basename(os.path.normpath(a.features_dir))}): "
              f"median {np.median(out.feat_sim):.3f}, max {out.feat_sim.max():.3f}")
        print(f"Val subclass accuracy, all {len(va)} images:            {correct.mean():.1%}")
        if dup.any():
            print(f"  on the {dup.sum()} near-duplicates only:              {correct[dup].mean():.1%}")
            print(f"  excluding near-duplicates ({(~dup).sum()} images):          {correct[~dup].mean():.1%}")

    top = out.sort_values("pixel_sim", ascending=False).head(a.n_show)
    save_grid(top, img_dir, os.path.join(a.out_dir, "closest_pairs.png"))
    print(f"\nSaved {a.out_dir}/nearest_pairs.csv and closest_pairs.png")


if __name__ == "__main__":
    main()
