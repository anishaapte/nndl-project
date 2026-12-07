"""
Extract frozen CLIP / DINOv2 image features (COMS 4776 project, Person B).

Saves files in the same format as train_scratch.py, so novelty.py treats these runs and the
ResNet-18 runs identically:
  - {train,val,test}_features.npy   one row per image (CLIP: 512-d projected image embedding,
                                    DINOv2: CLS token after the final layer norm)
  - {train,val,test}_index.csv      image name + labels, same row order (same order as Anisha's runs)
  - label_maps.json                 subclass_ids_by_column, subclass_to_superclass
  - split.csv                       the split used
CLIP runs also save, for zero-shot novelty scores:
  - text_features.npy               one row per subclass, in label_maps column order
                                    (prompt: --template filled with the subclass name)
  - other_text_features.npy         one row per line of --other_prompts (if given). Keep this
                                    list fixed: it was written before we saw any test data.
  - prompts.json                    the exact prompts used

The 64x64 images are resized to 224x224 (bicubic) with no augmentation and no crop.

Example (in Colab):
  python src/extract_features.py --data_dir /content/Released_Data_NNDL_2025 \
      --split_csv splits/split.csv --model clip_b32 \
      --other_prompts prompts/other.txt --out_dir "/content/drive/MyDrive/nndl project/runs/clip_b32"
  python src/extract_features.py --data_dir /content/Released_Data_NNDL_2025 \
      --split_csv splits/split.csv --model dinov2_b14 --out_dir "/content/drive/MyDrive/nndl project/runs/dinov2_b14"
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MODELS = {  # name: (Hugging Face id, kind)
    "clip_b32": ("openai/clip-vit-base-patch32", "clip"),
    "clip_b16": ("openai/clip-vit-base-patch16", "clip"),
    "clip_l14": ("openai/clip-vit-large-patch14", "clip"),
    "dinov2_s14": ("facebook/dinov2-small", "dino"),
    "dinov2_b14": ("facebook/dinov2-base", "dino"),
    "dinov2_l14": ("facebook/dinov2-large", "dino"),
}
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split_csv", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--template", default="a photo of a {}.",
                   help="CLIP prompt for each subclass name.")
    p.add_argument("--other_prompts", default=None,
                   help="Text file, one prompt per line: the fixed 'other' list from the proposal.")
    return p.parse_args()


class Images(Dataset):
    def __init__(self, img_dir, names, tf):
        self.paths = [os.path.join(img_dir, str(n)) for n in names]
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def as_tensor(out):
    """get_image_features / get_text_features return a tensor in most transformers versions,
    and a model-output object in some newer ones."""
    if torch.is_tensor(out):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    return out[0]


def load_model(name):
    hf_id, kind = MODELS[name]
    if kind == "clip":
        from transformers import CLIPModel, CLIPTokenizer
        return CLIPModel.from_pretrained(hf_id).eval(), CLIPTokenizer.from_pretrained(hf_id), kind, CLIP_MEAN, CLIP_STD
    from transformers import AutoModel
    return AutoModel.from_pretrained(hf_id).eval(), None, kind, IMAGENET_MEAN, IMAGENET_STD


@torch.no_grad()
def embed_images(model, kind, loader, device):
    out = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            f = as_tensor(model.get_image_features(pixel_values=x)) if kind == "clip" \
                else model(pixel_values=x).pooler_output
        out.append(f.float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_text(model, tok, prompts, device):
    t = tok(prompts, padding=True, truncation=True, return_tensors="pt").to(device)
    return as_tensor(model.get_text_features(**t)).float().cpu().numpy()


def subclass_names(data_dir):
    m = pd.read_csv(os.path.join(data_dir, "subclass_mapping.csv"))
    return {int(i): str(n).replace("_", " ").strip() for i, n in zip(m.iloc[:, 0], m.iloc[:, 1])}


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} model={a.model} ({MODELS[a.model][0]})")

    # ---- same split and row order as train_scratch.py
    df = pd.read_csv(os.path.join(a.data_dir, "train_data.csv")).merge(pd.read_csv(a.split_csv), on="image")
    df[["image", "split"]].to_csv(os.path.join(a.out_dir, "split.csv"), index=False)
    frames = {"train": df[df.split == "train"].reset_index(drop=True),
              "val": df[df.split != "train"].reset_index(drop=True)}
    test_dir = os.path.join(a.data_dir, "test_images")
    names = [f for f in os.listdir(test_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    names.sort(key=lambda f: (int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else float("inf"), f))
    frames["test"] = pd.DataFrame({"image": names})

    sub_ids = sorted(frames["train"].subclass_index.unique().tolist())
    sub_to_super = frames["train"].groupby("subclass_index").superclass_index.first().to_dict()
    with open(os.path.join(a.out_dir, "label_maps.json"), "w") as f:
        json.dump({"subclass_ids_by_column": sub_ids,
                   "subclass_to_superclass": {int(k): int(v) for k, v in sub_to_super.items()}}, f, indent=1)
    print(f"train={len(frames['train'])} val={len(frames['val'])} test={len(frames['test'])} subclasses={len(sub_ids)}")

    # ---- images
    model, tok, kind, mean, std = load_model(a.model)
    model = model.to(device)
    tf = transforms.Compose([
        transforms.Resize((a.img_size, a.img_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    kw = dict(batch_size=a.batch_size, num_workers=a.workers, pin_memory=device == "cuda")
    for split, frame in frames.items():
        img_dir = test_dir if split == "test" else os.path.join(a.data_dir, "train_images")
        feats = embed_images(model, kind, DataLoader(Images(img_dir, frame.image, tf), **kw), device)
        np.save(os.path.join(a.out_dir, f"{split}_features.npy"), feats)
        cols = [c for c in ("image", "superclass_index", "subclass_index") if c in frame.columns]
        frame[cols].to_csv(os.path.join(a.out_dir, f"{split}_index.csv"), index=False)
        print(f"saved {split}: features {feats.shape}")

    # ---- text (CLIP only)
    if kind == "clip":
        names = subclass_names(a.data_dir)
        prompts = {"subclass": [a.template.format(names[s]) for s in sub_ids], "other": []}
        np.save(os.path.join(a.out_dir, "text_features.npy"), embed_text(model, tok, prompts["subclass"], device))
        if a.other_prompts:
            with open(a.other_prompts) as f:
                prompts["other"] = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            np.save(os.path.join(a.out_dir, "other_text_features.npy"), embed_text(model, tok, prompts["other"], device))
        with open(os.path.join(a.out_dir, "prompts.json"), "w") as f:
            json.dump(prompts, f, indent=1)
        print(f"saved text features: {len(prompts['subclass'])} subclass prompts, {len(prompts['other'])} 'other' prompts")
        print("  e.g.", prompts["subclass"][:3])

        # quick sanity check: zero-shot accuracy on val (seen subclasses)
        img = np.load(os.path.join(a.out_dir, "val_features.npy"))
        txt = np.load(os.path.join(a.out_dir, "text_features.npy"))
        img /= np.linalg.norm(img, axis=1, keepdims=True)
        txt /= np.linalg.norm(txt, axis=1, keepdims=True)
        pred = np.array(sub_ids)[(img @ txt.T).argmax(1)]
        print(f"zero-shot val subclass accuracy: {(pred == frames['val'].subclass_index.values).mean():.3f}")


if __name__ == "__main__":
    main()
