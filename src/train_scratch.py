"""
Train a ResNet-18 on the 64x64 bird/dog/reptile images (COMS 4776 project, Person A).

Three modes, same architecture, so differences come from initialisation and training alone:
  (default)                       from scratch: 64x64 input, 3x3 stem, no max-pool
  --pretrained                    ImageNet weights, whole network fine-tuned; images upsampled
                                  to --img_size (default 224) to match pretraining
  --pretrained --freeze_backbone  ImageNet weights frozen, only the linear head is trained

The model has a single subclass head. As in the proposal, the superclass probability is the sum
of its subclasses' probabilities, so the two predictions always agree.

After training it saves:
  - best.pt                    best checkpoint (by validation subclass accuracy on seen subclasses)
  - split.csv                  the train/val split used (reuse it so every model sees the same split)
  - {train,val,test}_features.npy   512-d penultimate-layer features, one row per image
  - {train,val,test}_logits.npy     subclass logits, same row order
  - {train,val,test}_index.csv      image name + labels, same row order as the .npy files
  - label_maps.json            subclass index <-> model output column, subclass -> superclass
  - history.csv                per-epoch loss and accuracy

Data layout (matches Released_Data_NNDL_2025 after unzipping train_images.zip and test_images.zip):
  data_dir/train_images/0.jpg ...   6,288 images, 64x64 RGB
  data_dir/train_data.csv           columns: image, superclass_index, subclass_index, description
  data_dir/test_images/0.jpg ...    11,180 images; features are saved for them too

Examples:
  python train_scratch.py --data_dir Released_Data_NNDL_2025 --out_dir runs/r18_scratch --epochs 100
  python train_scratch.py --data_dir Released_Data_NNDL_2025 --out_dir runs/r18_finetune --pretrained --epochs 30
  python train_scratch.py --data_dir Released_Data_NNDL_2025 --out_dir runs/r18_linear --pretrained --freeze_backbone --epochs 30
  python train_scratch.py --data_dir Released_Data_NNDL_2025 --out_dir runs/r18_scratch_round0 \
      --rounds_json splits/rounds.json --round 0 --epochs 100   # backbone never sees round 0's hidden classes
  python train_scratch.py --data_dir Released_Data_NNDL_2025 --out_dir runs/r18_lpft --pretrained \
      --init_from runs/r18_linear/best.pt --epochs 30          # LP-FT: linear probe first, then fine-tune
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# --------------------------------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--train_csv", default="train_data.csv")
    p.add_argument("--train_img_dir", default="train_images")
    p.add_argument("--test_img_dir", default="test_images")
    p.add_argument("--img_col", default="image")
    p.add_argument("--super_col", default="superclass_index")
    p.add_argument("--sub_col", default="subclass_index")
    p.add_argument("--split_csv", default=None,
                   help="Shared split file (columns: image, split). If omitted, a stratified "
                        "random split is made and saved to out_dir/split.csv.")
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--rounds_json", default=None,
                   help="Hidden-class rounds from make_rounds.py. With --round r, training leaves out every "
                        "subclass hidden in round r (features are still saved for all images, same row order).")
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--pretrained", action="store_true",
                   help="Start from ImageNet ResNet-18 weights (standard stem, upsampled input).")
    p.add_argument("--freeze_backbone", action="store_true",
                   help="With --pretrained: train only the final linear layer (linear probe).")
    p.add_argument("--init_from", default=None,
                   help="Start from a saved best.pt (e.g. the linear-probe run) before training. "
                        "With --pretrained and no --freeze_backbone this gives LP-FT.")
    p.add_argument("--img_size", type=int, default=None,
                   help="Input size fed to the network. Default: 64 from scratch, 224 pretrained.")
    p.add_argument("--lr", type=float, default=None,
                   help="Default: 0.1 from scratch or linear probe, 0.01 for fine-tuning.")
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="Keep at 0 for the main run: smoothing caps softmax confidence, "
                        "which changes MSP/energy novelty scores.")
    p.add_argument("--aug", choices=["none", "basic", "strong"], default="strong")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.freeze_backbone and not args.pretrained:
        p.error("--freeze_backbone needs --pretrained (a frozen random backbone is meaningless)")
    if args.img_size is None:
        args.img_size = 224 if args.pretrained else 64
    if args.lr is None:
        args.lr = 0.01 if (args.pretrained and not args.freeze_backbone) else 0.1
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------- data
class ImageTable(Dataset):
    """Reads images listed in a DataFrame. Rows with label -1 (e.g. test) are returned with -1."""

    def __init__(self, df, img_dir, img_col, transform, label_col=None):
        self.paths = [os.path.join(img_dir, str(n)) for n in df[img_col]]
        self.labels = df[label_col].tolist() if label_col else [-1] * len(df)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def make_transforms(aug, mean, std, img_size=64):
    # augment at the native 64x64, then upsample if the network expects larger input
    resize = [transforms.Resize((img_size, img_size), antialias=True)] if img_size != 64 else []
    norm = resize + [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if aug == "none":
        train = transforms.Compose(norm)
    elif aug == "basic":
        train = transforms.Compose([transforms.RandomCrop(64, padding=4),
                                    transforms.RandomHorizontalFlip()] + norm)
    else:  # strong
        train = transforms.Compose([
            transforms.RandomResizedCrop(64, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        ] + norm + [transforms.RandomErasing(p=0.25)])
    test = transforms.Compose([transforms.Resize((64, 64))] + norm)
    return train, test


IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def channel_stats(df, img_dir, img_col, n=1000, seed=0):
    """Per-channel mean/std from up to n training images (computed once, saved with the run)."""
    rows = df.sample(min(n, len(df)), random_state=seed)
    px = np.stack([np.asarray(Image.open(os.path.join(img_dir, str(f))).convert("RGB")
                              .resize((64, 64)), dtype=np.float32) / 255.0
                   for f in rows[img_col]])
    return px.mean(axis=(0, 1, 2)).tolist(), px.std(axis=(0, 1, 2)).tolist()


def make_split(df, sub_col, val_frac, seed):
    """Stratified by subclass so every subclass appears in both train and val."""
    rng = np.random.RandomState(seed)
    split = np.array(["train"] * len(df), dtype=object)
    for _, idx in df.groupby(sub_col).indices.items():
        idx = rng.permutation(idx)
        n_val = int(round(val_frac * len(idx))) if len(idx) > 1 else 0
        split[idx[:n_val]] = "val"
    return split


# --------------------------------------------------------------------------------------- model
def resnet18_64(num_classes):
    """ResNet-18 adapted to 64x64 inputs: 3x3 stride-1 stem, no max-pool (CIFAR-style)."""
    m = models.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def resnet18_imagenet(num_classes):
    """Standard ResNet-18 with ImageNet weights; only the final layer is replaced."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_model(args, num_classes):
    if not args.pretrained:
        return resnet18_64(num_classes)
    m = resnet18_imagenet(num_classes)
    if args.freeze_backbone:
        for name, p in m.named_parameters():
            p.requires_grad = name.startswith("fc.")
    return m


def set_train_mode(model, freeze_backbone):
    """train() for the trainable parts; a frozen backbone keeps BatchNorm in eval mode so its
    ImageNet running statistics are not overwritten."""
    model.train()
    if freeze_backbone:
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()


def forward_with_features(model, x):
    """Returns (512-d penultimate features, logits)."""
    m = model
    x = m.relu(m.bn1(m.conv1(x)))
    x = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(x)))))
    feats = torch.flatten(m.avgpool(x), 1)
    return feats, m.fc(feats)


# --------------------------------------------------------------------------------------- eval
@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    feats, logits, labels = [], [], []
    for x, y in loader:
        f, z = forward_with_features(model, x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        logits.append(z.float().cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(feats), torch.cat(logits), torch.cat(labels)


def accuracies(logits, sub_targets, super_targets, col_to_super, n_super):
    """Subclass acc (seen subclasses only) and superclass acc via summed subclass probabilities."""
    probs = logits.softmax(1)
    super_probs = torch.zeros(len(probs), n_super).index_add_(1, col_to_super, probs)
    known = super_targets >= 0
    super_acc = (super_probs[known].argmax(1) == super_targets[known]).float().mean().item()
    seen = sub_targets >= 0
    sub_acc = (probs[seen].argmax(1) == sub_targets[seen]).float().mean().item() if seen.any() else float("nan")
    return sub_acc, super_acc


# --------------------------------------------------------------------------------------- main
def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"device={device}")

    img_dir = os.path.join(args.data_dir, args.train_img_dir)
    df = pd.read_csv(os.path.join(args.data_dir, args.train_csv))

    # ---- split (reuse the shared one if given, so all models are comparable)
    if args.split_csv:
        split = pd.read_csv(args.split_csv)[[args.img_col, "split"]]
        df = df.merge(split, on=args.img_col, how="inner")
    else:
        df["split"] = make_split(df, args.sub_col, args.val_frac, args.seed)
    df[[args.img_col, "split"]].to_csv(os.path.join(args.out_dir, "split.csv"), index=False)
    train_df = df[df.split == "train"].reset_index(drop=True)
    val_df = df[df.split != "train"].reset_index(drop=True)

    # ---- hidden-class round: the backbone never trains on these subclasses
    hidden = set()
    if args.rounds_json is not None:
        if args.round is None:
            raise SystemExit("--rounds_json needs --round")
        rnd = json.load(open(args.rounds_json))["rounds"][args.round]
        hidden = set(int(s) for s in rnd["hidden_subclasses"])
        print(f"round {args.round}: hiding superclass {rnd['hidden_superclass']} and "
              f"{len(hidden)} subclasses in total")
    fit_df = train_df[~train_df[args.sub_col].isin(hidden)].reset_index(drop=True)  # rows used for training

    # ---- label maps: output columns cover only subclasses the model trains on
    sub_ids = sorted(fit_df[args.sub_col].unique().tolist())
    sub_to_col = {s: i for i, s in enumerate(sub_ids)}
    sub_to_super = fit_df.groupby(args.sub_col)[args.super_col].first().to_dict()
    n_super = int(df[args.super_col].max()) + 1
    col_to_super = torch.tensor([sub_to_super[s] for s in sub_ids], dtype=torch.long)
    for d in (fit_df, train_df, val_df):
        d["target"] = d[args.sub_col].map(sub_to_col).fillna(-1).astype(int)  # -1 = not trained on
    with open(os.path.join(args.out_dir, "label_maps.json"), "w") as f:
        json.dump({"subclass_ids_by_column": sub_ids,
                   "subclass_to_superclass": {int(k): int(v) for k, v in sub_to_super.items()},
                   "round": args.round, "hidden_subclasses": sorted(hidden)}, f, indent=1)
    print(f"train={len(train_df)} (training on {len(fit_df)}) val={len(val_df)} "
          f"subclasses={len(sub_ids)} superclasses={n_super}")

    # ---- transforms + loaders
    if args.pretrained:  # pretrained weights expect ImageNet normalisation
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean, std = channel_stats(fit_df, img_dir, args.img_col, seed=args.seed)
    train_tf, test_tf = make_transforms(args.aug, mean, std, args.img_size)
    mode = ("linear probe" if args.freeze_backbone else "fine-tune") if args.pretrained else "scratch"
    print(f"mode={mode} img_size={args.img_size} lr={args.lr}")
    kw = dict(num_workers=args.workers, pin_memory=device == "cuda")
    train_loader = DataLoader(ImageTable(fit_df, img_dir, args.img_col, train_tf, "target"),
                              batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    eval_loaders = {
        "train": DataLoader(ImageTable(train_df, img_dir, args.img_col, test_tf, "target"), batch_size=256, **kw),
        "val": DataLoader(ImageTable(val_df, img_dir, args.img_col, test_tf, "target"), batch_size=256, **kw),
    }

    # ---- model + optimiser (SGD + cosine with 5-epoch warmup)
    model = build_model(args, len(sub_ids))
    if args.init_from:  # e.g. LP-FT: start from the trained linear-probe model, then fine-tune everything
        state = torch.load(args.init_from, map_location="cpu")["model"]
        model.load_state_dict(state)
        print(f"initialised from {args.init_from}")
    model = model.to(device).to(memory_format=torch.channels_last)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    decay = [p for n, p in trainable if p.ndim > 1]
    no_decay = [p for n, p in trainable if p.ndim <= 1]  # no weight decay on BN/bias
    opt = torch.optim.SGD([{"params": decay, "weight_decay": args.weight_decay},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=args.lr, momentum=0.9, nesterov=True)
    steps = args.epochs * len(train_loader)
    warm = min(5, max(1, args.epochs // 10)) * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=use_amp)
    known_supers = set(sub_to_super.values())  # superclass accuracy only over superclasses still trained on
    super_targets_val = torch.tensor([s if s in known_supers else -1 for s in val_df[args.super_col].values])

    best, history = -1.0, []
    for epoch in range(args.epochs):
        set_train_mode(model, args.freeze_backbone)
        t0, tot, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)

        _, logits, _ = run_inference(model, eval_loaders["val"], device)
        sub_acc, super_acc = accuracies(logits, torch.tensor(val_df.target.values), super_targets_val,
                                        col_to_super, n_super)
        history.append({"epoch": epoch + 1, "train_loss": tot / n, "val_sub_acc": sub_acc, "val_super_acc": super_acc})
        print(f"epoch {epoch + 1:3d} | loss {tot / n:.3f} | val sub {sub_acc:.3f} | val super {super_acc:.3f} "
              f"| {time.time() - t0:.0f}s")
        if sub_acc > best:
            best = sub_acc
            torch.save({"model": model.state_dict(), "args": vars(args), "mean": mean, "std": std,
                        "epoch": epoch + 1, "val_sub_acc": sub_acc}, os.path.join(args.out_dir, "best.pt"))
        pd.DataFrame(history).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)

    # ---- reload best and save features for train / val / test
    ckpt = torch.load(os.path.join(args.out_dir, "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"best epoch {ckpt['epoch']} val subclass acc {ckpt['val_sub_acc']:.3f}")

    test_dir = os.path.join(args.data_dir, args.test_img_dir)
    if os.path.isdir(test_dir):
        # numeric order (0.jpg, 1.jpg, 2.jpg, ...) so row i = image i, as the submission CSV expects
        names = [f for f in os.listdir(test_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        names.sort(key=lambda f: (int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else float("inf"), f))
        test_df = pd.DataFrame({args.img_col: names})
        eval_loaders["test"] = DataLoader(ImageTable(test_df, test_dir, args.img_col, test_tf), batch_size=256, **kw)
    frames = {"train": train_df, "val": val_df, "test": test_df if "test" in eval_loaders else None}

    for name, loader in eval_loaders.items():
        feats, logits, _ = run_inference(model, loader, device)
        np.save(os.path.join(args.out_dir, f"{name}_features.npy"), feats.numpy())
        np.save(os.path.join(args.out_dir, f"{name}_logits.npy"), logits.numpy())
        cols = [c for c in (args.img_col, args.super_col, args.sub_col) if c in frames[name].columns]
        frames[name][cols].to_csv(os.path.join(args.out_dir, f"{name}_index.csv"), index=False)
        print(f"saved {name}: features {tuple(feats.shape)}")


if __name__ == "__main__":
    main()
