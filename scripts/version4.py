"""Version 4: Version 3, plus a second check before calling an image a novel superclass.

An image is a novel superclass only if BOTH
  (a) Version 3's kNN rule flags it (image evidence: far from all training images), and
  (b) a CLIP text check agrees (--gate):
      semantic (default): the image is far from every known superclass in CLIP space; each
                superclass is represented by the mean embedding of its subclass names.
      other: CLIP's zero-shot p("a photo of a fish"/"a photo of an insect"), the prompts fixed
                in our proposal.
The text-check threshold is set on the 6 hidden-class rounds as the value that still catches
95% of hidden-superclass images. Subclass labels are unchanged from Version 3 (an image moved back to
a known superclass keeps the label "novel subclass").

usage: python scripts/version4.py REPO_DIR CLIP_DIR V3_DIR --data_dir DATA_DIR [--gate semantic|other] [--catch 0.95]
writes V3_DIR/submission_v4_<gate>.csv
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

p = argparse.ArgumentParser()
for x in ("repo_dir", "clip_dir", "v3_dir"): p.add_argument(x)
p.add_argument("--data_dir", required=True); p.add_argument("--catch", type=float, default=0.95)
p.add_argument("--gate", choices=["semantic", "other"], default="semantic",
               help="semantic: low max cosine to the known superclasses (text prototype = mean of their subclass-name embeddings); other: CLIP p(fish/insect prompt)")
a = p.parse_args()
sys.path.insert(0, os.path.join(a.repo_dir, "src")); import novelty as nv

R = nv.load_run(a.clip_dir, {})
assert R["text"] is not None and R["other"] is not None, "CLIP_DIR needs text_features.npy and other_text_features.npy"
tr, va, te = R["train_index"], R["val_index"], R["test_index"]
d = pd.read_csv(os.path.join(a.data_dir, "train_data.csv"))
s2s = dict(zip(d.subclass_index, d.superclass_index)); va_super = va.subclass_index.map(s2s).values

def semantic(classes, Xq):
    """Higher = less like any known superclass: -max cosine to each known superclass's text prototype,
    where a superclass prototype is the normalised mean of its (kept) subclass-name embeddings."""
    X = Xq / np.linalg.norm(Xq, axis=1, keepdims=True)
    sups = sorted({s2s[c] for c in classes})
    P = np.stack([np.mean([R["text"][c] for c in classes if s2s[c] == g], 0) for g in sups])
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    return -(X @ P.T).max(1)

def p_other(classes, Xq):
    T = np.stack([R["text"][c] for c in classes]).astype(np.float64)
    cos = torch.as_tensor(Xq.astype(np.float64) @ T.T)
    cos_o = torch.as_tensor(Xq.astype(np.float64) @ R["other"].astype(np.float64).T)
    q = (100 * torch.cat([cos, cos_o], 1)).softmax(1)     # CLIP's logit scale, as in novelty.py
    return q[:, len(classes):].sum(1).numpy()

# ---- threshold from the rounds (only the kept subclasses' names are used in each round)
rounds = json.load(open(os.path.join(a.repo_dir, "splits", "rounds.json")))["rounds"]
known, novel = [], []
for rd in rounds:
    keep = ~tr.subclass_index.isin(rd["hidden_subclasses"]).values
    gate = semantic if a.gate == "semantic" else p_other
    s = gate(np.array(sorted(set(tr.subclass_index.values[keep]))), R["val"])
    m = va_super == rd["hidden_superclass"]; known.append(s[~m]); novel.append(s[m])
known, novel = np.concatenate(known), np.concatenate(novel)
thr = float(np.quantile(novel, 1 - a.catch))
print(f"rounds: {a.gate} threshold {thr:.4f} catches {(novel > thr).mean():.4f} of novel superclass, "
      f"flags {(known > thr).mean():.4f} of known")

# ---- apply to the test set on top of Version 3
v3 = pd.read_csv(os.path.join(a.v3_dir, "submission_v3.csv"))
assert (v3.image.values == te.image.values).all()
pt = (semantic if a.gate == "semantic" else p_other)(np.array(sorted(set(tr.subclass_index))), R["test"])
cfg = json.load(open(os.path.join(a.v3_dir, "calibration_v3.json")))
# Version 3's known-superclass argmax for images that are no longer flagged
X = np.load(os.path.join(a.v3_dir, "v3_super_known_argmax.npy"))
v4 = v3.copy()
unflag = (v3.superclass_index.values == 3) & (pt <= thr)
v4.loc[unflag, "superclass_index"] = X[unflag]
out = f"submission_v4_{a.gate}.csv"
v4.to_csv(os.path.join(a.v3_dir, out), index=False)
print(f"test: novel superclass v3 {(v3.superclass_index == 3).sum()} -> v4 {(v4.superclass_index == 3).sum()} "
      f"({unflag.sum()} moved back to a known superclass); wrote {out}")
