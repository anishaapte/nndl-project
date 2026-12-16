"""Rounds evaluation of the novel-superclass decision for Versions 3 and 4 (numbers in Section 6).

Compares, on two kinds of rounds:
  * superclass rounds  (splits/rounds.json): one superclass + 20% of the others' subclasses hidden
  * subclass-only rounds (6 rounds, seed 1): 20% of each superclass's subclasses hidden,
    all three superclasses known, so every validation image is a known superclass
the rules
  kNN only (Version 3)            kNN on joined DINOv2 + CLIP B/32 features, threshold: 0.5% of known flagged
  kNN AND semantic gate (CLIP X)  Version 4's rule with CLIP X as the text check, threshold: 95% recall of
                                  hidden superclasses (also at 90% and 85% for reference)
and reports known images flagged, novel superclasses caught, and unfamiliar breeds flagged.

usage: python scripts/gate_rounds.py REPO_DIR DATA_DIR DINO_DIR CLIP_B32_DIR CLIP_L14_DIR [OUT_CSV]
"""
import json, os, sys
import numpy as np, pandas as pd

repo, data_dir, dino_dir, b32_dir, l14_dir = sys.argv[1:6]
out_csv = sys.argv[6] if len(sys.argv) > 6 else None
sys.path.insert(0, os.path.join(repo, "src")); import novelty as nv

n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
Rd, B, L = nv.load_run(dino_dir, {}), nv.load_run(b32_dir, {}), nv.load_run(l14_dir, {})
tr, va = Rd["train_index"], Rd["val_index"]
for R in (B, L):
    for s in ("train", "val"):
        assert (R[s + "_index"].image.values == Rd[s + "_index"].image.values).all()
d = pd.read_csv(os.path.join(data_dir, "train_data.csv"))
s2s = dict(zip(d.subclass_index, d.superclass_index))
va_super = va.subclass_index.map(s2s).values
allsub = np.array(sorted(set(tr.subclass_index)))
X = {s: np.concatenate([n(Rd[s]), n(B[s])], 1).astype(np.float32) for s in ("train", "val")}

rounds = json.load(open(os.path.join(repo, "splits", "rounds.json")))["rounds"]
rng = np.random.default_rng(1)
subonly = [[c for g in range(3) for c in rng.choice([c for c in allsub if s2s[c] == g], 6, replace=False)]
           for _ in range(6)]


def semantic(Rc, classes, supers):
    P = n(np.stack([np.mean([Rc["text"][c] for c in classes if s2s[c] == g], 0) for g in supers]))
    return -(n(Rc["val"].astype(np.float64)) @ P.T).max(1)


def knn(keep):
    return np.asarray(-nv.knn_sim(X["val"], X["train"][keep], 5))


# superclass rounds
k, y, sem = [], [], {"B32": [], "L14": []}
for rd in rounds:
    keep = ~tr.subclass_index.isin(rd["hidden_subclasses"]).values
    cls = np.array(sorted(set(tr.subclass_index.values[keep])))
    sup = [g for g in range(3) if g != rd["hidden_superclass"]]
    k.append(knn(keep)); y.append(va_super == rd["hidden_superclass"])
    for name, Rc in (("B32", B), ("L14", L)):
        sem[name].append(semantic(Rc, cls, sup))
k, y = np.concatenate(k), np.concatenate(y); sem = {m: np.concatenate(v) for m, v in sem.items()}

# subclass-only rounds
ks, hid, sems = [], [], {"B32": [], "L14": []}
for h in subonly:
    keep = ~tr.subclass_index.isin(h).values
    cls = np.array(sorted(set(tr.subclass_index.values[keep])))
    ks.append(knn(keep)); hid.append(va.subclass_index.isin(h).values)
    for name, Rc in (("B32", B), ("L14", L)):
        sems[name].append(semantic(Rc, cls, [0, 1, 2]))
ks, hid = np.concatenate(ks), np.concatenate(hid); sems = {m: np.concatenate(v) for m, v in sems.items()}

tk = np.quantile(k[~y], 0.995)  # Version 3's kNN threshold: 0.5% of known flagged
rows = []
def add(rule, flag_super, flag_sub):
    rows.append({"rule": rule,
                 "known_flagged_super_rounds": flag_super[~y].mean(), "n_known_flagged": int(flag_super[~y].sum()),
                 "novel_caught": flag_super[y].mean(),
                 "known_flagged_subonly_rounds": flag_sub.mean(),
                 "unfamiliar_breeds_flagged": flag_sub[hid].mean()})
add("kNN only (Version 3)", k > tk, ks > tk)
for m in ("B32", "L14"):
    for catch in (0.95, 0.90, 0.85):
        ts = np.quantile(sem[m][y], 1 - catch)
        add(f"kNN AND semantic gate, CLIP {m}, {int(catch * 100)}% recall", (k > tk) & (sem[m] > ts), (ks > tk) & (sems[m] > ts))
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
if out_csv:
    res.to_csv(out_csv, index=False); print(f"wrote {out_csv}")
