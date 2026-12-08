"""
Novelty detection, hidden-subclass calibration and test predictions (COMS 4776 project, Person B).

Works on any run folder in the train_scratch.py / extract_features.py format
({train,val,test}_features.npy + _index.csv + label_maps.json). For every run it:

1. Seen classes: fits a linear softmax head on the train features (weight decay picked on val),
   then fits a temperature on val. Reports val subclass/superclass accuracy and cross-entropy.
   The same head is used for every run, so runs differ only in their features.

2. Calibration rounds (training data only, never test). Round r:
     - hides one whole superclass (round r hides superclass r % 3)  -> simulated novel superclass
     - hides int(rho * 29) random subclasses of each other one        -> simulated novel subclasses
     - refits the head and the kNN bank on the remaining train rows
     - scores the val images.
   The hidden sets depend only on --seed and are written to rounds.json, with one split file
   per round (round_splits/split_round<r>.csv: train rows of hidden classes removed, all val
   rows kept) for retraining a backbone without them.

   Per-round features: if <runs_dir>/<run>_round<r>/ exists (a backbone retrained on that
   round's split), round r uses its train/val features instead of the run's shared ones. This
   removes the leak below for that run. rounds.csv records which features each round used.

   Three evaluation groups per round, all on val images:
     subclass level   hidden subclasses of a KNOWN superclass vs seen subclasses.
                      Images of the hidden superclass are left out: they are the superclass
                      decision's job, and they are far easier, so including them would inflate
                      the subclass numbers and loosen the subclass threshold.
     superclass level images of the hidden superclass vs all other val images (images of a
                      hidden subclass of a known superclass must NOT be called a novel superclass)
     auroc_sub_all    every hidden image vs seen (reported for reference only)

3. Novelty scores (higher = more novel):
     msp        1 - (max subclass probability)          (Hendrycks & Gimpel 2017)
     msp_super  1 - (max superclass probability)
     energy     -logsumexp(logits)                       (Liu et al. 2020)
     knn        -cos similarity to the k-th nearest train feature (Sun et al. 2022)
     mcm        CLIP only: 1 - max softmax of image-text cosines (Ming et al. 2022)
     zs_other   CLIP only: zero-shot probability on the fixed "other" prompts. Reported, but the
                rounds never hide one of the "other" categories, so they cannot calibrate it:
                do not use it for a decision.

4. Per (score, level) a 1-d logistic regression with balanced class weights is fitted on the
   pooled round scores of that level's evaluation group. Its output is p(novel); p > 0.5 means
   "novel". This is the threshold.

Caveat for the report: without per-round features, the ResNet backbones were trained on every
subclass, so hiding a subclass only hides it from the head and the kNN bank, and their results
are optimistic. Frozen CLIP/DINOv2 features have no such leak.

Outputs (in --out_dir):
  results.csv      one row per run x score: seen accuracy, AUROC / FPR@95TPR / balanced accuracy
                   at each level (mean over rounds)
  rounds.csv       the same metrics for every single round
  rounds.json      the hidden superclass and subclasses of every round
  round_splits/    split_round<r>.csv for each round
  calibration.json per run: weight decay, temperature, and the p(novel) mappings

With --predict_run (+ --sub_score, --super_score) it also writes test predictions. The head and
the kNN bank are the ones calibrated against: head fitted on train (--final_fit trainval refits
it on train + val), kNN bank = train features only.
  submission.csv            image, superclass_index, subclass_index (novel = 3 / 87)
  test_super_probs.npy      (n_test, 4)   columns: superclass 0..2, novel
  test_sub_probs.npy        (n_test, 88)  columns: subclass 0..86, novel
  submission_probs.csv      the same probabilities as columns, with the image name

Example (in Colab):
  python src/novelty.py --data_dir /content/Released_Data_NNDL_2025 --split_csv splits/split.csv \
      --runs_dir "/content/drive/MyDrive/nndl project/runs" \
      --runs clip_b32 dinov2_b14 r18_scratch r18_finetune r18_linear r18_lpft \
      --out_dir "/content/drive/MyDrive/nndl project/runs/novelty"
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCORES_ALL = ["msp", "msp_super", "energy", "knn", "mcm", "zs_other"]
NOT_FOR_DECISIONS = {"zs_other"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split_csv", required=True)
    p.add_argument("--runs_dir", required=True)
    p.add_argument("--runs", nargs="+", default=[])
    p.add_argument("--write_rounds_only", action="store_true",
                   help="Only write rounds.json and round_splits/ (for retraining backbones per round), then stop.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--rounds", type=int, default=6,
                   help="Use a multiple of 3 so each superclass is hidden equally often. The first 3 "
                        "rounds are the same whatever --rounds is (same seed).")
    p.add_argument("--rho", type=float, default=0.2, help="Fraction of each known superclass's subclasses hidden per round.")
    p.add_argument("--k", type=int, default=5, help="k for the kNN score.")
    p.add_argument("--wd_grid", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    p.add_argument("--iters", type=int, default=300, help="L-BFGS iterations for the linear head.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--predict_run", default=None, help="Run to make test predictions with (must be in --runs).")
    p.add_argument("--sub_score", default="energy")
    p.add_argument("--super_score", default="knn")
    p.add_argument("--final_fit", choices=["train", "trainval"], default="train",
                   help="Data for the final head. 'train' matches calibration exactly; 'trainval' "
                        "adds the 945 val images (the kNN bank stays train-only either way).")
    p.add_argument("--novel_super", type=int, default=3)
    p.add_argument("--novel_sub", type=int, default=87)
    p.add_argument("--eps", type=float, default=1e-4, help="Probability floor, so cross-entropy is never infinite.")
    return p.parse_args()


# ------------------------------------------------------------------------------------- utils
def t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_split_feats(run_dir, split, expect_images):
    """L2-normalised features of one split, checked against the expected image order."""
    f = l2norm(np.load(os.path.join(run_dir, f"{split}_features.npy")).astype(np.float32))
    idx = pd.read_csv(os.path.join(run_dir, f"{split}_index.csv"))
    if expect_images is not None and not (len(idx) == len(expect_images) and (idx.image.values == expect_images).all()):
        raise ValueError(f"{run_dir}: {split} rows are not in the expected split's order (made with another split?)")
    return f, idx


def check_round_dir(round_dir, tr, keep, rd):
    """Why a per-round folder can't be used for this round, or None if it can.

    The model must have been trained on exactly this round's kept subclasses (its output classes in
    label_maps.json). Its train features may cover either only the kept rows or all train rows
    (train_scratch.py's per-round mode saves all of them); load_round_feats picks the kept rows."""
    for f in ("train_features.npy", "train_index.csv", "val_features.npy", "val_index.csv", "label_maps.json"):
        if not os.path.exists(os.path.join(round_dir, f)):
            return f"no {f} yet: still training?"
    trained_on = set(json.load(open(os.path.join(round_dir, "label_maps.json")))["subclass_ids_by_column"])
    expected = set(int(s) for s in tr.subclass_index[keep])
    if trained_on != expected:
        hidden_theirs = sorted(set(int(s) for s in tr.subclass_index) - trained_on)
        return (f"its model was trained without a different set of subclasses: it hides {hidden_theirs}, "
                f"this round hides {sorted(rd['hidden_all'])}")
    idx = pd.read_csv(os.path.join(round_dir, "train_index.csv"))
    if not (len(idx) in (keep.sum(), len(tr)) and
            (idx.image.values == (tr.image.values[keep] if len(idx) == keep.sum() else tr.image.values)).all()):
        return "train rows are not in the shared split's order"
    return None


def load_round_feats(round_dir, tr, va, keep):
    """Train features of the kept rows only (the kNN bank and head must not see hidden classes) + val features."""
    full = pd.read_csv(os.path.join(round_dir, "train_index.csv"))
    X_tr, _ = load_split_feats(round_dir, "train", None)
    if len(full) == len(tr):
        X_tr = X_tr[keep]
    X_va, _ = load_split_feats(round_dir, "val", va.image.values)
    return X_tr, X_va


def load_run(run_dir, expect):
    """Features and index for train/val/test, plus CLIP text features if present."""
    R = {}
    for s in ("train", "val", "test"):
        R[s], R[s + "_index"] = load_split_feats(run_dir, s, expect.get(s))
    maps = json.load(open(os.path.join(run_dir, "label_maps.json")))
    R["text"], R["other"] = None, None
    if os.path.exists(os.path.join(run_dir, "text_features.npy")):
        R["text"] = dict(zip(maps["subclass_ids_by_column"],
                             l2norm(np.load(os.path.join(run_dir, "text_features.npy")).astype(np.float32))))
    if os.path.exists(os.path.join(run_dir, "other_text_features.npy")):
        R["other"] = l2norm(np.load(os.path.join(run_dir, "other_text_features.npy")).astype(np.float32))
    return R


class Head:
    """Linear softmax classifier on standardised features, trained full-batch with L-BFGS."""

    def __init__(self, X, sub_ids, wd, iters, seed=0):
        torch.manual_seed(seed)
        self.classes = np.array(sorted(set(int(s) for s in sub_ids)))
        y = torch.as_tensor(np.searchsorted(self.classes, sub_ids), device=DEV)
        X = t(X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        self.lin = nn.Linear(Z.shape[1], len(self.classes)).to(DEV)
        opt = torch.optim.LBFGS(self.lin.parameters(), lr=1, max_iter=iters, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(self.lin(Z), y) + wd * self.lin.weight.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)

    @torch.no_grad()
    def logits(self, X):
        return self.lin((t(X) - self.mu) / self.sd).double().cpu()

    def cols(self, sub_ids):
        return torch.as_tensor(np.searchsorted(self.classes, sub_ids))


def fit_temperature(logits, cols):
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), cols)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp())


def super_probs(p, classes, sub_to_super, n_super):
    col_super = torch.as_tensor([sub_to_super[c] for c in classes])
    return torch.zeros(len(p), n_super, dtype=p.dtype).index_add_(1, col_super, p)


@torch.no_grad()
def knn_sim(Q, B, k):
    B, out = t(B), []
    for i in range(0, len(Q), 2048):
        out.append((t(Q[i:i + 2048]) @ B.T).topk(k, dim=1).values[:, -1].double().cpu())
    return torch.cat(out)


def novelty_scores(head, Xq, bank, R, sub_to_super, n_super, k):
    """All novelty scores for the query features Xq (higher = more novel)."""
    z = head.logits(Xq)
    p = z.softmax(1)
    ps = super_probs(p, head.classes, sub_to_super, n_super)
    s = {"msp": 1 - p.max(1).values, "msp_super": 1 - ps.max(1).values,
         "energy": -torch.logsumexp(z, 1), "knn": -knn_sim(Xq, bank, k)}
    if R["text"] is not None:  # zero-shot scores use only the text of the subclasses the head knows
        T = np.stack([R["text"][c] for c in head.classes]).astype(np.float64)
        cos = torch.as_tensor(Xq.astype(np.float64) @ T.T)
        s["mcm"] = 1 - cos.softmax(1).max(1).values  # temperature 1, as in the MCM paper
        if R["other"] is not None:
            cos_o = torch.as_tensor(Xq.astype(np.float64) @ R["other"].astype(np.float64).T)
            q = (100 * torch.cat([cos, cos_o], 1)).softmax(1)  # CLIP's logit scale
            s["zs_other"] = q[:, len(head.classes):].sum(1)
    return {name: v.numpy() for name, v in s.items()}


def fpr_at_95tpr(score, label):
    thr = np.percentile(score[label], 5)
    return float((score[~label] >= thr).mean())


def platt(score, label):
    """p(novel | score): 1-d logistic regression with balanced class weights (0.5 = threshold)."""
    mu, sd = score.mean(), score.std() + 1e-12
    lr = LogisticRegression(class_weight="balanced", C=1e4).fit(((score - mu) / sd)[:, None], label)
    return {"mu": float(mu), "sd": float(sd), "coef": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def platt_apply(m, score):
    return 1 / (1 + np.exp(-(m["coef"] * (score - m["mu"]) / m["sd"] + m["intercept"])))


def balanced_acc(pred, label):
    return float(0.5 * (pred[label].mean() + (~pred[~label]).mean()))


def make_rounds(a, tr, va, supers, subs_by_super):
    """Hidden sets (fixed by the seed, identical for every run), saved with one split file per round."""
    rng = np.random.RandomState(a.seed)
    rounds, info = [], []
    os.makedirs(os.path.join(a.out_dir, "round_splits"), exist_ok=True)
    for r in range(a.rounds):
        s_out = supers[r % len(supers)]
        hidden_sub = set()
        for s in supers:
            if s != s_out:
                hidden_sub |= set(int(x) for x in rng.choice(subs_by_super[s], int(a.rho * len(subs_by_super[s])), replace=False))
        hidden_all = hidden_sub | set(int(x) for x in subs_by_super[s_out])
        keep = ~tr.subclass_index.isin(hidden_all).values
        rounds.append({"round": r, "hidden_superclass": int(s_out), "hidden_subclasses": sorted(hidden_sub),
                       "hidden_all": hidden_all, "keep": keep})
        info.append({"round": r, "hidden_superclass": int(s_out),
                     "hidden_subclasses_of_known_superclasses": sorted(hidden_sub),
                     "n_train_kept": int(keep.sum()), "n_val_hidden": int(va.subclass_index.isin(hidden_all).sum()),
                     "split_csv": f"round_splits/split_round{r}.csv"})
        # train_scratch.py --split_csv drops images that are not listed, so hidden train rows are
        # simply left out; val keeps everything (hidden val rows become target -1 there).
        pd.concat([tr.loc[keep, ["image"]].assign(split="train"), va[["image"]].assign(split="val")]) \
            .to_csv(os.path.join(a.out_dir, "round_splits", f"split_round{r}.csv"), index=False)
    json.dump({"seed": a.seed, "rho": a.rho, "rounds": info}, open(os.path.join(a.out_dir, "rounds.json"), "w"), indent=1)
    return rounds


# -------------------------------------------------------------------------------------- main
def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(a.data_dir, "train_data.csv")).merge(pd.read_csv(a.split_csv), on="image")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split != "train"].reset_index(drop=True)
    expect = {"train": tr.image.values, "val": va.image.values}
    sub_to_super = tr.groupby("subclass_index").superclass_index.first().astype(int).to_dict()
    n_super = int(df.superclass_index.max()) + 1
    supers = sorted(tr.superclass_index.unique())
    subs_by_super = {s: sorted(tr.subclass_index[tr.superclass_index == s].unique()) for s in supers}
    print(f"device={DEV} train={len(tr)} val={len(va)} rounds={a.rounds} rho={a.rho}")
    rounds = make_rounds(a, tr, va, supers, subs_by_super)
    for rd in rounds:
        print(f"  round {rd['round']}: hide superclass {rd['hidden_superclass']} + subclasses {rd['hidden_subclasses']}")
    if a.write_rounds_only:
        print(f"Wrote rounds.json and round_splits/ in {a.out_dir}")
        return
    if not a.runs:
        raise SystemExit("--runs is required (unless --write_rounds_only)")

    results, round_rows, calib, state = [], [], {}, {}
    for run in a.runs:
        print(f"\n=== {run}")
        R = load_run(os.path.join(a.runs_dir, run), expect)

        # ---- 1. seen classes: pick weight decay on val, then temperature
        best = None
        for wd in a.wd_grid:
            head = Head(R["train"], tr.subclass_index.values, wd, a.iters, a.seed)
            z = head.logits(R["val"])
            acc = float((head.classes[z.argmax(1).numpy()] == va.subclass_index.values).mean())
            print(f"  wd {wd:g}: val subclass acc {acc:.3f}")
            if best is None or acc > best[1]:
                best = (wd, acc, head, z)
        wd, sub_acc, head, z = best
        cols = head.cols(va.subclass_index.values)
        T = fit_temperature(z, cols)
        p = (z / T).softmax(1)
        ps = super_probs(p, head.classes, sub_to_super, n_super)
        sup_t = torch.as_tensor(va.superclass_index.values)
        seen = {"val_sub_acc": sub_acc,
                "val_super_acc": float((ps.argmax(1) == sup_t).double().mean()),
                "val_sub_ce": float(F.nll_loss(p.clamp_min(1e-12).log(), cols)),
                "val_super_ce": float(F.nll_loss(ps.clamp_min(1e-12).log(), sup_t))}
        print(f"  chosen wd {wd:g}, temperature {T:.3f} | " + ", ".join(f"{k} {v:.3f}" for k, v in seen.items()))

        # ---- 2. calibration rounds
        pooled = defaultdict(lambda: ([], []))
        n_round_feats = 0
        for rd in rounds:
            r, keep = rd["round"], rd["keep"]
            round_dir = os.path.join(a.runs_dir, f"{run}_round{r}")
            X_tr, X_va, feats_src = R["train"][keep], R["val"], "shared"
            if os.path.isdir(round_dir):  # backbone retrained without this round's hidden classes
                problem = check_round_dir(round_dir, tr, keep, rd)
                if problem:
                    print(f"  WARNING: skipping {run}_round{r}/ ({problem}); round {r} uses the shared features")
                else:
                    X_tr, X_va = load_round_feats(round_dir, tr, va, keep)
                    feats_src = f"{run}_round{r}"
                    n_round_feats += 1
            h = Head(X_tr, tr.subclass_index.values[keep], wd, a.iters, a.seed)
            sc = novelty_scores(h, X_va, X_tr, R, sub_to_super, n_super, a.k)

            is_hidden = va.subclass_index.isin(rd["hidden_all"]).values
            is_new_super = (va.superclass_index == rd["hidden_superclass"]).values
            sub_group = ~is_new_super                    # seen + hidden subclasses of known superclasses
            sub_label = is_hidden[sub_group]
            for name, s in sc.items():
                pooled[(name, "sub")][0].append(s[sub_group]); pooled[(name, "sub")][1].append(sub_label)
                pooled[(name, "super")][0].append(s); pooled[(name, "super")][1].append(is_new_super)
                round_rows.append({
                    "run": run, "round": r, "features": feats_src, "hidden_superclass": rd["hidden_superclass"],
                    "score": name,
                    "auroc_hidden_subclass_only": roc_auc_score(sub_label, s[sub_group]),
                    "auroc_super": roc_auc_score(is_new_super, s),
                    "auroc_sub_all": roc_auc_score(is_hidden, s),
                    "fpr95_sub": fpr_at_95tpr(s[sub_group], sub_label),
                    "fpr95_super": fpr_at_95tpr(s, is_new_super)})
        print(f"  {len(rounds)} rounds done ({n_round_feats} with per-round features)")
        if 0 < n_round_feats < len(rounds):
            print(f"  WARNING: only {n_round_feats} of {len(rounds)} rounds used {run}_round<r>/ features; "
                  f"the others use the shared (leaky) features")

        # ---- 3. p(novel) mappings + summary
        calib[run] = {"wd": wd, "temperature": T, "platt": {}}
        rr = pd.DataFrame([x for x in round_rows if x["run"] == run])
        for name in [s for s in SCORES_ALL if (s, "sub") in pooled]:
            row = {"run": run, "score": name, "round_features": f"{n_round_feats}/{len(rounds)}", **seen}
            for level in ("sub", "super"):
                s, lab = np.concatenate(pooled[(name, level)][0]), np.concatenate(pooled[(name, level)][1])
                m = platt(s, lab)
                calib[run]["platt"][f"{name}/{level}"] = m
                row[f"bal_acc_{level}"] = balanced_acc(platt_apply(m, s) > 0.5, lab)
            g = rr[rr.score == name]
            for c in ("auroc_hidden_subclass_only", "auroc_super", "auroc_sub_all", "fpr95_sub", "fpr95_super"):
                row[c], row[c + "_std"] = g[c].mean(), g[c].std()
            results.append(row)
        state[run] = (R, wd, T, head)

    cols_first = ["run", "score", "round_features", "val_sub_acc", "auroc_hidden_subclass_only", "bal_acc_sub",
                  "fpr95_sub", "auroc_super", "bal_acc_super", "fpr95_super", "auroc_sub_all"]
    res = pd.DataFrame(results)
    res = res[cols_first + [c for c in res.columns if c not in cols_first]]
    res.to_csv(os.path.join(a.out_dir, "results.csv"), index=False)
    pd.DataFrame(round_rows).to_csv(os.path.join(a.out_dir, "rounds.csv"), index=False)
    json.dump(calib, open(os.path.join(a.out_dir, "calibration.json"), "w"), indent=1)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        print("\nMean over rounds. Subclass level = hidden subclasses of known superclasses vs seen "
              "(hidden-superclass images excluded). AUROC/bal_acc: higher is better; FPR95: lower is better.")
        print(res[cols_first].to_string(index=False))
    print(f"\nSaved results.csv, rounds.csv, rounds.json, round_splits/, calibration.json in {a.out_dir}")

    if a.predict_run:
        predict(a, state, calib, tr, va, sub_to_super, n_super, subs_by_super)


def predict(a, state, calib, tr, va, sub_to_super, n_super, subs_by_super):
    run = a.predict_run
    if run not in state:
        raise ValueError("--predict_run must be one of --runs")
    for sc_name in (a.sub_score, a.super_score):
        if sc_name in NOT_FOR_DECISIONS:
            print(f"WARNING: {sc_name} cannot be calibrated by the rounds; its threshold is not meaningful")
    R, wd, T, head = state[run]
    if a.final_fit == "trainval":
        head = Head(np.concatenate([R["train"], R["val"]]),
                    np.concatenate([tr.subclass_index.values, va.subclass_index.values]), wd, a.iters, a.seed)
    sc = novelty_scores(head, R["test"], R["train"], R, sub_to_super, n_super, a.k)  # bank = train, as in calibration
    q_sub = platt_apply(calib[run]["platt"][f"{a.sub_score}/sub"], sc[a.sub_score])
    q_sup = platt_apply(calib[run]["platt"][f"{a.super_score}/super"], sc[a.super_score])
    q_sub = np.maximum(q_sub, q_sup)  # a novel superclass always means a novel subclass

    p = (head.logits(R["test"]) / T).softmax(1).numpy()
    ps = super_probs(torch.as_tensor(p), head.classes, sub_to_super, n_super).numpy()
    n = len(p)
    P_sup = np.zeros((n, a.novel_super + 1))
    P_sup[:, :n_super] = (1 - q_sup)[:, None] * ps
    P_sup[:, a.novel_super] = q_sup
    P_sub = np.zeros((n, a.novel_sub + 1))
    P_sub[:, head.classes] = (1 - q_sub)[:, None] * p
    P_sub[:, a.novel_sub] = q_sub
    P_sup = np.maximum(P_sup, a.eps); P_sup /= P_sup.sum(1, keepdims=True)
    P_sub = np.maximum(P_sub, a.eps); P_sub /= P_sub.sum(1, keepdims=True)

    # hard labels: threshold p(novel) at 0.5; a known subclass must belong to the predicted superclass
    sup_pred = np.where(q_sup > 0.5, a.novel_super, ps.argmax(1))
    sub_pred = np.full(n, a.novel_sub)
    for i in np.where((q_sub <= 0.5) & (sup_pred != a.novel_super))[0]:
        allowed = subs_by_super[sup_pred[i]]
        sub_pred[i] = allowed[int(np.argmax(P_sub[i, allowed]))]

    names = R["test_index"].image.values
    pd.DataFrame({"image": names, "superclass_index": sup_pred, "subclass_index": sub_pred}) \
        .to_csv(os.path.join(a.out_dir, "submission.csv"), index=False)
    np.save(os.path.join(a.out_dir, "test_super_probs.npy"), P_sup)
    np.save(os.path.join(a.out_dir, "test_sub_probs.npy"), P_sub)
    wide = pd.DataFrame(np.hstack([P_sup, P_sub]),
                        columns=[f"super_{i}" for i in range(P_sup.shape[1])] + [f"sub_{i}" for i in range(P_sub.shape[1])])
    wide.insert(0, "image", names)
    wide.to_csv(os.path.join(a.out_dir, "submission_probs.csv"), index=False)
    print(f"\nPredictions from {run} (sub score {a.sub_score}, super score {a.super_score}, head fit on {a.final_fit}, "
          f"kNN bank = train):")
    print(f"  test predicted novel superclass: {(sup_pred == a.novel_super).mean():.1%}, "
          f"novel subclass: {(sub_pred == a.novel_sub).mean():.1%}  (report only; do not tune on this)")
    print(f"  saved submission.csv, submission_probs.csv, test_super_probs.npy, test_sub_probs.npy")


if __name__ == "__main__":
    main()
