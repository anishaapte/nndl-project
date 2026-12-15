"""Version 3: class-balanced linear probe on DINOv2 + CLIP features, combined with kNN.

- Features: L2-normalised DINOv2 ViT-B/14 and CLIP ViT-B/32 features, concatenated.
- Linear probe: the same linear head as before, but with class-balanced cross-entropy
  (each subclass weighted by 1 / its training count).
- Novel subclass: a logistic regression on the probe's energy (default), or on
  [energy, kNN] with --sub_scores energy knn, fit on the 6 hidden-class rounds
  (hidden-superclass images excluded, as before). The script prints a leave-one-round-out
  comparison of energy, kNN and energy+kNN so the choice is made on the rounds.
- Novel superclass: kNN on the joint features, threshold fixed on the rounds so that
  TARGET_FPR of known images are flagged (as in Version 2).
Nothing is fit on test labels or leaderboard scores.

usage: python scripts/version3.py REPO_DIR DINO_DIR CLIP_DIR OUT_DIR --data_dir DATA_DIR
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
for x in ("repo_dir", "dino_dir", "clip_dir", "out_dir"): p.add_argument(x)
p.add_argument("--data_dir", required=True)
p.add_argument("--k", type=int, default=5); p.add_argument("--iters", type=int, default=300)
p.add_argument("--wd_grid", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
p.add_argument("--target_fpr", type=float, default=0.005)
p.add_argument("--sub_scores", nargs="+", default=["energy"], help="scores combined for the novel-subclass decision (chosen on the rounds)")
a = p.parse_args()
sys.path.insert(0, os.path.join(a.repo_dir, "src")); import novelty as nv
os.makedirs(a.out_dir, exist_ok=True); torch.manual_seed(0)

# ---------- features
Rd, Rc = nv.load_run(a.dino_dir, {}), nv.load_run(a.clip_dir, {})
for s in ("train", "val", "test"):
    assert (Rd[s + "_index"].image.values == Rc[s + "_index"].image.values).all(), s
n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
X = {s: np.concatenate([n(Rd[s]), n(Rc[s])], 1).astype(np.float32) for s in ("train", "val", "test")}
tr, va, te = Rd["train_index"], Rd["val_index"], Rd["test_index"]
d = pd.read_csv(os.path.join(a.data_dir, "train_data.csv"))
s2s = dict(zip(d.subclass_index, d.superclass_index)); N_SUPER = 3
va_super = va.subclass_index.map(s2s).values


class BalancedHead(nv.Head):
    """nv.Head with class-balanced cross-entropy (weights = 1 / class count, mean 1)."""
    def __init__(self, X, sub_ids, wd, iters, seed=0):
        torch.manual_seed(seed)
        self.classes = np.array(sorted(set(int(s) for s in sub_ids)))
        y = torch.as_tensor(np.searchsorted(self.classes, sub_ids))
        cnt = torch.bincount(y, minlength=len(self.classes)).double()
        w = (1 / cnt); w = (w / w.mean()).float()
        Xt = torch.as_tensor(X, dtype=torch.float32)
        self.mu, self.sd = Xt.mean(0), Xt.std(0) + 1e-6
        Z = (Xt - self.mu) / self.sd
        self.lin = nn.Linear(Z.shape[1], len(self.classes))
        opt = torch.optim.LBFGS(self.lin.parameters(), lr=1, max_iter=iters, history_size=20,
                                line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(self.lin(Z), y, weight=w) + wd * self.lin.weight.pow(2).sum()
            loss.backward(); return loss
        opt.step(closure)

    @torch.no_grad()
    def logits(self, X):
        return self.lin((torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd).double()


def scores(head, Xq, bank):
    z = head.logits(Xq)
    return {"energy": (-torch.logsumexp(z, 1)).numpy(), "knn": (-nv.knn_sim(Xq, bank, a.k)).numpy()}

# ---------- 1. weight decay + temperature on the validation split
best = None
for wd in a.wd_grid:
    h = BalancedHead(X["train"], tr.subclass_index.values, wd, a.iters)
    acc = float((h.classes[h.logits(X["val"]).argmax(1).numpy()] == va.subclass_index.values).mean())
    print(f"wd {wd:g}: val subclass acc {acc:.4f}")
    if best is None or acc > best[1]: best = (wd, acc, h)
wd, val_acc, head = best
T = nv.fit_temperature(head.logits(X["val"]), head.cols(va.subclass_index.values))
print(f"chosen wd {wd:g}, val subclass acc {val_acc:.4f}, temperature {T:.3f}")

# ---------- 2. hidden-class rounds
rounds = json.load(open(os.path.join(a.repo_dir, "splits", "rounds.json")))["rounds"]
sub_rows, sup_rows = [], []
for rd in rounds:
    keep = ~tr.subclass_index.isin(rd["hidden_subclasses"]).values
    h = BalancedHead(X["train"][keep], tr.subclass_index.values[keep], wd, a.iters)
    sc = scores(h, X["val"], X["train"][keep])
    new_sup = va_super == rd["hidden_superclass"]
    hidden = va.subclass_index.isin(rd["hidden_subclasses"]).values
    g = ~new_sup
    sub_rows.append(pd.DataFrame({"round": rd["round"], "energy": sc["energy"][g], "knn": sc["knn"][g], "y": hidden[g]}))
    sup_rows.append(pd.DataFrame({"round": rd["round"], "knn": sc["knn"], "y": new_sup}))
S, P = pd.concat(sub_rows), pd.concat(sup_rows)

def fit_lr(df, cols):
    mu, sd = df[cols].mean().values, df[cols].std().values + 1e-12
    m = LogisticRegression(class_weight="balanced", C=1e4).fit((df[cols].values - mu) / sd, df.y)
    return {"cols": cols, "mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0])}

def apply_lr(m, df):
    z = ((df[m["cols"]].values - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]
    return 1 / (1 + np.exp(-z))

# leave-one-round-out evaluation of the novel-subclass decision
print("\nnovel subclass, leave-one-round-out (fit on 5 rounds, test on the 6th):")
for cols in (["energy"], ["knn"], ["energy", "knn"]):
    au, fl, ca = [], [], []
    for r in S["round"].unique():
        m = fit_lr(S[S["round"] != r], cols); te_ = S[S["round"] == r]; q = apply_lr(m, te_)
        au.append(roc_auc_score(te_.y, q)); fl.append((q[~te_.y.values] > .5).mean()); ca.append((q[te_.y.values] > .5).mean())
    print(f"  {'+'.join(cols):12s} AUROC {np.mean(au):.3f} ± {np.std(au):.3f} | known flagged {np.mean(fl):.3f} | novel caught {np.mean(ca):.3f}")

m_sub = fit_lr(S, a.sub_scores); m_sup = fit_lr(P, ["knn"])
q_sup_r = apply_lr(m_sup, P)
thr = float(np.quantile(q_sup_r[~P.y.values], 1 - a.target_fpr))
print(f"\nnovel superclass (kNN): AUROC {roc_auc_score(P.y, P.knn):.4f}; strict threshold {thr:.4f} "
      f"flags {(q_sup_r[~P.y.values] > thr).mean():.4f} of known, catches {(q_sup_r[P.y.values] > thr).mean():.4f} of novel")

# ---------- 3. test predictions (final head on all training images)
sc = scores(head, X["test"], X["train"]); df = pd.DataFrame(sc)
q_sup = apply_lr(m_sup, df); q_sub = np.maximum(apply_lr(m_sub, df), q_sup)
z = head.logits(X["test"]); pr = (z / T).softmax(1).numpy()
ps = nv.super_probs(torch.as_tensor(pr), head.classes, s2s, N_SUPER).numpy()
sup_pred = np.where(q_sup > thr, 3, ps.argmax(1))
sub_by_sup = {s: [i for i, c in enumerate(head.classes) if s2s[c] == s] for s in range(N_SUPER)}
sub_pred = np.full(len(pr), 87)
for i in np.where((q_sub <= .5) & (sup_pred != 3))[0]:
    cols_ = sub_by_sup[sup_pred[i]]; sub_pred[i] = head.classes[cols_[int(np.argmax(pr[i, cols_]))]]
pd.DataFrame({"image": te.image, "superclass_index": sup_pred, "subclass_index": sub_pred}).to_csv(
    os.path.join(a.out_dir, "submission_v3.csv"), index=False)
np.save(os.path.join(a.out_dir, "v3_super_known_argmax.npy"), ps.argmax(1))
json.dump({"wd": wd, "temperature": T, "sub": m_sub, "super": m_sup, "super_threshold": thr},
          open(os.path.join(a.out_dir, "calibration_v3.json"), "w"), indent=1)
print(f"\ntest: novel superclass {(sup_pred == 3).mean():.3f}, novel subclass {(sub_pred == 87).mean():.3f}; "
      f"wrote {a.out_dir}/submission_v3.csv")
