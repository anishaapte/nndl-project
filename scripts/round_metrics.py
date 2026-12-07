"""Competition-style metrics on the hidden-class rounds (Table 4).

For each round, the p(novel) thresholds are fitted on the OTHER 5 rounds (leave-one-round-out), so the
round acts as a small test set the thresholds never saw. Predictions follow novelty.py's predict() exactly:
same head, scores, p(novel) mapping and label rules. Reports accuracy overall / seen / unseen for superclass
and subclass, and cross-entropy for both, averaged over rounds.

Needs the repo's src/novelty.py (aadhi-test branch or main after the merge) and novelty.py's calibration.json
(for each run's chosen weight decay and temperature).

Usage (in Colab, from the repo folder):
  python scripts/round_metrics.py . /content/Released_Data_NNDL_2025 \
      "/content/drive/MyDrive/nndl project/runs" \
      "/content/drive/MyDrive/nndl project/runs/novelty/calibration.json" \
      "/content/drive/MyDrive/nndl project/runs/novelty/round_metrics.csv"
Arguments: repo dir, data dir, runs dir, calibration.json, output CSV.
"""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, sys.argv[1] + '/src'); import novelty as N
data_dir, runs_dir, calib_path = sys.argv[2], sys.argv[3], sys.argv[4]
runs = [("dinov2_b14", "energy", "knn"), ("clip_b32", "knn", "knn"), ("clip_b32", "msp", "knn")]
df = pd.read_csv(f'{data_dir}/train_data.csv').merge(pd.read_csv(sys.argv[1] + '/splits/split.csv'), on='image')
tr = df[df.split == 'train'].reset_index(drop=True); va = df[df.split != 'train'].reset_index(drop=True)
s2s = tr.groupby('subclass_index').superclass_index.first().astype(int).to_dict()
supers = sorted(tr.superclass_index.unique())
subs_by_super = {s: sorted(tr.subclass_index[tr.superclass_index == s].unique()) for s in supers}
import os, tempfile
class A: rounds, rho, seed, out_dir = 6, 0.2, 0, tempfile.mkdtemp()  # make_rounds writes split files here; not needed
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    rounds = N.make_rounds(A, tr, va, supers, subs_by_super)
cal = json.load(open(calib_path))
EPS = 1e-4
out = []
for run, sub_sc, sup_sc in runs:
    R = N.load_run(f'{runs_dir}/{run}', {"train": tr.image.values, "val": va.image.values})
    wd, T = cal[run]['wd'], cal[run]['temperature']
    per = []
    for rd in rounds:
        keep = rd['keep']
        h = N.Head(R['train'][keep], tr.subclass_index.values[keep], wd, 300, 0)
        sc = N.novelty_scores(h, R['val'], R['train'][keep], R, s2s, 3, 5)
        hid = va.subclass_index.isin(rd['hidden_all']).values
        new_sup = (va.superclass_index == rd['hidden_superclass']).values
        per.append(dict(rd=rd, h=h, sc=sc, hid=hid, new_sup=new_sup))
    for i, P in enumerate(per):                      # leave-one-round-out Platt fits
        others = [q for j, q in enumerate(per) if j != i]
        def fit(score, level):
            if level == 'sub':
                s = np.concatenate([q['sc'][score][~q['new_sup']] for q in others]); l = np.concatenate([q['hid'][~q['new_sup']] for q in others])
            else:
                s = np.concatenate([q['sc'][score] for q in others]); l = np.concatenate([q['new_sup'] for q in others])
            return N.platt(s, l)
        q_sup = N.platt_apply(fit(sup_sc, 'super'), P['sc'][sup_sc])
        q_sub = np.maximum(N.platt_apply(fit(sub_sc, 'sub'), P['sc'][sub_sc]), q_sup)
        h = P['h']; z = h.logits(R['val']); p = (z / T).softmax(1).numpy()
        ps = N.super_probs(torch.as_tensor(p), h.classes, s2s, 3).numpy()
        n = len(p)
        Psup = np.zeros((n, 4)); Psup[:, :3] = (1 - q_sup)[:, None] * ps; Psup[:, 3] = q_sup
        Psub = np.zeros((n, 88)); Psub[:, h.classes] = (1 - q_sub)[:, None] * p; Psub[:, 87] = q_sub
        Psup = np.maximum(Psup, EPS); Psup /= Psup.sum(1, keepdims=True)
        Psub = np.maximum(Psub, EPS); Psub /= Psub.sum(1, keepdims=True)
        sup_pred = np.where(q_sup > 0.5, 3, ps.argmax(1))
        kept = set(h.classes.tolist())
        sub_pred = np.full(n, 87)
        for k in np.where((q_sub <= 0.5) & (sup_pred != 3))[0]:
            allowed = [c for c in subs_by_super[sup_pred[k]] if c in kept]
            sub_pred[k] = allowed[int(np.argmax(Psub[k, allowed]))]
        y_sup = np.where(P['new_sup'], 3, va.superclass_index.values)
        y_sub = np.where(P['hid'], 87, va.subclass_index.values)
        u_sup, u_sub = P['new_sup'], P['hid']
        acc = lambda pr, y, m: float((pr[m] == y[m]).mean())
        out.append(dict(run=f'{run} ({sub_sc}/{sup_sc})', round=i,
            super_overall=acc(sup_pred, y_sup, np.ones(n, bool)), super_seen=acc(sup_pred, y_sup, ~u_sup), super_unseen=acc(sup_pred, y_sup, u_sup),
            sub_overall=acc(sub_pred, y_sub, np.ones(n, bool)), sub_seen=acc(sub_pred, y_sub, ~u_sub), sub_unseen=acc(sub_pred, y_sub, u_sub),
            ce_super=float(-np.log(Psup[np.arange(n), y_sup]).mean()), ce_sub=float(-np.log(Psub[np.arange(n), y_sub]).mean()),
            frac_unseen_sub=float(u_sub.mean())))
r = pd.DataFrame(out)
pd.set_option('display.width', 250)
m = r.groupby('run', sort=False).mean(numeric_only=True).drop(columns='round')
print((m * pd.Series({c: (1 if c.startswith('ce') else 100) for c in m.columns})).round(2).to_string())
r.to_csv(sys.argv[5], index=False)
print(f'saved per-round results to {sys.argv[5]}')
