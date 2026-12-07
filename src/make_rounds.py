"""
Write the hidden-class rounds used by novelty.py to a JSON file, so train_scratch.py can retrain
a backbone without each round's hidden classes (removes the leak in the ResNet calibration).

The logic is copied line for line from novelty.py (same seed, same order of random draws), so the
hidden sets are identical. Running it again always gives the same file.

Each round hides one whole superclass (cycling through them) plus int(rho * n) random subclasses
of each other superclass. "hidden_subclasses" lists every subclass the backbone must not see:
all subclasses of the hidden superclass plus the randomly hidden ones.

Example:
  python src/make_rounds.py --data_dir /content/Released_Data_NNDL_2025 --split_csv splits/split.csv \
      --out splits/rounds.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def make_rounds(tr, n_rounds, rho, seed):
    """tr: training rows (split == 'train') with superclass_index / subclass_index columns."""
    supers = sorted(tr.superclass_index.unique())
    subs_by_super = {s: sorted(tr.subclass_index[tr.superclass_index == s].unique()) for s in supers}
    rng = np.random.RandomState(seed)
    rounds = []
    for r in range(n_rounds):
        s_out = supers[r % len(supers)]
        hidden_sub = set()
        for s in supers:
            if s != s_out:
                hidden_sub |= set(rng.choice(subs_by_super[s], int(rho * len(subs_by_super[s])), replace=False).tolist())
        rounds.append({
            "round": r,
            "hidden_superclass": int(s_out),
            "hidden_subclasses_of_known_superclasses": sorted(int(x) for x in hidden_sub),
            "hidden_subclasses": sorted(int(x) for x in hidden_sub | set(subs_by_super[s_out])),
        })
    return rounds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split_csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--rho", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "train_data.csv")).merge(pd.read_csv(a.split_csv), on="image")
    tr = df[df.split == "train"].reset_index(drop=True)
    rounds = make_rounds(tr, a.rounds, a.rho, a.seed)
    with open(a.out, "w") as f:
        json.dump({"seed": a.seed, "rho": a.rho, "rounds": rounds}, f, indent=1)
    for r in rounds:
        print(f"round {r['round']}: hidden superclass {r['hidden_superclass']}, "
              f"+{len(r['hidden_subclasses_of_known_superclasses'])} subclasses of the others "
              f"-> {len(r['hidden_subclasses'])} hidden in total")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
