"""V11 reading (the design note §3): C3 and C4 from V11e beside V08e v1's CURE, remove, self, C0 and C1, with V08's
measurements (scripts/v08_read.py). C3 and C4 are scored from V11e's raw outputs by V08's own code; the other models come from V08e
v1's per_query.csv (V05a / V05d raw outputs are not kept locally). With the seed runs (C3s1, C3s2) present, `C3m` is the per-query
mean of C3, C3s1 and C3s2 (IoU and the half / flag indicators); with C1s1, C1s2 present, `C1m` is the same mean of V08e v1's C1
and the two C1 seeds. Measurements only; no threshold decides anything.

    python scripts/v11_read.py <V08e v1 dir> <out_dir> <V11e dir> [<V11e seeds dir> ...]

Writes summary.json and per_query.csv (C3 and C4 rows, no identifiers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v08_read as r8  # noqa: E402

NEW = ["C3", "C4", "C3s1", "C3s2", "C3m", "C1s1", "C1s2", "C1m"]
SEEDS = {"C3m": ["C3", "C3s1", "C3s2"], "C1m": ["C1", "C1s1", "C1s2"]}
r8.TRAINED = ["C0", "C1"] + NEW
r8.MODELS = ["floor", "CURE", "remove", "self"] + r8.TRAINED
r8.CONTRASTS = [(a, b) for a in NEW for b in ("C0", "C1", "CURE", "remove", "self")] + [("C3", "C4"), ("C3m", "C4")]


def raw_outputs(v11e_dirs):
    out = {}
    for f in sorted(f for d in v11e_dirs for f in Path(d).glob("predictions_*.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            if not r["error"]:
                out[(r["model"], r["set"], int(r["sample"]), r["variant"])] = r["raw_prediction"]
    return out


def seed_mean(d, name):
    """C3m / C1m: per (set, variant, sample) mean of the three seeds; indicator columns become shares."""
    s = d[d.model.isin(SEEDS[name])]
    keep = s.groupby(["set", "variant", "sample"]).model.transform("nunique").eq(len(SEEDS[name]))
    num = ["iou", "centre_hit", "precision", "coverage", "flag", "on_ref", "on_text", "across", "no_box"]
    m = s[keep].groupby(["set", "variant", "sample"], as_index=False).agg(
        {**{c: "mean" for c in num}, **{c: "first" for c in ("cluster", "label", "gt_half", "text_half", "side_rows")}})
    return m.assign(model=name, pred_half="mean")


def main(v08e_dir, out_dir, *v11e_dirs):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = r8.kernel()
    rows = r8.rows_of(k, v08e_dir)
    raw = {key: t for key, t in raw_outputs(v11e_dirs).items() if (key[1], key[2]) in rows.index}
    new = r8.per_query(k, rows[rows.index.isin({(st, s) for (_, st, s, _) in raw})].rename_axis(["set_", "sample_"]), raw)
    new = new[new.model.isin(NEW)]                         # floor is already in V08e's table; remove / self need CURE
    old = pd.read_csv(Path(v08e_dir) / "read" / "per_query.csv")
    old["cluster"] = rows.cluster.reindex(pd.MultiIndex.from_frame(old[["set", "sample"]])).to_numpy()
    both = pd.concat([old, new], ignore_index=True)
    means = [seed_mean(both, n) for n, ms in SEEDS.items() if set(ms) <= set(both.model)]
    new = pd.concat([new, *means], ignore_index=True)
    d = pd.concat([old, new], ignore_index=True)
    new.drop(columns=["cluster"]).to_csv(out / "per_query.csv", index=False)     # no identifiers in git (rule 6)
    res = {"inputs": {"v11e": [str(d) for d in v11e_dirs], "v08e": str(v08e_dir)},
           "counts": d.groupby(["set", "variant", "model"]).size().rename("n").reset_index().to_dict("records"),
           **r8.summarise(d)}
    for st in ("fresh", "PadChest-GR"):                   # IoU(m) of C3 / C4 minus self-check, paired by query
        good, bad = r8.PAIRS[st]
        s = d[(d.set == st) & d.variant.isin([good, bad]) & d.text_half.notna()]
        w = s.pivot_table(index=["sample", "cluster"], columns=["model", "variant"], values="iou").reset_index()
        for m in [m for m in NEW if (m, good) in w]:
            x = w[w[[(m, good), (m, bad), ("self", good), ("self", bad)]].notna().all(axis=1)]
            f = lambda c, mm: (1 - mm) * x[(c, good)].to_numpy(float) + mm * x[(c, bad)].to_numpy(float)  # noqa: E731
            res["mismatch"][st][m]["minus_self"] = {str(mm): r8.boot_mean(x[("cluster", "")], f(m, mm) - f("self", mm))
                                                     for mm in r8.M_GRID}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    for st in ("fresh", "PadChest-GR"):
        print(f"== {st}")
        good, bad = r8.PAIRS[st]
        for m in r8.MODELS:
            c = [res["cells"].get(f"{st}/{v}/{m}", {}).get("iou", [None])[0] for v in ("no_side", good, bad)]
            mm = res["mismatch"].get(st, {}).get(m, {})
            fl = res["flags"].get(f"{st}/{m}")
            print(f"{m:7s} IoU none/correct/wrong {' / '.join(r8.fmt(x) for x in c)}  break-even {mm.get('break_even_m')}"
                  + (f"  flags caught {fl['caught']:.3f} false {fl['false_correct']:.3f}" if fl else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
