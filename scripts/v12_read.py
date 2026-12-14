"""V12 reading (the design note §3): CURE at 448 and 896 on V08e v1's fresh rows and the 353 PadChest-GR side sentences,
both without side words, scored by V08's own code (scripts/v08_read.py). Measurements only; no threshold decides anything.

Per (set, size): union IoU, share of boxes wholly on the reference half (correct), on the other half (wrong), across the midline,
none; correct among committed boxes; the same by tertile of reference box area. Paired 896 - 448 differences (cluster bootstrap:
PadChest-GR patient, ChestX-Det10 image; 2,000 replicates). The 448 rows are also compared with V08e v1's CURE rows (rerun agreement).

    python scripts/v12_read.py <V08e v1 dir> <V12 dir> <out_dir>

Writes summary.json and per_query.csv (no sentences, no identifiers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v08_read as r8  # noqa: E402
from v06_compare import boot_mean  # noqa: E402

SIZES = (448, 896)
r8.TRAINED = [f"CURE{z}" for z in SIZES]


def outputs(v12_dir):
    out = {}
    for f in sorted(Path(v12_dir).glob("predictions_*.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            if not r["error"]:
                out[(f"CURE{r['size']}", r["set"], int(r["sample"]), r["variant"])] = r["raw_prediction"]
    return out


def area(boxes_norm):
    return float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in json.loads(boxes_norm)))


def shares(g):
    committed = g[g.pred_half.isin(["imgL", "imgR"])]
    r = {"n": len(g), "iou": boot_mean(g.cluster, g.iou.to_numpy(float)),
         "correct": boot_mean(g.cluster, g.on_ref.to_numpy(float)), "wrong": boot_mean(g.cluster, g.wrong.to_numpy(float)),
         "across": float(g.across.mean()), "no_box": float(g.no_box.mean()),
         "correct_among_committed": float(committed.on_ref.mean()) if len(committed) else None, "n_committed": len(committed)}
    return r


def paired(d, col):
    w = d.pivot_table(index=["sample", "cluster"], columns="model", values=col).dropna().reset_index()
    return {"n": len(w), "diff": boot_mean(w.cluster, (w["CURE896"] - w["CURE448"]).to_numpy(float))}


def main(v08e_dir, v12_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = r8.kernel()
    same_rows = (Path(v12_dir) / "fresh_rows.csv").read_bytes() == (Path(v08e_dir) / "fresh_rows.csv").read_bytes()
    rows = r8.rows_of(k, v08e_dir)
    raw = {key: t for key, t in outputs(v12_dir).items() if (key[1], key[2]) in rows.index}
    rows = rows[rows.index.isin({(st, s) for (_, st, s, _) in raw})]
    d = r8.per_query(k, rows.rename_axis(["set_", "sample_"]), raw)
    d = d[d.model.isin(r8.TRAINED)].copy()
    d["wrong"] = d.pred_half.isin(["imgL", "imgR"]) & ~d.on_ref
    d["area"] = [area(rows.loc[(st, s)].boxes_norm) for st, s in zip(d.set, d["sample"])]
    d["size_tertile"] = d.groupby("set").area.transform(lambda a: pd.qcut(a.rank(method="first"), 3, labels=["small", "mid", "large"]))
    res = {"fresh_rows_identical_to_v08e_v1": same_rows, "cells": {}, "paired_896_minus_448": {}, "by_size": {}, "rerun_448": {}}
    old = pd.read_csv(Path(v08e_dir) / "read" / "per_query.csv")
    old = old[(old.model == "CURE") & (old.variant == "no_side")].set_index(["set", "sample"]).iou
    for st, g in d.groupby("set"):
        res["cells"][st] = {m: shares(x) for m, x in g.groupby("model")}
        res["paired_896_minus_448"][st] = {c: paired(g, c) for c in ("iou", "on_ref", "wrong", "no_box")}
        res["by_size"][st] = {t: {m: shares(y) for m, y in x.groupby("model")} | {"paired_correct": paired(x, "on_ref"),
                                                                                   "paired_wrong": paired(x, "wrong")}
                              for t, x in g.groupby("size_tertile", observed=True)}
        a = g[g.model == "CURE448"].set_index(["set", "sample"]).iou
        both = a.index.intersection(old.index)
        res["rerun_448"][st] = {"n": int(len(both)), "identical_iou": float(np.mean(np.abs(a[both] - old[both]) < 1e-9)),
                                "mean_v12": float(a[both].mean()), "mean_v08e": float(old[both].mean())}
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str))
    d.drop(columns=["cluster"]).to_csv(out / "per_query.csv", index=False)
    for st in res["cells"]:
        print(f"== {st}  (fresh rows identical: {same_rows}; 448 rerun identical IoU {res['rerun_448'][st]['identical_iou']:.3f})")
        for m, c in res["cells"][st].items():
            print(f"  {m}: n {c['n']} IoU {c['iou'][0]:.3f} correct {c['correct'][0]:.3f} wrong {c['wrong'][0]:.3f} "
                  f"across {c['across']:.3f} none {c['no_box']:.3f} correct|committed {c['correct_among_committed']:.3f}")
        for c, p in res["paired_896_minus_448"][st].items():
            print(f"  896-448 {c}: {p['diff'][0]:+.3f} [{p['diff'][1]:+.3f}, {p['diff'][2]:+.3f}] n {p['n']}")
        for t, x in res["by_size"][st].items():
            print(f"  {t}: correct 448 {x['CURE448']['correct'][0]:.3f} 896 {x['CURE896']['correct'][0]:.3f} "
                  f"(diff {x['paired_correct']['diff'][0]:+.3f} [{x['paired_correct']['diff'][1]:+.3f}, {x['paired_correct']['diff'][2]:+.3f}]); "
                  f"wrong 448 {x['CURE448']['wrong'][0]:.3f} 896 {x['CURE896']['wrong'][0]:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
