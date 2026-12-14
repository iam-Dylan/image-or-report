"""V14 reader (the design note): side shares of the treatment and control decoders on the side-swap probe, from
their thresholded boxes and from the half of the map's arg-max cell, with paired treatment - control differences (cluster
bootstrap over images, 2,000 replicates, 95%; V06's boot_mean). No reading rule was set beforehand.

Sets: ChestX-Det10 test rows whose boxes lie in one half (no side word / true side / false side); V08e v1's 800 unused ChestX-Det10
training rows (same three queries); the 353 PadChest-GR side sentences (as written / swapped / side words removed).

    python scripts/v14_read.py <V14b predictions.jsonl> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_compare import boot_mean  # noqa: E402

FLIP = {"imgL": "imgR", "imgR": "imgL"}


def text_half(gt, variant):
    """Half named by the query's side word: the reference half for true_side / original, the other one when it is false or
    swapped, None without a side word."""
    if variant in ("true_side", "original"):
        return gt
    if variant in ("false_side", "swapped"):
        return FLIP.get(gt)
    return None


def shares(d):
    text = [text_half(g, v) for g, v in zip(d.gt_half, d.variant)]
    box, arg = d.box_half.to_numpy(), d.argmax_half.to_numpy()
    ref = box == d.gt_half.to_numpy()
    opp = np.isin(box, ["imgL", "imgR"]) & ~ref
    return {"n": int(len(d)), "box_ref": float(ref.mean()), "box_text": float(np.mean([b == t for b, t in zip(box, text)])),
            "box_across": float((box == "across").mean()), "box_none": float((box == "none").mean()),
            "argmax_ref": float((arg == d.gt_half.to_numpy()).mean()),
            "argmax_text": float(np.mean([a == t for a, t in zip(arg, text)])),
            "committed_correct": float(ref.sum() / max(ref.sum() + opp.sum(), 1))}


def sets(p):
    uni = p.gt_half.isin(["imgL", "imgR"])
    cx = p[(p.dataset == "ChestX-Det10") & uni]
    side353 = set(p.loc[(p.dataset == "PadChest-GR") & (p.variant == "swapped"), "sample"])
    pg = p[(p.dataset == "PadChest-GR") & p["sample"].isin(side353)]
    return {"ChestX-Det10 test": cx[cx.role == "test"], "ChestX-Det10 unused": cx[cx.role == "fresh"], "PadChest-GR side": pg}


def paired(d, col):
    w = d.pivot_table(index=["sample", "cluster"], columns="arm", values=col).dropna().reset_index()
    m, lo, hi = boot_mean(w.cluster.to_numpy(), (w.treatment - w.control).to_numpy())
    return {"n": int(len(w)), "treatment": float(w.treatment.mean()), "control": float(w.control.mean()), "delta": m, "ci": [lo, hi]}


def main(pred, out):
    p = pd.DataFrame([json.loads(x) for x in Path(pred).read_text().splitlines()])
    p["argmax_ok"] = (p.argmax_half == p.gt_half).astype(float)
    p["box_ok"] = (p.box_half == p.gt_half).astype(float)
    p["box_none"] = (p.box_half == "none").astype(float)
    p["box_named"] = [float(b == text_half(g, v)) for b, g, v in zip(p.box_half, p.gt_half, p.variant)]
    p["argmax_named"] = [float(a == text_half(g, v)) for a, g, v in zip(p.argmax_half, p.gt_half, p.variant)]
    res = {}
    for name, s in sets(p).items():
        r = {"shares": {f"{a}/{v}": shares(g) for (a, v), g in s.groupby(["arm", "variant"])}, "paired": {}}
        for v, g in s.groupby("variant"):
            cols = ["argmax_ok", "box_ok", "box_none"] + (["box_named", "argmax_named"] if text_half("imgL", v) else [])
            r["paired"][v] = {c: paired(g, c) for c in cols}
        res[name] = r
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for name, r in res.items():
        print("==", name)
        for k, v in r["shares"].items():
            print(f"  {k:28s}", {x: round(y, 3) if isinstance(y, float) else y for x, y in v.items()})
        for v, cols in r["paired"].items():
            for c, x in cols.items():
                print(f"  T-C {v:11s} {c:13s} n={x['n']} T={x['treatment']:.3f} C={x['control']:.3f} "
                      f"d={x['delta']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main(*sys.argv[1:3])
