"""V07b reading (the design note §3): CURE forced to open its answer with `{phrase}: [`, against CURE's own V05a v5 output,
the label-wise `floor`, and V06b's `conns` / `head` boxes, on the same PadChest-GR rows. Exploratory (no reading rule set beforehand);
paired patient-cluster bootstrap, 95%, 2,000 replicates (V06's boot_mean).

    python scripts/v07_forced_box.py <V05a predictions.jsonl> <V07b predictions.jsonl> <V06b per_phrase_long.csv> <out_dir>

Writes per_row.csv (no patient identifiers, no sentences) and summary.json, and prints the numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v05_fail_analysis as fa  # noqa: E402
from v06_compare import boot_mean  # noqa: E402


def main(v05a, v07b, v06_long, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = fa.kernel()
    base = fa.per_phrase(k, v05a).set_index("sample")
    base = base[base.dataset == "PadChest-GR"]
    raw = {r["sample"]: r["raw_prediction"] for r in map(json.loads, open(v05a))}
    forced = pd.DataFrame([json.loads(x) for x in open(v07b)]).set_index("sample")
    rows = k.test_rows(fa.CACHE).set_index("sample")
    other = pd.read_csv(v06_long)
    other = other[(other.dataset == "PadChest-GR") & (other.variant == "original")].pivot_table(index="sample", columns="method", values="iou")
    d = forced[["group", "iou", "n_boxes"]].rename(columns={"iou": "forced"}).join(base[["cluster", "label", "iou", "floor_iou"]])
    d = d.rename(columns={"iou": "cure"}).join(other[["conns", "head"]])
    d["same_boxes"] = [k.parse_boxes(raw[s]) == k.parse_boxes(forced.loc[s, "raw_prediction"]) for s in d.index]
    gt = {s: json.loads(rows.loc[s].boxes_norm) for s in d.index}
    d["forced_centre_in_gt"] = [bool(p) and any(b[0] <= (fa.bbox(p)[0] + fa.bbox(p)[2]) / 2 <= b[2] and
                                                b[1] <= (fa.bbox(p)[1] + fa.bbox(p)[3]) / 2 <= b[3] for b in gt[s])
                                for s, p in ((s, k.parse_boxes(forced.loc[s, "raw_prediction"])) for s in d.index)]
    res = {}
    nb = d[d.group == "no_box"]
    for col in ("forced", "floor_iou", "conns", "head"):
        res[f"no_box: mean {col}"] = [len(nb), *boot_mean(nb.cluster, nb[col].to_numpy())]
    for a, b in (("forced", "floor_iou"), ("forced", "conns"), ("forced", "head")):
        res[f"no_box: {a} - {b}"] = [len(nb), *boot_mean(nb.cluster, (nb[a] - nb[b]).to_numpy())]
    res["no_box: forced output has a box"] = [len(nb), int((nb.n_boxes > 0).sum())]
    res["no_box: forced box centre in a reference box"] = [len(nb), float(nb.forced_centre_in_gt.mean())]
    # all 1,238 boxed sentences: V05a output, with the no-box rows replaced by the forced output
    allp = base[["cluster", "iou"]].copy()
    allp["sub"] = allp["iou"]
    allp.loc[nb.index, "sub"] = nb["forced"]
    res["PadChest-GR 1,238: CURE"] = [len(allp), *boot_mean(allp.cluster, allp["iou"].to_numpy())]
    res["PadChest-GR 1,238: CURE with forced boxes on no-box rows"] = [len(allp), *boot_mean(allp.cluster, allp["sub"].to_numpy())]
    ct = d[d.group == "control"]
    res["control: same parsed boxes as V05a"] = [len(ct), int(ct.same_boxes.sum())]
    res["control: forced - V05a IoU"] = [len(ct), *boot_mean(ct.cluster, (ct.forced - ct.cure).to_numpy())]
    by = nb.groupby("label").agg(n=("forced", "size"), forced=("forced", "mean"), floor=("floor_iou", "mean"),
                                 conns=("conns", "mean")).sort_values("n", ascending=False)
    by.to_csv(out / "no_box_by_label.csv")
    d.drop(columns="cluster").reset_index().to_csv(out / "per_row.csv", index=False)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    for name, v in res.items():
        print(f"{name:62s} " + (f"n={v[0]:4d} {v[1]:+.3f} [{v[2]:+.3f}, {v[3]:+.3f}]" if len(v) == 4 else f"{v[1]}/{v[0]}" if isinstance(v[1], int) else f"n={v[0]} {v[1]:.3f}"))
    print(by.head(12).round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:5])
