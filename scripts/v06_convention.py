"""How much of the low union IoU is box convention (CURE weakness 4, V05 §10)? Exploratory reading of V05a v5 and V06b v2 outputs,
written after they were read; thresholds below are set here, at writing.

Per phrase and method (`cure`, `head`, `conns`, `floor`) on the rows without side words (PadChest-GR original 1,238, ChestX-Det10
no_side 966), on the unions of predicted (P) and reference (G) boxes:
- `iou`: CURE's union IoU; `centre_hit`: the centre of P's bounding box lies in a reference box (V05's pointing-style measure);
- `precision` = |P ∩ G| / |P| and `coverage` = |P ∩ G| / |G| (no box: 0).
Rows with iou < 0.5 get one type: `no_box`; `inside` (centre hit and precision >= 0.5: placed on the finding, extent differs);
`too_large` (coverage >= 0.5, precision < 0.5); `misplaced` (the rest). Paired patient / image cluster bootstrap, 95%, 2,000.

    python scripts/v06_convention.py <V05a predictions.jsonl> <V06b predictions.jsonl> <out_dir>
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

METHODS = ["cure", "head", "conns", "floor"]


def areas(pred, gt):
    """(|P ∩ G|, |P|, |G|) of the unions of two xyxy box lists (coordinate compression, as V05a's union_iou)."""
    p = [b for b in pred if b[0] < b[2] and b[1] < b[3]]
    g = [b for b in gt if b[0] < b[2] and b[1] < b[3]]
    if not p or not g:
        return 0.0, 0.0, 0.0
    xs = np.unique([v for b in p + g for v in (b[0], b[2])])
    ys = np.unique([v for b in p + g for v in (b[1], b[3])])
    cell = (xs[1:] - xs[:-1])[None, :] * (ys[1:] - ys[:-1])[:, None]

    def mask(boxes):
        m = np.zeros(cell.shape, bool)
        for x0, y0, x1, y1 in boxes:
            m[np.searchsorted(ys, y0):np.searchsorted(ys, y1), np.searchsorted(xs, x0):np.searchsorted(xs, x1)] = True
        return m

    mp, mg = mask(p), mask(g)
    return float(cell[mp & mg].sum()), float(cell[mp].sum()), float(cell[mg].sum())


def centre_hit(pred, gt):
    b = fa.bbox(pred)
    if b is None:
        return False
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in gt)


def table(k, v05a, v06b):
    rows = k.test_rows(fa.CACHE).set_index("sample")
    base = fa.per_phrase(k, v05a).set_index("sample")
    gt = {s: json.loads(rows.loc[s].boxes_norm) for s in base.index}
    preds = {(s, "cure"): k.parse_boxes(r["raw_prediction"]) for s, r in ((r["sample"], r) for r in map(json.loads, open(v05a)))}
    for r in map(json.loads, open(v06b)):
        if r["variant"] in ("original", "no_side"):
            preds[(r["sample"], r["method"])] = r["boxes"]
    # the label-wise fixed box of V05 §8: coordinate median of the other clusters' reference bounding boxes of the same label
    bb = base.assign(gt_bbox=[fa.bbox(gt[s]) for s in base.index])
    for s, r in bb.iterrows():
        o = bb[(bb.dataset == r.dataset) & (bb.label == r.label) & (bb.cluster != r.cluster)]
        o = o if len(o) else bb[(bb.dataset == r.dataset) & (bb.cluster != r.cluster)]
        preds[(s, "floor")] = [np.median(np.stack(o.gt_bbox.values), axis=0).tolist()]
    out = []
    for s, r in base.iterrows():
        for m in METHODS:
            p = preds[(s, m)]
            inter, ap, ag = areas(p, gt[s])
            out.append(dict(sample=s, dataset=r.dataset, cluster=r.cluster, label=r.label, gt_area_q=r.gt_area_q, method=m,
                            iou=k.union_iou(gt[s], p), centre_hit=centre_hit(p, gt[s]), precision=inter / ap if ap else 0.0,
                            coverage=inter / ag if ag else 0.0, no_box=not p))
    d = pd.DataFrame(out)
    d["type"] = np.select([d.iou >= 0.5, d.no_box, d.centre_hit & (d.precision >= 0.5), d.coverage >= 0.5],
                          ["ok", "no_box", "inside", "too_large"], "misplaced")
    return d


def main(v05a, v06b, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = table(fa.kernel(), v05a, v06b)
    d.drop(columns="cluster").to_csv(out / "convention_per_phrase.csv", index=False)
    res = {}
    for (ds, m), g in d.groupby(["dataset", "method"]):
        for col in ("iou", "centre_hit", "precision", "coverage"):
            res[f"{ds}/{m}: {col}"] = [len(g), *boot_mean(g.cluster, g[col].astype(float).to_numpy())]
    w = d.pivot_table(index=["dataset", "sample", "cluster"], columns="method", values="centre_hit", aggfunc="first").reset_index()
    for ds, g in w.groupby("dataset"):
        for a, b in (("head", "cure"), ("conns", "cure"), ("cure", "floor"), ("conns", "floor"), ("head", "floor")):
            res[f"{ds}: centre_hit {a} - {b}"] = [len(g), *boot_mean(g.cluster, (g[a].astype(float) - g[b].astype(float)).to_numpy())]
    types = d.groupby(["dataset", "method", "type"]).size().unstack(fill_value=0)
    types.to_csv(out / "convention_types.csv")
    cure = d[d.method == "cure"]
    by_label = cure.groupby(["dataset", "label"]).agg(n=("iou", "size"), iou=("iou", "mean"), centre_hit=("centre_hit", "mean"),
                                                      precision=("precision", "mean"), coverage=("coverage", "mean"),
                                                      inside=("type", lambda s: int((s == "inside").sum())),
                                                      misplaced=("type", lambda s: int((s == "misplaced").sum()))).reset_index()
    by_label.to_csv(out / "convention_cure_by_label.csv", index=False)
    by_q = cure.groupby(["dataset", "gt_area_q"])[["iou", "centre_hit", "precision", "coverage"]].mean()
    by_q.to_csv(out / "convention_cure_by_area_quartile.csv")
    (out / "convention_summary.json").write_text(json.dumps(res, indent=2))
    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.3f}")
    for name, (n, est, lo, hi) in res.items():
        print(f"{name:45s} n={n:5d} {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(types.to_string())
    print(by_q.to_string())
    print(by_label[by_label.n >= 20].sort_values(["dataset", "iou"]).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
