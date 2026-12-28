"""V05 failure analysis of CURE, written after V05a v5's outputs were read (the design note §4 and §8).

Reads `predictions.jsonl` (kept outside git: it holds PadChest-GR report sentences) and the local V01a cache, and writes
counts and per-phrase geometry without any sentence text. Every group below was chosen after looking at the outputs, so
every contrast is exploratory; CIs are paired cluster bootstraps (PadChest-GR patient, ChestX-Det10 image), 95% and
Bonferroni-adjusted over the contrasts listed in CONTRASTS.

    python scripts/v05_fail_analysis.py <predictions.jsonl> <out_dir> [<V05d predictions.jsonl>]

With V05d's predictions it also reads the side-swap probe (§9): for each variant, the share of outputs whose boxes lie in
the image half the words name, in the half of the reference boxes, across the midline, or missing, and the IoU change
against the same image's V05a output.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("V01A_CACHE", ROOT / "output/kaggle/v01a/v2/cache"))   # the `cache` folder written by v01a_extract
SMALL_CLASSES = ["Calcification", "Fracture", "Nodule"]
N_BOOT, SEED = 2000, 0


def kernel():
    os.environ["V05A_SKIP_RUN"] = "1"
    spec = importlib.util.spec_from_file_location("v05a", ROOT / "kaggle/v05a_cure_ground/v05a_cure_ground.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def bbox(boxes):
    b = np.asarray(boxes, float)
    return [b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()] if len(b) else None


def side(b):
    """Image half holding the whole box (patient right = image left); 'both' when it crosses the midline."""
    return None if b is None else "imgL" if b[2] <= 0.5 else "imgR" if b[0] >= 0.5 else "both"


def side_word(text):
    t = text.lower()
    if re.search(r"\bbilateral|\bboth\b|bibasal|biapical", t):
        return "bilateral"
    left, right = bool(re.search(r"\bleft\b", t)), bool(re.search(r"\bright\b", t))
    return "both" if left and right else "left" if left else "right" if right else "none"


def per_phrase(k, predictions):
    rows = k.test_rows(CACHE).set_index("sample")
    out = []
    for line in open(predictions):
        rec = json.loads(line)
        row = rows.loc[rec["sample"]]
        gt, pred = json.loads(row.boxes_norm), k.parse_boxes(rec["raw_prediction"])
        pc = row.dataset == "PadChest-GR"
        g, p = bbox(gt), bbox(pred)
        out.append(dict(
            sample=rec["sample"], dataset=row.dataset, cluster=str(row.patient_id) if pc else row.image_id,
            label=row.labels.split("|")[0] if pc else row.finding, position=row.position if pc else "",
            side_word=side_word(rec["phrase"]), iou=k.union_iou(gt, pred), n_gt=len(gt), n_pred=len(pred),
            no_box=not pred, gt_area=k.union_iou(gt, [[0, 0, 1, 1]]), pred_area=k.union_iou(pred, [[0, 0, 1, 1]]),
            gt_side=side(g), pred_side=side(p),
            pred_centre_in_gt=bool(pred) and any(b[0] <= (p[0] + p[2]) / 2 <= b[2] and b[1] <= (p[1] + p[3]) / 2 <= b[3]
                                                 for b in gt),
            gt_bbox=g))
    d = pd.DataFrame(out)
    # label-wise fixed-box floor: the coordinate median of the other clusters' GT bounding boxes of the same label
    floor = []
    for r in d.itertuples():
        o = d[(d.dataset == r.dataset) & (d.label == r.label) & (d.cluster != r.cluster)]
        o = o if len(o) else d[(d.dataset == r.dataset) & (d.cluster != r.cluster)]
        box = np.median(np.stack(o.gt_bbox.values), axis=0).tolist()
        floor.append(k.union_iou(json.loads(rows.loc[r.sample].boxes_norm), [box]))
    d["floor_iou"] = floor
    d["unilateral"] = d.gt_side.isin(["imgL", "imgR"])
    d["wrong_side"] = d.unilateral & d.pred_side.isin(["imgL", "imgR"]) & (d.pred_side != d.gt_side)
    d["gt_area_q"] = d.groupby("dataset").gt_area.transform(lambda s: pd.qcut(s, 4, labels=False) + 1)
    d["mode"] = mode(d)
    return d.drop(columns="gt_bbox")


def mode(d):
    """One label per phrase with IoU < 0.5, first matching rule wins (order and rules read off the outputs, not fixed in
    advance): no box, box on the wrong side, no overlap, fewer boxes than the reference, area off by more than 2x, offset."""
    ratio = d.pred_area / d.gt_area
    return np.select([d.iou >= 0.5, d.no_box, d.wrong_side, d.iou == 0, d.n_pred < d.n_gt, (ratio > 2) | (ratio < 0.5)],
                     ["ok", "no_box", "wrong_side", "no_overlap", "under_count", "size"], "offset")


def boot(d, stat):
    """Point estimate and cluster-bootstrap replicates of stat(df)."""
    rng = np.random.default_rng(SEED)
    groups = {c: g for c, g in d.groupby("cluster")}
    keys = np.array(list(groups))
    reps = [stat(pd.concat([groups[c] for c in rng.choice(keys, len(keys))])) for _ in range(N_BOOT)]
    return stat(d), np.asarray(reps)


gap = lambda s: (s.iou - s.floor_iou).mean()  # noqa: E731
CONTRASTS = {  # name: (rows, statistic)
    "CXD small classes: CURE - floor": (lambda d: d[(d.dataset == "ChestX-Det10") & d.label.isin(SMALL_CLASSES)], gap),
    "CXD largest GT quartile: CURE - floor": (lambda d: d[(d.dataset == "ChestX-Det10") & (d.gt_area_q == 4)], gap),
    "CXD >1 GT box: CURE - floor": (lambda d: d[(d.dataset == "ChestX-Det10") & (d.n_gt > 1)], gap),
    "CXD Emphysema: CURE - floor": (lambda d: d[(d.dataset == "ChestX-Det10") & (d.label == "Emphysema")], gap),
    "PGR air trapping: CURE - floor": (lambda d: d[(d.dataset == "PadChest-GR") & (d.label == "air trapping")], gap),
    "PGR vertebral degenerative changes: CURE - floor":
        (lambda d: d[(d.dataset == "PadChest-GR") & (d.label == "vertebral degenerative changes")], gap),
    "CXD wrong-side rate (unilateral GT)": (lambda d: d[(d.dataset == "ChestX-Det10") & d.unilateral],
                                            lambda s: s.wrong_side.mean()),
    "PGR wrong-side rate, sentence names a side": (lambda d: d[(d.dataset == "PadChest-GR") & d.unilateral & ~d.no_box
                                                              & d.side_word.isin(["left", "right"])],
                                                   lambda s: s.wrong_side.mean()),
    "PGR wrong-side rate, sentence names no side": (lambda d: d[(d.dataset == "PadChest-GR") & d.unilateral & ~d.no_box
                                                               & (d.side_word == "none")], lambda s: s.wrong_side.mean()),
    "PGR no-box rate": (lambda d: d[d.dataset == "PadChest-GR"], lambda s: s.no_box.mean()),
}


def side_swap(k, v05a, v05d):
    """One row per V05d output, with the matching V05a v5 output of the same row as the `original` / `no_side` variant."""
    rows = k.test_rows(CACHE).set_index("sample")
    base = {r["sample"]: r for r in map(json.loads, open(v05a))}
    out = []
    for line in open(v05d):
        rec = json.loads(line)
        row = rows.loc[rec["sample"]]
        gt = json.loads(row.boxes_norm)
        gt_half = side(bbox(gt))
        opposite = "imgR" if gt_half == "imgL" else "imgL"
        pc = row.dataset == "PadChest-GR"
        variants = [(rec["variant"], rec["raw_prediction"], opposite if rec["variant"] in ("swapped", "false_side") else gt_half)]
        if rec["variant"] in ("swapped", "true_side"):   # add V05a's output once per row
            variants.append(("original" if pc else "no_side", base[rec["sample"]]["raw_prediction"], gt_half if pc else None))
        for variant, text, text_half in variants:
            pred = k.parse_boxes(text)
            half = side(bbox(pred)) if pred else "none"
            out.append(dict(sample=rec["sample"], dataset=row.dataset, cluster=str(row.patient_id) if pc else row.image_id,
                            label=row.labels.split("|")[0] if pc else row.finding, variant=variant, gt_half=gt_half,
                            text_half=text_half, pred_half=half, iou=k.union_iou(gt, pred),
                            iou_mirrored=k.union_iou(gt, [[1 - x1, y0, 1 - x0, y1] for x0, y0, x1, y1 in pred])))
    d = pd.DataFrame(out)
    d["follows_text"] = d.pred_half == d.text_half
    d["follows_gt"] = d.pred_half == d.gt_half
    d["crosses"] = d.pred_half == "both"
    d["no_box"] = d.pred_half == "none"
    return d


def side_swap_summary(d):
    res = {}
    for (ds, v), g in d.groupby(["dataset", "variant"]):
        r = {"n": len(g), "clusters": int(g.cluster.nunique())}
        for col in ("follows_gt", "follows_text", "crosses", "no_box", "iou", "iou_mirrored"):
            if col == "follows_text" and g.text_half.isna().all():
                continue
            est, reps = boot(g, lambda s, c=col: s[c].mean())
            r[col] = [est, *np.percentile(reps, [2.5, 97.5]).tolist()]
        res[f"{ds}/{v}"] = r
    for ds, ref, alt in (("PadChest-GR", "original", "swapped"), ("ChestX-Det10", "no_side", "true_side"),
                         ("ChestX-Det10", "no_side", "false_side"), ("ChestX-Det10", "true_side", "false_side")):
        w = d[d.dataset == ds].pivot_table(index=["sample", "cluster"], columns="variant", values="iou").reset_index()
        w["delta"] = w[alt] - w[ref]
        est, reps = boot(w, lambda s: s.delta.mean())
        res[f"{ds}: IoU {alt} - {ref}"] = [est, *np.percentile(reps, [2.5, 97.5]).tolist()]
    # rows where V05a's box was on the reference side: how many move to the side the false words name
    for ds, ref, alt in (("PadChest-GR", "original", "swapped"), ("ChestX-Det10", "no_side", "false_side")):
        g = d[d.dataset == ds]
        a = g[g.variant == ref].set_index("sample")
        b = g[g.variant == alt].set_index("sample")
        ok = a.index[a.follows_gt]
        res[f"{ds}: of {ref} on the reference side, {alt} moves to the named side"] = [int(b.loc[ok].follows_text.sum()),
                                                                                       len(ok)]
    return res


def main(predictions, out_dir, v05d=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = kernel()
    d = per_phrase(k, predictions)
    d.drop(columns="cluster").to_csv(out / "per_phrase.csv", index=False)  # no patient identifiers in git (rule 6)
    summary = {"predictions": str(predictions), "n_boot": N_BOOT, "datasets": {}, "contrasts": {}}
    for ds, g in d.groupby("dataset"):
        summary["datasets"][ds] = dict(
            n=len(g), clusters=int(g.cluster.nunique()), mean_iou=g.iou.mean(), mean_floor_iou=g.floor_iou.mean(),
            no_box=int(g.no_box.sum()), iou_0=int((g.iou == 0).sum()), iou_lt_0_3=int((g.iou < 0.3).sum()),
            iou_lt_0_5=int((g.iou < 0.5).sum()), below_floor=int((g.iou < g.floor_iou).sum()),
            pred_centre_in_gt=g[~g.no_box].pred_centre_in_gt.mean(), unilateral=int(g.unilateral.sum()),
            wrong_side=int(g.wrong_side.sum()), under_count=int((g.n_pred < g.n_gt).sum()))
    by = ["dataset", "label"]
    groups = d.groupby(by).agg(
        n=("iou", "size"), mean_iou=("iou", "mean"), mean_floor_iou=("floor_iou", "mean"),
        iou_0=("iou", lambda s: int((s == 0).sum())), iou_lt_0_5=("iou", lambda s: int((s < 0.5).sum())),
        no_box=("no_box", "sum"), pred_centre_in_gt=("pred_centre_in_gt", "mean"), unilateral=("unilateral", "sum"),
        wrong_side=("wrong_side", "sum"), median_gt_area=("gt_area", "median"),
        multi_gt=("n_gt", lambda s: int((s > 1).sum()))).reset_index()
    groups.to_csv(out / "per_label.csv", index=False)
    summary["modes"] = {ds: g["mode"].value_counts().to_dict() for ds, g in d.groupby("dataset")}
    d.groupby(["dataset", "label", "mode"]).size().unstack(fill_value=0).reset_index().to_csv(out / "modes_by_label.csv",
                                                                                              index=False)
    z = 1 - 0.05 / len(CONTRASTS) / 2
    for name, (select, stat) in CONTRASTS.items():
        rows = select(d)
        est, reps = boot(rows, stat)
        summary["contrasts"][name] = dict(n=len(rows), clusters=int(rows.cluster.nunique()), estimate=est,
                                          ci95=np.percentile(reps, [2.5, 97.5]).tolist(),
                                          ci_bonferroni=np.percentile(reps, [100 * (1 - z), 100 * z]).tolist())
    if v05d:
        sw = side_swap(k, predictions, v05d)
        sw.drop(columns="cluster").to_csv(out / "side_swap_per_output.csv", index=False)
        summary["side_swap"] = {"predictions": str(v05d), **side_swap_summary(sw)}
    (out / "failure_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
