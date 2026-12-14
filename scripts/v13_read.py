"""V13 reading (the design note §3): the side-swap probe's Table 1 columns for MAIRA-2, computed as V05's side_swap does
for CURE (box half of the union bounding box, union IoU, cluster bootstrap by PadChest-GR patient / ChestX-Det10 image, 2,000 replicates).
Measurements only; no threshold decides anything.

    python scripts/v13_read.py <V13 dir with predictions_*.jsonl> <out_dir>

Writes summary.json and per_query.csv (no sentences, no identifiers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v05_fail_analysis as fa  # noqa: E402
from v06_compare import boot_mean  # noqa: E402

OPPOSITE = {"imgL": "imgR", "imgR": "imgL"}


def per_query(k, v13_dir):
    rows = k.test_rows(fa.CACHE).set_index("sample")
    out = []
    for f in sorted(Path(v13_dir).glob("predictions_*.jsonl")):
        for rec in map(json.loads, open(f, encoding="utf-8")):
            row = rows.loc[rec["sample"]]
            gt, pred = json.loads(row.boxes_norm), rec["boxes"]
            gt_half = fa.side(fa.bbox(gt))
            v, pc = rec["variant"], row.dataset == "PadChest-GR"
            text = OPPOSITE.get(gt_half) if v in ("swapped", "false_side") else gt_half if v in ("original", "true_side") else None
            out.append(dict(sample=rec["sample"], dataset=row.dataset, variant=v, cluster=str(row.patient_id) if pc else row.image_id,
                            label=row.labels.split("|")[0] if pc else row.finding, gt_half=gt_half, text_half=text,
                            pred_half=fa.side(fa.bbox(pred)) if pred else "none", iou=k.union_iou(gt, pred),
                            iou_mirrored=k.union_iou(gt, [[1 - x1, y0, 1 - x0, y1] for x0, y0, x1, y1 in pred]),
                            error=rec["error"], truncated=rec["truncated"]))
    d = pd.DataFrame(out)
    d["unilateral"] = d.gt_half.isin(["imgL", "imgR"])
    d["follows_gt"], d["follows_text"] = d.pred_half == d.gt_half, d.pred_half == d.text_half
    d["crosses"], d["no_box"] = d.pred_half == "both", d.pred_half == "none"
    return d


def cell(g):
    b = lambda col: boot_mean(g.cluster, g[col].to_numpy(float))  # noqa: E731
    committed = g[g.pred_half.isin(["imgL", "imgR"])]
    return {"n": len(g), "ref": b("follows_gt"), "text": b("follows_text") if g.text_half.notna().any() else None,
            "across": float(g.crosses.mean()), "none": float(g.no_box.mean()), "iou": b("iou"),
            "correct_among_committed": float(committed.follows_gt.mean()) if len(committed) else None, "n_committed": len(committed)}


def paired(d, ds, ref, alt):
    w = d[d.dataset == ds].pivot_table(index=["sample", "cluster"], columns="variant", values="iou").dropna(subset=[ref, alt]).reset_index()
    return {"n": len(w), "diff": boot_mean(w.cluster, (w[alt] - w[ref]).to_numpy(float))}


def main(v13_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = fa.kernel()
    d = per_query(k, v13_dir)
    swapped = set(d[d.variant == "swapped"]["sample"])
    probe = pd.concat([d[(d.dataset == "PadChest-GR") & ((d.variant == "swapped") | d["sample"].isin(swapped))],
                       d[(d.dataset == "ChestX-Det10") & d.unilateral]])
    res = {"all_rows": {f"{ds}/{v}": {"n": len(g), "iou": boot_mean(g.cluster, g.iou.to_numpy(float)), "no_box": float(g.no_box.mean())}
                        for (ds, v), g in d.groupby(["dataset", "variant"])},
           "probe": {f"{ds}/{v}": cell(g) for (ds, v), g in probe.groupby(["dataset", "variant"])},
           "paired": {"PadChest-GR swapped - original": paired(probe, "PadChest-GR", "original", "swapped"),
                      "ChestX-Det10 true_side - no_side": paired(probe, "ChestX-Det10", "no_side", "true_side"),
                      "ChestX-Det10 false_side - true_side": paired(probe, "ChestX-Det10", "true_side", "false_side")},
           "mirrored_iou_wrong_side": {f"{ds}/{v}": float(g.iou_mirrored.mean()) for (ds, v), g in probe.groupby(["dataset", "variant"])
                                       if v in ("swapped", "false_side")},
           "n_error": int(d.error.sum()), "n_truncated": int(d.truncated.sum())}
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str))
    d.drop(columns="cluster").to_csv(out / "per_query.csv", index=False)
    for key, c in res["all_rows"].items():
        print(f"all {key}: n {c['n']} IoU {c['iou'][0]:.3f} [{c['iou'][1]:.3f}, {c['iou'][2]:.3f}] none {c['no_box']:.3f}")
    for key, c in res["probe"].items():
        t = f"text {c['text'][0]:.3f} [{c['text'][1]:.3f}, {c['text'][2]:.3f}] " if c["text"] else ""
        print(f"probe {key}: n {c['n']} ref {c['ref'][0]:.3f} {t}across {c['across']:.3f} none {c['none']:.3f} "
              f"IoU {c['iou'][0]:.3f} correct|committed {c['correct_among_committed']:.3f} ({c['n_committed']})")
    for key, p in res["paired"].items():
        print(f"{key}: {p['diff'][0]:+.3f} [{p['diff'][1]:+.3f}, {p['diff'][2]:+.3f}] n {p['n']}")
    print("mirrored:", res["mirrored_iou_wrong_side"])


if __name__ == "__main__":
    main(*sys.argv[1:])
