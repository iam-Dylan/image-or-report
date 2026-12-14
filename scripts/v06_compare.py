"""V06 comparison on CURE's metric (the design note §4): union IoU per phrase (no box -> 0), micro over phrases, macro over
labels, for `cure` (V05a v5, V05d v2), `head` and `conns` (V06b) and the label-wise fixed-box `floor`, on the same rows.
No reading rule was set before the run (§5), so every contrast here is exploratory; CIs are paired cluster bootstraps (PadChest-GR
patient, ChestX-Det10 image), 95%, 2,000 replicates. Reuses V05's functions so IoU, floor and image halves are computed alike.

    python scripts/v06_compare.py <V05a predictions.jsonl> <V05d predictions.jsonl> <V06b predictions.jsonl> <out_dir>

Writes per_phrase_long.csv (no patient identifiers, no sentences), summary.json and prints the tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v05_fail_analysis as fa  # noqa: E402

METHODS = ["cure", "head", "conns", "floor"]
VARIANTS = [("PadChest-GR", "original"), ("PadChest-GR", "swapped"), ("ChestX-Det10", "no_side"),
            ("ChestX-Det10", "true_side"), ("ChestX-Det10", "false_side")]
PAIRS = [("head", "cure"), ("conns", "cure"), ("head", "conns"), ("head", "floor"), ("conns", "floor"), ("cure", "floor")]


def long_table(k, v05a, v05d, v06b):
    base = fa.per_phrase(k, v05a)                       # one row per V05 row: cluster, label, n_gt, floor_iou, CURE original output
    meta = base.set_index("sample")
    rows = k.test_rows(fa.CACHE).set_index("sample")
    recs = []

    def add(method, sample, variant, iou, half):
        m = meta.loc[sample]
        gt_half = m.gt_side
        text = (None if variant in ("original", "no_side") and m.dataset == "ChestX-Det10" else
                gt_half if variant in ("original", "true_side") else
                ("imgR" if gt_half == "imgL" else "imgL") if variant in ("swapped", "false_side") else None)
        recs.append(dict(method=method, sample=int(sample), dataset=m.dataset, variant=variant, cluster=m.cluster, label=m.label,
                         n_gt=int(m.n_gt), iou=float(iou), half=half, gt_half=gt_half, text_half=text))

    for r in base.itertuples():
        variant = "original" if r.dataset == "PadChest-GR" else "no_side"
        add("cure", r.sample, variant, r.iou, "none" if r.no_box else r.pred_side)
        add("floor", r.sample, variant, r.floor_iou, "n/a")
    sw = fa.side_swap(k, v05a, v05d)
    for r in sw[sw.variant.isin(["swapped", "true_side", "false_side"])].itertuples():
        add("cure", r.sample, r.variant, r.iou, r.pred_half)
        add("floor", r.sample, r.variant, meta.loc[r.sample].floor_iou, "n/a")
    for line in open(v06b):
        rec = json.loads(line)
        gt = json.loads(rows.loc[rec["sample"]].boxes_norm)
        b = rec["boxes"]
        add(rec["method"], rec["sample"], rec["variant"], k.union_iou(gt, b), fa.side(fa.bbox(b)) if b else "none")
    d = pd.DataFrame(recs)
    d["no_box"] = d.half.eq("none")
    d["unilateral"] = d.gt_half.isin(["imgL", "imgR"])
    return d


def boot_mean(cluster, x, n_boot=fa.N_BOOT, seed=fa.SEED):
    """Mean of x with a cluster-bootstrap 95% CI."""
    codes, uniq = pd.factorize(cluster)
    s = np.bincount(codes, weights=x, minlength=len(uniq))
    c = np.bincount(codes, minlength=len(uniq)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(uniq), (n_boot, len(uniq)))
    reps = s[idx].sum(1) / c[idx].sum(1)
    return float(x.mean()), *np.percentile(reps, [2.5, 97.5]).tolist()


def wide(d, col="iou"):
    return d.pivot_table(index=["dataset", "variant", "sample", "cluster", "label", "n_gt", "unilateral"], columns="method",
                         values=col, observed=True).reset_index()


def table_metrics(d):
    out = []
    for (ds, v), g in d.groupby(["dataset", "variant"]):
        for m in METHODS:
            s = g[g.method == m]
            out.append(dict(dataset=ds, variant=v, method=m, n=len(s), micro=s.iou.mean(), macro=s.groupby("label").iou.mean().mean(),
                            iou_0=int((s.iou == 0).sum()), lt_03=int((s.iou < 0.3).sum()), lt_05=int((s.iou < 0.5).sum()),
                            no_box=int(s.no_box.sum())))
    return pd.DataFrame(out)


def contrasts(d):
    w = wide(d)
    res = {}
    for (ds, v), g in w.groupby(["dataset", "variant"]):
        for a, b in PAIRS:
            res[f"{ds}/{v}: {a} - {b}"] = [len(g), *boot_mean(g.cluster, (g[a] - g[b]).to_numpy())]
    # effect of the words: same rows, different text
    for ds, ref, alt in (("PadChest-GR", "original", "swapped"), ("ChestX-Det10", "no_side", "true_side"),
                         ("ChestX-Det10", "true_side", "false_side"), ("ChestX-Det10", "no_side", "false_side")):
        for m in ("cure", "head", "conns"):
            s = d[(d.dataset == ds) & (d.method == m)].pivot_table(index=["sample", "cluster"], columns="variant", values="iou",
                                                                      observed=True).dropna(subset=[ref, alt]).reset_index()
            res[f"{ds}: {m} IoU {alt} - {ref}"] = [len(s), *boot_mean(s.cluster, (s[alt] - s[ref]).to_numpy())]
    # subsets named in V06 §1: several GT boxes, small classes (no side words)
    for ds, v in (("PadChest-GR", "original"), ("ChestX-Det10", "no_side")):
        g = w[(w.dataset == ds) & (w.variant == v)]
        subsets = {"n_gt > 1": g[g.n_gt > 1], "n_gt = 1": g[g.n_gt == 1]}
        if ds == "ChestX-Det10":
            small = g.label.isin(fa.SMALL_CLASSES)
            subsets.update({"small classes": g[small], "other classes": g[~small]})
        for name, s in subsets.items():
            for a, b in PAIRS[:4]:
                res[f"{ds}/{v} [{name}]: {a} - {b}"] = [len(s), *boot_mean(s.cluster, (s[a] - s[b]).to_numpy())]
            for m in ("cure", "head", "conns", "floor"):
                res[f"{ds}/{v} [{name}]: mean {m}"] = [len(s), *boot_mean(s.cluster, s[m].to_numpy())]
    return res


def table_halves(d):
    """Unilateral-GT rows only: where the box lies. follows_text uses the half the words name (swapped/false_side: the opposite half)."""
    out = []
    g = d[d.unilateral & d.method.isin(["cure", "head", "conns"])]
    for (ds, v, m), s in g.groupby(["dataset", "variant", "method"]):
        r = dict(dataset=ds, variant=v, method=m, n=len(s), follows_gt=(s.half == s.gt_half).mean(), crosses=(s.half == "both").mean(),
                 no_box=s.no_box.mean(), wrong_side=(s.half.isin(["imgL", "imgR"]) & (s.half != s.gt_half)).mean())
        if s.text_half.notna().any():
            r["follows_text"] = (s.half == s.text_half).mean()
        out.append(r)
    return pd.DataFrame(out)


def main(v05a, v05d, v06b, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = fa.kernel()
    d = long_table(k, v05a, v05d, v06b)
    d.drop(columns="cluster").to_csv(out / "per_phrase_long.csv", index=False)
    metrics, halves, con = table_metrics(d), table_halves(d), contrasts(d)
    metrics.to_csv(out / "metrics.csv", index=False)
    halves.to_csv(out / "halves.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"n_boot": fa.N_BOOT, "contrasts": con}, indent=2))
    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.3f}")
    print(metrics.to_string(index=False))
    print(halves.to_string(index=False))
    for name, (n, est, lo, hi) in con.items():
        print(f"{name:75s} n={n:5d} {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main(*sys.argv[1:5])
