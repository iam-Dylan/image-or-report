"""V08 reading (the design note §6 and §11): CURE, C0 and C1 on the fresh ChestX-Det10 rows and the PadChest-GR test,
against two baselines built from CURE's own outputs and the label floor. Measurements only; no threshold decides anything.

Models, per query (set, sample, variant):
- `CURE`: PadChest-GR original and swapped from V05a v5 / V05d v2 (fp32); PadChest-GR no_side and every fresh row from V08e (NF4).
- `C0`, `C1`: V08e.
- `remove`: CURE's no_side output used whatever the query's side word.
- `self`: CURE's no_side box decides; when it lies wholly in the half opposite to the one the text names, CURE's output for the
  query with the side word corrected is used (and counted as a flag), else its output for the query as given.
- `floor`: the coordinate median of the reference bounding boxes of the same label on other patients / images of the same set.
Per (model, set, variant): union IoU (micro, cluster-bootstrap CI; macro over labels), shares with IoU 0 / < 0.3 / < 0.5, box half
(reference, text, across the midline, none), centre hit, region precision and coverage, flag rate. Paired differences between
models. IoU(m) = (1 - m) IoU_correct + m IoU_wrong over the side-naming queries (correct: PadChest-GR original on the 353 swap rows,
fresh true_side; wrong: swapped, false_side), with the m at which a model falls to `remove`. Clusters: PadChest-GR patient,
ChestX-Det10 image; 2,000 replicates, 95%.

    python scripts/v08_read.py <V08e dir> <V05a predictions.jsonl> <V05d predictions.jsonl> <out_dir> [<V08t dir>]

Writes summary.json, per_query.csv (no sentences, no identifiers), fresh_table.tex and the figures (learning curve from V08t,
IoU against m).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v05_fail_analysis as fa  # noqa: E402
from v06_compare import boot_mean  # noqa: E402
from v06_convention import areas, centre_hit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAINED = ["C0", "C1"]                                  # fine-tuned arms read from the evaluation outputs
MODELS = ["floor", "CURE", "remove", "self", "C0", "C1"]
CONTRASTS = [("C1", "C0"), ("C1", "CURE"), ("C1", "remove"), ("C1", "self"), ("C0", "CURE")]
PAIRS = {"PadChest-GR": ("original", "swapped"), "fresh": ("true_side", "false_side")}   # (correct, wrong) side word
OTHER = {"original": "swapped", "swapped": "original", "true_side": "false_side", "false_side": "true_side"}
M_GRID = [0, 0.1, 0.25, 0.5, 1]
FLAG = "laterality mismatch"


def kernel():
    os.environ["V08E_SKIP_RUN"] = "1"
    spec = importlib.util.spec_from_file_location("v08e", ROOT / "kaggle/v08e_eval/v08e_eval.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def outputs(v08e_dir, v05a, v05d, pg_samples):
    """{(model, set, sample, variant): raw text}; V08e rows that failed are left out."""
    out = {}
    for f in sorted(Path(v08e_dir).glob("predictions_*.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            if not r["error"]:
                out[(r["model"], r["set"], int(r["sample"]), r["variant"])] = r["raw_prediction"]
    for r in map(json.loads, open(v05a, encoding="utf-8")):
        if r["sample"] in pg_samples and not r["error"]:
            out[("CURE", "PadChest-GR", int(r["sample"]), "original")] = r["raw_prediction"]
    for r in map(json.loads, open(v05d, encoding="utf-8")):
        if r["variant"] == "swapped" and not r["error"]:
            out[("CURE", "PadChest-GR", int(r["sample"]), "swapped")] = r["raw_prediction"]
    return out


def floor_boxes(rows):
    """sample -> [label-wise median bounding box of the other clusters' references] (V05 §8)."""
    bb = rows.assign(bbox=[fa.bbox(json.loads(b)) for b in rows.boxes_norm])
    out = {}
    for s, r in bb.iterrows():
        o = bb[(bb.label == r.label) & (bb.cluster != r.cluster)]
        o = o if len(o) else bb[bb.cluster != r.cluster]
        out[s] = [np.median(np.stack(o.bbox.values), axis=0).tolist()]
    return out


def per_query(k, rows, raw):
    """One row per (model, set, variant, sample) that has an output, plus `remove`, `self` and `floor`."""
    preds = {key: k.parse_boxes(t) for key, t in raw.items()}
    flags = {key: FLAG in (t or "").lower() for key, t in raw.items()}
    floors = {st: floor_boxes(rows[rows.set == st]) for st in rows.set.unique()}
    keys = sorted({(st, s, v) for (_, st, s, v) in raw})
    swap_rows = {(st, s) for (_, st, s, v) in raw if v == "swapped"}
    out = []
    for st, s, v in keys:
        row = rows.loc[(st, s)]
        gt = json.loads(row.boxes_norm)
        gt_half = k.box_half(gt)
        opp = {"imgL": "imgR", "imgR": "imgL"}.get(gt_half)
        text_half = gt_half if v in ("original", "true_side") else opp if v in ("swapped", "false_side") else None
        if st == "PadChest-GR" and v == "original" and (st, s) not in swap_rows:
            text_half = None                                     # a sentence outside the 353 swap rows
        cand = {m: (preds.get((m, st, s, v)), flags.get((m, st, s, v), False)) for m in ["CURE"] + TRAINED}
        cand["floor"] = (floors[st][(st, s)] if (st, s) in floors[st] else None, False)
        no_side = preds.get(("CURE", st, s, "no_side"))
        if no_side is not None and text_half is not None:
            cand["remove"] = (no_side, False)
            h0 = k.box_half(no_side)
            switch = h0 is not None and h0 != text_half
            cand["self"] = (preds.get(("CURE", st, s, OTHER[v])) if switch else preds.get(("CURE", st, s, v)), switch)
        elif v == "no_side" and no_side is not None:
            cand["remove"] = (no_side, False)
        for m, (p, flag) in cand.items():
            if p is None:
                continue
            inter, ap, ag = areas(p, gt)
            half = fa.side(fa.bbox(p)) if p else "none"
            out.append(dict(model=m, set=st, variant=v, sample=s, cluster=row.cluster, label=row.label, gt_half=gt_half,
                            text_half=text_half, pred_half=half, iou=k.union_iou(gt, p), centre_hit=centre_hit(p, gt),
                            precision=inter / ap if ap else 0.0, coverage=inter / ag if ag else 0.0, flag=bool(flag)))
    d = pd.DataFrame(out)
    d["on_ref"] = d.pred_half == d.gt_half
    d["on_text"] = d.pred_half == d.text_half
    d["across"] = d.pred_half == "both"
    d["no_box"] = d.pred_half == "none"
    d["side_rows"] = d.text_half.notna() | d.variant.eq("no_side")
    return d


def cell(g):
    r = {"n": len(g), "clusters": int(g.cluster.nunique()), "iou": boot_mean(g.cluster, g.iou.to_numpy(float)),
         "iou_macro": float(g.groupby("label").iou.mean().mean())}
    for t in (0, 0.3, 0.5):
        r[f"iou_lt_{t}" if t else "iou_0"] = float((g.iou <= 0).mean() if t == 0 else (g.iou < t).mean())
    for c in ("on_ref", "on_text", "across", "no_box", "centre_hit", "precision", "coverage", "flag"):
        if c == "on_text" and g.text_half.isna().all():
            continue
        r[c] = boot_mean(g.cluster, g[c].to_numpy(float)) if c in ("on_ref", "on_text", "flag") else float(g[c].mean())
    return r


def paired(d, a, b, col="iou"):
    w = d[d.model.isin([a, b])].pivot_table(index=["sample", "cluster"], columns="model", values=col).dropna().reset_index()
    if w.empty or a not in w or b not in w:
        return None
    return {"n": len(w), "diff": boot_mean(w.cluster, (w[a] - w[b]).to_numpy(float))}


def mismatch(d, st):
    """IoU(m) per model on the side-naming queries of `st`, with the difference to `remove` and the break-even m."""
    good, bad = PAIRS[st]
    s = d[(d.set == st) & d.variant.isin([good, bad]) & d.text_half.notna()]
    w = s.pivot_table(index=["sample", "cluster"], columns=["model", "variant"], values="iou").reset_index()
    res = {}
    for m in MODELS:
        if (m, good) not in w or (m, bad) not in w:
            continue
        ok = w[[(m, good), (m, bad), ("remove", good)]].notna().all(axis=1) if ("remove", good) in w else w[(m, good)].notna()
        x = w[ok]
        cl = x[("cluster", "")]
        c, b = x[(m, good)].to_numpy(float), x[(m, bad)].to_numpy(float)
        r = {"n": int(len(x)), "curve": {str(mm): boot_mean(cl, (1 - mm) * c + mm * b) for mm in M_GRID}}
        if ("remove", good) in w and m != "remove":
            rem = x[("remove", good)].to_numpy(float)
            r["minus_remove"] = {str(mm): boot_mean(cl, (1 - mm) * c + mm * b - rem) for mm in M_GRID}
            gap_c, gap_b = c.mean() - rem.mean(), b.mean() - rem.mean()
            r["break_even_m"] = float(gap_c / (gap_c - gap_b)) if gap_c > 0 > gap_b else None
        res[m] = r
    return res


def summarise(d):
    res = {"cells": {}, "contrasts": {}, "mismatch": {}, "flags": {}}
    for (st, v, m), g in d.groupby(["set", "variant", "model"]):
        res["cells"][f"{st}/{v}/{m}"] = cell(g)
        if st == "PadChest-GR" and v == "original" and g.text_half.notna().any():
            res["cells"][f"{st}/original_353/{m}"] = cell(g[g.text_half.notna()])
    for (st, v), g in d.groupby(["set", "variant"]):
        for a, b in CONTRASTS:
            p = paired(g, a, b)
            if p:
                res["contrasts"][f"{st}/{v}: {a} - {b}"] = p
    for st in d.set.unique():
        res["mismatch"][st] = mismatch(d, st)
        good, bad = PAIRS[st]
        for m in TRAINED + ["self"]:
            g = d[(d.set == st) & (d.model == m)]
            if g.empty:
                continue
            res["flags"][f"{st}/{m}"] = {"caught": float(g[g.variant == bad].flag.mean()),
                                         "false_correct": float(g[(g.variant == good) & g.text_half.notna()].flag.mean()),
                                         "false_no_side": float(g[g.variant == "no_side"].flag.mean()) if m != "self" else None}
    return res


def fmt(x, signed=False):
    return "--" if x is None else (f"{x:+.3f}" if signed else f"{x:.3f}")


def fresh_table(res):
    """The body rows of Table tab:fresh: IoU no side / true side / false side, box on the text side (false), flags F / T / none."""
    c = res["cells"]
    lines = []
    for m, name in (("floor", "Label floor"), ("CURE", "CURE"), ("remove", "Remove side words"), ("self", "Self-check"),
                    ("C0", "C0"), ("C1", "C1")):
        iou = [c.get(f"fresh/{v}/{m}", {}).get("iou", [None])[0] for v in ("no_side", "true_side", "false_side")]
        text = c.get(f"fresh/false_side/{m}", {}).get("on_text", [None])[0] if m != "floor" else None
        fl = res["flags"].get(f"fresh/{m}") if m in ("self", "C0", "C1") else None
        flag = " / ".join("--" if fl[k] is None else f"{fl[k]:.2f}" for k in ("caught", "false_correct", "false_no_side")) if fl else "--"
        if m == "self":
            iou[0] = None
        lines.append(f"  {name} & {' & '.join(fmt(x) for x in iou)} & {fmt(text)} & {flag} \\\\")
    for a, b in (("C1", "C0"), ("C1", "remove")):
        diffs = []
        for v in ("no_side", "true_side", "false_side"):
            p = res["contrasts"].get(f"fresh/{v}: {a} - {b}")
            diffs.append(f"{p['diff'][0]:+.3f} ({p['diff'][1]:+.3f}, {p['diff'][2]:+.3f})" if p else "--")
        lines.append(f"  {a} $-$ {b} & {' & '.join(diffs)} & & \\\\")
    return "\n".join(lines) + "\n"


def figures(res, v08t, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42})
    colours = {"C0": "#2a78d6", "C1": "#eb6834", "CURE": "#1baf7a", "remove": "#eda100", "self": "#e87ba4"}
    markers = {"C0": "o", "C1": "s", "CURE": "^", "remove": "v", "self": "D"}
    names = {"C0": "Control model", "C1": "Counterfactual model", "remove": "Remove side words", "self": "Self-check"}   # paper names
    if v08t:
        s = json.loads((Path(v08t) / "run_summary.json").read_text())
        fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.6), sharey=True)
        for ax, v, title in zip(axes, ("original", "swapped", "no_side"), ("Original", "Side swapped", "Side removed")):
            for arm in ("C0", "C1"):
                pts = sorted((c["step"], c["on_true"]) for c in s["arms_run"][arm]["curve"] if c["variant"] == v)
                ax.plot([p[0] / 1000 for p in pts], [p[1] for p in pts], color=colours[arm], marker=markers[arm], ms=3, lw=1.2,
                        label=names[arm])
            ax.set_title(title, fontsize=7)
            ax.set_xlabel("Step (thousands)")
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", lw=0.3, color="#dddddd")
        axes[0].set_ylabel("Share on true side")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=6.5, loc="lower center", ncol=2, handlelength=1.5)
        fig.tight_layout(pad=0.3, rect=(0, 0.12, 1, 1))
        fig.savefig(out / "fig_curve.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    sets = [st for st in ("fresh", "PadChest-GR") if res["mismatch"].get(st)]
    if sets:
        fig, axes = plt.subplots(1, len(sets), figsize=(3.3, 2.05), sharey=True, squeeze=False)
        for ax, st in zip(axes[0], sets):
            for m in ("CURE", "remove", "self", "C0", "C1"):
                r = res["mismatch"][st].get(m)
                if not r:
                    continue
                xs = [float(x) for x in r["curve"]]
                ys = [v[0] for v in r["curve"].values()]
                lo = [v[1] for v in r["curve"].values()]
                hi = [v[2] for v in r["curve"].values()]
                ax.fill_between(xs, lo, hi, color=colours[m], alpha=0.12, lw=0)
                ax.plot(xs, ys, color=colours[m], marker=markers[m], ms=3, lw=1.2, label=names.get(m, m))
            ax.set_title("ChestX-Det10 (unused images)" if st == "fresh" else "PadChest-GR test", fontsize=7)
            ax.set_xlabel("Wrong-side share $m$")
            ax.grid(axis="y", lw=0.3, color="#dddddd")
        axes[0][0].set_ylabel("Union IoU")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=6.5, loc="lower center", ncol=3, handlelength=1.5, columnspacing=0.8)
        fig.tight_layout(pad=0.3, rect=(0, 0.16, 1, 1))
        fig.savefig(out / "fig_mismatch.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def rows_of(k, v08e_dir):
    """Reference rows of both sets, indexed by (set, sample): cluster, first label, normalised boxes."""
    test = k.test_rows(fa.CACHE)
    pg = test[test.dataset.eq("PadChest-GR")].assign(set="PadChest-GR", cluster=lambda x: x.patient_id.astype(str),
                                                     label=lambda x: x.labels.str.split("|").str[0])
    fresh = pd.read_csv(Path(v08e_dir) / "fresh_rows.csv").assign(set="fresh", cluster=lambda x: x.image_id.astype(str),
                                                                 label=lambda x: x.finding)
    cols = ["set", "sample", "cluster", "label", "boxes_norm"]
    return pd.concat([pg[cols], fresh[cols]]).set_index(["set", "sample"], drop=False)


def main(v08e_dir, v05a, v05d, out_dir, v08t=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = kernel()
    rows = rows_of(k, v08e_dir)
    pg = rows[rows.set == "PadChest-GR"]
    raw = outputs(v08e_dir, v05a, v05d, set(pg["sample"]))
    raw = {key: t for key, t in raw.items() if (key[1], key[2]) in rows.index}
    rows = rows[rows.index.isin({(st, s) for (_, st, s, _) in raw})]
    d = per_query(k, rows.rename_axis(["set_", "sample_"]), raw)
    d.drop(columns=["cluster"]).to_csv(out / "per_query.csv", index=False)       # no identifiers in git (rule 6)
    res = {"inputs": {"v08e": str(v08e_dir), "v05a": str(v05a), "v05d": str(v05d)},
           "counts": d.groupby(["set", "variant", "model"]).size().rename("n").reset_index().to_dict("records"),
           **summarise(d)}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    if (d.set == "fresh").any():
        (out / "fresh_table.tex").write_text(fresh_table(res))
    figures(res, v08t, out)
    print(json.dumps({k_: v for k_, v in res.items() if k_ in ("mismatch", "flags")}, indent=1,
                     default=lambda x: round(float(x), 3))[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:6])
