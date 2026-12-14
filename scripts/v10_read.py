"""V10 reading (the design note): does the frozen-attention decoder, asked without a side word, check CURE's side word
better than CURE checks itself? Measurements only; no threshold decides anything.

For each side-naming query of a set, its correct and wrong version (PadChest-GR original / swapped, ChestX-Det10 true / false side):
- `CURE`: CURE's answer to the query as given; `remove`: CURE's answer without side words, whatever the query says;
- a check reads a half from a side-free answer; when that half is committed (wholly left or right) and is not the half the text names,
  the query is flagged and CURE's answer for the corrected side is used, else its answer as given:
  `self` reads CURE's side-free box (V08's self-check), `dec` the decoder's side-free boxes, `and` flags when both flag, `or` when
  either does.
Per set and method: flag rate on wrong and on correct queries, union IoU on correct and wrong queries, IoU(m) = (1 - m) correct +
m wrong and its difference to `remove` and to `self`, the m at which a method falls to `remove`, and flag precision at m (point
only, from the two flag rates). Also the decoder's side reading (committed share, correct share among committed, AUC of left_share)
and, on fresh, its own boxes under the three queries. Clusters: ChestX-Det10 image, PadChest-GR patient; 2,000 replicates, 95%.

Sets: `test` (ChestX-Det10 test, 593 unilateral rows; CURE V05a v5 / V05d v2 and decoder V06b v2, from V06b's per_phrase_long.csv;
the probe was developed on it, so exploratory), `fresh` (ChestX-Det10 train, 800 rows: CURE from V08e v1's per_query.csv, decoder
from V10b) and `PadChest-GR` (353 side sentences: CURE from V08e v1's per_query.csv, decoder from V10b).

    python scripts/v10_read.py <out_dir> <V06b per_phrase_long.csv> <V08e v1 read/per_query.csv> <V08e v1 fresh_rows.csv> [<V10b predictions.jsonl>]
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

OPP = {"imgL": "imgR", "imgR": "imgL"}
RULES = ("self", "dec", "and", "or")
METHODS = ("CURE", "remove") + RULES
M_GRID = (0, 0.05, 0.1, 0.25, 0.5, 1)


def half_of(boxes):
    return fa.side(fa.bbox(boxes)) if boxes else "none"


def auc(score, positive):
    """Mann-Whitney AUC of `score` for `positive` (ties count half)."""
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def test_table(per_phrase, test_rows):
    """`test` set: one row per unilateral ChestX-Det10 test row with CURE's and the decoder's outputs."""
    d = per_phrase[per_phrase.dataset.eq("ChestX-Det10")]
    w = lambda m, v, c: d[(d.method == m) & (d.variant == v)].set_index("sample")[c]  # noqa: E731
    t = pd.DataFrame({"gt_half": w("cure", "true_side", "gt_half"), "iou_c": w("cure", "true_side", "iou"),
                      "iou_w": w("cure", "false_side", "iou")}).dropna(subset=["iou_c", "iou_w"])
    t["iou_rm"] = w("cure", "no_side", "iou").reindex(t.index)
    t["cure0"] = w("cure", "no_side", "half").reindex(t.index).fillna("none")
    t["dec0"] = w("head", "no_side", "half").reindex(t.index).fillna("none")
    t["dec_left"] = np.nan
    t["cluster"] = test_rows.set_index("sample").image_id.reindex(t.index).astype(str)
    return t.assign(set="test").rename_axis("sample").reset_index()


def cure_table(per_query, st, good, bad, clusters):
    """`fresh` or `PadChest-GR`: CURE's side-naming rows of V08e v1's per_query.csv (correct `good`, wrong `bad`, side-free)."""
    q = per_query[(per_query.model == "CURE") & (per_query.set == st)]
    w = lambda v, c: q[q.variant == v].set_index("sample")[c]  # noqa: E731
    ok = q[(q.variant == good) & q.text_half.notna()].set_index("sample")
    t = pd.DataFrame({"gt_half": ok.gt_half, "iou_c": ok.iou, "iou_w": w(bad, "iou").reindex(ok.index),
                      "iou_rm": w("no_side", "iou").reindex(ok.index), "cure0": w("no_side", "pred_half").reindex(ok.index)})
    t["cluster"] = clusters.reindex(t.index).astype(str)
    return t.dropna(subset=["iou_c", "iou_w", "iou_rm"]).assign(set=st).rename_axis("sample").reset_index()


def add_decoder(t, v10b, dataset, role):
    """dec0 / dec_left from V10b's side-free predictions of `dataset` rows with `role`."""
    p = v10b[(v10b.dataset == dataset) & (v10b.role == role) & (v10b.variant == "no_side")].set_index("sample")
    t["dec0"] = p.boxes.map(half_of).reindex(t["sample"]).fillna("none").to_numpy()
    t["dec_left"] = p.left_share.reindex(t["sample"]).to_numpy()
    return t


def apply_checks(t):
    """Per row and method: flag and IoU on the correct query (`f_c`, `i_c`) and on the wrong one (`f_w`, `i_w`)."""
    t = t.copy()
    committed = lambda h: h.isin(["imgL", "imgR"])  # noqa: E731
    opp = t.gt_half.map(OPP)
    read = {"self": t.cure0.fillna("none"), "dec": t.dec0.fillna("none")}
    flag_c = {m: committed(r) & (r == opp) for m, r in read.items()}           # correct text names gt_half
    flag_w = {m: committed(r) & (r == t.gt_half) for m, r in read.items()}     # wrong text names the opposite half
    flag_c["and"], flag_w["and"] = flag_c["self"] & flag_c["dec"], flag_w["self"] & flag_w["dec"]
    flag_c["or"], flag_w["or"] = flag_c["self"] | flag_c["dec"], flag_w["self"] | flag_w["dec"]
    t["CURE_i_c"], t["CURE_i_w"], t["remove_i_c"], t["remove_i_w"] = t.iou_c, t.iou_w, t.iou_rm, t.iou_rm
    for m in RULES:
        t[f"{m}_f_c"], t[f"{m}_f_w"] = flag_c[m].astype(float), flag_w[m].astype(float)
        t[f"{m}_i_c"] = np.where(flag_c[m], t.iou_w, t.iou_c)
        t[f"{m}_i_w"] = np.where(flag_w[m], t.iou_c, t.iou_w)
    return t


def summarise_set(t):
    cl = t.cluster.to_numpy()
    res = {"n": int(len(t)), "clusters": int(t.cluster.nunique()), "methods": {}, "side_reading": {}}
    for m in METHODS:
        c, w = t[f"{m}_i_c"].to_numpy(float), t[f"{m}_i_w"].to_numpy(float)
        r = {"iou_correct": boot_mean(cl, c), "iou_wrong": boot_mean(cl, w),
             "curve": {str(mm): boot_mean(cl, (1 - mm) * c + mm * w) for mm in M_GRID}}
        if m in RULES:
            fc, fw = t[f"{m}_f_c"].to_numpy(float), t[f"{m}_f_w"].to_numpy(float)
            r["flag_wrong"], r["flag_correct"] = boot_mean(cl, fw), boot_mean(cl, fc)
            r["precision_at_m"] = {str(mm): (mm * fw.mean() / (mm * fw.mean() + (1 - mm) * fc.mean())
                                             if mm * fw.mean() + (1 - mm) * fc.mean() > 0 else None) for mm in M_GRID if 0 < mm < 1}
        for ref in ("remove", "self"):
            if m == ref or (ref == "self" and m in ("CURE", "remove")):
                continue
            rc, rw = t[f"{ref}_i_c"].to_numpy(float), t[f"{ref}_i_w"].to_numpy(float)
            r[f"minus_{ref}"] = {str(mm): boot_mean(cl, (1 - mm) * (c - rc) + mm * (w - rw)) for mm in M_GRID}
        if m != "remove":
            gc, gw = c.mean() - t.remove_i_c.mean(), w.mean() - t.remove_i_w.mean()
            r["break_even_m"] = float(gc / (gc - gw)) if gc > 0 > gw else ("never below" if gc >= 0 and gw >= 0 else None)
        res["methods"][m] = r
    for name, col in (("CURE", "cure0"), ("decoder", "dec0")):
        h = t[col].fillna("none")
        com = h.isin(["imgL", "imgR"])
        res["side_reading"][name] = {"committed": float(com.mean()),
                                     "correct_among_committed": float((h[com] == t.gt_half[com]).mean()) if com.any() else None,
                                     "correct_all": float((h == t.gt_half).mean())}
    if t.dec_left.notna().any():
        res["side_reading"]["decoder"]["auc_left_share"] = auc(t.dec_left.dropna(), t.gt_half[t.dec_left.notna()] == "imgL")
    return res


def decoder_probe(v10b, clusters):
    """The decoder's own boxes on fresh rows under each query: half (reference, text, across, none) and IoU."""
    p = v10b[(v10b.dataset == "ChestX-Det10") & (v10b.role == "fresh")].copy()
    p["half"] = p.boxes.map(half_of)
    p["text_half"] = np.where(p.variant == "true_side", p.gt_half, np.where(p.variant == "false_side", p.gt_half.map(OPP), None))
    out = {}
    for v, g in p.groupby("variant"):
        cl = clusters.reindex(g["sample"]).astype(str).to_numpy()
        out[v] = {"n": int(len(g)), "on_ref": float((g.half == g.gt_half).mean()), "on_text": float((g.half == g.text_half).mean()),
                  "across": float((g.half == "both").mean()), "none": float((g.half == "none").mean()),
                  "iou": boot_mean(cl, g.iou.to_numpy(float))}
    return out


def main(out_dir, per_phrase, per_query, fresh_rows, v10b=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = fa.kernel()
    test = k.test_rows(fa.CACHE)
    tables = [test_table(pd.read_csv(per_phrase), test[test.dataset.eq("ChestX-Det10")])]
    res = {"inputs": {"per_phrase": str(per_phrase), "per_query": str(per_query), "fresh_rows": str(fresh_rows), "v10b": str(v10b)}}
    if v10b:
        pq = pd.read_csv(per_query)
        p = pd.DataFrame([json.loads(x) for x in open(v10b, encoding="utf-8")])
        fr = pd.read_csv(fresh_rows).set_index("sample").image_id
        pg = test[test.dataset.eq("PadChest-GR")].set_index("sample").patient_id
        fr_gt = pd.Series({s: fa.side(fa.bbox(json.loads(b))) for s, b in pd.read_csv(fresh_rows).set_index("sample").boxes_norm.items()})
        p["gt_half"] = p["sample"].map(fr_gt)
        tables.append(add_decoder(cure_table(pq, "fresh", "true_side", "false_side", fr), p, "ChestX-Det10", "fresh"))
        tables.append(add_decoder(cure_table(pq, "PadChest-GR", "original", "swapped", pg), p, "PadChest-GR", "test"))
        res["decoder_probe_fresh"] = decoder_probe(p, fr)
    res["sets"] = {t.set.iloc[0]: summarise_set(apply_checks(t)) for t in tables}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    for st, r in res["sets"].items():
        print(f"\n== {st}: n {r['n']}, clusters {r['clusters']}; side reading {json.dumps(r['side_reading'], default=lambda x: round(x, 3))}")
        for m, x in r["methods"].items():
            fl = f"flag wrong {x['flag_wrong'][0]:.3f} correct {x['flag_correct'][0]:.3f} prec@0.05 {x['precision_at_m']['0.05'] or 0:.2f}" if "flag_wrong" in x else ""
            print(f"{m:7s} IoU correct {x['iou_correct'][0]:.3f} wrong {x['iou_wrong'][0]:.3f} break-even {x.get('break_even_m')} {fl}")
    return res


if __name__ == "__main__":
    main(*sys.argv[1:6])
