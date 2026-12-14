"""V08s — training and validation rows for V08 (side-conflict grounding), built from the full PadChest-GR. CPU only.

Design: the design note §4 (author choices 2026-10-26: Q1 (a) real lesion box + mismatch flag,
Q2 yes, a side-removed variant). Rows follow CURE's PadChestGRPhraseGroundingDataset (commit 9365333): every finding with
boxes gives one sentence phrase (final full stop dropped) and one phrase per label; boxes are JSON xyxy -> cxcywh, written with
two decimals as CURE's `_format_bbox_string`; target `{phrase}: [b] [b]`. Sentence phrases that name exactly one side, with no
bilateral word, and whose boxes all lie in that side's image half (V05d's rule, functions copied verbatim) also give
- `swapped`: left <-> right in the phrase; target = the same (real) boxes + FLAG;
- `no_side`: the side word removed; target = the same boxes, no flag.
Splits `train` and `validation` of master_table.csv; the test split is never written. rows.jsonl holds report sentences and
stays in the private Kaggle output (rule 6); counts.json and run_summary.json hold counts only.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

OUT = Path("/kaggle/working/v08s")
REPORTS_GLOB = "/kaggle/input/**/grounded_reports_20240819.json"
SPLITS = ("train", "validation")
FLAG = " (laterality mismatch)"

# ------------------------------------------------------------------------------------------ copied from V05d (verbatim)
SIDE_WORD = re.compile(r"\b(left|right)\b", re.IGNORECASE)
BILATERAL = re.compile(r"\bbilateral|\bboth\b|bibasal|biapical", re.IGNORECASE)


def box_half(boxes):
    """'imgL' / 'imgR' when every box lies in that half of the image (image left = patient right), else None."""
    if not boxes:
        return None
    return "imgL" if max(b[2] for b in boxes) <= 0.5 else "imgR" if min(b[0] for b in boxes) >= 0.5 else None


def swap_sides(text):
    """left <-> right, keeping each word's capitalisation."""
    flip = {"left": "right", "right": "left"}
    return SIDE_WORD.sub(lambda m: (lambda w: w.capitalize() if m.group(0)[0].isupper() else w)(flip[m.group(0).lower()]), text)


# ------------------------------------------------------------------------------------------ V08s
SIDE_DROP = re.compile(r"\b(left|right)(-sided)?\b\s*", re.IGNORECASE)


def drop_sides(text):
    """The phrase without its side words ('left', 'right', 'left-sided'); spaces tidied, first letter kept upper case if it was."""
    out = re.sub(r"\s+([,;.])", r"\1", re.sub(r"\s{2,}", " ", SIDE_DROP.sub("", text))).strip()
    return out[:1].upper() + out[1:] if text[:1].isupper() else out


def cxcywh(box):
    x0, y0, x1, y1 = box
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def box_string(box, decimal_places=2):
    """CURE's `_format_bbox_string` (scripts/train_medgemma.py), verbatim body."""
    return f"[{','.join([f'{coord:.{decimal_places}f}' for coord in box])}]"


def target(phrase, boxes_xyxy, flag=False):
    """CURE's phrase-grounding answer `{phrase}: [b] [b]` (format_phrase_grounding), plus FLAG for a swapped side."""
    return f'{phrase}: {" ".join(box_string(cxcywh(b)) for b in boxes_xyxy)}' + (FLAG if flag else "")


def side_variants(phrase, boxes):
    """[(variant, phrase, flag)] added for a sentence phrase that passes V05d's rule; [] otherwise."""
    half = box_half(boxes)
    if half is None:
        return []
    true_side = "right" if half == "imgL" else "left"
    if {w.lower() for w in SIDE_WORD.findall(phrase)} != {true_side} or BILATERAL.search(phrase):
        return []
    out = [("swapped", swap_sides(phrase), True)]
    dropped = drop_sides(phrase)
    if dropped and not SIDE_WORD.search(dropped):
        out.append(("no_side", dropped, False))
    return out


def build_rows(master, reports):
    """Rows of every split in SPLITS, in report order."""
    meta = master.drop_duplicates("ImageID").set_index("ImageID")
    split = meta["split"].astype(str).str.lower().to_dict()
    rows = []
    for entry in reports:
        image_id = str(entry.get("ImageID", ""))
        s = split.get(image_id)
        if s not in SPLITS:
            continue
        for f in entry.get("findings") or []:
            boxes = [list(map(float, b)) for b in (f.get("boxes") or [])] if isinstance(f, dict) else []
            if not boxes:
                continue
            base = dict(split=s, image_id=image_id, boxes_xyxy=boxes, labels=list(f.get("labels") or []))
            sentence = str(f.get("sentence_en", "")).strip()
            if sentence.endswith("."):
                sentence = sentence[:-1]
            phrases = ([("sentence", sentence)] if sentence else []) + [("label", str(x)) for x in f.get("labels") or [] if str(x)]
            for kind, phrase in phrases:
                rows.append(dict(base, phrase_type=kind, variant="original", phrase=phrase, target=target(phrase, boxes)))
                if kind == "sentence":
                    for variant, p, flag in side_variants(phrase, boxes):
                        rows.append(dict(base, phrase_type=kind, variant=variant, phrase=p, target=target(p, boxes, flag)))
    return rows


def run(reports_path=None, out=OUT):
    import pandas as pd
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    gates = {}

    def gate(name, ok, detail=""):
        gates[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        return bool(ok)

    def finish(summary):
        summary.update(gates=gates, runtime_min=(time.time() - started) / 60)
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=int))
        return summary

    found = [Path(reports_path)] if reports_path else [Path(p) for p in sorted(glob.glob(REPORTS_GLOB, recursive=True))]
    found = [p for p in found if (p.parent / "master_table.csv").is_file()]
    if not gate("G_INPUTS", bool(found), [str(p) for p in found]):
        return finish({"status": "GATE_FAIL"})
    rows = build_rows(pd.read_csv(found[0].parent / "master_table.csv"), json.loads(found[0].read_text(encoding="utf-8")))
    with (out / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for r in rows:
            stream.write(json.dumps(r) + "\n")
    counts = Counter((r["split"], r["phrase_type"], r["variant"]) for r in rows)
    table = {f"{s}/{k}/{v}": n for (s, k, v), n in sorted(counts.items())}
    images = {s: len({r["image_id"] for r in rows if r["split"] == s}) for s in SPLITS}
    (out / "counts.json").write_text(json.dumps({"rows": table, "images": images}, indent=2))
    ok = all(counts[(s, "sentence", "original")] > 0 and counts[(s, "sentence", "swapped")] > 0 for s in SPLITS)
    gate("G_ROWS", ok, table)
    gate("G_TARGETS", all(r["target"].startswith(r["phrase"] + ": [") for r in rows), "every target is `{phrase}: [`...")
    return finish({"status": "COMPLETE" if all(g["pass"] for g in gates.values()) else "GATE_FAIL", "reports": str(found[0]),
                   "rows": table, "images": images, "flag": FLAG})


if __name__ == "__main__" and not os.environ.get("V08S_SKIP_RUN"):
    print(json.dumps(run(), indent=1))
