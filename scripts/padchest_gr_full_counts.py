"""Counts for the V04 design on the full PadChest-GR (labels only, no image, no outcome metric).

Usage: python3 padchest_gr_full_counts.py <dir with master_table.csv and grounded_reports_20240819.json> [--images DIR]
Prints, per side (official test / held-out train-val / training), the boxed abnormal sentences by position class
(seen / fixed / variable) and the patients, using V04a's own query builder and V01's frozen stems, so the numbers are
the ones V04b will see. With --images it also checks that every image with a query has a file.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["V04A_SKIP_RUN"] = "1"
SRC = Path(__file__).resolve().parents[1] / "kaggle/v04a_extract/v04a_extract.py"


def load_v04a():
    spec = importlib.util.spec_from_file_location("v04a", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counts(master, reports, k=None):
    """-> dict of counts; `k` is the loaded V04a module."""
    k = k or load_v04a()
    split = master["split"].astype(str).str.lower()
    test_ids = set(master.loc[split.eq("test"), "ImageID"].astype(str))
    test_patient = master[split.eq("test")].drop_duplicates("ImageID").set_index("ImageID")["PatientID"].astype(str).to_dict()
    official = Counter()
    off_patients = set()
    for entry in reports:
        i = str(entry.get("ImageID", ""))
        if i not in test_ids:
            continue
        for f in entry.get("findings") or []:
            if isinstance(f, dict) and f.get("abnormal") is True and str(f.get("sentence_en", "")).strip() and f.get("boxes"):
                labs = f.get("labels") or []
                pos = k.position_from_labels([labs] if isinstance(labs, str) else labs)
                official[pos] += 1
                if pos == "variable":
                    off_patients.add(test_patient.get(i, i))
    images, samples, stats = k.padchest_trainval_queries(master, reports)
    held, train = Counter(), Counter()
    held_var_patients = set()
    for s in samples:
        if s["present"] != 1:
            continue
        (held if s["role"] == "test" else train)[s["position"]] += 1
        if s["role"] == "test" and s["position"] == "variable":
            held_var_patients.add(s["patient_id"])
    return {"official_test_boxed": dict(official), "held_out_boxed": dict(held), "training_boxed": dict(train),
            "v04_primary_unseen_variable": official["variable"] + held["variable"],
            "v04_unseen_all": official["variable"] + official["fixed"] + held["variable"] + held["fixed"],
            "v04_primary_patients": len(off_patients | held_var_patients), "builder_stats": stats,
            "training_rows_with_box": sum(train.values()), "query_images": len(images)}


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--images")
    a = ap.parse_args(argv)
    root = Path(a.root)
    master = pd.read_csv(root / "master_table.csv")
    reports = json.loads((root / "grounded_reports_20240819.json").read_text(encoding="utf-8"))
    if isinstance(reports, dict):
        reports = list(reports.values()) if not reports.get("findings") else [reports]
    k = load_v04a()
    out = counts(master, reports, k)
    if a.images:
        images, _, _ = k.padchest_trainval_queries(master, reports)
        missing = [im["image_id"] for im in images if not (Path(a.images) / im["image_id"]).is_file()]
        out["missing_image_files"] = len(missing)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
