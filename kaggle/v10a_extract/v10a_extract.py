"""V10a — frozen-LMM signal cache for V08e's evaluation rows (V10, the design note).

A copy of V06a (itself V04a / V01a) except for the queries and their inputs: the extraction code is AST-identical, so V10b can
merge this cache after V01a's and V04a's. Queries, each the decoder's wording of a query CURE answered in V08e v1:
- PadChest-GR test: the 353 side sentences of V05d's rule with their side words removed (V08s drop_sides; variant `no_side`);
  query = span = that sentence;
- ChestX-Det10 train (`fresh`): V08e v1's 800 rows (fresh_rows / pick_fresh, N_FRESH 800, seed 0, so `sample` matches V08e's), as
  V01's template without a side ("There is a nodule.", `no_side`) and with the true or false side ("There is a right nodule.",
  `true_side`, `false_side`, V06a's wording); boxes in pixels from train.json, normalised by run() as for every ChestX-Det10 row.
Every row records `variant` and `src_sample` (V01a test row index for PadChest-GR, V08e's fresh `sample` for ChestX-Det10).
Needs HF_TOKEN (gated HAI-DEF) and 2 x T4, as V01a.
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEED = 20261020
MODEL_ID = "google/medgemma-4b-it"       # MedGemma 1 (no grounding training); 1.5 is a later comparison
MODEL_REVISION = None                    # optional HF commit after the 2025-07-09 fix; the hash used is recorded
PINS = ["transformers==4.53.2", "accelerate>=0.30"]
OUT = "/kaggle/working/v10a"
TIME_BUDGET_MIN = 680            # Kaggle stops at 12 h; extraction stops early and marks the cache PARTIAL (650 in v2; deviation 001)
RESUME_GLOB = "/kaggle/input/**/v10a/run_summary.json"   # a previous (PARTIAL) V10a cache to continue from
CHESTX_TRAIN_GLOB = "/kaggle/input/**/chestxdet10dataset/**/train.json"
N_FRESH, FRESH_SEED, FRESH_BASE = 800, 0, 100000          # V08e v1's fresh rows (its N_FRESH, SEED, FRESH_BASE)
V01A_GLOB = "/kaggle/input/**/v01a/run_summary.json"     # the V01a cache whose test rows are probed
RESUME_KEYS = ("dataset", "image_id", "image_idx", "finding", "query", "present", "boxes_px")
SHARD = 500                      # samples per NPZ shard
COMP = "vinbigdata-chest-xray-abnormalities-detection"
COMP_ROOTS = (f"/kaggle/input/{COMP}", f"/kaggle/input/competitions/{COMP}")   # Kaggle moved mounts in 2026
CHESTX_JSON_GLOB = "/kaggle/input/**/chestxdet10dataset/**/test.json"
PADCHEST_ROOTS = ("/kaggle/input/padchest-gr-official-test-915-private",
                  "/kaggle/input/datasets/your-kaggle-user/padchest-gr-official-test-915-private")   # V01a's test images
PADCHEST_IMAGES = "PadChest_GR_8bit_short896"
PADCHEST_TEST_IMAGES = 915
N_VINDR_ABNORMAL = 1500          # images with >= 2-reader boxes for at least one named finding
N_VINDR_NORMAL = 1500            # images every reader marked "No finding"
N_ABSENT = 2                     # absent-finding queries sampled per image
QUERY = "There is {}."
PROMPT = "Consider the following finding in this chest X-ray: {}"
SYSTEM = "You are an expert radiologist."
DICOM_EXTRAS = ["pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg"]

# Query wording per source class. "Other lesion" has no wording and is never queried.
VINDR_NAMES = {"Aortic enlargement": "aortic enlargement", "Atelectasis": "atelectasis", "Calcification": "calcification",
               "Cardiomegaly": "cardiomegaly", "Consolidation": "consolidation", "ILD": "interstitial lung disease",
               "Infiltration": "infiltration", "Lung Opacity": "lung opacity", "Nodule/Mass": "a nodule or mass",
               "Pleural effusion": "pleural effusion", "Pleural thickening": "pleural thickening",
               "Pneumothorax": "pneumothorax", "Pulmonary fibrosis": "pulmonary fibrosis"}
NO_FINDING = "No finding"
CHESTX_NAMES = {"Atelectasis": "atelectasis", "Calcification": "calcification", "Consolidation": "consolidation",
                "Effusion": "pleural effusion", "Emphysema": "emphysema", "Fibrosis": "pulmonary fibrosis",
                "Fracture": "a fracture", "Mass": "a mass", "Nodule": "a nodule", "Pneumothorax": "pneumothorax"}
PADCHEST_LABELS = {"atelectasis": "atelectasis", "cardiomegaly": "cardiomegaly", "consolidation": "consolidation",
                   "infiltrates": "infiltrates", "nodule": "a nodule", "pleural effusion": "pleural effusion",
                   "pneumothorax": "pneumothorax", "rib fracture": "a rib fracture"}
# A test label is SEEN when it names something the head was trained on (VinBigData's 13 queried findings),
# matched conservatively on these stems; a sentence is UNSEEN only when none of its labels is seen.
# Frozen with the design (section 4); never edited after V01b runs.
SEEN_KEYWORDS = ("atelecta", "calcif", "cardiomegal", "consolidat", "interstitial", "infiltrat", "opacit", "densit",
                 "nodul", "mass", "effusion", "pleural thickening", "pneumothorax", "fibro", "aortic", "alveolar",
                 "costophrenic", "cardiac")
# An UNSEEN sentence is FIXED-position when any label names a structure with a fixed place on the film (spine,
# hila, diaphragm, retrocardiac space, neck, bones, lines and devices); otherwise VARIABLE. Frozen with section 4.
FIXED_POSITION_KEYWORDS = ("scolio", "kypho", "vertebr", "spine", "spinal", "hilar", "hilum", "hemidiaphragm", "diaphragm",
                           "hernia", "goiter", "goitre", "tube", "catheter", "device", "pacemaker", "osteopenia",
                           "osteoporo", "sternotomy", "suture", "nipple", "mediastin", "trache", "azygo", "clavic")


def seen_from_labels(labels):
    """True when any label contains a seen stem; an empty label list counts as seen (unknown, conservative)."""
    labels = [str(x).lower() for x in labels if str(x).strip()]
    if not labels:
        return True
    return any(k in lab for lab in labels for k in SEEN_KEYWORDS)


def position_from_labels(labels):
    """'seen' | 'fixed' | 'variable' (section 4): the primary of V01 reads the unseen variable-position class."""
    if seen_from_labels(labels):
        return "seen"
    labels = [str(x).lower() for x in labels]
    return "fixed" if any(k in lab for lab in labels for k in FIXED_POSITION_KEYWORDS) else "variable"


def find_subsequence(ids, sub):
    """Last start index of `sub` inside `ids`, or -1."""
    n, m = len(ids), len(sub)
    if m == 0 or m > n:
        return -1
    for s in range(n - m, -1, -1):
        if list(ids[s:s + m]) == list(sub):
            return s
    return -1


def normalize_rows(raw, eps=1e-12):
    """raw [..., n_img] attention rows (softmax slices over the image tokens) -> (rows / mass, mass [...])."""
    raw = np.asarray(raw, np.float32)
    mass = raw.sum(axis=-1)
    return raw / np.maximum(mass, eps)[..., None], mass


def image_feature_tensor(out):
    """transformers 4.x returns the projected tensor; 5.x returns an output object with `.pooler_output`."""
    return getattr(out, "pooler_output", out)


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def merge_reader_boxes(boxes, readers, iou_thr=0.4, min_readers=2):
    """Consensus WBF without scores (verbatim from cxrwhere.datasets): greedy clusters, keep clusters marked by
    >= min_readers readers, coordinates = mean of the cluster; union of all boxes when no cluster qualifies."""
    order = np.argsort([-box_area(b) for b in boxes])
    clusters = []
    for i in order:
        b, r = boxes[i], readers[i]
        for cb, cr in clusters:
            mean = np.mean(cb, axis=0).tolist()
            if r not in cr and iou(mean, b) >= iou_thr:
                cb.append(b)
                cr.add(r)
                break
        else:
            clusters.append(([b], {r}))
    kept = [np.mean(cb, axis=0).tolist() for cb, cr in clusters if len(cr) >= min_readers]
    if kept:
        return kept, "consensus_wbf"
    return [list(map(float, b)) for b in boxes], "union_fallback"


def norm_boxes(boxes, width, height):
    """Pixel boxes -> [x1, y1, x2, y2] in [0, 1], clipped."""
    out = []
    for x1, y1, x2, y2 in boxes:
        b = [min(max(x1 / width, 0.0), 1.0), min(max(y1 / height, 0.0), 1.0),
             min(max(x2 / width, 0.0), 1.0), min(max(y2 / height, 0.0), 1.0)]
        if b[2] > b[0] and b[3] > b[1]:
            out.append(b)
    return out


# ------------------------------------------------------------------------------------------ query building
def sample_row(dataset, role, image_id, patient_id, finding, span, present, boxes, labels, kind):
    """One cache row. kind: 'template' (query = QUERY.format(span)) or 'sentence' (query = span, a real sentence).
    present: 1 present, 0 absent, -1 present but not localizable (box-less abnormal sentence)."""
    labels = list(labels)
    return {"dataset": dataset, "role": role, "image_id": image_id, "patient_id": patient_id, "finding": finding,
            "query": QUERY.format(span) if kind == "template" else span, "span": span, "kind": kind,
            "present": int(present), "boxes_px": json.dumps(boxes), "labels": "|".join(labels),
            "seen": seen_from_labels(labels), "position": position_from_labels(labels)}


def vindr_queries(train, n_abnormal=N_VINDR_ABNORMAL, n_normal=N_VINDR_NORMAL, n_absent=N_ABSENT, seed=SEED):
    """train.csv rows -> (image rows, sample rows). Positive = >= 2 of 3 readers mark the class (consensus WBF
    boxes, DICOM pixels, normalized later); exactly one reader = neither present nor absent (never queried);
    absent = no reader marked it. Normal images = every row "No finding"."""
    rng = random.Random(seed)
    images, samples = [], []
    by_image = {k: g for k, g in train.groupby("image_id", sort=True)}
    normals = sorted(k for k, g in by_image.items() if (g.class_name == NO_FINDING).all())
    abnormal = []
    for k, g in by_image.items():
        if k in normals:
            continue
        pos = {}
        excluded = set()
        for class_name, c in g[g.class_name != NO_FINDING].groupby("class_name"):
            if class_name not in VINDR_NAMES:
                continue
            if c.rad_id.nunique() < 2:
                excluded.add(class_name)
                continue
            raw = c[["x_min", "y_min", "x_max", "y_max"]].to_numpy(float)
            ok = np.isfinite(raw).all(axis=1)
            boxes, _ = merge_reader_boxes(raw[ok].tolist(), c.rad_id.astype(str).to_numpy()[ok].tolist())
            pos[class_name] = boxes
        if pos:
            abnormal.append((k, pos, excluded))
    rng.shuffle(abnormal)
    rng.shuffle(normals)
    for k, pos, excluded in abnormal[:n_abnormal]:
        images.append({"image_id": k, "patient_id": k, "dataset": "VinBigData", "role": "train"})
        for class_name, boxes in sorted(pos.items()):
            samples.append(sample_row("VinBigData", "train", k, k, class_name, VINDR_NAMES[class_name], 1, boxes,
                                      [VINDR_NAMES[class_name]], "template"))
        absent = [c for c in VINDR_NAMES if c not in pos and c not in excluded]
        for class_name in rng.sample(absent, min(n_absent, len(absent))):
            samples.append(sample_row("VinBigData", "train", k, k, class_name, VINDR_NAMES[class_name], 0, [],
                                      [VINDR_NAMES[class_name]], "template"))
    for k in normals[:n_normal]:
        images.append({"image_id": k, "patient_id": k, "dataset": "VinBigData", "role": "train"})
        for class_name in rng.sample(sorted(VINDR_NAMES), n_absent):
            samples.append(sample_row("VinBigData", "train", k, k, class_name, VINDR_NAMES[class_name], 0, [],
                                      [VINDR_NAMES[class_name]], "template"))
    return images, samples


def chestx_queries(items, n_absent=N_ABSENT, seed=SEED):
    """ChestX-Det10 test.json items -> (image rows, sample rows); boxes in image pixels."""
    rng = random.Random(seed)
    images, samples = [], []
    for item in items:
        k = str(item["file_name"])
        images.append({"image_id": k, "patient_id": k, "dataset": "ChestX-Det10", "role": "test"})
        grouped = {}
        for finding, box in zip(item.get("syms", []), item.get("boxes", [])):
            grouped.setdefault(str(finding), []).append([float(v) for v in box])
        for finding, boxes in sorted(grouped.items()):
            samples.append(sample_row("ChestX-Det10", "test", k, k, finding, CHESTX_NAMES[finding], 1, boxes,
                                      [CHESTX_NAMES[finding]], "template"))
        absent = [f for f in CHESTX_NAMES if f not in grouped]
        for finding in rng.sample(absent, min(n_absent, len(absent))):
            samples.append(sample_row("ChestX-Det10", "test", k, k, finding, CHESTX_NAMES[finding], 0, [],
                                      [CHESTX_NAMES[finding]], "template"))
    return images, samples


def padchest_queries(labels, master, reports, n_absent=N_ABSENT, seed=SEED):
    """Official PadChest-GR test (915 images of master_table split == test):
    - every abnormal finding of grounded_reports_20240819.json (schema: {ImageID, findings: [{abnormal, labels,
      sentence_en, boxes}]}; boxes normalized [x1, y1, x2, y2]) as one sample with the real sentence as query:
      present = 1 when boxed (localizable), -1 when box-less (present, not localizable);
    - template queries on BOTH sides of the 8 classification labels (present without box, absent), so the presence
      AUROC compares template with template.
    Returns (images, samples, stats)."""
    rng = random.Random(seed)
    test = master[master["split"].astype(str).str.lower().eq("test")] if "split" in master else master
    patient = test.drop_duplicates("ImageID").set_index("ImageID")["PatientID"].astype(str).to_dict()
    test_ids = set(patient)
    images, samples = [], []
    for _, row in labels.iterrows():
        k = str(row["ImageID"])
        images.append({"image_id": k, "patient_id": patient.get(k, k), "dataset": "PadChest-GR", "role": "test"})
        present = [c for c in PADCHEST_LABELS if c in row and float(row[c]) == 1.0]
        absent = [c for c in PADCHEST_LABELS if c in row and float(row[c]) == 0.0]
        for c in present + rng.sample(absent, min(n_absent, len(absent))):
            samples.append(sample_row("PadChest-GR", "test", k, patient.get(k, k), c, PADCHEST_LABELS[c],
                                      int(c in present), [], [c], "template"))
    stats = {"test_images": len(test_ids), "images_with_report": 0, "sentences": 0, "boxed": 0}
    gid = 0
    for entry in reports:
        k = str(entry.get("ImageID", ""))
        if k not in test_ids:
            continue
        stats["images_with_report"] += 1
        for f in entry.get("findings") or []:
            if not isinstance(f, dict) or f.get("abnormal") is not True:
                continue
            text = str(f.get("sentence_en", "")).strip()
            if not text:
                continue
            boxes = [list(map(float, b)) for b in (f.get("boxes") or [])]
            labs = f.get("labels") or []
            labs = [labs] if isinstance(labs, str) else [str(x) for x in labs]
            samples.append(sample_row("PadChest-GR", "test", k, patient.get(k, k), "g{0:04d}".format(gid), text,
                                      1 if boxes else -1, boxes, labs, "sentence"))
            gid += 1
            stats["sentences"] += 1
            stats["boxed"] += bool(boxes)
    return images, samples, stats


def padchest_trainval_queries(master, reports):
    """V04: PadChest-GR images whose master_table split is not test -> (images, samples, stats). A patient is held out
    (all their sentences are test rows) when any abnormal sentence of any of their images has an unseen label or no
    label, or when they also have an official test image; the other patients' sentences are training rows. Held-out
    images come first."""
    split = master["split"].astype(str).str.lower()
    test_patients = set(master.loc[split.eq("test"), "PatientID"].astype(str))
    patient = master[~split.eq("test")].drop_duplicates("ImageID").set_index("ImageID")["PatientID"].astype(str).to_dict()
    findings = {}
    for entry in reports:
        k = str(entry.get("ImageID", ""))
        if k not in patient:
            continue
        rows = findings.setdefault(k, [])
        for f in entry.get("findings") or []:
            if not isinstance(f, dict) or f.get("abnormal") is not True:
                continue
            text = str(f.get("sentence_en", "")).strip()
            if not text:
                continue
            labs = f.get("labels") or []
            labs = [labs] if isinstance(labs, str) else [str(x) for x in labs]
            rows.append((text, [list(map(float, b)) for b in (f.get("boxes") or [])], labs))
    unseen = {patient[k] for k, rows in findings.items() for _, _, labs in rows
              if not [x for x in labs if x.strip()] or not seen_from_labels(labs)}
    shared = set(patient.values()) & test_patients
    held = unseen | shared
    images, samples = [], []
    stats = {"trainval_images": len(patient), "images_with_report": len(findings), "sentences": 0, "boxed": 0,
             "patients": len(set(patient.values())), "held_out_patients": len(held), "held_out_unseen": len(unseen),
             "held_out_shared_with_test": len(shared), "train_patients": len(set(patient.values()) - held)}
    gid = 0
    for k in sorted(findings, key=lambda x: (patient[x] not in held, x)):
        role = "test" if patient[k] in held else "train"
        if not findings[k]:
            continue
        images.append({"image_id": k, "patient_id": patient[k], "dataset": "PadChest-GR", "role": role})
        for text, boxes, labs in findings[k]:
            samples.append(sample_row("PadChest-GR", role, k, patient[k], "v{0:05d}".format(gid), text,
                                      1 if boxes else -1, boxes, labs, "sentence"))
            gid += 1
            stats["sentences"] += 1
            stats["boxed"] += bool(boxes)
    return images, samples, stats


# ------------------------------------------------------------------------------------------ V06 probe queries (V05a / V05d, verbatim)
SIDE_WORD = re.compile(r"\b(left|right)\b", re.IGNORECASE)
BILATERAL = re.compile(r"\bbilateral|\bboth\b|bibasal|biapical", re.IGNORECASE)
ARTICLE = re.compile(r"^(a|an|the)\s+", re.IGNORECASE)


def phrase_of(row):
    """PadChest-GR: the report sentence verbatim. ChestX-Det10: V01's finding wording without its article, first letter
    capitalised, which equals CURE's VINDRCXR_CLASS_TO_PHRASE for the shared classes ("Pleural effusion", "Pulmonary
    fibrosis", ...) and gives the class name for the others ("Mass", "Nodule", "Fracture")."""
    return row["query"] if row["kind"] == "sentence" else ARTICLE.sub("", str(row["span"])).capitalize()


def test_rows(cache_dir):
    """V01 test rows in the cache's row order; `sample` is the row index V01b's load_cache gives them."""
    import pandas as pd
    rows = pd.concat([pd.read_csv(f) for f in sorted(Path(cache_dir).glob("shard_*.csv"))], ignore_index=True)
    rows["sample"] = np.arange(len(rows))
    return rows[~rows.role.eq("train")].reset_index(drop=True)


def select_jobs(rows):
    """[(row, phrase)]: the rows with reference boxes (CURE's PG protocol), PadChest-GR sentences first, then ChestX-Det10."""
    keep = rows[rows.present.eq(1) & ((rows.kind == "sentence") | (rows.dataset == "ChestX-Det10"))]
    return [(r, phrase_of(r)) for _, r in keep.iterrows()]


def box_half(boxes):
    """'imgL' / 'imgR' when every box lies in that half of the image (image left = patient right), else None."""
    if not boxes:
        return None
    return "imgL" if max(b[2] for b in boxes) <= 0.5 else "imgR" if min(b[0] for b in boxes) >= 0.5 else None

def swap_sides(text):
    """left <-> right, keeping each word's capitalisation."""
    flip = {"left": "right", "right": "left"}
    return SIDE_WORD.sub(lambda m: (lambda w: w.capitalize() if m.group(0)[0].isupper() else w)(flip[m.group(0).lower()]), text)

def side_jobs(rows):
    """[(row, variant, phrase)] for the probe; see the module docstring."""
    jobs = []
    for r, phrase in select_jobs(rows):
        half = box_half(json.loads(r["boxes_norm"]))
        if half is None:
            continue
        true_side = "right" if half == "imgL" else "left"
        if r["dataset"] == "PadChest-GR":
            words = {w.lower() for w in SIDE_WORD.findall(phrase)}
            if words == {true_side} and not BILATERAL.search(phrase):
                jobs.append((r, "swapped", swap_sides(phrase)))
        else:
            false_side = "left" if true_side == "right" else "right"
            low = phrase[0].lower() + phrase[1:]
            jobs.append((r, "true_side", f"{true_side.capitalize()} {low}"))
            jobs.append((r, "false_side", f"{false_side.capitalize()} {low}"))
    return jobs

def with_side(span, side):
    """V01 finding wording with a side: "a nodule" -> "a right nodule", "pleural effusion" -> "right pleural effusion"."""
    m = ARTICLE.match(span)
    return f"{m.group(0)}{side} {span[m.end():]}" if m else f"{side} {span}"


# ------------------------------------------------------------------------------------------ copied from V08s / V08e v1 (verbatim)
SIDE_DROP = re.compile(r"\b(left|right)(-sided)?\b\s*", re.IGNORECASE)


def drop_sides(text):
    """The phrase without its side words ('left', 'right', 'left-sided'); spaces tidied, first letter kept upper case if it was."""
    out = re.sub(r"\s+([,;.])", r"\1", re.sub(r"\s{2,}", " ", SIDE_DROP.sub("", text))).strip()
    return out[:1].upper() + out[1:] if text[:1].isupper() else out


def fresh_rows(items, size_of):
    """ChestX-Det10 train.json items -> rows in the V01a cache's schema, as V01a's chestx_queries (present findings only, boxes
    grouped per finding) with boxes normalised by the image size (norm_boxes); classes outside CHESTX_NAMES are left out.
    Items in file-name order; `sample` counts from FRESH_BASE so it never clashes with a test row."""
    import pandas as pd
    out = []
    for item in sorted(items, key=lambda x: str(x["file_name"])):
        k = str(item["file_name"])
        grouped = {}
        for finding, box in zip(item.get("syms", []), item.get("boxes", [])):
            grouped.setdefault(str(finding), []).append([float(v) for v in box])
        for finding, boxes in sorted(grouped.items()):
            if finding not in CHESTX_NAMES:
                continue
            w, h = size_of(k)
            out.append({"dataset": "ChestX-Det10", "role": "fresh", "image_id": k, "patient_id": k, "finding": finding,
                        "query": CHESTX_NAMES[finding], "span": CHESTX_NAMES[finding], "kind": "template", "present": 1,
                        "boxes_norm": json.dumps(norm_boxes(boxes, w, h)), "width": w, "height": h})
    d = pd.DataFrame(out)
    d["sample"] = FRESH_BASE + np.arange(len(d))
    return d


def pick_fresh(rows, n=N_FRESH, seed=FRESH_SEED):
    """Rows whose boxes all lie in one image half, whole images in a seed-fixed order until at least n rows."""
    import pandas as pd
    uni = rows[[box_half(json.loads(b)) is not None for b in rows.boxes_norm]]
    by_image = {k: g for k, g in uni.groupby("image_id")}
    order = sorted(by_image)
    random.Random(seed).shuffle(order)
    keep, total = [], 0
    for k in order:
        if total >= n:
            break
        keep.append(by_image[k])
        total += len(by_image[k])
    return pd.concat(keep).sort_values("sample") if keep else uni.iloc[:0]


def fresh_path(chestx_dir, name):
    for cand in (chestx_dir / "train_data" / "train-old" / name, chestx_dir / "train_data" / name,
                 chestx_dir / "train_data" / "train_data" / name):
        if cand.is_file():
            return cand
    found = glob.glob(f"{chestx_dir}/train_data/**/{name}", recursive=True)
    return Path(found[0]) if found else None


# ------------------------------------------------------------------------------------------ V10a
def pixel_boxes(items):
    """{(file_name, finding): [pixel boxes]} grouped as fresh_rows groups them."""
    out = {}
    for item in items:
        for finding, box in zip(item.get("syms", []), item.get("boxes", [])):
            out.setdefault((str(item["file_name"]), str(finding)), []).append([float(v) for v in box])
    return out


def sample_of(r, variant, query, span, kind, boxes_px):
    return {"dataset": r["dataset"], "role": r["role"], "image_id": r["image_id"], "patient_id": r["patient_id"],
            "finding": r["finding"], "query": query, "span": span, "kind": kind, "present": 1, "boxes_px": boxes_px,
            "labels": r["labels"], "seen": r["seen"], "position": r["position"], "variant": variant, "src_sample": int(r["sample"])}


def v10_queries(pg, fresh, px):
    """(V01a test rows of PadChest-GR, V08e's fresh rows, pixel_boxes) -> (image rows, sample rows); see the module docstring."""
    samples = []
    for r, _, _ in side_jobs(pg):
        q = drop_sides(phrase_of(r))
        samples.append(sample_of(r, "no_side", q, q, "sentence", r["boxes_px"]))
    fresh = fresh.assign(labels=fresh["query"], seen=True, position="seen")
    for _, r in fresh.iterrows():
        samples.append(sample_of(r, "no_side", QUERY.format(r["span"]), str(r["span"]), "template",
                                 json.dumps(px[(r["image_id"], r["finding"])])))
    for r, variant, phrase in side_jobs(fresh):
        span = with_side(str(r["span"]), phrase.split(" ", 1)[0].lower())
        samples.append(sample_of(r, variant, QUERY.format(span), span, "template", json.dumps(px[(r["image_id"], r["finding"])])))
    images, seen_images = [], set()
    for s in samples:
        if s["image_id"] not in seen_images:
            seen_images.add(s["image_id"])
            images.append({k: s[k] for k in ("image_id", "patient_id", "dataset", "role")})
    return images, samples


# ------------------------------------------------------------------------------------------ images
def read_dicom_rgb(path):
    """VinBigData DICOM -> 8-bit RGB PIL (VOI LUT, MONOCHROME1 inverted, min-max; the cxrwhere recipe)."""
    from PIL import Image
    import pydicom
    try:
        from pydicom.pixels import apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    ds = pydicom.dcmread(path)
    try:
        arr = ds.pixel_array
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + DICOM_EXTRAS, check=False)
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array
    arr = apply_voi_lut(arr, ds).astype(np.float64)
    if str(ds.PhotometricInterpretation).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    arr -= arr.min()
    arr = np.rint(arr / arr.max() * 255) if arr.max() > 0 else np.zeros_like(arr)
    return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")


def open_rgb(path):
    """PNG/JPG -> RGB PIL; 16-bit inputs (PadChest I;16) are min-max rescaled instead of clipped."""
    from PIL import Image
    with Image.open(path) as im:
        if im.mode in ("L", "RGB"):
            return im.convert("RGB")
        arr = np.asarray(im).astype(np.float64)
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
    return Image.fromarray(np.rint(arr).astype(np.uint8)).convert("RGB")


# ------------------------------------------------------------------------------------------ model
class Extractor:
    def __init__(self, token, model_id=MODEL_ID, revision=MODEL_REVISION):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
        n = torch.cuda.device_count()
        if n < 2:
            raise RuntimeError(f"V01a needs 2 GPUs for fp32 MedGemma, found {n}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, token=token, revision=revision, torch_dtype=torch.float32, device_map="auto",
            attn_implementation="eager", max_memory={i: "14GiB" for i in range(n)}).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, token=token, revision=revision)
        self.tok = self.processor.tokenizer
        self.image_token_id = getattr(self.model.config, "image_token_index", None) or getattr(self.model.config, "image_token_id", None)
        self.versions = {"transformers": transformers.__version__, "torch": torch.__version__,
                         "model_commit": getattr(self.model.config, "_commit_hash", None)}

    def positions(self, inputs, span, query):
        """Image token positions (token_type_ids == 1) and the span token positions (the finding wording; the whole
        query when the span is not found as a token subsequence)."""
        ids = inputs["input_ids"][0].tolist()
        if "token_type_ids" in inputs:
            img = [i for i, t in enumerate(inputs["token_type_ids"][0].tolist()) if t == 1]
        else:
            img = [i for i, t in enumerate(ids) if t == self.image_token_id]
        for text in (span, " " + span, query, " " + query):
            sub = self.tok.encode(text, add_special_tokens=False)
            q = find_subsequence(ids, sub)
            if q >= 0:
                return img, list(range(q, q + len(sub)))
        return img, []

    def inputs_for(self, img, query):
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT.format(query)}]}]
        return self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                  return_tensors="pt")

    def image_features(self, inputs):
        """Projected image tokens [n_img, D] the LLM receives (once per image)."""
        import torch
        with torch.inference_mode():
            fn = getattr(self.model, "get_image_features", None) or self.model.model.get_image_features
            vis = image_feature_tensor(fn(pixel_values=inputs["pixel_values"].to(self.model.device)))
            return (vis[0] if vis.dim() == 3 else vis).float().cpu().numpy()

    def run(self, inputs, span, query):
        """-> attention [L, H, n_img] (span mean, renormalised), last-token attention [L, H, n_img] (renormalised),
        mass [L, H] (share of the span-mean softmax on the image tokens), span embedding [D]; None when the
        span tokens are not found."""
        import torch
        img_pos, s_pos = self.positions(inputs, span, query)
        if not img_pos or not s_pos:
            return None
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs, output_attentions=True, use_cache=False)
            rows = torch.stack([a[0][:, s_pos][:, :, img_pos].float().cpu() for a in out.attentions])   # [L, H, n_span, n_img]
            emb = self.model.get_input_embeddings()(inputs["input_ids"][0, s_pos]).float().mean(dim=0).cpu().numpy()
        rows = rows.numpy()
        att, mass = normalize_rows(rows.mean(axis=2))
        last, _ = normalize_rows(rows[:, :, -1])
        return att, last, mass, emb


# ------------------------------------------------------------------------------------------ cache
def adopt_previous(prev_dir, out, sdf, keys=RESUME_KEYS):
    """Deviation 001: copy a previous run's shards and vision files into `out` and check that its rows are exactly the
    first rows of `sdf` (same ordered sample list). -> (rows to skip, shards, vision files, previous summary, image_idx
    that already have vision features, so a run that stopped inside an image does not store that image twice)."""
    import pandas as pd
    prev_dir, out = Path(prev_dir), Path(out)
    prev = json.loads((prev_dir / "run_summary.json").read_text())
    csvs = sorted(prev_dir.glob("shard_*.csv"))
    rows = pd.concat([pd.read_csv(f, dtype=str) for f in csvs], ignore_index=True) if csvs else pd.DataFrame(columns=list(keys))
    n = len(rows)
    head = sdf[list(keys)].head(n).astype(str).reset_index(drop=True)
    if n > len(sdf) or not head.equals(rows[list(keys)].reset_index(drop=True)):
        raise RuntimeError(f"G_RESUME: the {n} previous rows are not the first rows of this sample list")
    vision = sorted(prev_dir.glob("vision_*.npz"))
    have = set()
    for f in vision:
        with np.load(f) as z:
            have |= set(int(i) for i in z["image_idx"])
    for f in csvs + [c.with_suffix(".npz") for c in csvs] + vision:
        shutil.copy2(f, out / f.name)
    return n, len(csvs), len(vision), prev, have


def write_vision(out, k, vis_buf):
    """vision_{k}.npz: image_idx [m] int64, vis [m, G*G, D] float16, at most SHARD images per file."""
    idx = sorted(vis_buf)
    np.savez(Path(out) / f"vision_{k:03d}.npz", image_idx=np.asarray(idx, np.int64), vis=np.stack([vis_buf[i] for i in idx]))


def write_shard(out, name, attn, attn_last, mass, qemb, rows):
    """attn, attn_last [n, L, H, G, G] float16, mass [n, L, H] float32, qemb [n, D] float16, rows (with image_idx)."""
    import pandas as pd
    np.savez(Path(out) / f"{name}.npz", attn=np.asarray(attn, np.float16), attn_last=np.asarray(attn_last, np.float16),
             mass=np.asarray(mass, np.float32), qemb=np.asarray(qemb, np.float16))
    pd.DataFrame(rows).to_csv(Path(out) / f"{name}.csv", index=False)


def run(prepare=None):
    import pandas as pd
    started = time.time()
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    gates, log = {}, []

    def gate(name, ok, detail=""):
        gates[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        return bool(ok)

    p = prepare() if prepare else prepare_kaggle()
    images, samples = [], []
    for name in p["queries"]:
        im, sm = p["queries"][name]
        images += im
        samples += sm
    img_df = pd.DataFrame(images).drop_duplicates("image_id").reset_index(drop=True)
    img_df["image_idx"] = np.arange(len(img_df))
    idx = img_df.set_index("image_id")["image_idx"].to_dict()
    sdf = pd.DataFrame(samples)
    sdf["image_idx"] = sdf.image_id.map(idx)
    gate("G_QUERIES", len(sdf) > 0 and sdf.image_idx.notna().all(), f"images={len(img_df)} samples={len(sdf)}")
    st = (sdf.dataset + "/" + sdf.variant).value_counts().to_dict()
    gate("G_JOBS", len(st) == 4 and sdf.src_sample.notna().all(), json.dumps(st))
    # order: PadChest-GR, ChestX-Det10, VinBigData, so a partial run still holds both test sets
    order = {"PadChest-GR": 0, "ChestX-Det10": 1, "VinBigData": 2}
    sdf["order"] = sdf.dataset.map(order)
    sdf = sdf.sort_values(["order", "image_idx"]).reset_index(drop=True)
    vis_buf, vis_i, shard_i, buf_a, buf_l, buf_m, buf_q, buf_rows, grid, dims = {}, 0, 0, [], [], [], [], [], None, None
    n_fail, status, current, img, w, h = 0, "COMPLETE", None, None, None, None
    skip, resumed, have_vis = 0, None, set()
    if p.get("previous"):
        skip, shard_i, vis_i, prev, have_vis = adopt_previous(p["previous"], out, sdf)
        n_fail, dims = int(prev.get("n_fail", 0)), prev.get("dims")
        if "G_GRID" in prev.get("gates", {}):
            gates["G_GRID"] = prev["gates"]["G_GRID"]
        resumed = {"from": str(p["previous"]), "status": prev.get("status"), "rows": skip, "shards": shard_i, "vision_files": vis_i}
        gate("G_RESUME", True, f"{skip} rows, {shard_i} shards, {vis_i} vision files from {p['previous']}")
    else:
        print("[v01a] no previous cache attached: extracting from the first sample", flush=True)
    ext = p["extractor"]()                     # after the resume check, so a CPU run already verifies G_RESUME
    for i, row in sdf.iterrows():
        if i < skip:
            continue
        if (time.time() - started) / 60 > TIME_BUDGET_MIN:
            status = "PARTIAL"
            break
        inputs = None
        if row.image_idx != current:
            current = row.image_idx
            img = p["open_image"](row.dataset, row.image_id)
            w, h = img.size
            inputs = ext.inputs_for(img, row.query)
            if int(row.image_idx) not in have_vis:
                vis_buf[int(row.image_idx)] = ext.image_features(inputs).astype(np.float16)
            if len(vis_buf) >= SHARD:
                write_vision(out, vis_i, vis_buf)
                vis_i, vis_buf = vis_i + 1, {}
        res = ext.run(inputs if inputs is not None else ext.inputs_for(img, row.query), row.span, row.query)
        if res is None:
            n_fail += 1
            continue
        att, last, mass, emb = res
        n_img = att.shape[-1]
        g = int(round(n_img ** 0.5))
        if grid is None:
            grid, dims = g, {"layers": int(att.shape[0]), "heads": int(att.shape[1]), "grid": g, "d": int(emb.shape[0])}
            gate("G_GRID", g * g == n_img, f"image tokens={n_img} grid={g} layers={dims['layers']} heads={dims['heads']} d={dims['d']}")
        boxes = json.loads(row.boxes_px)
        nb = boxes if row.dataset == "PadChest-GR" else norm_boxes(boxes, w, h)
        r = dict(row)
        r["boxes_norm"] = json.dumps(nb)
        r["width"], r["height"] = w, h
        buf_a.append(att.reshape(att.shape[0], att.shape[1], g, g))
        buf_l.append(last.reshape(last.shape[0], last.shape[1], g, g))
        buf_m.append(mass)
        buf_q.append(emb)
        buf_rows.append(r)
        if len(buf_rows) >= SHARD:
            write_shard(out, f"shard_{shard_i:03d}", buf_a, buf_l, buf_m, buf_q, buf_rows)
            shard_i += 1
            buf_a, buf_l, buf_m, buf_q, buf_rows = [], [], [], [], []
            log.append({"minute": (time.time() - started) / 60, "done": int(i) + 1})
            print(f"[v10a] {i + 1}/{len(sdf)} samples at {log[-1]['minute']:.1f} min", flush=True)
    if buf_rows:
        write_shard(out, f"shard_{shard_i:03d}", buf_a, buf_l, buf_m, buf_q, buf_rows)
        shard_i += 1
    if vis_buf:
        write_vision(out, vis_i, vis_buf)
        vis_i += 1
    img_df.to_csv(out / "images.csv", index=False)
    n_done = int(sum(len(pd.read_csv(f)) for f in out.glob("shard_*.csv")))
    masses = []
    for f in sorted(out.glob("shard_*.npz")):
        with np.load(f) as z:
            masses.append(z["mass"])
    gate("G_TOKENS", n_fail <= 0.01 * len(sdf), f"span tokens not located for {n_fail}/{len(sdf)} samples")
    gate("G_COMPLETE", status == "COMPLETE", f"{n_done}/{len(sdf)} samples in {(time.time() - started) / 60:.1f} min")
    summary = {"status": status, "model": MODEL_ID, "revision": MODEL_REVISION, "versions": getattr(ext, "versions", None),
               "dims": dims, "n_images": len(img_df), "n_samples": int(len(sdf)), "n_done": n_done, "n_fail": n_fail,
               "shards": shard_i, "vision_files": vis_i, "gates": gates, "per_variant": st,
               "per_dataset": sdf.groupby(["dataset", "present"]).size().unstack(fill_value=0).to_dict(),
               "mean_image_mass_per_layer": np.concatenate(masses).mean(axis=(0, 2)).tolist() if masses else None,
               "runtime_min": (time.time() - started) / 60, "time_budget_min": TIME_BUDGET_MIN, "resumed": resumed, "seed": SEED, "query_template": QUERY, "prompt": PROMPT,
               "seen_keywords": list(SEEN_KEYWORDS), "fixed_position_keywords": list(FIXED_POSITION_KEYWORDS)}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def prepare_kaggle():
    from PIL import Image
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PINS, check=False)
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        print(f"[v10a] HF_TOKEN not readable: {e}", flush=True)
    caches = sorted(glob.glob(V01A_GLOB, recursive=True))
    print(f"[v10a] V01a caches: {caches}", flush=True)
    rows = test_rows(Path(caches[0]).parent)
    train_json = Path(sorted(glob.glob(CHESTX_TRAIN_GLOB, recursive=True))[0])
    chestx_dir = train_json.parent
    items = json.loads(train_json.read_text(encoding="utf-8"))
    paths = {str(i["file_name"]): fresh_path(chestx_dir, str(i["file_name"])) for i in items}

    def size_of(name):
        with Image.open(paths[name]) as im:
            return im.size
    fresh = pick_fresh(fresh_rows(items, size_of))
    images, samples = v10_queries(rows[rows.dataset.eq("PadChest-GR")], fresh, pixel_boxes(items))
    pd_dir = next(Path(d) for d in PADCHEST_ROOTS if Path(d, "grounded_reports_20240819.json").is_file())
    pd_images = next((d for d in [pd_dir / PADCHEST_IMAGES] + [Path(x) for x in glob.glob(f"{pd_dir}/**/{PADCHEST_IMAGES}", recursive=True)] if d.is_dir()), pd_dir)

    def open_image(dataset, image_id):
        return open_rgb(paths[image_id] if dataset == "ChestX-Det10" else pd_images / image_id)

    previous = sorted(glob.glob(RESUME_GLOB, recursive=True))
    return {"queries": {"v10": (images, samples)}, "open_image": open_image, "extractor": lambda: Extractor(token),
            "previous": str(Path(previous[0]).parent) if previous else None}


if __name__ == "__main__" and not os.environ.get("V10A_SKIP_RUN"):
    run()
