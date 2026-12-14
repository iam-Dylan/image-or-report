"""V08e — generate with CURE, C0 and C1 on V08's evaluation sets, one process per T4 at the same time.

Scope B (author, 2026-10-28; v1, `output/kaggle/v08e/v1/`, ran past its time on Kaggle): N_FRESH 300; PadChest-GR original only
for the 353 side sentences; on PadChest-GR only C1, plus CURE on no_side (models_for). Every (job, model) pair is dealt round-robin
over NPARTS accounts x 2 GPUs; this file is part PART (0 and 1: two Kaggle accounts; the only line that differs). Each GPU holds both
adapters. Workers log to worker_<gpu>.log, not to the kernel log; the parent kills them MAX_MINUTES + 20 min after it started.
The description below is v1's; scope B overrides it where they differ.

Design: the design note §6 and §11 (plan approved by the author 2026-10-26). Generation is V05a's
make_generate (verbatim): prompt `Ground the phrase: {phrase}`, CLAHE 448, greedy, 200 tokens. Every model is NF4 with fp32 compute
(V08p2's load_nf4 on V08p v4's merged CURE); C0 and C1 add V08t's LoRA at step STEPS; CURE is the same model with the adapter disabled.
Sets (jobs()):
- PadChest-GR test (V01a cache rows, V05d's rules): original 1,238; swapped 353 (V05d side_jobs); no_side, the same 353 sentences with
  their side words removed (V08s drop_sides). In-domain and confirmatory: the test set was read while the weakness was found.
- ChestX-Det10 train (`fresh`), never read before: rows built from train.json as V01a builds test rows (present findings, boxes
  normalised by the image size); N_FRESH or a few more rows whose boxes all lie in one image half, whole images in a seed-0 order;
  each as no_side (V05a's phrase), true_side and false_side (V05d side_jobs).
C0 and C1 run every job; CURE only the jobs V05a v5 / V05d v2 have no output for (PadChest-GR no_side, every fresh job).
GPU 0: C0, then half of CURE's jobs; GPU 1: C1, then the other half. A previous version attached as input is resumed (PREV_GLOB).
Writes predictions_<gpu>.jsonl (PadChest-GR sentences: private Kaggle output, never in git), fresh_rows.csv (ChestX-Det10 rows, no
sentences) and run_summary.json (counts, gates, mean union IoU per model, set and variant). The reading is done locally afterwards.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = Path("/kaggle/working/v08e")
CACHE_GLOB = "/kaggle/input/**/v01a/run_summary.json"
CHESTX_JSON_GLOB = "/kaggle/input/**/chestxdet10dataset/**/test.json"
CHESTX_TRAIN_GLOB = "/kaggle/input/**/chestxdet10dataset/**/train.json"
PADCHEST_ROOTS = ("/kaggle/input/padchest-gr-official-test-915-private",
                  "/kaggle/input/datasets/your-kaggle-user/padchest-gr-official-test-915-private")
PADCHEST_IMAGES = "PadChest_GR_8bit_short896"
MERGED_GLOB = "/kaggle/input/**/v08p/merged/config.json"
STEPS = 5000                                      # V08t's arm in use
ADAPTER_GLOB = "/kaggle/input/**/v08t/{arm}/step_{steps}/adapter_config.json"
PREV_GLOB = "/kaggle/input/**/v08e/predictions_*.jsonl"   # a previous version attached as input: its rows are reused
PINS = ["transformers==4.55.4", "peft==0.17.1", "accelerate", "bitsandbytes"]
IMAGE_SIZE, CLAHE_CLIP, CLAHE_TILE = 448, 3.0, (8, 8)
MAX_NEW_TOKENS = 200
N_FRESH, SEED, FRESH_BASE = 300, 0, 100000        # fresh rows; their `sample` starts at FRESH_BASE
ARMS = ("C0", "C1")
PART, NPARTS = 0, 2                               # this account's share of the (job, model) pairs
GPUS = (0, 1)
MAX_MINUTES = 330                                 # per worker; ~2.3 h expected, well under the GPU quota
MIN_PARSE_RATE = 0.90                             # V05a's threshold
MAX_TRUNCATED = 0.01
gates = {}
started = time.time()


class GateFailure(RuntimeError):
    pass


def set_gate(name, passed, detail, raise_on_fail=True):
    gates[name] = {"pass": bool(passed), "detail": str(detail)}
    print(f"[gate] {name}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)
    if not passed and raise_on_fail:
        raise GateFailure(f"{name}: {detail}")


# ------------------------------------------------------------------------------------------ copied from V05d (verbatim)
BOX_PATTERN = re.compile(r"\[([\d\.\s,]+)\]")        # CURE's Evaluate_PadChest-GR_Phrase_Grounding.ipynb, verbatim
ARTICLE = re.compile(r"^(a|an|the)\s+", re.IGNORECASE)


def parse_boxes(text):
    """CURE's parser: every `[a, b, c, d]` is a [cx, cy, w, h] box (normalised); returned as xyxy."""
    boxes = []
    for match in BOX_PATTERN.findall(text or ""):
        try:
            cx, cy, w, h = [float(c.strip()) for c in match.split(",")]
        except ValueError:
            continue
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


def union_iou(boxes_a, boxes_b):
    """CURE's `calculate_bbox_union_iou` for normalised xyxy boxes: IoU of the two unions; degenerate boxes are dropped;
    1.0 when both are empty, 0.0 when one is. Exact for axis-aligned boxes (coordinate compression instead of shapely)."""
    a = [b for b in boxes_a if b[0] < b[2] and b[1] < b[3]]
    b = [b for b in boxes_b if b[0] < b[2] and b[1] < b[3]]
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    xs = np.unique([v for box in a + b for v in (box[0], box[2])])
    ys = np.unique([v for box in a + b for v in (box[1], box[3])])
    cell = (xs[1:] - xs[:-1])[None, :] * (ys[1:] - ys[:-1])[:, None]

    def mask(boxes):
        m = np.zeros(cell.shape, bool)
        for x0, y0, x1, y1 in boxes:
            m[np.searchsorted(ys, y0):np.searchsorted(ys, y1), np.searchsorted(xs, x0):np.searchsorted(xs, x1)] = True
        return m

    ma, mb = mask(a), mask(b)
    inter, union = cell[ma & mb].sum(), cell[ma | mb].sum()
    return float(inter / union)


def phrase_of(row):
    """PadChest-GR: the report sentence verbatim. ChestX-Det10: V01's finding wording without its article, first letter
    capitalised, which equals CURE's VINDRCXR_CLASS_TO_PHRASE for the shared classes ("Pleural effusion", "Pulmonary
    fibrosis", ...) and gives the class name for the others ("Mass", "Nodule", "Fracture")."""
    return row["query"] if row["kind"] == "sentence" else ARTICLE.sub("", str(row["span"])).capitalize()


def query_key(dataset, image_id, query):
    return hashlib.sha256(f"{dataset}|{image_id}|{query}".encode("utf-8")).hexdigest()[:16]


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


def clahe_resize(rgb):
    """Albumentations A.CLAHE (RGB -> LAB, CLAHE on L) then A.Resize(448, 448, cubic), as the CURE test pipeline."""
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return cv2.resize(out, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)


def rgb8(path):
    """FCR correction A1: PadChest-GR `I;16` is divided by 257 (never a min-max normalise)."""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype == np.uint16:
        a = np.rint(a.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = ((a - a.min()) / max(float(a.max() - a.min()), 1e-12) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(a).convert("RGB"))


def image_paths(rows):
    """PadChest-GR and ChestX-Det10 image files, found as V01a finds them; checks the size V01a recorded."""
    from PIL import Image
    pd_dir = next(Path(d) for d in PADCHEST_ROOTS if Path(d, "grounded_reports_20240819.json").is_file())
    pd_images = next((d for d in [pd_dir / PADCHEST_IMAGES] + [Path(x) for x in glob.glob(f"{pd_dir}/**/{PADCHEST_IMAGES}", recursive=True)] if d.is_dir()), pd_dir)
    chestx_dir = Path(sorted(glob.glob(CHESTX_JSON_GLOB, recursive=True))[0]).parent

    def path(ds, iid):
        if ds == "PadChest-GR":
            return pd_images / iid
        for cand in (chestx_dir / "test_data" / iid, chestx_dir / "test_data" / "test_data" / iid):
            if cand.is_file():
                return cand
        return Path(next(iter(glob.glob(f"{chestx_dir}/**/{iid}", recursive=True))))

    first = rows.drop_duplicates(["dataset", "image_id"])
    paths = {(r.dataset, r.image_id): path(r.dataset, r.image_id) for r in first.itertuples(index=False)}
    bad = []
    for r in first.itertuples(index=False):
        with Image.open(paths[(r.dataset, r.image_id)]) as im:
            if im.size != (int(r.width), int(r.height)):
                bad.append(r.image_id)
    set_gate("G_IMAGES", not bad, f"{len(paths)} images; size differs from the V01a cache for {len(bad)}")
    return [str(paths[(r.dataset, r.image_id)]) for r in rows.itertuples(index=False)]


def make_generate(model, processor):
    import torch
    from PIL import Image

    def generate(path, phrase):
        image = Image.fromarray(clahe_resize(rgb8(path)))
        prompt = f"Ground the phrase: {phrase}"
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new = out[0][inputs["input_ids"].shape[-1]:]
        text = processor.decode(new, skip_special_tokens=True).strip()
        return prompt, text, int(new.shape[0])
    return generate


# ------------------------------------------------------------------------------------------ copied from V01a (verbatim)
CHESTX_NAMES = {"Atelectasis": "atelectasis", "Calcification": "calcification", "Consolidation": "consolidation",
                "Effusion": "pleural effusion", "Emphysema": "emphysema", "Fibrosis": "pulmonary fibrosis",
                "Fracture": "a fracture", "Mass": "a mass", "Nodule": "a nodule", "Pneumothorax": "pneumothorax"}


def norm_boxes(boxes, width, height):
    """Pixel boxes -> [x1, y1, x2, y2] in [0, 1], clipped."""
    out = []
    for x1, y1, x2, y2 in boxes:
        b = [min(max(x1 / width, 0.0), 1.0), min(max(y1 / height, 0.0), 1.0),
             min(max(x2 / width, 0.0), 1.0), min(max(y2 / height, 0.0), 1.0)]
        if b[2] > b[0] and b[3] > b[1]:
            out.append(b)
    return out


# ------------------------------------------------------------------------------------------ copied from V08s (verbatim)
SIDE_DROP = re.compile(r"\b(left|right)(-sided)?\b\s*", re.IGNORECASE)


def drop_sides(text):
    """The phrase without its side words ('left', 'right', 'left-sided'); spaces tidied, first letter kept upper case if it was."""
    out = re.sub(r"\s+([,;.])", r"\1", re.sub(r"\s{2,}", " ", SIDE_DROP.sub("", text))).strip()
    return out[:1].upper() + out[1:] if text[:1].isupper() else out


# ------------------------------------------------------------------------------------------ copied from V08p (verbatim)
def free_gpus():
    """Drop unreachable models (PEFT wrappers hold reference cycles, so `del` alone does not free them); GiB still allocated per GPU."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return {i: round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


# ------------------------------------------------------------------------------------------ copied from V08p2 (verbatim)
def load_nf4(path, device):
    """V08p's load_merged(path, "nf4") on GPU `device`; also whether embed_tokens and lm_head are separate tensors."""
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForImageTextToText.from_pretrained(path, attn_implementation="eager", quantization_config=q,
                                                        torch_dtype=torch.float32, device_map={"": device})
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    untied = emb.data_ptr() != head.data_ptr() and not torch.equal(emb[:1000].float().cpu(), head[:1000].float().cpu())
    return model.eval(), untied


# ------------------------------------------------------------------------------------------ V08e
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


def pick_fresh(rows, n=N_FRESH, seed=SEED):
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


def jobs(pg, fresh):
    """[(set, variant, row, phrase)]: fresh rows first (the main test), then the 353 PadChest-GR side sentences in three variants."""
    out = [("fresh", "no_side", r, p) for r, p in select_jobs(fresh)]
    out += [("fresh", v, r, p) for r, v, p in side_jobs(fresh)]
    for r, _, p in side_jobs(pg):
        out += [("PadChest-GR", "original", r, phrase_of(r)), ("PadChest-GR", "swapped", r, p),
                ("PadChest-GR", "no_side", r, drop_sides(phrase_of(r)))]
    return out


def models_for(job_set, variant):
    """Every model on the fresh rows; on PadChest-GR C1, and CURE only where V05a v5 / V05d v2 (fp32) have no output (no_side)."""
    if job_set == "fresh":
        return ["C0", "C1", "CURE"]
    return ["C1", "CURE"] if variant == "no_side" else ["C1"]


def queues(all_jobs, part=PART):
    """GPU -> [job dict]: this part's (job, model) pairs, dealt round-robin over NPARTS x len(GPUS) GPUs."""
    pairs = [dict(j, model=m) for j in all_jobs for m in models_for(j["set"], j["variant"])]
    n = NPARTS * len(GPUS)
    return {g: pairs[part * len(GPUS) + g::n] for g in GPUS}


def job_key(job):
    return job["model"], job["set"], int(job["sample"]), job["variant"]


def fresh_path(chestx_dir, name):
    for cand in (chestx_dir / "train_data" / "train-old" / name, chestx_dir / "train_data" / name,
                 chestx_dir / "train_data" / "train_data" / name):
        if cand.is_file():
            return cand
    found = glob.glob(f"{chestx_dir}/train_data/**/{name}", recursive=True)
    return Path(found[0]) if found else None


def iou_table(records, boxes_of):
    """Mean union IoU (no box -> 0) and parse rate per (model, set, variant)."""
    import pandas as pd
    d = pd.DataFrame([{"model": r["model"], "set": r["set"], "variant": r["variant"],
                       "iou": union_iou(boxes_of[(r["set"], int(r["sample"]))], parse_boxes(r["raw_prediction"])),
                       "parsed": bool(parse_boxes(r["raw_prediction"]))} for r in records if not r["error"]])
    if d.empty:
        return []
    return d.groupby(["model", "set", "variant"]).agg(n=("iou", "size"), iou=("iou", "mean"), parsed=("parsed", "mean")).reset_index().to_dict("records")


def worker(gpu):
    """Run queue_<gpu>.json on the one visible GPU; writes predictions_<gpu>.jsonl and worker_<gpu>.json."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor
    res = {"gpu": gpu, "n_error": 0, "n_skipped": 0, "n_reused": 0}
    try:
        queue = json.loads((OUT / f"queue_{gpu}.json").read_text())
        done = {}
        for f in sorted(glob.glob(PREV_GLOB, recursive=True)):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if not rec["error"]:
                    done[job_key(rec)] = rec
        merged_dir = Path(sorted(glob.glob(MERGED_GLOB, recursive=True))[0]).parent
        processor = AutoProcessor.from_pretrained(merged_dir)
        processor.tokenizer.padding_side = "left"
        model, res["untied"] = load_nf4(merged_dir, 0)
        (OUT / f"loaded_{gpu}").write_text("1")
        adapters = {a: Path(sorted(glob.glob(ADAPTER_GLOB.format(arm=a, steps=STEPS), recursive=True))[0]).parent for a in ARMS}
        peft = PeftModel.from_pretrained(model, str(adapters[ARMS[0]]), adapter_name=ARMS[0])
        for a in ARMS[1:]:
            peft.load_adapter(str(adapters[a]), adapter_name=a)
        peft.eval()
        res["adapters"] = {a: str(p) for a, p in adapters.items()}
        generate = make_generate(peft, processor)
        with (OUT / f"predictions_p{PART}_{gpu}.jsonl").open("w", encoding="utf-8") as stream:
            for n, job in enumerate(queue, 1):
                if job_key(job) in done:
                    stream.write(json.dumps(done[job_key(job)]) + "\n")
                    res["n_reused"] += 1
                    continue
                if (time.time() - started) / 60 > MAX_MINUTES:
                    res["n_skipped"] += 1
                    continue
                try:
                    if job["model"] == "CURE":
                        with peft.disable_adapter():
                            prompt, text, n_new = generate(job["path"], job["phrase"])
                    else:
                        peft.set_adapter(job["model"])
                        prompt, text, n_new = generate(job["path"], job["phrase"])
                except Exception as e:  # noqa: BLE001 -- one failed row must not lose the run; it is counted
                    res["n_error"] += 1
                    prompt, text, n_new = f"Ground the phrase: {job['phrase']}", "", -1
                    print(f"[v08e {gpu}] {job_key(job)}: {type(e).__name__}: {e}", flush=True)
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        free_gpus()
                rec = {"model": job["model"], "set": job["set"], "sample": int(job["sample"]), "variant": job["variant"],
                       "key": job["key"], "phrase": job["phrase"], "prompt": prompt, "raw_prediction": text, "n_new_tokens": n_new,
                       "truncated": n_new >= MAX_NEW_TOKENS, "error": n_new < 0}
                stream.write(json.dumps(rec) + "\n")
                if n % 25 == 0:
                    stream.flush()
                    print(f"[v08e {gpu}] {n}/{len(queue)} {(time.time() - started) / 60:.1f} min", flush=True)
        res["status"] = "COMPLETE" if not res["n_skipped"] else "PARTIAL"
    except Exception as e:  # noqa: BLE001 -- reported to run() through worker_<gpu>.json
        res["status"] = "ERROR"
        res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    res["minutes"] = (time.time() - started) / 60
    (OUT / f"worker_{gpu}.json").write_text(json.dumps(res, indent=2, default=str))


def run():
    import pandas as pd
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"status": "ERROR", "steps": STEPS, "n_fresh_target": N_FRESH, "seed": SEED}
    try:
        caches = sorted(glob.glob(CACHE_GLOB, recursive=True))
        trains = sorted(glob.glob(CHESTX_TRAIN_GLOB, recursive=True))
        merged = sorted(glob.glob(MERGED_GLOB, recursive=True))
        adapters = {a: sorted(glob.glob(ADAPTER_GLOB.format(arm=a, steps=STEPS), recursive=True)) for a in ARMS}
        set_gate("G_INPUTS", bool(caches and trains and merged) and all(adapters.values()),
                 f"V01a {caches[:1]}, train.json {trains[:1]}, merged {merged[:1]}, adapters {adapters}")
        pg = test_rows(Path(caches[0]).parent)
        pg = pg[pg.dataset.eq("PadChest-GR")].reset_index(drop=True)
        pg["path"] = image_paths(pg)
        chestx_dir = Path(trains[0]).parent
        items = json.loads(Path(trains[0]).read_text(encoding="utf-8"))
        paths = {str(i["file_name"]): fresh_path(chestx_dir, str(i["file_name"])) for i in items}
        set_gate("G_FRESH_IMAGES", all(paths.values()), f"{sum(p is not None for p in paths.values())}/{len(paths)} train images found")

        def size_of(name):
            with Image.open(paths[name]) as im:
                return im.size
        all_rows = fresh_rows(items, size_of)
        unknown = sorted({str(s) for i in items for s in i.get("syms", []) if str(s) not in CHESTX_NAMES})
        fresh = pick_fresh(all_rows)
        fresh["path"] = [str(paths[k]) for k in fresh.image_id]
        fresh.drop(columns="path").to_csv(OUT / "fresh_rows.csv", index=False)
        summary["fresh"] = {"train_images": len(items), "rows": int(len(all_rows)), "unknown_classes": unknown,
                            "unilateral_rows": int(sum(box_half(json.loads(b)) is not None for b in all_rows.boxes_norm)),
                            "picked_rows": int(len(fresh)), "picked_images": int(fresh.image_id.nunique())}
        all_jobs = [{"set": s, "variant": v, "sample": int(r["sample"]), "path": r["path"], "phrase": p,
                     "key": query_key(r["dataset"], r["image_id"], r["query"])} for s, v, r, p in jobs(pg, fresh)]
        counts = pd.Series([f"{j['set']}/{j['variant']}" for j in all_jobs]).value_counts().to_dict()
        summary["jobs"] = counts
        set_gate("G_JOBS", counts.get("PadChest-GR/original") == counts.get("PadChest-GR/swapped") == 353
                 and counts.get("PadChest-GR/no_side") == 353 and len(fresh) >= N_FRESH
                 and counts.get("fresh/no_side") == counts.get("fresh/true_side") == counts.get("fresh/false_side") == len(fresh), counts)
        qs = queues(all_jobs)
        for g, q in qs.items():
            (OUT / f"queue_{g}.json").write_text(json.dumps(q))
        summary["queue_sizes"] = {g: len(q) for g, q in qs.items()}
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
        import torch
        set_gate("G_GPU", torch.cuda.device_count() >= len(GPUS), f"{torch.cuda.device_count()} GPUs")
        procs = []
        for g in GPUS:
            env = {**os.environ, "V08E_WORKER": str(g), "CUDA_VISIBLE_DEVICES": str(g)}
            log = (OUT / f"worker_{g}.log").open("w")          # v1's kernel log stalled for hours; workers never write to it
            procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve())], env=env, stdout=log, stderr=subprocess.STDOUT))
            while not (OUT / f"loaded_{g}").exists() and procs[-1].poll() is None:   # one model load at a time (CPU memory)
                time.sleep(10)
        deadline = started + (MAX_MINUTES + 20) * 60
        while any(p.poll() is None for p in procs) and time.time() < deadline:
            time.sleep(600)
            for g in GPUS:
                tail = [x for x in (OUT / f"worker_{g}.log").read_text(errors="replace").splitlines() if x.startswith("[v08e")][-1:]
                print(f"{(time.time() - started) / 60:.0f} min {tail}", flush=True)
        for p in procs:
            if p.poll() is None:
                p.kill()
        workers = {g: (json.loads((OUT / f"worker_{g}.json").read_text()) if (OUT / f"worker_{g}.json").exists()
                       else {"status": "ERROR", "error": "no worker summary"}) for g in GPUS}
        summary["workers"] = workers
        records = [json.loads(x) for f in sorted(OUT.glob("predictions_*.jsonl"))
                   for x in f.read_text(encoding="utf-8").splitlines()]
        boxes_of = {("PadChest-GR", int(r["sample"])): json.loads(r["boxes_norm"]) for _, r in pg.iterrows()}
        boxes_of.update({("fresh", int(r["sample"])): json.loads(r["boxes_norm"]) for _, r in fresh.iterrows()})
        summary["iou"] = iou_table(records, boxes_of)
        n_err = sum(r["error"] for r in records)
        n_trunc = sum(r["truncated"] for r in records)
        parse_rate = float(np.mean([bool(parse_boxes(r["raw_prediction"])) for r in records])) if records else float("nan")
        summary.update({"n_records": len(records), "n_error": n_err, "parse_rate": parse_rate})
        for g, w in workers.items():
            set_gate(f"G_WORKER_{g}", w.get("status") in ("COMPLETE", "PARTIAL"), f"{w.get('status')} {w.get('error', '')}", raise_on_fail=False)
            set_gate(f"G_MERGE_{g}", bool(w.get("untied")), "embed_tokens and lm_head are separate trained tensors", raise_on_fail=False)
        set_gate("G_NO_ERRORS", n_err == 0, f"{n_err} rows failed", raise_on_fail=False)
        set_gate("G_TRUNCATION", n_trunc <= MAX_TRUNCATED * max(len(records), 1), f"{n_trunc} outputs hit {MAX_NEW_TOKENS} tokens",
                 raise_on_fail=False)
        set_gate("G_PARSE", parse_rate >= MIN_PARSE_RATE, f"parsed >= 1 box for {parse_rate:.3f} of {len(records)}", raise_on_fail=False)
        skipped = any(w.get("status") == "PARTIAL" for w in workers.values())
        summary["status"] = "GATE_FAIL" if not all(g["pass"] for g in gates.values()) else "PARTIAL" if skipped else "COMPLETE"
    except GateFailure as e:
        summary["status"] = "GATE_FAIL"
        summary["error"] = str(e)
    except Exception as e:  # noqa: BLE001 -- keep what was measured
        summary["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    summary["gates"] = gates
    summary["runtime_min"] = (time.time() - started) / 60
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not os.environ.get("V08E_SKIP_RUN"):
    if os.environ.get("V08E_WORKER"):
        worker(int(os.environ["V08E_WORKER"]))
    else:
        run()
