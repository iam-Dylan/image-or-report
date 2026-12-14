"""V13: the side-swap probe on MAIRA-2, a second box-writing model (the design note).

Inference only. The rows and phrases of V05a v5 and V05d v2 (CURE), built by V05d's code: PadChest-GR test, the 1,238 sentences with
boxes as written and the 353 single-side sentences swapped; ChestX-Det10 test, every query with boxes without a side word and the 593
unilateral queries with the true and the false side word. MAIRA-2 (`microsoft/maira-2`, pinned revision) through its model card's
phrase-grounding call, greedy, 150 new tokens, NF4 with fp16 compute (CURE was read in NF4 in V08e), one copy per T4; boxes are on
MAIRA-2's cropped image and are mapped back with the processor's adjust_box_for_original_image_size. transformers 4.51.3 (MAIRA-2's
remote code is tested below 4.52) is installed apart and put first on the workers' PYTHONPATH.
Needs the Kaggle secret HF_TOKEN with MAIRA-2's terms accepted: run from the editor. Writes predictions_<gpu>.jsonl (PadChest-GR
sentences: private Kaggle output, never in git) and run_summary.json. Records carry `method`, `sample`, `variant` and normalised xyxy
`boxes`, the fields scripts/v06_compare.py reads.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = Path("/kaggle/working/v13")
CACHE_GLOB = "/kaggle/input/**/v01a/run_summary.json"
CHESTX_JSON_GLOB = "/kaggle/input/**/chestxdet10dataset/**/test.json"
PADCHEST_ROOTS = ("/kaggle/input/padchest-gr-official-test-915-private",
                  "/kaggle/input/datasets/your-kaggle-user/padchest-gr-official-test-915-private")
PADCHEST_IMAGES = "PadChest_GR_8bit_short896"
PREV_GLOB = "/kaggle/input/**/v13/predictions_*.jsonl"   # a previous version attached as input: its rows are reused
PINS = ["tokenizers==0.21.4", "huggingface_hub>=0.34,<1.0", "accelerate==1.10.1", "bitsandbytes", "sentencepiece", "protobuf"]
REPO, REVISION, TRANSFORMERS = "microsoft/maira-2", "795a2b1cd4a310624b4e3d14b5a23e41fd273deb", "4.51.3"
MAX_NEW_TOKENS = 150                              # MAIRA-2's model card
GPUS = (0, 1)
MAX_MINUTES = 680                                 # per worker; Kaggle stops at 12 h, a PARTIAL run is resumed from PREV_GLOB
MIN_PARSE_RATE = 0.90                             # V05a's threshold, recorded only
MAX_TRUNCATED = 0.01
N_UNILATERAL_CHESTX = 593                         # V05d v2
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


# ------------------------------------------------------------------------------------------ copied from V08p (verbatim)
def free_gpus():
    """Drop unreachable models (PEFT wrappers hold reference cycles, so `del` alone does not free them); GiB still allocated per GPU."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return {i: round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


# ------------------------------------------------------------------------------------------ MAIRA-2 output
def maira_boxes(prediction, width, height, adjust):
    """MAIRA-2's parsed output (a string, or a list of (text, boxes or None)) -> normalised xyxy on the original image."""
    if isinstance(prediction, str):
        return []
    out = []
    for item in prediction:
        for box in (item[1] or []) if isinstance(item, (tuple, list)) and len(item) > 1 else []:
            out.append([float(v) for v in adjust(box, width, height)])
    return out


def call_adjust(processor):
    """processor.adjust_box_for_original_image_size as f(box, width, height), whatever the order of its parameters."""
    fn = processor.adjust_box_for_original_image_size
    names = list(inspect.signature(fn).parameters)
    box_name = next(n for n in names if "box" in n)
    w_name = next(n for n in names if "width" in n)
    h_name = next(n for n in names if "height" in n)
    return lambda box, w, h: fn(**{box_name: box, w_name: w, h_name: h}), names


def hf_token():
    """The Kaggle secret HF_TOKEN (API launches have never read it: run from the editor)."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001 -- reported by G_HF_TOKEN
        print(f"[v13] HF_TOKEN not readable: {e}", flush=True)
        return None


# ------------------------------------------------------------------------------------------ V13
def jobs(rows):
    """[(set, variant, row, phrase)]: V05a's rows (PadChest-GR as written, ChestX-Det10 without a side word), then V05d's probe."""
    out = [(r["dataset"], "original" if r["dataset"] == "PadChest-GR" else "no_side", r, p) for r, p in select_jobs(rows)]
    out += [(r["dataset"], v, r, p) for r, v, p in side_jobs(rows)]
    return out


def queues(all_jobs):
    """GPU -> [job dict], dealt in turn."""
    return {g: [dict(j, method="maira2") for j in all_jobs[i::len(GPUS)]] for i, g in enumerate(GPUS)}


def job_key(job):
    return job["set"], int(job["sample"]), job["variant"]


def load(token):
    """NF4 on the one visible GPU with fp16 compute (MAIRA-2's Vicuna-7B), the model card's remote code."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REVISION, token=token, quantization_config=q, torch_dtype=torch.float16,
                                                 device_map={"": 0}, trust_remote_code=True).eval()
    processor = AutoProcessor.from_pretrained(REPO, revision=REVISION, token=token, trust_remote_code=True)
    return model, processor


def make_generate(model, processor):
    """f(path, phrase, width, height) -> (raw text, boxes as normalised xyxy on the original image, new tokens)."""
    import torch
    from PIL import Image
    adjust = call_adjust(processor)[0]

    def generate(path, phrase, width, height):
        image = Image.fromarray(rgb8(path))
        inputs = processor.format_and_preprocess_phrase_grounding_input(frontal_image=image, phrase=phrase, return_tensors="pt")
        inputs = {k: (v.to(model.device, torch.float16) if v.is_floating_point() else v.to(model.device)) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
        new = out[0][inputs["input_ids"].shape[-1]:]
        text = processor.decode(new, skip_special_tokens=True).lstrip()
        try:
            boxes = maira_boxes(processor.convert_output_to_plaintext_or_grounded_sequence(text), width, height, adjust)
        except AssertionError:                      # CURE's run_maira2_inference keeps such rows as parsing errors
            boxes = []
        return text, boxes, int(new.shape[0])
    return generate


def iou_table(records, boxes_of):
    """Mean union IoU (no box -> 0) and parse rate per (set, variant)."""
    import pandas as pd
    d = pd.DataFrame([{"set": r["set"], "variant": r["variant"], "iou": union_iou(boxes_of[int(r["sample"])], r["boxes"]),
                       "parsed": bool(r["boxes"])} for r in records if not r["error"]])
    if d.empty:
        return []
    return d.groupby(["set", "variant"]).agg(n=("iou", "size"), iou=("iou", "mean"), parsed=("parsed", "mean")).reset_index().to_dict("records")


def worker(gpu):
    """Run queue_<gpu>.json on the one visible GPU; writes predictions_<gpu>.jsonl and worker_<gpu>.json."""
    import torch
    import transformers
    res = {"gpu": gpu, "n_error": 0, "n_skipped": 0, "n_reused": 0, "transformers": transformers.__version__}
    try:
        queue = json.loads((OUT / f"queue_{gpu}.json").read_text())
        done = {}
        for f in sorted(glob.glob(PREV_GLOB, recursive=True)):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if not rec["error"]:
                    done[job_key(rec)] = rec
        model, processor = load(os.environ.get("HF_TOKEN"))
        res["adjust_signature"] = call_adjust(processor)[1]
        (OUT / f"loaded_{gpu}").write_text("1")
        res["gib_after_load"] = round(torch.cuda.memory_allocated(0) / 2**30, 2)
        generate = make_generate(model, processor)
        with (OUT / f"predictions_{gpu}.jsonl").open("w", encoding="utf-8") as stream:
            for n, job in enumerate(queue, 1):
                if job_key(job) in done:
                    stream.write(json.dumps(done[job_key(job)]) + "\n")
                    res["n_reused"] += 1
                    continue
                if (time.time() - started) / 60 > MAX_MINUTES:
                    res["n_skipped"] += 1
                    continue
                t0 = time.time()
                try:
                    text, boxes, n_new = generate(job["path"], job["phrase"], job["width"], job["height"])
                except Exception as e:  # noqa: BLE001 -- one failed row must not lose the run; it is counted
                    res["n_error"] += 1
                    text, boxes, n_new = "", [], -1
                    print(f"[v13 {gpu}] {job_key(job)}: {type(e).__name__}: {e}", flush=True)
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        free_gpus()
                rec = {"method": "maira2", "set": job["set"], "sample": int(job["sample"]), "variant": job["variant"], "key": job["key"],
                       "phrase": job["phrase"], "raw_prediction": text, "boxes": boxes, "n_new_tokens": n_new,
                       "seconds": round(time.time() - t0, 2), "truncated": n_new >= MAX_NEW_TOKENS, "error": n_new < 0}
                stream.write(json.dumps(rec) + "\n")
                if n % 25 == 0:
                    stream.flush()
                    print(f"[v13 {gpu}] {n}/{len(queue)} {(time.time() - started) / 60:.1f} min", flush=True)
        res["status"] = "COMPLETE" if not res["n_skipped"] else "PARTIAL"
    except Exception as e:  # noqa: BLE001 -- reported to run() through worker_<gpu>.json
        res["status"] = "ERROR"
        res["error"] = f"{type(e).__name__}: {str(e)[:800]}"
    res["minutes"] = (time.time() - started) / 60
    (OUT / f"worker_{gpu}.json").write_text(json.dumps(res, indent=2, default=str))


def run():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"status": "ERROR", "repo": REPO, "revision": REVISION, "transformers": TRANSFORMERS}
    try:
        token = hf_token()
        set_gate("G_HF_TOKEN", bool(token), "Kaggle secret HF_TOKEN read" if token else "not readable: run from the editor with HF_TOKEN")
        caches = sorted(glob.glob(CACHE_GLOB, recursive=True))
        set_gate("G_INPUTS", bool(caches), f"V01a {caches[:1]}")
        rows = test_rows(Path(caches[0]).parent)
        rows["path"] = image_paths(rows)
        all_jobs = [{"set": s, "variant": v, "sample": int(r["sample"]), "path": r["path"], "phrase": p,
                     "width": int(r["width"]), "height": int(r["height"]),
                     "key": query_key(r["dataset"], r["image_id"], r["query"])} for s, v, r, p in jobs(rows)]
        counts = pd.Series([f"{j['set']}/{j['variant']}" for j in all_jobs]).value_counts().to_dict()
        summary["jobs"] = counts
        set_gate("G_JOBS", counts.get("PadChest-GR/original") == 1238 and counts.get("PadChest-GR/swapped") == 353
                 and counts.get("ChestX-Det10/true_side") == counts.get("ChestX-Det10/false_side") == N_UNILATERAL_CHESTX
                 and counts.get("ChestX-Det10/no_side", 0) >= N_UNILATERAL_CHESTX and len(counts) == 5, counts)
        qs = queues(all_jobs)
        for g, q in qs.items():
            (OUT / f"queue_{g}.json").write_text(json.dumps(q))
        summary["queue_sizes"] = {g: len(q) for g, q in qs.items()}
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
        target = f"/kaggle/tmp/transformers_{TRANSFORMERS}"
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", target, f"transformers=={TRANSFORMERS}"])
        import torch
        set_gate("G_GPU", torch.cuda.device_count() >= len(GPUS), f"{torch.cuda.device_count()} GPUs")
        procs = []
        for g in GPUS:
            env = {**os.environ, "V13_WORKER": str(g), "CUDA_VISIBLE_DEVICES": str(g), "HF_TOKEN": token,
                   "PYTHONPATH": os.pathsep.join([target] + [p for p in [os.environ.get("PYTHONPATH")] if p])}
            procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve())], env=env))
            while not (OUT / f"loaded_{g}").exists() and procs[-1].poll() is None:   # one model load at a time (CPU memory)
                time.sleep(10)
        for p in procs:
            p.wait()
        workers = {g: (json.loads((OUT / f"worker_{g}.json").read_text()) if (OUT / f"worker_{g}.json").exists()
                       else {"status": "ERROR", "error": "no worker summary"}) for g in GPUS}
        summary["workers"] = workers
        records = [json.loads(x) for g in GPUS if (OUT / f"predictions_{g}.jsonl").exists()
                   for x in (OUT / f"predictions_{g}.jsonl").read_text(encoding="utf-8").splitlines()]
        boxes_of = {int(r["sample"]): json.loads(r["boxes_norm"]) for _, r in rows.iterrows()}
        summary["iou"] = iou_table(records, boxes_of)
        summary["n_records"] = len(records)
        for g, w in workers.items():
            set_gate(f"G_WORKER_{g}", w.get("status") in ("COMPLETE", "PARTIAL"), f"{w.get('status')} {w.get('error', '')}", raise_on_fail=False)
        n_err, n_trunc = sum(r["error"] for r in records), sum(r["truncated"] for r in records)
        rate = float(np.mean([bool(r["boxes"]) for r in records])) if records else float("nan")
        set_gate("G_NO_ERRORS", n_err == 0, f"{n_err} of {len(records)} rows failed", raise_on_fail=False)
        set_gate("G_TRUNCATION", n_trunc <= MAX_TRUNCATED * max(len(records), 1), f"{n_trunc} hit the token limit", raise_on_fail=False)
        set_gate("G_PARSE", rate >= MIN_PARSE_RATE, f">= 1 box for {rate:.3f} of {len(records)}", raise_on_fail=False)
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


if __name__ == "__main__" and not os.environ.get("V13_SKIP_RUN"):
    if os.environ.get("V13_WORKER"):
        worker(int(os.environ["V13_WORKER"]))
    else:
        run()
