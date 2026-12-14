"""V05a — CURE phrase grounding re-run on the V01 test rows (a published model, no training).

Design: the design note. CURE (Messina et al., CVPR 2026, github.com/PabloMessina/CURE,
commit 9365333) is a LoRA adapter on google/medgemma-4b-it. This kernel reads the V01a cache's row tables only and runs
CURE's own phrase-grounding protocol (phrases that have reference boxes) on two sets: the 1,238 boxed PadChest-GR test
sentences (the paper's PG test, for reproduction) and the 966 boxed ChestX-Det10 test rows (a set CURE never saw).
Per row it runs CURE exactly as `scripts/eval_phrase_grounding.py` does: prompt `Ground the phrase: {phrase}`, one image,
greedy decoding, image preprocessing = CLAHE (clip 3.0, tile 8x8) then cubic resize to 448x448 (the `pil_with_augmentations`
test pipeline, written with cv2). Raw model text is saved; boxes are parsed with CURE's parser (`parse_boxes`).
No failure analysis here: it is written after the outputs have been read.
Stage 1 (ONLY_REPRO = True, version 1) runs PadChest-GR only; stage 2 sets it False and runs everything. Rows of a previous version attached as input are reused, and no new
job starts after MAX_MINUTES (status PARTIAL).
Local dtype choice: T4 has no bf16 and Gemma-3 overflows fp16, so the default is the fp32 base on 2 GPUs plus the adapter
(CURE ran NF4 + bf16); `V05A_LOAD=nf4` switches to NF4 + fp16 compute. G_REPRO compares the micro union-IoU on the boxed
PadChest-GR sentences with the paper's 0.453; the gate is recorded after inference, so the predictions are never lost.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/v05a")
CACHE_GLOB = "/kaggle/input/**/v01a/run_summary.json"
CHESTX_JSON_GLOB = "/kaggle/input/**/chestxdet10dataset/**/test.json"
PADCHEST_ROOTS = ("/kaggle/input/padchest-gr-official-test-915-private",
                  "/kaggle/input/datasets/your-kaggle-user/padchest-gr-official-test-915-private")
PADCHEST_IMAGES = "PadChest_GR_8bit_short896"
BASE_ID, ADAPTER_ID = "google/medgemma-4b-it", "pamessina/medgemma-4b-it-cure"
CURE_COMMIT = "9365333856c0534af0cb05cb4291ce48dd95bb1d"
PINS = ["transformers==4.55.4", "peft==0.17.1", "accelerate", "bitsandbytes"]
IMAGE_SIZE, CLAHE_CLIP, CLAHE_TILE = 448, 3.0, (8, 8)
MAX_NEW_TOKENS = 200
PREV_GLOB = "/kaggle/input/**/v05a/predictions.jsonl"   # a previous version attached as input: its rows are reused
MAX_MINUTES = 690                                       # Kaggle stops at 12 h; jobs left after this are skipped (PARTIAL)
# CURE Table 2, PadChest-GR micro IoU 0.453 +- 0.006 on the same 1,238 un-augmented test sentences (checked 2026-10-25).
# Same rows, so the gap is implementation (precision, image files, checkpoint), not sampling. The tolerance is a quarter
# of the gap to the nearest reference on these rows, the label box prior (0.329): a reproduction within it is still
# clearly the published model. Approved by the author 2026-10-25, frozen in configs/v05_frozen.json.
PAPER_IOU_PADCHEST, REPRO_TOL = 0.453, 0.03
ONLY_REPRO = False        # stage 1: the 1,238 boxed PadChest-GR sentences only; set False for stage 2 (the editor sets no env)
MIN_PARSE_RATE = 0.90                            # of boxed PadChest-GR sentences with >= 1 parsed box
MAX_TRUNCATED = 0.01                             # share of outputs allowed to hit MAX_NEW_TOKENS
DRY_RUN = False
gates = {}
started = time.time()


class GateFailure(RuntimeError):
    pass


def set_gate(name, passed, detail, raise_on_fail=True):
    gates[name] = {"pass": bool(passed), "detail": str(detail)}
    print(f"[gate] {name}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)
    if not passed and raise_on_fail:
        raise GateFailure(f"{name}: {detail}")


# ------------------------------------------------------------------------------------------ pure functions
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


def micro_iou(records, rows):
    """Mean union-IoU over the PadChest-GR sentences that have boxes (the paper's PG test: 1,238 instances), and the share
    of them with at least one parsed box."""
    by_sample = rows.set_index("sample")
    ious, parsed = [], 0
    for rec in records:
        r = by_sample.loc[rec["sample"]]
        if r.dataset != "PadChest-GR" or r.present != 1:
            continue
        pred = parse_boxes(rec["raw_prediction"])
        parsed += bool(pred)
        ious.append(union_iou(json.loads(r.boxes_norm) if isinstance(r.boxes_norm, str) else r.boxes_norm, pred))
    return (float(np.mean(ious)) if ious else float("nan")), len(ious), (parsed / len(ious) if ious else float("nan"))


# ------------------------------------------------------------------------------------------ Kaggle side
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


def hf_token():
    """The Kaggle secret HF_TOKEN (HAI-DEF accepted for google/medgemma-4b-it), as V01a reads it."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001 -- reported by G_HF_TOKEN
        print(f"[v05a] HF_TOKEN not readable: {e}", flush=True)
        return None


def load_cure(token):
    """Base + CURE adapter. The adapter also saves full `embed_tokens` and `lm_head` (modules_to_save, 2.84 GB file); PEFT
    deep-copies both modules (2 x 671M parameters, ~5 GiB in fp32) on the device of the originals, so GPU 0 holds at most
    7 GiB of the base (v2 ran out of memory there with device_map="auto"), and the adapter file is read on the CPU."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import PeftModel
    from peft.utils.other import ModulesToSaveWrapper
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    mode = os.environ.get("V05A_LOAD", "fp32")
    need = 1 if mode == "nf4" else 2                     # fp32 4B weights (~16 GB) do not fit one 15 GB T4
    set_gate("G_GPU", torch.cuda.device_count() >= need, f"{torch.cuda.device_count()} GPUs, load={mode} needs {need}")
    if mode == "nf4":
        kwargs = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                                            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16),
                  "torch_dtype": torch.float16}
    else:
        kwargs = {"torch_dtype": torch.float32, "max_memory": {0: "7GiB", 1: "13GiB"}}
    base = AutoModelForImageTextToText.from_pretrained(BASE_ID, device_map="auto", token=token, **kwargs)
    model = PeftModel.from_pretrained(base, ADAPTER_ID, token=token, torch_device="cpu").eval()
    processor = AutoProcessor.from_pretrained(BASE_ID, token=token)
    processor.tokenizer.padding_side = "left"
    saved = [m for m in model.modules() if isinstance(m, ModulesToSaveWrapper)]
    changed = [not torch.equal(m.original_module.weight, m.modules_to_save["default"].weight) for m in saved]
    n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default"))
    memory = {i: round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}
    set_gate("G_ADAPTER", len(saved) == 2 and all(changed) and n_lora > 0,
             f"{ADAPTER_ID} load={mode}: {len(saved)} saved modules (trained weights differ: {changed}), {n_lora} LoRA layers, GiB per GPU {memory}")
    return model, processor, mode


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


def run(generate=None, paths=None, rows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"status": "ERROR", "cure_commit": CURE_COMMIT, "base": BASE_ID, "adapter": ADAPTER_ID}
    try:
        if rows is None:
            caches = sorted(glob.glob(CACHE_GLOB, recursive=True))
            set_gate("G_CACHE_ROWS", bool(caches), f"V01a caches: {caches}")
            rows = test_rows(Path(caches[0]).parent)
            summary["cache"] = str(Path(caches[0]).parent)
        rows = rows.copy()
        rows["path"] = paths(rows) if paths else image_paths(rows)
        jobs = select_jobs(rows)
        if ONLY_REPRO:
            jobs = [j for j in jobs if j[0]["dataset"] == "PadChest-GR"]
        per_dataset = {}
        for r, _ in jobs:
            per_dataset[r["dataset"]] = per_dataset.get(r["dataset"], 0) + 1
        summary.update({"only_repro": ONLY_REPRO, "n_rows": int(len(rows)), "n_jobs": len(jobs), "per_dataset": per_dataset})
        set_gate("G_JOBS", per_dataset.get("PadChest-GR", 0) > 0, per_dataset)
        if generate is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
            token = hf_token()
            set_gate("G_HF_TOKEN", bool(token), "Kaggle secret HF_TOKEN read" if token else "secret not readable: relaunch from the editor with HF_TOKEN enabled")
            model, processor, summary["load"] = load_cure(token)
            summary["versions"] = {k: __import__(k).__version__ for k in ("torch", "transformers", "peft")}
            generate = make_generate(model, processor)
        done = {}
        for f in sorted(glob.glob(PREV_GLOB, recursive=True)):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if not rec["error"]:
                    done[rec["sample"]] = rec
        summary["n_reused"] = len(done)
        records, failures, skipped = [], 0, 0
        with (OUT / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for n, (r, phrase) in enumerate(jobs, 1):
                if int(r["sample"]) in done:
                    rec = done[int(r["sample"])]
                    records.append(rec)
                    stream.write(json.dumps(rec) + "\n")
                    continue
                if (time.time() - started) / 60 > MAX_MINUTES:
                    skipped += 1
                    continue
                try:
                    prompt, text, n_new = generate(r["path"], phrase)
                except Exception as e:  # noqa: BLE001 -- one failed row must not lose the run; it is counted and listed
                    failures += 1
                    prompt, text, n_new = f"Ground the phrase: {phrase}", "", -1
                    print(f"[v05a] row {r['sample']}: {type(e).__name__}: {e}", flush=True)
                rec = {"sample": int(r["sample"]), "key": query_key(r["dataset"], r["image_id"], r["query"]),
                       "phrase": phrase, "prompt": prompt, "raw_prediction": text, "n_new_tokens": n_new,
                       "truncated": n_new >= MAX_NEW_TOKENS, "error": n_new < 0}
                records.append(rec)
                stream.write(json.dumps(rec) + "\n")
                if n % 50 == 0:
                    stream.flush()
                    print(f"[v05a] {n}/{len(jobs)} {(time.time() - started) / 60:.1f} min", flush=True)
        summary["n_error"], summary["n_skipped"] = failures, skipped
        set_gate("G_NO_ERRORS", failures == 0, f"{failures} rows failed", raise_on_fail=False)
        set_gate("G_TRUNCATION", sum(r["truncated"] for r in records) <= MAX_TRUNCATED * len(records),
                 f"{sum(r['truncated'] for r in records)} outputs hit {MAX_NEW_TOKENS} tokens", raise_on_fail=False)
        iou, n, parse_rate = micro_iou(records, rows)
        summary.update({"micro_iou_padchest": iou, "n_padchest_boxed": n, "parse_rate": parse_rate})
        set_gate("G_PARSE", parse_rate >= MIN_PARSE_RATE, f"parsed >= 1 box for {parse_rate:.3f} of {n} boxed sentences", raise_on_fail=False)
        set_gate("G_REPRO", abs(iou - PAPER_IOU_PADCHEST) <= REPRO_TOL,
                 f"micro union-IoU {iou:.4f} vs paper {PAPER_IOU_PADCHEST} (tol {REPRO_TOL}), n={n}", raise_on_fail=False)
        summary["status"] = ("GATE_FAIL" if not all(g["pass"] for g in gates.values()) else "PARTIAL" if skipped else "COMPLETE")
    except GateFailure as e:
        summary["status"] = "GATE_FAIL"
        summary["error"] = str(e)
    summary["gates"] = gates
    summary["runtime_min"] = (time.time() - started) / 60
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not os.environ.get("V05A_SKIP_RUN"):
    run()
