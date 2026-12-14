"""V07b — does CURE know where the finding is when it gives no box? CURE forced to open its answer with a box bracket.

Design: the design note §2. On the 115 boxed PadChest-GR test sentences for which V05a v5 gave no
box (V05a v5 analysis/per_phrase.csv, `no_box`), and on 100 boxed sentences for which it gave one (seed 0, a check of the
forcing itself), CURE runs exactly as in V05a (functions copied verbatim, AST-pinned: prompt, image, CLAHE, fp32 on 2 GPUs,
greedy, 200 tokens), except that the model's turn is opened with `{phrase}: [`, CURE's own answer format. Row lists are fixed
here (V05a sample indices = V01a cache rows). Only generation and per-row IoU; the reading is done locally afterwards.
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
OUT = Path("/kaggle/working/v07b")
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
MAX_TRUNCATED = 0.01                             # share of outputs allowed to hit MAX_NEW_TOKENS
NO_BOX = [17, 52, 84, 118, 135, 141, 160, 260, 291, 334, 346, 350, 396, 410, 452, 458, 513, 535, 543, 554, 591, 641, 644, 645,
    646, 649, 669, 680, 694, 724, 725, 794, 802, 815, 820, 844, 865, 873, 967, 978, 979, 1001, 1005, 1047, 1050, 1097, 1100,
    1101, 1146, 1211, 1227, 1329, 1334, 1383, 1426, 1534, 1602, 1608, 1650, 1686, 1698, 1730, 1758, 1810, 1831, 1859, 1958,
    2046, 2056, 2089, 2102, 2117, 2188, 2197, 2198, 2204, 2229, 2230, 2252, 2267, 2300, 2301, 2318, 2378, 2455, 2472, 2500,
    2574, 2587, 2619, 2622, 2625, 2676, 2711, 2765, 2783, 2813, 2830, 2847, 2858, 2864, 2872, 2882, 2904, 2905, 2997, 3088,
    3177, 3200, 3253, 3258, 3308, 3332, 3384, 3403]
CONTROL = [29, 74, 93, 101, 200, 210, 479, 529, 545, 556, 557, 581, 746, 761, 824, 825, 827, 829, 896, 899, 910, 951, 960, 971,
    1094, 1210, 1224, 1250, 1251, 1278, 1287, 1314, 1326, 1430, 1497, 1541, 1561, 1565, 1582, 1586, 1598, 1603, 1640, 1676,
    1690, 1794, 1906, 1920, 1979, 2003, 2040, 2053, 2157, 2176, 2196, 2227, 2238, 2243, 2291, 2328, 2384, 2436, 2445, 2452,
    2496, 2556, 2565, 2586, 2593, 2602, 2633, 2644, 2661, 2679, 2681, 2694, 2695, 2744, 2875, 2883, 2915, 2942, 2959, 2980,
    3028, 3058, 3060, 3061, 3089, 3157, 3166, 3167, 3232, 3273, 3284, 3300, 3310, 3361, 3394, 3453]
gates = {}
started = time.time()


class GateFailure(RuntimeError):
    pass


def set_gate(name, passed, detail, raise_on_fail=True):
    gates[name] = {"pass": bool(passed), "detail": str(detail)}
    print(f"[gate] {name}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)
    if not passed and raise_on_fail:
        raise GateFailure(f"{name}: {detail}")


# ------------------------------------------------------------------------------------------ copied from V05a (verbatim)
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


# ------------------------------------------------------------------------------------------ V07b
def forced_prefix(phrase):
    """The start of CURE's own answer format `{phrase}: [cx,cy,w,h]` (2,055/2,090 boxed V05a v5 outputs), opened up to the
    first box bracket: the phrase without its final full stop, then ': ['."""
    return phrase.rstrip().rstrip(".").rstrip() + ": ["


def append_prefix(inputs, prefix_ids):
    """Chat-template inputs with `prefix_ids` [1, k] appended to the generation prompt: input_ids and attention_mask grow by
    k; token_type_ids (Gemma 3 marks image tokens with 1) grows by k zeros; pixel_values are unchanged."""
    import torch
    out = dict(inputs)
    k = prefix_ids.shape[-1]
    out["input_ids"] = torch.cat([inputs["input_ids"], prefix_ids.to(inputs["input_ids"])], dim=-1)
    out["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(prefix_ids).to(inputs["attention_mask"])], dim=-1)
    if "token_type_ids" in inputs:
        out["token_type_ids"] = torch.cat([inputs["token_type_ids"], torch.zeros_like(prefix_ids).to(inputs["token_type_ids"])], dim=-1)
    return out


def make_forced_generate(model, processor):
    """make_generate (V05a) with the model's turn opened by forced_prefix(phrase); the returned text is prefix + continuation."""
    import torch
    from PIL import Image

    def generate(path, phrase):
        image = Image.fromarray(clahe_resize(rgb8(path)))
        prompt = f"Ground the phrase: {phrase}"
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", padding=True)
        prefix = forced_prefix(phrase)
        ids = processor.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"]
        inputs = append_prefix(inputs, ids)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new = out[0][inputs["input_ids"].shape[-1]:]
        text = prefix + processor.decode(new, skip_special_tokens=True).rstrip()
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
        group = {**{s: "no_box" for s in NO_BOX}, **{s: "control" for s in CONTROL}}
        pg = {int(r["sample"]): (r, p) for r, p in select_jobs(rows) if r["dataset"] == "PadChest-GR"}
        jobs = [(pg[s][0], pg[s][1], group[s]) for s in sorted(group) if s in pg]
        counts = {g: sum(1 for *_, x in jobs if x == g) for g in ("no_box", "control")}
        summary.update({"n_jobs": len(jobs), "per_group": counts})
        set_gate("G_JOBS", counts == {"no_box": len(NO_BOX), "control": len(CONTROL)}, counts)
        rows = rows[rows["sample"].isin(list(group))].copy()
        rows["path"] = paths(rows) if paths else image_paths(rows)
        path = dict(zip(rows["sample"].astype(int), rows["path"]))
        if generate is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
            token = hf_token()
            set_gate("G_HF_TOKEN", bool(token), "Kaggle secret HF_TOKEN read" if token else "secret not readable: relaunch from the editor with HF_TOKEN enabled")
            model, processor, summary["load"] = load_cure(token)
            summary["versions"] = {k: __import__(k).__version__ for k in ("torch", "transformers", "peft")}
            generate = make_forced_generate(model, processor)
        records, failures = [], 0
        with (OUT / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for n, (r, phrase, g) in enumerate(jobs, 1):
                try:
                    prompt, text, n_new = generate(path[int(r["sample"])], phrase)
                except Exception as e:  # noqa: BLE001 -- one failed row must not lose the run; it is counted and listed
                    failures += 1
                    prompt, text, n_new = f"Ground the phrase: {phrase}", "", -1
                    print(f"[v07b] row {r['sample']}: {type(e).__name__}: {e}", flush=True)
                boxes = json.loads(r["boxes_norm"]) if isinstance(r["boxes_norm"], str) else r["boxes_norm"]
                pred = parse_boxes(text)
                rec = {"sample": int(r["sample"]), "group": g, "key": query_key(r["dataset"], r["image_id"], r["query"]),
                       "phrase": phrase, "prompt": prompt, "prefix": forced_prefix(phrase), "raw_prediction": text,
                       "n_new_tokens": n_new, "truncated": n_new >= MAX_NEW_TOKENS, "error": n_new < 0,
                       "n_boxes": len(pred), "iou": union_iou(boxes, pred)}
                records.append(rec)
                stream.write(json.dumps(rec) + "\n")
                if n % 25 == 0:
                    stream.flush()
                    print(f"[v07b] {n}/{len(jobs)} {(time.time() - started) / 60:.1f} min", flush=True)
        summary["n_error"] = failures
        set_gate("G_NO_ERRORS", failures == 0, f"{failures} rows failed", raise_on_fail=False)
        set_gate("G_TRUNCATION", sum(r["truncated"] for r in records) <= MAX_TRUNCATED * len(records),
                 f"{sum(r['truncated'] for r in records)} outputs hit {MAX_NEW_TOKENS} tokens", raise_on_fail=False)
        for g in ("no_box", "control"):
            rs = [r for r in records if r["group"] == g]
            summary[g] = {"n": len(rs), "with_box": sum(r["n_boxes"] > 0 for r in rs),
                          "micro_iou": float(np.mean([r["iou"] for r in rs])) if rs else float("nan")}
        summary["status"] = "GATE_FAIL" if not all(x["pass"] for x in gates.values()) else "COMPLETE"
    except GateFailure as e:
        summary["status"] = "GATE_FAIL"
        summary["error"] = str(e)
    summary["gates"] = gates
    summary["runtime_min"] = (time.time() - started) / 60
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not os.environ.get("V07B_SKIP_RUN"):
    run()
