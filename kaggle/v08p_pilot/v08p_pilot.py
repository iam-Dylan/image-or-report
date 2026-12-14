"""V08p — pilot for V08 training on Kaggle T4: merge CURE, check the merged model still is CURE, and time a few training steps.

Design: the design note §5 and §7. CURE's adapter saves full embed_tokens and lm_head, so it is
not trained further as is: it is merged into google/medgemma-4b-it (both trained modules kept untied), saved in fp16 to
`merged/` (private Kaggle output, input of V08t), and reloaded two ways: fp32 on two T4 (as V05a) and NF4 with fp32 compute
on one T4 (CURE itself trained on an NF4 base with bf16 compute; T4 has no bf16 and Gemma 3 overflows fp16). For each:
- G_START: micro union-IoU on N_VAL validation sentences (seed 0) within START_TOL of CURE loaded as V05a (functions copied
  verbatim, AST-pinned), so the merge and the load do not change the model;
- a new LoRA on the language layers, TRAIN_STEPS steps of batch 1 on V08s training rows (original, swapped, no_side), with
  CURE's own collate (loss on the whole chat text, pad and image tokens masked): seconds per step, peak memory, losses.
Nothing is trained for real and no reading is made here: V08t's precision and budget are chosen from these numbers.
"""
from __future__ import annotations

import gc
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("/kaggle/working/v08p")
ROWS_GLOB = "/kaggle/input/**/v08s/rows.jsonl"
IMAGES_GLOB = "/kaggle/input/**/v04s/PadChest_GR_8bit_short896"
BASE_ID, ADAPTER_ID = "google/medgemma-4b-it", "pamessina/medgemma-4b-it-cure"
CURE_COMMIT = "9365333856c0534af0cb05cb4291ce48dd95bb1d"
PINS = ["transformers==4.55.4", "peft==0.17.1", "accelerate", "bitsandbytes"]
IMAGE_SIZE, CLAHE_CLIP, CLAHE_TILE = 448, 3.0, (8, 8)
MAX_NEW_TOKENS = 200
N_VAL, TRAIN_STEPS, SEED = 100, 20, 0
START_TOL = 0.03                                  # as V05's G_REPRO
MODES = ("fp32", "nf4")
LR = 2.0e-5                                       # CURE v9
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "task_type": "CAUSAL_LM",
        "target_modules": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"}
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


# ------------------------------------------------------------------------------------------ V08p
def pick(rows, split, n, seed, variants=("original",)):
    """n sentence rows of `split` (seed-fixed order), only the given variants."""
    import random
    keep = [r for r in rows if r["split"] == split and r["phrase_type"] == "sentence" and r["variant"] in variants]
    random.Random(seed).shuffle(keep)
    return keep[:n]


def box_xyxy_iou(row, text):
    return union_iou(row["boxes_xyxy"], parse_boxes(text))


def merge_and_save(model, processor, out_dir):
    """CURE adapter merged into the base; embed_tokens and lm_head (both trained by CURE, modules_to_save) are kept as two
    tensors (tie_word_embeddings off), stored in fp16 to fit Kaggle's output; returns the number of saved files."""
    import torch
    merged = model.merge_and_unload()
    for cfg in (merged.config, getattr(merged.config, "text_config", None)):
        if cfg is not None:
            cfg.tie_word_embeddings = False
    merged = merged.to(torch.float16)
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="2GB")
    processor.save_pretrained(out_dir)
    return len(list(Path(out_dir).glob("*.safetensors")))


def free_gpus():
    """Drop unreachable models (PEFT wrappers hold reference cycles, so `del` alone does not free them); GiB still allocated per GPU."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return {i: round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


def load_merged(path, mode):
    """The merged checkpoint as fp32 on two GPUs (as V05a's load) or NF4 with fp32 compute on one GPU."""
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    if mode == "nf4":
        kwargs = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                                            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32),
                  "torch_dtype": torch.float32, "device_map": {"": 0}}
    else:
        kwargs = {"torch_dtype": torch.float32, "device_map": "auto", "max_memory": {0: "7GiB", 1: "13GiB"}}
    model = AutoModelForImageTextToText.from_pretrained(path, attn_implementation="eager", **kwargs)
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    untied = emb.data_ptr() != head.data_ptr() and not torch.equal(emb[:1000].float().cpu(), head[:1000].float().cpu())
    return model.eval(), untied


def training_batch(processor, image, row):
    """CURE's collate_fn for one phrase-grounding example (scripts/train_medgemma.py): full chat text, labels = input ids with
    pad, image-start and image tokens (262144) masked."""
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": f"Ground the phrase: {row['phrase']}"}]},
                {"role": "assistant", "content": [{"type": "text", "text": row["target"]}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False).strip()
    batch = processor(text=[text], images=[[image]], return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    boi = processor.tokenizer.convert_tokens_to_ids(processor.tokenizer.special_tokens_map["boi_token"])
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == boi] = -100
    labels[labels == 262144] = -100
    batch["labels"] = labels
    return batch


def train_probe(model, processor, rows, image_of, steps):
    """A new LoRA (LORA) on the language layers of the merged model; `steps` optimiser steps of batch 1; seconds per step,
    peak GiB per GPU and losses. Nothing is saved."""
    import torch
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    peft = get_peft_model(model, LoraConfig(**LORA))
    n_train = sum(p.numel() for p in peft.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=LR)
    peft.train()
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    losses, t0 = [], time.time()
    for row in rows[:steps]:
        batch = {k: v.to(peft.device) for k, v in training_batch(processor, image_of(row), row).items()}
        loss = peft(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in peft.parameters() if p.requires_grad], 0.3)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
    sec = (time.time() - t0) / max(len(losses), 1)
    peak = {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}
    return {"n_trainable": int(n_train), "sec_per_step": sec, "peak_gib": peak, "losses": losses}


def run(rows=None):
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"status": "ERROR", "cure_commit": CURE_COMMIT, "base": BASE_ID, "adapter": ADAPTER_ID, "lora": LORA}
    try:
        if rows is None:
            found = sorted(glob.glob(ROWS_GLOB, recursive=True))
            set_gate("G_ROWS", bool(found), f"V08s rows: {found}")
            rows = [json.loads(x) for x in Path(found[0]).read_text(encoding="utf-8").splitlines()]
        val = pick(rows, "validation", N_VAL, SEED)
        train = pick(rows, "train", TRAIN_STEPS, SEED, variants=("original", "swapped", "no_side"))
        roots = [Path(p) for p in sorted(glob.glob(IMAGES_GLOB, recursive=True)) if Path(p).is_dir()]
        set_gate("G_IMAGES", bool(roots) and all((roots[0] / r["image_id"]).is_file() for r in val + train),
                 f"{[str(x) for x in roots[:1]]}; {len(val) + len(train)} images needed")
        root = roots[0]
        image_of = lambda r: Image.fromarray(clahe_resize(rgb8(root / r["image_id"])))  # noqa: E731
        summary.update({"n_val": len(val), "n_train_probe": len(train), "images": str(root)})
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
        import torch
        token = hf_token()
        set_gate("G_HF_TOKEN", bool(token), "Kaggle secret HF_TOKEN read" if token else "secret not readable: relaunch from the editor with HF_TOKEN enabled")
        model, processor, _ = load_cure(token)

        def score(gen):
            ious = [box_xyxy_iou(r, gen(str(root / r["image_id"]), r["phrase"])[1]) for r in val]
            return float(np.mean(ious)), ious

        summary["reference_iou"], ref = score(make_generate(model, processor))
        merged_dir = OUT / "merged"
        summary["merged_files"] = merge_and_save(model, processor, merged_dir)
        del model
        left = free_gpus()
        set_gate("G_FREED", all(v < 1.0 for v in left.values()), f"GiB still allocated after the merge: {left}")
        for mode in MODES:
            res, m = {}, None
            try:
                m, untied = load_merged(merged_dir, mode)
                set_gate(f"G_MERGE_{mode}", untied, "embed_tokens and lm_head are separate trained tensors", raise_on_fail=False)
                res["iou"], ious = score(make_generate(m, processor))
                res["max_abs_row_diff"] = float(np.max(np.abs(np.array(ious) - np.array(ref))))
                set_gate(f"G_START_{mode}", abs(res["iou"] - summary["reference_iou"]) <= START_TOL,
                         f"val IoU {res['iou']:.4f} vs CURE fp32 {summary['reference_iou']:.4f} (tol {START_TOL}), n={len(val)}",
                         raise_on_fail=False)
                res["train"] = train_probe(m, processor, train, image_of, TRAIN_STEPS)
                set_gate(f"G_FIT_{mode}", all(np.isfinite(res["train"]["losses"])), res["train"]["losses"][-3:], raise_on_fail=False)
            except Exception as e:  # noqa: BLE001 -- one load mode failing (e.g. out of memory) must not lose the other
                res["error"] = f"{type(e).__name__}: {e}"
                set_gate(f"G_MODE_{mode}", False, res["error"], raise_on_fail=False)
            summary[mode] = res
            del m
            res["gib_left_after"] = free_gpus()
        summary["status"] = "GATE_FAIL" if not all(g["pass"] for g in gates.values()) else "COMPLETE"
    except GateFailure as e:
        summary["status"] = "GATE_FAIL"
        summary["error"] = str(e)
    summary["gates"] = gates
    summary["runtime_min"] = (time.time() - started) / 60
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not os.environ.get("V08P_SKIP_RUN"):
    run()
