"""V11t — V08t with two new mixes in which a side word is usually right (the design note).

V08t's C1 drew each side sentence about four times as often with its side swapped as in its original form, so a side word in
training was mostly wrong. Here a side sentence (an original sentence row whose swapped variant V08s built: `original_side`) is drawn
in its original form more often than swapped, so a side word is informative but not always right:
- C3: 50% other original rows, 30% `original_side`, 10% `swapped`, 10% `no_side` (side word wrong in 1 of 4 side-sentence draws);
- C4: 50% other original rows, 36% `original_side`, 4% `swapped`, 10% `no_side` (wrong in 1 of 10).
Everything else is V08t's (same starting model, rows, LoRA, optimiser, 5,000 steps, seed 0, learning-curve read, outputs), one arm
per T4. V08t's C0 and C1 adapters are not retrained; V11e reads C3 and C4 against them.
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = Path("/kaggle/working/v11t")
MERGED_GLOB = "/kaggle/input/**/v08p/merged/config.json"
ROWS_GLOB = "/kaggle/input/**/v08s/rows.jsonl"
IMAGES_GLOB = "/kaggle/input/**/v04s/PadChest_GR_8bit_short896"
PINS = ["transformers==4.55.4", "peft==0.17.1", "accelerate", "bitsandbytes"]
IMAGE_SIZE, CLAHE_CLIP, CLAHE_TILE = 448, 3.0, (8, 8)
ARMS = ["C3", "C4"]
MIX = {"C3": {"original": 0.5, "original_side": 0.3, "swapped": 0.1, "no_side": 0.1},
       "C4": {"original": 0.5, "original_side": 0.36, "swapped": 0.04, "no_side": 0.1}}
STEPS, CURVE_EVERY = 5000, 1000
N_READ, SEED = 60, 0                              # validation rows per variant for the learning curve
MAX_MINUTES = 670                                 # per worker (started up to ~15 min after the kernel); Kaggle stops at 12 h
MAX_SKIPPED = 0.01                                # share of steps allowed to be skipped for running out of memory
DIGITS = "0123456789"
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


# ------------------------------------------------------------------------------------------ copied from V07b (verbatim)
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


# ------------------------------------------------------------------------------------------ copied from V05d (verbatim)
SIDE_WORD = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def swap_sides(text):
    """left <-> right, keeping each word's capitalisation."""
    flip = {"left": "right", "right": "left"}
    return SIDE_WORD.sub(lambda m: (lambda w: w.capitalize() if m.group(0)[0].isupper() else w)(flip[m.group(0).lower()]), text)


def box_half(boxes):
    """'imgL' / 'imgR' when every box lies in that half of the image (image left = patient right), else None."""
    if not boxes:
        return None
    return "imgL" if max(b[2] for b in boxes) <= 0.5 else "imgR" if min(b[0] for b in boxes) >= 0.5 else None


# ------------------------------------------------------------------------------------------ copied from V08p (verbatim)
def pick(rows, split, n, seed, variants=("original",)):
    """n sentence rows of `split` (seed-fixed order), only the given variants."""
    import random
    keep = [r for r in rows if r["split"] == split and r["phrase_type"] == "sentence" and r["variant"] in variants]
    random.Random(seed).shuffle(keep)
    return keep[:n]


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


def make_side_read(model, processor, digit_ids):
    """make_forced_generate (V07b) stopped after three greedy tokens; when they are `0`, `.` and a digit, the probability that
    cx >= 0.5 (image right half) from the third token's distribution over the ten digits, else None; and the first two tokens."""
    import torch
    from PIL import Image

    def read(path, phrase):
        image = Image.fromarray(clahe_resize(rgb8(path)))
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": f"Ground the phrase: {phrase}"}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", padding=True)
        ids = processor.tokenizer(forced_prefix(phrase), add_special_tokens=False, return_tensors="pt")["input_ids"]
        inputs = {k: v.to(model.device) for k, v in append_prefix(inputs, ids).items()}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=3, do_sample=False, output_scores=True, return_dict_in_generate=True)
        head = processor.decode(out.sequences[0][inputs["input_ids"].shape[-1]:][:2])
        if len(out.scores) < 3 or head != "0.":
            return None, head
        p = torch.softmax(out.scores[2][0].float(), -1)[digit_ids]
        return float(p[5:].sum() / p.sum()), head
    return read


def collate(processor, images, rows):
    """CURE's collate_fn (scripts/train_medgemma.py; V08p's training_batch for one example) on several examples: full chat
    texts, padded, labels = input ids with pad, image-start and image tokens (262144) masked."""
    texts = [processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": f"Ground the phrase: {r['phrase']}"}]},
         {"role": "assistant", "content": [{"type": "text", "text": r["target"]}]}], add_generation_prompt=False, tokenize=False).strip()
        for im, r in zip(images, rows)]
    batch = processor(text=texts, images=[[im] for im in images], return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    boi = processor.tokenizer.convert_tokens_to_ids(processor.tokenizer.special_tokens_map["boi_token"])
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == boi] = -100
    labels[labels == 262144] = -100
    batch["labels"] = labels
    return batch


def new_lora(model, checkpointing):
    import torch
    from peft import LoraConfig, get_peft_model
    model.enable_input_require_grads()
    peft = get_peft_model(model, LoraConfig(**LORA))
    set_checkpointing(peft, checkpointing)
    peft.train()
    return peft, torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=LR)


def set_checkpointing(peft, on):
    hf = peft.base_model.model
    if on:
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        hf.gradient_checkpointing_disable()


def read_rows(rows):
    """N_READ validation rows of each variant whose boxes all lie in one image half (swapped and no_side always do)."""
    one_sided = [r for r in pick(rows, "validation", 10**9, SEED) if box_half(r["boxes_xyxy"])]
    return (one_sided[:N_READ] + pick(rows, "validation", N_READ, SEED, ("swapped",))
            + pick(rows, "validation", N_READ, SEED, ("no_side",)))


# ------------------------------------------------------------------------------------------ V08t
def pool_of(rows):
    """Row -> pool name: `original_side` for an original sentence row whose swapped variant exists (same image, phrase =
    swap_sides of the swapped phrase), else the row's variant."""
    side = {(r["image_id"], swap_sides(r["phrase"])) for r in rows if r["variant"] == "swapped"}
    return lambda r: ("original_side" if r["variant"] == "original" and r["phrase_type"] == "sentence"
                      and (r["image_id"], r["phrase"]) in side else r["variant"])


def schedule(rows, arm, steps=STEPS, seed=SEED):
    """The training rows of `arm`, one per step: each step draws a pool with MIX[arm]'s probabilities, then the next row of that
    pool (split `train` only; sentence and label phrases; pools from pool_of); a pool is reshuffled each time it runs out."""
    import random
    rng = random.Random(seed)
    names, weights = list(MIX[arm]), list(MIX[arm].values())
    pool = pool_of(rows)
    pools = {v: [r for r in rows if r["split"] == "train" and pool(r) == v] for v in names}
    queue = {v: [] for v in names}
    out = []
    for _ in range(steps):
        v = rng.choices(names, weights)[0]
        if not queue[v]:
            queue[v] = rng.sample(pools[v], len(pools[v]))
        out.append(queue[v].pop())
    return out


def curve_table(curve):
    """Per (step, variant): rows, share read, share whose short-read half (p >= 0.5 -> imgR) is the true half."""
    import pandas as pd
    d = pd.DataFrame(curve)
    d["on_true"] = np.where(d.p_imgR.isna(), np.nan, (np.where(d.p_imgR >= 0.5, "imgR", "imgL") == d.true_half).astype(float))
    return d.groupby(["step", "variant"]).agg(n=("on_true", "size"), read=("p_imgR", lambda s: float(s.notna().mean())),
                                              on_true=("on_true", "mean")).reset_index()


def inputs():
    merged = sorted(glob.glob(MERGED_GLOB, recursive=True))
    found = sorted(glob.glob(ROWS_GLOB, recursive=True))
    rows = [json.loads(x) for x in Path(found[0]).read_text(encoding="utf-8").splitlines()] if found else []
    roots = [Path(p) for p in sorted(glob.glob(IMAGES_GLOB, recursive=True)) if Path(p).is_dir()]
    return (Path(merged[0]).parent if merged else None), rows, (roots[0] if roots else None)


def worker(arm):
    """Train one arm on the one visible GPU; writes OUT/<arm>/ (adapters, curve.csv, losses.csv, worker_summary.json)."""
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    out = OUT / arm
    out.mkdir(parents=True, exist_ok=True)
    res = {"arm": arm, "steps_done": 0, "skipped": 0}
    curve, losses = [], []
    try:
        merged_dir, rows, root = inputs()
        processor = AutoProcessor.from_pretrained(merged_dir)
        processor.tokenizer.padding_side = "left"
        digit_ids = [processor.tokenizer.convert_tokens_to_ids(c) for c in DIGITS]
        model, res["untied"] = load_nf4(merged_dir, 0)
        (out / "loaded").write_text("1")
        peft, opt = new_lora(model, False)
        params = [p for p in peft.parameters() if p.requires_grad]
        read, val, plan = make_side_read(peft, processor, digit_ids), read_rows(rows), schedule(rows, arm)

        def point(step):
            peft.eval()
            for r in val:
                p, _ = read(str(root / r["image_id"]), r["phrase"])
                curve.append({"step": step, "variant": r["variant"], "true_half": box_half(r["boxes_xyxy"]), "p_imgR": p})
            peft.train()
            print(f"[v11t {arm}] step {step}: {curve_table(curve).query('step == @step').to_dict('records')}", flush=True)

        point(0)
        t0 = time.time()
        for step, row in enumerate(plan, 1):
            if (time.time() - started) / 60 > MAX_MINUTES:
                peft.save_pretrained(out / f"step_{step - 1}")
                break
            loss = None
            try:
                batch = collate(processor, [Image.fromarray(clahe_resize(rgb8(root / row["image_id"])))], [row])
                loss = peft(**{k: v.to(peft.device) for k, v in batch.items()}).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.3)
                opt.step()
                losses.append({"step": step, "variant": row["variant"], "phrase_type": row["phrase_type"], "loss": float(loss)})
            except torch.cuda.OutOfMemoryError:
                loss = None
                res["skipped"] += 1
                free_gpus()
            opt.zero_grad(set_to_none=True)
            res["steps_done"] = step
            if step % CURVE_EVERY == 0:
                peft.save_pretrained(out / f"step_{step}")
                res["sec_per_step"] = (time.time() - t0) / step
                point(step)
        res["status"] = "COMPLETE" if res["steps_done"] == STEPS else "PARTIAL"
    except Exception as e:  # noqa: BLE001 -- reported to run() through worker_summary.json
        res["status"] = "ERROR"
        res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    if curve:
        pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)
    if losses:
        pd.DataFrame(losses).to_csv(out / "losses.csv", index=False)
    res["minutes"] = (time.time() - started) / 60
    (out / "worker_summary.json").write_text(json.dumps(res, indent=2, default=str))


def run():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"status": "ERROR", "arms": MIX, "steps": STEPS, "lora": LORA, "lr": LR, "seed": SEED}
    try:
        merged_dir, rows, root = inputs()
        need = {r["image_id"] for r in rows if r["split"] in ("train", "validation")}
        set_gate("G_INPUTS", merged_dir is not None and bool(rows) and root is not None and all((root / i).is_file() for i in need),
                 f"merged {merged_dir}, {len(rows)} V08s rows, {len(need)} train/validation images under {root}")
        pool = pool_of(rows)
        pools = {f"{s}/{v}": sum(r["split"] == s and pool(r) == v for r in rows) for s in ("train", "validation")
                 for v in ("original", "original_side", "swapped", "no_side")}
        set_gate("G_ROWS", all(pools.values()) and not any(r["split"] == "test" for r in rows)
                 and pools["train/original_side"] == pools["train/swapped"], pools)
        summary["pools"] = pools
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
        import torch
        set_gate("G_GPU", torch.cuda.device_count() >= len(ARMS), f"{torch.cuda.device_count()} GPUs for {len(ARMS)} arms")
        procs = []
        for i, arm in enumerate(ARMS):
            env = {**os.environ, "V11T_WORKER": arm, "CUDA_VISIBLE_DEVICES": str(i)}
            procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve())], env=env))
            while not (OUT / arm / "loaded").exists() and procs[-1].poll() is None:   # one model load at a time (CPU memory)
                time.sleep(10)
        for p in procs:
            p.wait()
        arms = {}
        for arm in ARMS:
            f = OUT / arm / "worker_summary.json"
            arms[arm] = json.loads(f.read_text()) if f.exists() else {"status": "ERROR", "error": "no worker summary"}
            lf = OUT / arm / "losses.csv"
            if lf.exists():
                arms[arm]["loss_by_variant"] = pd.read_csv(lf).groupby("variant").loss.mean().to_dict()
            cf = OUT / arm / "curve.csv"
            if cf.exists():
                arms[arm]["curve"] = curve_table(pd.read_csv(cf).to_dict("records")).to_dict("records")
        summary["arms_run"] = arms
        for arm, a in arms.items():
            set_gate(f"G_TRAIN_{arm}", a.get("status") == "COMPLETE", f"{a.get('status')} {a.get('steps_done')}/{STEPS} {a.get('error', '')}",
                     raise_on_fail=False)
            set_gate(f"G_SKIPPED_{arm}", a.get("skipped", 0) <= MAX_SKIPPED * STEPS, f"{a.get('skipped')} steps out of memory",
                     raise_on_fail=False)
            set_gate(f"G_MERGE_{arm}", bool(a.get("untied")), "embed_tokens and lm_head are separate trained tensors", raise_on_fail=False)
            lf = OUT / arm / "losses.csv"
            set_gate(f"G_FIT_{arm}", lf.exists() and bool(np.isfinite(pd.read_csv(lf).loss).all()), "losses finite", raise_on_fail=False)
        failed = [n for n, g in gates.items() if not g["pass"]]
        summary["status"] = ("COMPLETE" if not failed else
                             "PARTIAL" if all(n.startswith("G_TRAIN_") and arms[n[len("G_TRAIN_"):]].get("status") == "PARTIAL" for n in failed)
                             else "GATE_FAIL")
    except GateFailure as e:
        summary["status"] = "GATE_FAIL"
        summary["error"] = str(e)
    except Exception as e:  # noqa: BLE001 -- keep what was measured
        summary["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    summary["gates"] = gates
    summary["runtime_min"] = (time.time() - started) / 60
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not os.environ.get("V11T_SKIP_RUN"):
    if os.environ.get("V11T_WORKER"):
        worker(os.environ["V11T_WORKER"])
    else:
        run()
