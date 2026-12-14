"""V15a — a contextual sentence embedding from frozen MedGemma, without the image (the design note).

Panel review of the ICAART paper (2026-11-08): the input ablation's control reads the sentence only through a context-free mean of
input embeddings, so "what the attention adds" may include the language model's reading of the sentence, not only image evidence
in the attention. V15a gives a control a contextual reading of the same sentence that carries no image information: MedGemma runs
with V01a's system turn and prompt but no image, and the last layer's hidden states are averaged over the span tokens (V01a's
span rule). Rows: every row of the V01a cache (part2, COMPLETE) followed by every V04a row, the order V04b and V15b merge them.
Output: qctx_{k}.npz (part [n] int8, row [n] int32, key [n] (16 hex chars of SHA-256 of dataset|image_id|query, an alignment
check that carries no text), qctx [n, D] float16, found [n] bool) and run_summary.json. No sentence text is written.
Needs HF_TOKEN (gated HAI-DEF) and 2 x T4 in fp32, like V01a.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEED = 20261020
MODEL_ID = "google/medgemma-4b-it"
MODEL_REVISION = None
PINS = ["transformers==4.53.2", "accelerate>=0.30"]
PROMPT = "Consider the following finding in this chest X-ray: {}"
SYSTEM = "You are an expert radiologist."
OUT = "/kaggle/working/v15a"
INPUT_GLOB = "/kaggle/input/**/v01a/run_summary.json"
V04A_GLOB = "/kaggle/input/**/v04a/run_summary.json"
SHARD = 2000
TIME_BUDGET_MIN = 600


# ------------------------------------------------------------------------------------------ copied verbatim (V01a, V10b)
def find_subsequence(ids, sub):
    """Last start index of `sub` inside `ids`, or -1."""
    n, m = len(ids), len(sub)
    if m == 0 or m > n:
        return -1
    for s in range(n - m, -1, -1):
        if list(ids[s:s + m]) == list(sub):
            return s
    return -1


def pick_cache(summaries):
    """Deviation 001: among attached V01a caches {dir: run_summary}, the COMPLETE one with the most rows, else the one
    with the most rows (G_CACHE then fails)."""
    return max(summaries, key=lambda d: (summaries[d].get("status") == "COMPLETE", summaries[d].get("n_done", 0)))


# ------------------------------------------------------------------------------------------ V15a
def row_key(dataset, image_id, query):
    return hashlib.sha256(f"{dataset}|{image_id}|{query}".encode()).hexdigest()[:16]


def cache_rows(dirs):
    """[(part, csv rows)] of the caches in merge order; only the text columns and keys are read."""
    import pandas as pd
    parts = []
    for j, d in enumerate(dirs):
        csvs = sorted(Path(d).glob("shard_*.csv"))
        parts.append((j, pd.concat([pd.read_csv(f, usecols=["dataset", "image_id", "query", "span"]) for f in csvs],
                                   ignore_index=True)))
    return parts


class TextEncoder:
    def __init__(self, token, model_id=MODEL_ID, revision=MODEL_REVISION):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
        n = torch.cuda.device_count()
        if n < 2:
            raise RuntimeError(f"V15a needs 2 GPUs for fp32 MedGemma, found {n}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, token=token, revision=revision, torch_dtype=torch.float32, device_map="auto",
            attn_implementation="eager", max_memory={i: "14GiB" for i in range(n)}).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, token=token, revision=revision)
        self.tok = self.processor.tokenizer
        self.versions = {"transformers": transformers.__version__, "torch": torch.__version__,
                         "model_commit": getattr(self.model.config, "_commit_hash", None)}

    def span_positions(self, ids, span, query):
        """V01a's rule: the span tokens, else the whole query, found as a token subsequence."""
        for text in (span, " " + span, query, " " + query):
            sub = self.tok.encode(text, add_special_tokens=False)
            q = find_subsequence(ids, sub)
            if q >= 0:
                return list(range(q, q + len(sub)))
        return []

    def embed(self, query, span):
        """-> mean last-layer hidden state over the span tokens [D], or None when the span is not found."""
        import torch
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": PROMPT.format(query)}]}]
        inputs = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                    return_tensors="pt")
        pos = self.span_positions(inputs["input_ids"][0].tolist(), span, query)
        if not pos:
            return None
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs, output_hidden_states=True, use_cache=False)
            return out.hidden_states[-1][0, pos].float().mean(dim=0).cpu().numpy()


def write_part(out, k, part, row, key, qctx, found):
    np.savez(Path(out) / f"qctx_{k:03d}.npz", part=np.asarray(part, np.int8), row=np.asarray(row, np.int32),
             key=np.asarray(key), qctx=np.asarray(qctx, np.float16), found=np.asarray(found, bool))


def run(prepare=None):
    started = time.time()
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    gates = {}

    def gate(name, ok, detail=""):
        gates[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        return bool(ok)

    p = prepare() if prepare else prepare_kaggle()
    parts = cache_rows(p["dirs"])
    n_total = sum(len(r) for _, r in parts)
    gate("G_ROWS", n_total == p["n_expected"], f"rows={n_total} expected={p['n_expected']}")
    enc = p["encoder"]()
    k, buf, n_done, n_fail, status, D = 0, ([], [], [], [], []), 0, 0, "COMPLETE", None
    for j, rows in parts:
        for i, r in enumerate(rows.itertuples(index=False)):
            if (time.time() - started) / 60 > TIME_BUDGET_MIN:
                status = "PARTIAL"
                break
            e = enc.embed(str(r.query), str(r.span))
            if e is not None and D is None:
                D = int(e.shape[0])
            n_fail += e is None
            for b, v in zip(buf, (j, i, row_key(r.dataset, r.image_id, r.query), e, e is not None)):
                b.append(v)
            n_done += 1
            if len(buf[0]) >= SHARD:
                write_part(out, k, *buf[:3], [x if x is not None else np.zeros(D, np.float32) for x in buf[3]], buf[4])
                k, buf = k + 1, ([], [], [], [], [])
                print(f"[v15a] {n_done}/{n_total} at {(time.time() - started) / 60:.1f} min", flush=True)
        if status != "COMPLETE":
            break
    if buf[0]:
        write_part(out, k, *buf[:3], [x if x is not None else np.zeros(D, np.float32) for x in buf[3]], buf[4])
        k += 1
    gate("G_TOKENS", n_fail <= 0.01 * max(n_done, 1), f"span tokens not located for {n_fail}/{n_done} rows")
    gate("G_COMPLETE", status == "COMPLETE" and n_done == n_total, f"{n_done}/{n_total} rows")
    summary = {"status": "COMPLETE" if all(g["pass"] for g in gates.values()) else ("PARTIAL" if status == "PARTIAL" else "GATE_FAIL"),
               "model": MODEL_ID, "revision": MODEL_REVISION, "versions": getattr(enc, "versions", None), "d": D,
               "n_done": n_done, "n_fail": int(n_fail), "files": k, "parts": [int(len(r)) for _, r in parts],
               "prompt": PROMPT, "system": SYSTEM, "layer": "last", "gates": gates, "runtime_min": (time.time() - started) / 60}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def prepare_kaggle():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PINS, check=False)
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        print(f"[v15a] HF_TOKEN not readable: {e}", flush=True)
    v01a = {str(Path(f).parent): json.loads(Path(f).read_text()) for f in sorted(glob.glob(INPUT_GLOB, recursive=True))}
    v04a = sorted(glob.glob(V04A_GLOB, recursive=True))
    d1 = pick_cache(v01a)
    dirs = [d1, str(Path(v04a[0]).parent)]
    n_expected = int(v01a[d1]["n_done"]) + int(json.loads(Path(v04a[0]).read_text())["n_done"])
    print(f"[v15a] caches {dirs}", flush=True)
    return {"dirs": dirs, "n_expected": n_expected, "encoder": lambda: TextEncoder(token)}


if __name__ == "__main__" and not os.environ.get("V15A_SKIP_RUN"):
    run()
