"""V03 — zero-shot concept-conditioned spatial similarity maps of CoNNS, VECL and RadZero on the V01 test rows.

Design: the design note. Reads the V01a cache's row tables only (no attention), so the
rows are exactly the V01 test rows in the same order: the official PadChest-GR test (report sentences verbatim and
template queries) and ChestX-Det10 test. Each frozen model runs once per image with all of that image's queries, with
its own native preprocessing (FCR's code: projects/fcr/kaggle/e2_25_fused_expert_routing); PadChest-GR `I;16` PNGs are
divided by 257 to 8 bit (FCR correction A1). Each map is restored to the original image's coordinates (FCR `restore`),
the part outside the model's field of view is -inf, and it is resampled to V01b's S x S grid, so V01b computes the
Pointing Game of every arm with one function on one grid. V01b reads `v03/<model>.npz` and computes the V03 label.
RadZero runs in a fresh interpreter with transformers 4.39.3 after CoNNS and VECL (as in E2.25).
No training, no outcome metric here beyond the template presence AUROC sanity gate.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

S = 64                                   # V01b's grid: UP (4) x G (16)
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/v03")
SCRATCH = Path("/tmp/v03")
CACHE_GLOB = "/kaggle/input/**/v01a/run_summary.json"
CHESTX_JSON_GLOB = "/kaggle/input/**/chestxdet10dataset/**/test.json"
PADCHEST_ROOTS = ("/kaggle/input/padchest-gr-official-test-915-private",
                  "/kaggle/input/datasets/your-kaggle-user/padchest-gr-official-test-915-private")
PADCHEST_IMAGES = "PadChest_GR_8bit_short896"
MODELS = ("CoNNS", "VECL", "RadZero")
CONNS_CKPT_SHA256 = "ca20da58c3d8df8b2737dd6c51915ae162e4defe3910bd87c6d56195b6b7bb4c"
VECL_COMMIT = "6da65d550faf50ede7a8036c6c9736884c60ba9a"
VECL_CKPT_SHA256 = "efccb019bf81d756760d60c69f68f34485431300a3737458624403857069f254"
VECL_CKPT_SIZE = 2568246185
RADZERO_ID, RADZERO_REVISION = "Deepnoid/RadZero", "1e6e7d6295a13aa0a4a7e1c1e2bb36b9ef4e02e8"
RADZERO_PINS = ["transformers==4.39.3", "huggingface-hub==0.28.1", "accelerate==0.27.2", "peft==0.9.0"]
VECL_PINS = ["omegaconf==2.3.0", "timm==0.9.16", "ipdb"]
MIN_TEMPLATE_AUROC = 0.60                # sanity: the A1 intensity bug gave 0.437; a working model is far above 0.6
DRY_RUN = False
gates = {}
started = time.time()


class GateFailure(RuntimeError):
    pass


def set_gate(name, passed, detail, fixed_value=False):
    gates[name] = {"pass": bool(passed), "detail": str(detail)}
    print(f"[gate] {name}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)
    if not passed:
        raise GateFailure(f"{name}: {detail}")


# ------------------------------------------------------------------------------------------ copied from FCR E2.25 (verbatim)
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 2**20):
            digest.update(chunk)
    return digest.hexdigest()


def find_files(name: str) -> list[Path]:
    """os.walk over the inputs that skips image folders (NIH images_*, VinDr train/test)."""
    found = []
    for root, dirs, files in os.walk(INPUT):
        dirs[:] = [d for d in dirs if not (d.startswith("images_") or d in ("images", "train", "test"))]
        if name in files:
            found.append(Path(root) / name)
    return found


def pip_install(packages) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
    importlib.invalidate_caches()


def restore(raw_map: np.ndarray, model: str, geom: dict) -> tuple[np.ndarray, np.ndarray]:
    original_size = (int(geom["original_height"]), int(geom["original_width"]))
    tensor = torch.as_tensor(np.asarray(raw_map, dtype=np.float32))[None, None]
    if model == "RadZero":
        restored = F.interpolate(tensor, size=original_size, mode="bilinear", align_corners=False)[0, 0]
        return restored.numpy(), np.ones(original_size, dtype=bool)
    crop_h, crop_w = int(geom["crop_height"]), int(geom["crop_width"])
    crop = F.interpolate(tensor, size=(crop_h, crop_w), mode="bilinear", align_corners=False)[0, 0]
    canvas_h, canvas_w = int(geom["canvas_height"]), int(geom["canvas_width"])
    canvas = torch.zeros((canvas_h, canvas_w), dtype=torch.float32)
    valid = torch.zeros((canvas_h, canvas_w), dtype=torch.float32)
    x0, y0 = int(geom["crop_x"]), int(geom["crop_y"])
    canvas[y0:y0 + crop_h, x0:x0 + crop_w] = crop
    valid[y0:y0 + crop_h, x0:x0 + crop_w] = 1
    if model == "VECL":
        px, py = int(geom["pad_x"]), int(geom["pad_y"])
        rw, rh = int(geom["resized_width"]), int(geom["resized_height"])
        canvas, valid = canvas[py:py + rh, px:px + rw], valid[py:py + rh, px:px + rw]
    restored = F.interpolate(canvas[None, None], size=original_size, mode="bilinear", align_corners=False)[0, 0]
    restored_valid = F.interpolate(valid[None, None], size=original_size, mode="nearest")[0, 0] > 0.5
    return restored.numpy(), restored_valid.numpy()


def unload(model=None) -> None:
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_vecl():
    repo = SCRATCH / "VECL"
    if not repo.exists():
        subprocess.check_call(["git", "clone", "https://github.com/WVeLong/VECL.git", str(repo)])
        subprocess.check_call(["git", "-C", str(repo), "checkout", "--detach", VECL_COMMIT])
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    set_gate("G_VECL_COMMIT", head == VECL_COMMIT, head)
    builder = repo / "VECL" / "builder.py"
    builder.write_text(builder.read_text(encoding="utf-8").replace("from . import lightning\n", ""), encoding="utf-8")
    destination = SCRATCH / "vecl_miccai_final.ckpt"
    if not (destination.exists() and destination.stat().st_size == VECL_CKPT_SIZE):
        import requests
        part_paths = []
        for part in range(25):
            url = f"https://github.com/WVeLong/VECL/releases/download/v1.0.0/vecl_miccai_final.ckpt.part-{part:02d}"
            part_path = SCRATCH / f"vecl_miccai_final.ckpt.part-{part:02d}"
            part_paths.append(part_path)
            for attempt in range(1, 7):
                try:
                    with requests.get(url, stream=True, timeout=(30, 300)) as response:
                        response.raise_for_status()
                        with part_path.open("wb") as stream:
                            for chunk in response.iter_content(8 * 2**20):
                                if chunk:
                                    stream.write(chunk)
                    if part_path.stat().st_size <= 0:
                        raise IOError(f"empty VECL checkpoint part {part:02d}")
                    print(f"VECL checkpoint part {part:02d} downloaded on attempt {attempt}", flush=True)
                    break
                except (requests.RequestException, OSError) as exc:
                    part_path.unlink(missing_ok=True)
                    if attempt == 6:
                        raise
                    delay = min(60, 5 * 2 ** (attempt - 1))
                    print(f"VECL checkpoint part {part:02d} attempt {attempt} failed: {exc}; retry in {delay}s", flush=True)
                    time.sleep(delay)
        with destination.open("wb") as stream:
            for part_path in part_paths:
                with part_path.open("rb") as source:
                    shutil.copyfileobj(source, stream, 8 * 2**20)
    set_gate("G_VECL_CHECKPOINT", destination.stat().st_size == VECL_CKPT_SIZE and sha256_file(destination) == VECL_CKPT_SHA256,
             f"size={destination.stat().st_size}")
    sys.path.insert(0, str(repo))
    import omegaconf
    import VECL.builder as vecl_builder
    import VECL.models.transformer_backbones as backbones
    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    cfg = checkpoint["hyper_parameters"]
    cfg = omegaconf.OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg
    cfg.model.text.bert_type = "Laihaoran/BioClinicalMPBERT"
    original = backbones.load_weight
    backbones.load_weight = lambda model, path: model
    try:
        model = vecl_builder.build_VECL_model(cfg)
    finally:
        backbones.load_weight = original
    prefix = "VECL_model." if "pretrain" in cfg.experiment_name else "classification_model."
    state = model.state_dict()
    filtered = {}
    for key, value in checkpoint["state_dict"].items():
        normalized = key.split(prefix, 1)[-1] if key.startswith(prefix) else key
        if normalized in state:
            filtered[normalized] = value
    set_gate("G_VECL_STRICT", set(filtered) == set(state) and all(filtered[k].shape == state[k].shape for k in state),
             f"{len(filtered)}/{len(state)} tensors")
    model.load_state_dict(filtered, strict=True)
    return model.to("cuda").eval()


# ------------------------------------------------------------------------------------------ copied from V01b (verbatim)
def auroc(scores, labels):
    """Rank AUROC (ties averaged); nan when one class is missing."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s), float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


# ------------------------------------------------------------------------------------------ pure functions
def geometry(model, w, h):
    """Native preprocessing geometry, the formulas of E2.25's run_conns / run_vecl / RadZero worker."""
    if model == "CoNNS":
        scale = 518 / min(w, h)
        rw, rh = round(w * scale), round(h * scale)
        return {"original_width": w, "original_height": h, "resized_width": rw, "resized_height": rh, "canvas_width": rw,
                "canvas_height": rh, "pad_x": 0, "pad_y": 0, "crop_x": max(0, (rw - 518) // 2), "crop_y": max(0, (rh - 518) // 2),
                "crop_width": 518, "crop_height": 518}
    if model == "VECL":
        scale = 256 / max(w, h)
        rw, rh = int(w * scale), int(h * scale)
        if h >= w:
            rh = 256
        else:
            rw = 256
        return {"original_width": w, "original_height": h, "resized_width": rw, "resized_height": rh, "canvas_width": 256,
                "canvas_height": 256, "pad_x": (256 - rw) // 2, "pad_y": (256 - rh) // 2, "crop_x": 16, "crop_y": 16,
                "crop_width": 224, "crop_height": 224}
    return {"original_width": w, "original_height": h, "resized_width": w, "resized_height": h, "canvas_width": w,
            "canvas_height": h, "pad_x": 0, "pad_y": 0, "crop_x": 0, "crop_y": 0, "crop_width": w, "crop_height": h}


def to_grid(heat, valid, size=S):
    """Restored map (original pixels) -> [size, size] float32 on normalised image coordinates (bilinear, antialiased);
    a cell is outside the field of view (-inf) when less than half of it is valid."""
    t = torch.as_tensor(np.where(valid, heat, 0.0), dtype=torch.float32)[None, None]
    v = torch.as_tensor(valid, dtype=torch.float32)[None, None]
    num = F.interpolate(t, size=(size, size), mode="area")[0, 0]
    den = F.interpolate(v, size=(size, size), mode="area")[0, 0]
    grid = (num / den.clamp_min(1e-6)).numpy()
    return np.where(den.numpy() >= 0.5, grid, -np.inf).astype(np.float32)


def query_key(dataset, image_id, query):
    return hashlib.sha256(f"{dataset}|{image_id}|{query}".encode("utf-8")).hexdigest()[:16]


def test_rows(cache_dir):
    """V01 test rows in the cache's row order; `sample` is the row index V01b's load_cache gives them."""
    import pandas as pd
    rows = pd.concat([pd.read_csv(f) for f in sorted(Path(cache_dir).glob("shard_*.csv"))], ignore_index=True)
    rows["sample"] = np.arange(len(rows))
    return rows[~rows.role.eq("train")].reset_index(drop=True)


def rgb8(path):
    """FCR correction A1: PadChest-GR `I;16` is divided by 257 (never PIL's saturating convert)."""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype == np.uint16:
        a = np.rint(a.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = ((a - a.min()) / max(float(a.max() - a.min()), 1e-12) * 255).astype(np.uint8)
    return Image.fromarray(a).convert("RGB")


def presence_auroc(rows, scores):
    """Macro AUROC over PadChest-GR template findings (present vs absent) -> sanity gate only."""
    t = rows.assign(score=scores)
    t = t[(t.dataset == "PadChest-GR") & (t.kind == "template") & t.present.isin([0, 1])]
    vals = [auroc(g.score, g.present) for _, g in t.groupby("finding")]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def export(model, rows, raw_maps, raw_scores):
    """Restore every raw map to the original image, put it on the S x S grid and save v03/<model>.npz."""
    grids = np.zeros((len(rows), S, S), np.float16)
    for j, r in enumerate(rows.itertuples(index=False)):
        heat, valid = restore(raw_maps[j], model, geometry(model, int(r.width), int(r.height)))
        grids[j] = to_grid(heat, valid, S)
    np.savez_compressed(OUT / f"{model}.npz", sample=rows["sample"].to_numpy(np.int64), maps=grids,
                        score=np.asarray(raw_scores, np.float32),
                        key=np.array([query_key(r.dataset, r.image_id, r.query) for r in rows.itertuples(index=False)]))
    return grids


# ------------------------------------------------------------------------------------------ models
def per_image(rows):
    """[(image path, row positions)] in row order."""
    out = []
    for (ds, iid), g in rows.groupby(["dataset", "image_id"], sort=False):
        out.append((g.path.iloc[0], g.index.to_numpy()))
    return out


def run_conns(rows):
    matches = [p for p in find_files("conns.pth") if p.stat().st_size == 453984347 and sha256_file(p) == CONNS_CKPT_SHA256]
    set_gate("G_CONNS_CHECKPOINT", len(matches) == 1, str(matches))
    repo = matches[0].parents[1]
    sys.path[:0] = [str(repo), str(repo / "evaluation")]
    from common import clean_state_dict, model_args
    from conns.model import CoNNSModel
    from transformers import AutoImageProcessor, AutoTokenizer
    args = model_args()
    args.vision_model_path = str(repo / "external" / "rad-dino-maira-2")
    args.text_model_path = str(repo / "external" / "BiomedVLP-CXR-BERT-specialized")
    args.device = "cuda"
    model = CoNNSModel(args=args)
    checkpoint = torch.load(matches[0], map_location="cpu", weights_only=False)
    status = model.load_state_dict(clean_state_dict(checkpoint.get("model", checkpoint)), strict=False)
    set_gate("G_CONNS_STRICT", not status.missing_keys and not status.unexpected_keys, "checkpoint keys match")
    model.to("cuda").eval()
    processor = AutoImageProcessor.from_pretrained(args.vision_model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_path, trust_remote_code=True)
    maps, scores = [None] * len(rows), np.zeros(len(rows), np.float32)
    try:
        with torch.no_grad():
            for n, (path, pos) in enumerate(per_image(rows), 1):
                pixels = processor(rgb8(path), return_tensors="pt")["pixel_values"].to("cuda")
                tokens = tokenizer(rows["query"].iloc[pos].tolist(), padding="max_length", truncation=True, max_length=128,
                                   return_tensors="pt")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    output = model.compute_logits(pixel_values=pixels, encoded_key_phrases=[tokens])
                sims = output["similarity_scores"][0].float().cpu().numpy()
                side = int(math.isqrt(sims.shape[-1]))
                scores[pos] = output["logits"][0].float().cpu().numpy()
                for k, p in enumerate(pos):
                    maps[p] = sims[k].reshape(side, side)
                if n % 200 == 0:
                    print("CoNNS", n, flush=True)
    finally:
        unload(model)
    return maps, scores


def run_vecl(rows):
    import cv2
    from torchvision import transforms
    model = load_vecl()
    transform = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.4978], [0.2449])])
    maps, scores = [None] * len(rows), np.zeros(len(rows), np.float32)
    try:
        with torch.no_grad():
            for n, (path, pos) in enumerate(per_image(rows), 1):
                texts = rows["query"].iloc[pos].tolist()
                processed = model.process_class_prompts({i: [t] for i, t in enumerate(texts)}, "cuda")
                ids = torch.cat([processed[i]["caption_ids"] for i in range(len(texts))])
                mask = torch.cat([processed[i]["attention_mask"] for i in range(len(texts))])
                types = torch.cat([processed[i]["token_type_ids"] for i in range(len(texts))])
                query_l, query_g, _ = model.text_encoder_forward(ids, mask, types)
                query_l_memory = query_l.view(query_l.size(0), query_l.size(1), -1).permute(0, 2, 1)
                array = cv2.imread(str(path), 0)
                if array is None:
                    raise GateFailure(f"VECL image read failed: {path}")
                pixels = transform(Image.fromarray(model._resize_img(array, 256)).convert("RGB")).to("cuda")[None]
                image_l, image_g = model.image_encoder_forward(pixels)
                local = image_l.flatten(2).permute(0, 2, 1)
                i2t, attention = model.fusion_module(torch.cat([image_g.unsqueeze(1), local], 1), query_g, return_atten=True)
                t2i = model.fusion_module(torch.cat([query_g.unsqueeze(1), query_l_memory], 1), image_g).transpose(1, 0)
                logits = ((i2t + t2i) / 2)[0]
                scores[pos] = logits[:, 0].float().cpu().numpy()
                att = torch.stack(attention[-4:]).mean(0)[0, :, 1:].reshape(len(texts), 14, 14).float().cpu().numpy()
                for k, p in enumerate(pos):
                    maps[p] = att[k]
                if n % 200 == 0:
                    print("VECL", n, flush=True)
    finally:
        unload(model)
    return maps, scores


RADZERO_WORKER = r'''
"""V03 RadZero worker: fresh interpreter with transformers 4.39.3 (E2.25 inference code, per-image queries)."""
import json
import math
import sys

import numpy as np
import pandas as pd
import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

config = json.loads(open(sys.argv[1], encoding="utf-8").read())
rows = pd.read_csv(config["rows"])


def rgb8(path):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype == np.uint16:
        a = np.rint(a.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = ((a - a.min()) / max(float(a.max() - a.min()), 1e-12) * 255).astype(np.uint8)
    return Image.fromarray(a).convert("RGB")


tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["revision"])
processor = AutoImageProcessor.from_pretrained(config["model_id"], revision=config["revision"], use_fast=False)
model = AutoModel.from_pretrained(config["model_id"], revision=config["revision"], trust_remote_code=True,
                                  torch_dtype=torch.float32).to("cuda").eval()
maps, scores = [None] * len(rows), np.zeros(len(rows), np.float32)
with torch.inference_mode():
    for n, (_, g) in enumerate(rows.groupby(["dataset", "image_id"], sort=False), 1):
        pos = g.index.to_numpy()
        encoded = tokenizer(g["query"].tolist(), padding=True, truncation=True, return_tensors="pt").to("cuda")
        processed = processor(rgb8(g.path.iloc[0]))
        pixels = torch.as_tensor(np.asarray(processed["pixel_values"]), dtype=torch.float32, device="cuda")
        output = model.compute_logits(pixels, [encoded])
        raw = output["logits"].detach().float().reshape(-1).cpu().numpy()
        sims = output["similarity_scores"].detach().float().squeeze()
        if sims.ndim == 1:
            sims = sims.unsqueeze(0)
        if sims.shape[0] != len(pos) and sims.shape[-1] == len(pos):
            sims = sims.transpose(0, 1)
        tokens = sims.shape[-1]
        side = int(math.isqrt(tokens))
        if side * side != tokens:
            side = int(math.isqrt(tokens - 1))
            sims = sims[:, 1:]
        m = torch.sigmoid(sims.reshape(len(pos), side, side)).cpu().numpy()
        if raw.shape != (len(pos),) or not np.isfinite(m).all():
            raise RuntimeError(f"unexpected RadZero output: {raw.shape}")
        scores[pos] = raw
        for k, p in enumerate(pos):
            maps[p] = m[k]
        if n % 200 == 0:
            print("RadZero", n, flush=True)
np.savez(config["out"], maps=np.stack(maps).astype(np.float32), scores=scores, transformers=np.asarray([transformers.__version__]))
'''


def run_radzero(rows):
    pip_install(RADZERO_PINS)
    rows_path, config_path, worker_path, out_path = (SCRATCH / "radzero_rows.csv", SCRATCH / "radzero_config.json",
                                                     SCRATCH / "radzero_worker.py", SCRATCH / "radzero_raw.npz")
    rows[["dataset", "image_id", "query", "path"]].to_csv(rows_path, index=False)
    config_path.write_text(json.dumps({"rows": str(rows_path), "model_id": RADZERO_ID, "revision": RADZERO_REVISION,
                                       "out": str(out_path)}), encoding="utf-8")
    worker_path.write_text(RADZERO_WORKER, encoding="utf-8")
    code = subprocess.call([sys.executable, str(worker_path), str(config_path)])
    set_gate("G_RADZERO_WORKER", code == 0 and out_path.exists(), f"return code {code}")
    z = np.load(out_path)
    set_gate("G_RADZERO_TRANSFORMERS", str(z["transformers"][0]) == "4.39.3", str(z["transformers"][0]))
    return list(z["maps"]), z["scores"]


# ------------------------------------------------------------------------------------------ run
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


def run(models=MODELS, runners=None):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    summary = {"status": "ERROR", "models": {}, "grid": S}
    try:
        caches = sorted(glob.glob(CACHE_GLOB, recursive=True))
        set_gate("G_CACHE_ROWS", bool(caches), f"V01a caches: {caches}")
        cache = Path(caches[0]).parent
        rows = test_rows(cache)
        rows["path"] = runners["paths"](rows) if runners else image_paths(rows)
        summary.update({"cache": str(cache), "n_rows": int(len(rows)), "per_dataset": rows.dataset.value_counts().to_dict()})
        set_gate("G_ROWS", len(rows) > 0 and rows.dataset.isin(["PadChest-GR", "ChestX-Det10"]).all(), summary["per_dataset"])
        if not runners:
            pip_install(VECL_PINS)
        for model in models:
            t0 = time.time()
            try:
                run_model = (runners or {"CoNNS": run_conns, "VECL": run_vecl, "RadZero": run_radzero})[model]
                maps, scores = run_model(rows)
                grids = export(model, rows, maps, scores)
                finite = np.isfinite(grids.astype(np.float32)).any(axis=(1, 2)).all() and np.isfinite(scores).all()
                sanity = presence_auroc(rows, scores)
                ok = bool(finite and sanity >= MIN_TEMPLATE_AUROC)
                summary["models"][model] = {"status": "COMPLETE" if ok else "GATE_FAIL", "n": int(len(grids)),
                                            "template_presence_auroc": sanity, "finite": bool(finite),
                                            "minutes": (time.time() - t0) / 60}
                gates[f"G_{model.upper()}_SANITY"] = {"pass": ok, "detail": f"finite={finite} template AUROC={sanity:.3f}"}
            except Exception as e:  # noqa: BLE001 -- one model failing must not lose the others
                summary["models"][model] = {"status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                print(f"[v03] {model} failed: {e}", flush=True)
        done = [m for m in models if summary["models"].get(m, {}).get("status") == "COMPLETE"]
        summary["status"] = "COMPLETE" if len(done) == len(models) else ("PARTIAL" if done else "ERROR")
    except GateFailure as e:
        summary["status"] = "GATE_FAIL"
        summary["error"] = str(e)
    summary["gates"] = gates
    summary["runtime_min"] = (time.time() - started) / 60
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not os.environ.get("V03_SKIP_RUN"):
    run()
