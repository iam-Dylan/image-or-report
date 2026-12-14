"""V14b — the control decoder and a threshold-free side reading on the side-swap probe (the design note).

Panel review of the ICAART paper (2026-11-08): the probe reported the attention decoder only, with boxes from a 0.5 threshold, so
(i) its bare-query side reading had no control and (ii) "it gives no box" could not be told apart from "it reads the image".
Both V04 heads are retrained exactly as V04b, V06b and V10b did (functions copied verbatim from V10b, AST-pinned): `treatment`
(attention + visual tokens + context-free span embedding) and `control` (the same network with the attention zeroed), training rows
= VinBigData + PadChest-GR train/val sentences of patients not held out, config TRAIN, seeds 0-2, probabilities averaged.
Targets, never trained on:
- V05's rows in the V01a cache: 1,238 boxed PadChest-GR test sentences (`original`) and 966 boxed ChestX-Det10 test rows (`no_side`);
- every V06a row: 353 PadChest-GR side sentences `swapped`, 593 ChestX-Det10 unilateral rows `true_side` / `false_side`;
- every V10a row: V08e v1's 800 unused ChestX-Det10 training rows (`fresh`) without, with the true and with the false side word,
  and the 353 PadChest-GR side sentences with their side words removed (`no_side`).
Per (target, arm): boxes (V06's map_boxes on probability >= 0.5) and their half, the half of the map's arg-max cell (always one
half: a forced commitment), left_share, max_prob, union IoU, presence logit, the reference half (V06a's box_half) and an integer
cluster (rank of the image id; no identifier leaves the kernel). The training cache and each target cache are loaded one at a time.
No reading rule is set beforehand; scripts/v14_read.py reports the shares and paired treatment - control differences.
Output: predictions.jsonl (no sentence text, no identifiers) and run_summary.json.
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np

SEED = 20261020
OUT = "/kaggle/working/v14b"
INPUT_GLOB = "/kaggle/input/**/v01a/run_summary.json"
V04A_GLOB = "/kaggle/input/**/v04a/run_summary.json"
V06A_GLOB = "/kaggle/input/**/v06a/run_summary.json"
V10A_GLOB = "/kaggle/input/**/v10a/run_summary.json"
UP = 4                        # mask logits at (UP*G) x (UP*G)
TRAIN = {"epochs": 15, "batch": 64, "lr": 1e-3, "weight_decay": 1e-4, "width": 64, "q_dropout": 0.2}
MAIN_SEEDS = (0, 1, 2)
VAL_SHARE = 0.1               # training images held out for a fit readout only; no model selection
HEAD_THRESHOLD = 0.5
MIN_TRAIN = 1000              # V04b's G_N_TRAIN
N_V05_TARGETS = 2204          # V05a: 1,238 boxed PadChest-GR sentences + 966 boxed ChestX-Det10 rows
ARMS = ("treatment", "control")


# ------------------------------------------------------------------------------------------ copied from V10b (verbatim)
def box_mask(boxes, size):
    """Normalized boxes -> bool [size, size] union mask (cell centres inside a box)."""
    m = np.zeros((size, size), bool)
    c = (np.arange(size) + 0.5) / size
    for x1, y1, x2, y2 in boxes:
        m |= ((c[None, :] >= x1) & (c[None, :] <= x2)) & ((c[:, None] >= y1) & (c[:, None] <= y2))
    return m


def pick_cache(summaries):
    """Deviation 001: among attached V01a caches {dir: run_summary}, the COMPLETE one with the most rows, else the one
    with the most rows (G_CACHE then fails)."""
    return max(summaries, key=lambda d: (summaries[d].get("status") == "COMPLETE", summaries[d].get("n_done", 0)))


def split_train_images(image_ids, share=VAL_SHARE, seed=SEED):
    """Deterministic held-out set of training images (fit readout only)."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(set(image_ids)))
    val = set(rng.choice(ids, int(round(share * len(ids))), replace=False).tolist()) if len(ids) else set()
    return val


def load_cache(input_dir):
    """-> summary, samples, attn [N,L,H,G,G] f16, attn_last, mass [N,L,H] f32, qemb [N,D] f16, vis [n_images, G*G, D] f16
    (full width, indexed by image_idx; no projection)."""
    import pandas as pd
    d = Path(input_dir)
    summ = json.loads((d / "run_summary.json").read_text())
    rows, attn, last, mass, qemb = [], [], [], [], []
    for csv in sorted(d.glob("shard_*.csv")):
        z = np.load(csv.with_suffix(".npz"))
        rows.append(pd.read_csv(csv))
        attn.append(z["attn"])
        last.append(z["attn_last"])
        mass.append(z["mass"])
        qemb.append(z["qemb"])
    samples = pd.concat(rows, ignore_index=True)
    attn, last, mass, qemb = np.concatenate(attn), np.concatenate(last), np.concatenate(mass), np.concatenate(qemb)
    vis = None
    for f in sorted(d.glob("vision_*.npz")):
        z = np.load(f)
        v = z["vis"]
        if vis is None:
            vis = np.zeros((int(summ["n_images"]),) + v.shape[1:], np.float16)
        vis[z["image_idx"]] = v.astype(np.float16)
    return summ, samples, attn, last, mass, qemb, vis


def merge_caches(parts):
    """V04: [(summary, samples, attn, attn_last, mass, qemb, vis)] -> one cache; image_idx of each later part is shifted
    past the earlier parts' images and `source` records the part. The merged status is COMPLETE only when every part is."""
    import pandas as pd
    dims = [p[0]["dims"] for p in parts]
    if any(d != dims[0] for d in dims):
        raise ValueError(f"caches differ in dims: {dims}")
    samples, vis, offset = [], [], 0
    for j, (summ, smp, *_, v) in enumerate(parts):
        smp = smp.copy()
        smp["image_idx"] = smp.image_idx.astype(int) + offset
        smp["source"] = j                                   # 0 = the V01a cache, 1.. = V04a caches
        samples.append(smp)
        vis.append(v)
        offset += int(summ["n_images"])
    summ = {"status": "COMPLETE" if all(p[0].get("status") == "COMPLETE" for p in parts) else "PARTIAL",
            "n_done": int(sum(p[0].get("n_done", 0) for p in parts)), "shards": int(sum(p[0].get("shards", 0) for p in parts)),
            "n_images": offset, "dims": dims[0], "model": parts[0][0].get("model"), "versions": parts[0][0].get("versions"),
            "parts": [{k: p[0].get(k) for k in ("status", "n_done", "n_images")} for p in parts]}
    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    return (summ, pd.concat(samples, ignore_index=True), cat(2), cat(3), cat(4), cat(5),
            None if any(v is None for v in vis) else np.concatenate(vis))


def merge_low_mem(dirs):
    """merge_caches() with one part in memory at a time: the merged arrays are filled part by part. merge_caches holds the
    parts and their concatenation together (~2x the cache), which Kaggle's RAM kills on V01a + V04a + V06a (14 GB)."""
    sums = [json.loads((Path(d) / "run_summary.json").read_text()) for d in dirs]
    rows, imgs = sum(int(s["n_done"]) for s in sums), sum(int(s["n_images"]) for s in sums)
    light, big, vbig, r, v = [], None, None, 0, 0
    for d, s in zip(dirs, sums):
        summ, smp, *arrs, vis = load_cache(d)
        if len(smp) != int(s["n_done"]) or vis is None or len(vis) != int(s["n_images"]):
            raise ValueError(f"{d}: cache rows/images differ from its run_summary")
        if big is None:
            big = [np.zeros((rows,) + a.shape[1:], a.dtype) for a in arrs]
            vbig = np.zeros((imgs,) + vis.shape[1:], np.float16)
        for dst, a in zip(big, arrs):
            dst[r:r + len(smp)] = a
        vbig[v:v + len(vis)] = vis
        r, v = r + len(smp), v + len(vis)
        light.append((summ, smp) + (np.zeros(0),) * 4 + (None,))
        del arrs, vis
    merged = merge_caches(light)
    return (merged[0], merged[1], *big, vbig)


def make_head(n_attn, d_vis, d_q, width=64, up=UP, q_dropout=0.2, depth=2):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv2d(n_attn, width, 1)
            self.v = nn.Conv2d(d_vis, width, 1)
            self.q = nn.Linear(d_q, 4 * width)
            layers = [nn.Conv2d(2 * width, width, 3, padding=1), nn.GELU()]
            for _ in range(depth - 1):
                layers += [nn.Conv2d(width, width, 3, padding=1), nn.GELU()]
            self.body = nn.Sequential(*layers)
            self.mask = nn.Conv2d(width, 1, 1)
            self.pres = nn.Linear(width, 1)

        def forward(self, a, v, q):
            x = torch.cat([self.a(a), self.v(v)], dim=1)
            q = nn.functional.dropout(q, q_dropout, self.training)
            g, b = self.q(q).chunk(2, dim=1)
            x = x * (1 + torch.tanh(g[:, :, None, None])) + b[:, :, None, None]     # bounded FiLM (design section 5)
            h = self.body(x)
            m = nn.functional.interpolate(self.mask(h), scale_factor=up, mode="bilinear", align_corners=False)
            return m[:, 0], self.pres(h.amax(dim=(2, 3)))[:, 0]

    return Head()


def train_head(data, use_attn, seed, device, cfg=None, layer=None, log=None, tag="", mass=False):
    """data: dict of arrays attn [N,C,G,G] f16, vis_idx [N], vis [M,Dv,G,G] f16, q [N,Dq] f16, mask [N,S,S] f16,
    present [N] f32 (only 0/1 rows are trained), train_idx. use_attn=False zeroes the attention input (control);
    layer=(lo, hi) keeps only those attention channels (V02); mass=True weights each map by its image mass
    (deviation 001, treatment_mass)."""
    import torch
    cfg = cfg or TRAIN
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_head(data["attn"].shape[1], data["vis"].shape[1], data["q"].shape[1], cfg["width"],
                      q_dropout=cfg.get("q_dropout", 0.0), depth=cfg.get("depth", 2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    idx = np.array(data["train_idx"])
    n_steps = cfg["epochs"] * int(np.ceil(len(idx) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(n_steps, 1))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rng = np.random.default_rng(seed)
    for ep in range(cfg["epochs"]):
        model.train()
        rng.shuffle(idx)
        tot = 0.0
        for s in range(0, len(idx), cfg["batch"]):
            b = idx[s:s + cfg["batch"]]
            a, v, q, m, pr = batch_tensors(data, b, device, use_attn, layer, mass)
            lm, lp = model(a, v, q)
            loss = bce(lp, pr)
            if pr.sum() > 0:
                loss = loss + (bce(lm, m, reduction="none").mean(dim=(1, 2)) * pr).sum() / pr.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
        if log is not None:
            log.append({"tag": tag, "seed": seed, "epoch": ep, "loss": tot / max(1, int(np.ceil(len(idx) / cfg["batch"])))})
    return model.eval()


def batch_tensors(data, b, device, use_attn, layer, mass=False):
    import torch
    a = torch.as_tensor(data["attn"][b]).to(device).float()
    a = a * (a.shape[-1] * a.shape[-2])        # cache maps sum to 1 over the grid (V01a renormalises); a flat map becomes 1 per cell
    if mass:                                   # deviation 001: image mass per (layer, head), scaled to mean 1 on training rows
        w = torch.as_tensor(data["mass"][b]).to(device).float() / float(data["mass_scale"])
        a = a * w[:, :, None, None]
    if layer is not None:
        keep = torch.zeros(a.shape[1], device=device)
        keep[layer[0]:layer[1]] = 1
        a = a * keep[None, :, None, None]
    if not use_attn:
        a = torch.zeros_like(a)
    v = torch.as_tensor(data["vis"][data["vis_idx"][b]]).to(device).float()
    q = torch.as_tensor(data["q"][b]).to(device).float()
    m = torch.as_tensor(data["mask"][b]).to(device).float()
    pr = torch.as_tensor(data["present"][b]).to(device).float()
    return a, v, q, m, pr


def predict(models, data, idx, device, use_attn, layer=None, batch=128, mass=False):
    """-> prob maps [n, S, S] float32 (mean over models), presence logits [n]."""
    import torch
    maps, pres = [], []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = np.asarray(idx[s:s + batch])
            a, v, q, _, _ = batch_tensors(data, b, device, use_attn, layer, mass)
            pm, pp = 0, 0
            for mdl in models:
                lm, lp = mdl(a, v, q)
                pm, pp = pm + torch.sigmoid(lm), pp + lp
            maps.append((pm / len(models)).cpu().numpy())
            pres.append((pp / len(models)).cpu().numpy())
    return np.concatenate(maps), np.concatenate(pres)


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


def map_boxes(mask):
    """bool [S, S] -> normalised xyxy bounding boxes of its 8-connected components (row = y, column = x)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    S = mask.shape[0]
    return [[sl[1].start / S, sl[0].start / S, sl[1].stop / S, sl[0].stop / S] for sl in ndimage.find_objects(lab)] if n else []


def left_share(prob):
    """Share of a probability map's mass in the image's left half (columns < S/2)."""
    prob = np.asarray(prob, np.float64)
    return float(prob[:, : prob.shape[1] // 2].sum() / max(prob.sum(), 1e-12))

# ------------------------------------------------------------------------------------------ copied from V06a (verbatim)
def box_half(boxes):
    """'imgL' / 'imgR' when every box lies in that half of the image (image left = patient right), else None."""
    if not boxes:
        return None
    return "imgL" if max(b[2] for b in boxes) <= 0.5 else "imgR" if min(b[0] for b in boxes) >= 0.5 else None


# ------------------------------------------------------------------------------------------ V14b
def pred_half(boxes):
    """Half of a set of predicted boxes: 'imgL' / 'imgR', 'across' when they cross the midline, 'none' without a box."""
    return "none" if not boxes else box_half(boxes) or "across"


def argmax_half(prob):
    """Half of the arg-max cell of a [S, S] map (column < S/2 is the image's left): a reading that always commits."""
    _, x = np.unravel_index(int(np.argmax(prob)), prob.shape)
    return "imgL" if x < prob.shape[1] // 2 else "imgR"


def target_data(samples, attn, qemb, vis, dims):
    """A cache's arrays in train_head/predict's layout; targets need no masks or presence labels."""
    L, H, G = dims["layers"], dims["heads"], dims["grid"]
    n = len(samples)
    return {"attn": attn.reshape(n, L * H, G, G), "vis": vis.reshape(vis.shape[0], G, G, -1).transpose(0, 3, 1, 2),
            "vis_idx": samples.image_idx.to_numpy().astype(int), "q": qemb, "mask": np.zeros((n, 1, 1), np.float16),
            "present": np.zeros(n, np.float32)}


def records(models, data, idx, samples, src, variant, device):
    """One record per (target, arm); `image_id` is kept only to number the clusters and is dropped before writing."""
    out = []
    for arm in ARMS:
        maps, pres = predict(models[arm], data, idx, device, arm == "treatment")
        for j, i in enumerate(idx):
            r = samples.iloc[i]
            ref = json.loads(r.boxes_norm)
            hb = map_boxes(maps[j] >= HEAD_THRESHOLD)
            out.append({"sample": int(src[j]), "variant": str(variant[j]), "dataset": r.dataset, "role": r.role, "arm": arm,
                        "image_id": str(r.image_id), "gt_half": box_half(ref) or ("none" if not ref else "both"),
                        "boxes": hb, "box_half": pred_half(hb), "argmax_half": argmax_half(maps[j]),
                        "left_share": left_share(maps[j]), "max_prob": float(maps[j].max()), "iou": union_iou(ref, hb),
                        "presence_logit": float(pres[j])})
    return out


def run(device=None, seeds=MAIN_SEEDS, cfg=None, paths=None):
    """paths (tests): {"v01a", "v04a", "v06a", "v10a"} directories instead of the Kaggle globs."""
    import pandas as pd
    import torch
    started = time.time()
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    gates = {}

    def gate(name, ok, detail=""):
        gates[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        return bool(ok)

    def finish(summary):
        summary["gates"] = gates
        summary["runtime_min"] = (time.time() - started) / 60
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary

    def found(glob_pat, key):
        if paths is not None:
            return [str(Path(paths[key]) / "run_summary.json")] if paths.get(key) else []
        return sorted(glob.glob(glob_pat, recursive=True))

    cfg = cfg or TRAIN
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if paths is None and not gate("G_GPU", device != "cpu", device):
        return finish({"status": "GATE_FAIL"})
    v01a = {str(Path(f).parent): json.loads(Path(f).read_text()) for f in found(INPUT_GLOB, "v01a")}
    v04a, v06a, v10a = found(V04A_GLOB, "v04a"), found(V06A_GLOB, "v06a"), found(V10A_GLOB, "v10a")
    if not gate("G_INPUTS", v01a and v04a and v06a and v10a, f"v01a={list(v01a)} v04a={v04a} v06a={v06a} v10a={v10a}"):
        return finish({"status": "GATE_FAIL"})
    summ, samples, attn, attn_last, mass, qemb, vis = merge_low_mem([pick_cache(v01a), Path(v04a[0]).parent])
    del attn_last
    dims = summ["dims"]
    L, H, G = dims["layers"], dims["heads"], dims["grid"]
    S = UP * G
    if not gate("G_CACHE", summ["status"] == "COMPLETE" and vis is not None, json.dumps(summ["parts"])):
        return finish({"status": "GATE_FAIL"})
    # V04b's training data, unchanged
    boxes_all = [json.loads(x) for x in samples.boxes_norm]
    masks = np.stack([box_mask(x, S) for x in boxes_all]).astype(np.float16)
    vis_arr = vis.reshape(vis.shape[0], G, G, -1).transpose(0, 3, 1, 2)
    train_mask = samples.role.eq("train").to_numpy()
    data = {"attn": attn.reshape(len(samples), L * H, G, G), "vis": vis_arr,
            "vis_idx": samples.image_idx.to_numpy().astype(int), "q": qemb, "mask": masks,
            "present": np.clip(samples.present.to_numpy().astype(np.float32), 0, 1), "mass": mass.reshape(len(samples), L * H)}
    val_images = split_train_images(samples.image_id[train_mask])
    is_val = samples.image_id.isin(val_images).to_numpy()
    data["train_idx"] = np.flatnonzero(train_mask & ~is_val & samples.present.isin([0, 1]).to_numpy())
    gate("G_N_TRAIN", len(data["train_idx"]) >= MIN_TRAIN, f"training queries={len(data['train_idx'])}")
    log = []
    models = {arm: [train_head(data, arm == "treatment", s, device, cfg, log=log, tag=arm) for s in seeds] for arm in ARMS}
    gate("G_FIT", all(np.isfinite(r["loss"]) for r in log), f"last losses={[r['loss'] for r in log[-2 * len(seeds):]]}")
    print(f"[v14b] trained at {(time.time() - started) / 60:.1f} min", flush=True)
    # targets 1: V05's rows in the V01a part of the training merge
    v05 = np.flatnonzero(((samples.source == 0) & samples.role.ne("train") & samples.present.eq(1)
                          & (samples.kind.eq("sentence") | samples.dataset.eq("ChestX-Det10"))).to_numpy())
    gate("G_V05", len(v05) == N_V05_TARGETS, f"V05 rows={len(v05)}")
    variant = np.where(samples.dataset.iloc[v05].eq("PadChest-GR"), "original", "no_side")
    recs = records(models, data, v05, samples, v05, variant, device)
    n_train = int(len(data["train_idx"]))
    del data, attn, vis, vis_arr, masks, mass, qemb
    # targets 2 and 3: every V06a and V10a row, one cache at a time
    counts = {"v05": int(len(v05))}
    for key, dirs in (("v06a", v06a), ("v10a", v10a)):
        tsum, tsmp, tattn, _, _, tq, tvis = load_cache(Path(dirs[0]).parent)
        ok = (tsum.get("status") == "COMPLETE" and tvis is not None and tsum["dims"] == dims and len(tsmp) == tsum["n_done"]
              and tsmp.src_sample.notna().all() and not tsmp.role.eq("train").any())
        if not gate(f"G_{key.upper()}", ok, f"rows={len(tsmp)} status={tsum.get('status')}"):
            return finish({"status": "GATE_FAIL"})
        idx = np.arange(len(tsmp))
        recs += records(models, target_data(tsmp, tattn, tq, tvis, dims), idx, tsmp, tsmp.src_sample.astype(int).to_numpy(),
                        tsmp.variant.astype(str).to_numpy(), device)
        counts[key] = int(len(tsmp))
        del tattn, tq, tvis
    ids = {k: n for n, k in enumerate(sorted({r["image_id"] for r in recs}))}
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in recs:
            r["cluster"] = ids[r.pop("image_id")]
            stream.write(json.dumps(r) + "\n")
    df = pd.DataFrame(recs)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    readout = df.groupby(["arm", "dataset", "role", "variant"]).agg(
        n=("iou", "size"), mean_iou=("iou", "mean"), no_box=("box_half", lambda s: int((s == "none").sum()))).reset_index()
    status = "COMPLETE" if all(g["pass"] for g in gates.values()) else "GATE_FAIL"
    return finish({"status": status, "targets": counts, "n_records": int(len(df)), "n_train": n_train,
                   "head_threshold": HEAD_THRESHOLD, "seeds": list(seeds), "train": cfg, "dims": dims,
                   "readout": readout.to_dict("records")})


if __name__ == "__main__" and not os.environ.get("V14B_SKIP_RUN"):
    run()
