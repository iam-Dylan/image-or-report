"""V15b — the input ablation with a contextual sentence embedding (the design note).

V04b's heads are retrained on V04b's training data (functions copied verbatim from V10b and V04b, AST-pinned) in four arms that
differ only in their inputs: attention on or zeroed, and the sentence as V04b's context-free span embedding (`qemb`) or as V15a's
contextual one (`qctx`, MedGemma's last hidden layer over the span, read without the image):
  treatment (A, qemb) | control (0, qemb) | treatment_ctx (A, qctx) | control_ctx (0, qctx).
Seeds 0-2, config TRAIN, probabilities averaged, no model selection. Pointing Game on V04's primary set (held-out unseen
variable-position PadChest-GR sentences, 882) and on V01's (official test split, 202), paired patient bootstrap for the contrasts
below. No reading rule is set beforehand.
Output: run_summary.json (arm means, contrasts) and per_sample.csv (arm, sample, set, subgroup, pg; no identifier, no text).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SEED = 20261020
OUT = "/kaggle/working/v15b"
INPUT_GLOB = "/kaggle/input/**/v01a/run_summary.json"
V04A_GLOB = "/kaggle/input/**/v04a/run_summary.json"
V15A_GLOB = "/kaggle/input/**/v15a/run_summary.json"
UP = 4                        # mask logits at (UP*G) x (UP*G)
TRAIN = {"epochs": 15, "batch": 64, "lr": 1e-3, "weight_decay": 1e-4, "width": 64, "q_dropout": 0.2}
MAIN_SEEDS = (0, 1, 2)
VAL_SHARE = 0.1               # training images held out for a fit readout only; no model selection
MIN_TRAIN = 1000              # V04b's G_N_TRAIN
DIFFUSE_LABELS = ("air trapping", "chronic changes", "volume loss", "bronchovascular markings", "hyperinflated lung",
                  "hypoexpansion")


NEAR_FIXED_LABELS = ("mastectomy", "gynecomastia", "mammary prosthesis", "surgery breast", "cervical rib", "surgery neck",
                     "humeral fracture", "non axial articular degenerative changes", "minor fissure thickening")


N_BOOT = 2000


CI_LEVEL = 0.95
ARMS = {"treatment": (True, "qemb"), "control": (False, "qemb"), "treatment_ctx": (True, "qctx"), "control_ctx": (False, "qctx")}
CONTRASTS = (("treatment", "control"), ("treatment_ctx", "control_ctx"), ("treatment", "control_ctx"),
             ("control_ctx", "control"), ("treatment_ctx", "treatment"))
EXPECTED = {"held_out": 882, "official": 202}   # V04b's primary set and V01's, as V04b counted them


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


# ------------------------------------------------------------------------------------------ copied from V04b and V15a (verbatim)
def pointing_game(prob, boxes):
    """1.0 when the argmax cell centre lies inside any box."""
    size = prob.shape[-1]
    y, x = np.unravel_index(int(np.argmax(prob)), prob.shape)
    return float(box_mask(boxes, size)[y, x])


def paired_bootstrap(delta, groups, n_boot=N_BOOT, seed=SEED, level=CI_LEVEL):
    """Mean of per-sample differences with a cluster bootstrap over `groups` (patients)."""
    delta, groups = np.asarray(delta, float), np.asarray(groups)
    if len(delta) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "n_groups": 0}
    keys, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=delta, minlength=len(keys))
    cnts = np.bincount(inv, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        reps.append(sums[pick].sum() / cnts[pick].sum())
    lo, hi = np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(delta.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(delta)),
            "n_groups": int(len(keys))}


def label_subgroup(labels):
    """'|'-joined PadChest labels -> "diffuse" / "near_fixed" / "focal" (deviation 001)."""
    labs = {x for x in str(labels if isinstance(labels, str) else "").split("|") if x}
    if labs & set(DIFFUSE_LABELS):
        return "diffuse"
    if labs & set(NEAR_FIXED_LABELS):
        return "near_fixed"
    return "focal"


def row_key(dataset, image_id, query):
    return hashlib.sha256(f"{dataset}|{image_id}|{query}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------ V15b
def load_qctx(v15a_dir, samples):
    """V15a's embeddings in merge order -> (qctx [N, D] float16, found [N] bool, keys match)."""
    parts, rows, keys, q, found = [], [], [], [], []
    for f in sorted(Path(v15a_dir).glob("qctx_*.npz")):
        with np.load(f) as z:
            parts.append(z["part"]), rows.append(z["row"]), keys.append(z["key"]), q.append(z["qctx"]), found.append(z["found"])
    part, row, key = np.concatenate(parts).astype(int), np.concatenate(rows).astype(int), np.concatenate(keys)
    q, found = np.concatenate(q), np.concatenate(found)
    offset = {j: int((samples.source < j).sum()) for j in np.unique(part)}
    pos = np.array([offset[p] + r for p, r in zip(part, row)])
    out_q, out_f = np.zeros((len(samples), q.shape[1]), np.float16), np.zeros(len(samples), bool)
    out_q[pos], out_f[pos] = q, found
    want = [row_key(d, i, s) for d, i, s in zip(samples.dataset, samples.image_id, samples["query"])]
    have = np.full(len(samples), "", dtype=object)
    have[pos] = key
    return out_q, out_f, len(pos) == len(samples) and all(a == b for a, b in zip(have, want))


def run(device=None, seeds=MAIN_SEEDS, cfg=None, paths=None, n_boot=N_BOOT, expected=None):
    """paths (tests): {"v01a", "v04a", "v15a"} directories instead of the Kaggle globs."""
    import pandas as pd
    import torch
    started = time.time()
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    gates = {}
    expected = expected or EXPECTED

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
    v04a, v15a = found(V04A_GLOB, "v04a"), found(V15A_GLOB, "v15a")
    if not gate("G_INPUTS", v01a and v04a and v15a, f"v01a={list(v01a)} v04a={v04a} v15a={v15a}"):
        return finish({"status": "GATE_FAIL"})
    v15_summ = json.loads(Path(v15a[0]).read_text())
    summ, samples, attn, attn_last, mass, qemb, vis = merge_low_mem([pick_cache(v01a), Path(v04a[0]).parent])
    del attn_last
    dims = summ["dims"]
    L, H, G = dims["layers"], dims["heads"], dims["grid"]
    S = UP * G
    if not gate("G_CACHE", summ["status"] == "COMPLETE" and vis is not None, json.dumps(summ["parts"])):
        return finish({"status": "GATE_FAIL"})
    qctx, have_ctx, aligned = load_qctx(Path(v15a[0]).parent, samples)
    if not gate("G_QCTX", v15_summ.get("status") == "COMPLETE" and aligned and (~have_ctx).sum() <= 0.01 * len(samples),
                f"aligned={aligned} missing={int((~have_ctx).sum())}/{len(samples)} v15a={v15_summ.get('status')}"):
        return finish({"status": "GATE_FAIL"})
    samples["seen"] = samples.seen.astype(str).str.lower().eq("true")
    samples["localizable"] = samples.boxes_norm.ne("[]")
    boxes_all = [json.loads(x) for x in samples.boxes_norm]
    masks = np.stack([box_mask(x, S) for x in boxes_all]).astype(np.float16)
    train_mask = samples.role.eq("train").to_numpy()
    data = {"attn": attn.reshape(len(samples), L * H, G, G), "vis": vis.reshape(vis.shape[0], G, G, -1).transpose(0, 3, 1, 2),
            "vis_idx": samples.image_idx.to_numpy().astype(int), "q": qemb, "mask": masks,
            "present": np.clip(samples.present.to_numpy().astype(np.float32), 0, 1), "mass": mass.reshape(len(samples), L * H)}
    val_images = split_train_images(samples.image_id[train_mask])
    is_val = samples.image_id.isin(val_images).to_numpy()
    data["train_idx"] = np.flatnonzero(train_mask & ~is_val & samples.present.isin([0, 1]).to_numpy())
    gate("G_N_TRAIN", len(data["train_idx"]) >= MIN_TRAIN, f"training queries={len(data['train_idx'])}")
    base = (~pd.Series(train_mask, index=samples.index)) & samples.dataset.eq("PadChest-GR") & ~samples.seen \
        & samples.localizable & samples.position.eq("variable")
    sets = {"held_out": np.flatnonzero((base & (samples.source == 1)).to_numpy()),
            "official": np.flatnonzero((base & (samples.source == 0)).to_numpy())}
    if not gate("G_SETS", all(len(sets[k]) == expected[k] for k in expected), {k: len(v) for k, v in sets.items()}):
        return finish({"status": "GATE_FAIL"})
    log, pg = [], {}
    for arm, (use_attn, qname) in ARMS.items():
        d = dict(data, q=qemb if qname == "qemb" else qctx)
        models = [train_head(d, use_attn, s, device, cfg, log=log, tag=arm) for s in seeds]
        for name, idx in sets.items():
            maps, _ = predict(models, d, idx, device, use_attn)
            pg[(arm, name)] = np.array([pointing_game(maps[j], boxes_all[i]) for j, i in enumerate(idx)])
        print(f"[v15b] {arm} at {(time.time() - started) / 60:.1f} min", flush=True)
    gate("G_FIT", all(np.isfinite(r["loss"]) for r in log), f"last losses={[r['loss'] for r in log[-len(seeds):]]}")
    readout = {}
    rows = []
    for name, idx in sets.items():
        patients = samples.patient_id.iloc[idx].astype(str).to_numpy()
        sub = np.array([label_subgroup(x) for x in samples.labels.iloc[idx]])
        r = {"n": int(len(idx)), "pg": {arm: float(pg[(arm, name)].mean()) for arm in ARMS}, "contrasts": {}}
        for a, b in CONTRASTS:
            delta = pg[(a, name)] - pg[(b, name)]
            r["contrasts"][f"{a} - {b}"] = paired_bootstrap(delta, patients, n_boot=n_boot)
            for g in ("focal", "diffuse"):
                keep = sub == g
                if keep.sum():
                    r["contrasts"][f"{a} - {b} | {g}"] = paired_bootstrap(delta[keep], patients[keep], n_boot=n_boot)
        readout[name] = r
        for arm in ARMS:
            rows += [{"arm": arm, "sample": int(i), "set": name, "subgroup": s, "pg": float(v)}
                     for i, s, v in zip(idx, sub, pg[(arm, name)])]
    pd.DataFrame(rows).to_csv(out / "per_sample.csv", index=False)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    status = "COMPLETE" if all(g["pass"] for g in gates.values()) else "GATE_FAIL"
    return finish({"status": status, "readout": readout, "n_train": int(len(data["train_idx"])), "seeds": list(seeds),
                   "train": cfg, "dims": dims, "qctx": {"d": int(qctx.shape[1]), "missing": int((~have_ctx).sum()),
                                                       "v15a": {k: v15_summ.get(k) for k in ("model", "layer", "versions")}}})


if __name__ == "__main__" and not os.environ.get("V15B_SKIP_RUN"):
    run()
