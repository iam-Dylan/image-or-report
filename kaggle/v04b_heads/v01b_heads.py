"""V01b — light grounding heads on the frozen-LMM cache (V01) and the layer/head probe (V02).

Reads V01a's cache (renormalised span-mean attention [L, H, G, G] per query, last-token attention, image-token
mass [L, H], span embedding, projected image tokens per image) and trains, on VinBigData queries only, two heads
of identical architecture and parameter count:
- treatment: attention maps + image tokens + span embedding;
- control:   the attention input replaced by zeros (image tokens + span embedding only).
Each head outputs a mask logit map (4G x 4G) and a presence logit; three seeds per arm, predictions averaged.
Readouts on the two external test sets (ChestX-Det10 test, official PadChest-GR test): Pointing Game and IoU on
localizable queries, presence AUROC on template queries (present vs absent) and the abstention rate on absent
template queries, split by SEEN / UNSEEN finding and, for UNSEEN, by FIXED / VARIABLE position.
Decision (frozen with the design, the design note section 7): `DECISION` and
`decide_v01()`, on the Pointing Game of UNSEEN localizable PadChest-GR sentences of the VARIABLE-position class
when it holds >= DECISION["min_unseen"] sentences, else of all UNSEEN localizable sentences; paired patient
bootstrap of treatment - control.
V02 (the design note), same kernel, reported only: Pointing Game of every raw
(layer, head) map (span mean and last token) and of the per-layer head mean, mean image mass per (layer, head),
and the treatment head retrained on one layer at a time.
Deviation 001 (the design note), all reported only, the decision above unchanged:
the COMPLETE cache is chosen among the attached V01a outputs (`pick_cache`); a third head, treatment_mass, reads the
attention maps weighted by their image mass; centre and leave-one-patient-out label atlases are baselines; the primary
Δ is reported per pre-declared label subgroup (diffuse / near-fixed / focal); a per-seed label flags seed sensitivity;
and when V03's zero-shot maps are attached, CoNNS, VECL and RadZero are arms and the V03 label is computed
(the design note, `decide_v03`).
V04 (the design note): the same file runs as the V04b kernel; when a V04a cache
(PadChest-GR train/val sentences with patient-level hold-out) is attached it is merged with the V01a cache
(`merge_caches`), its training rows join VinBigData's and its held-out rows join the test side; the decision rule is
V01's, applied to the merged test side, and `experiment` in run_summary.json says which one ran.
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np

SEED = 20261020
OUT = "/kaggle/working/v01b"
INPUT_GLOB = "/kaggle/input/**/v01a/run_summary.json"
V03_GLOB = "/kaggle/input/**/v03/run_summary.json"
V04A_GLOB = "/kaggle/input/**/v04a/run_summary.json"
V04C_GLOB = "/kaggle/input/**/v04c/run_summary.json"      # V04: zero-shot maps on the V04a rows (same format as V03)
N_BOOT = 2000
CI_LEVEL = 0.95
UP = 4                        # mask logits at (UP*G) x (UP*G)
TRAIN = {"epochs": 15, "batch": 64, "lr": 1e-3, "weight_decay": 1e-4, "width": 64, "q_dropout": 0.2}
PROBE_TRAIN = {"epochs": 6, "batch": 64, "lr": 1e-3, "weight_decay": 1e-4, "width": 64, "q_dropout": 0.2}
MAIN_SEEDS = (0, 1, 2)
VAL_SHARE = 0.1               # training images held out for a fit readout only; no model selection
TIME_BUDGET_MIN = 600
ARMS = ("treatment", "control")
VARIANTS = ("treatment_mass",)  # deviation 001: reported only
V03_MODELS = ("CoNNS", "VECL", "RadZero")
DECISION = {
    "delta_pg": 0.02,         # treatment - control Pointing Game on the primary set
    "min_unseen": 200,        # primary = unseen VARIABLE-position sentences if >= this, else all unseen; fewer -> NOT_EVALUABLE
}
V03_DECISION = {
    "delta_pg": 0.02,         # treatment - CoNNS Pointing Game on all unseen localizable PadChest-GR sentences
    "min_unseen": 200,
    "reference": "CoNNS",
}
# deviation 001: subgroups of the primary set, fixed after the cache check (the design note section 8.2)
# and before any outcome; a sentence takes the first group any of its labels is in, else "focal"
DIFFUSE_LABELS = ("air trapping", "chronic changes", "volume loss", "bronchovascular markings", "hyperinflated lung",
                  "hypoexpansion")
NEAR_FIXED_LABELS = ("mastectomy", "gynecomastia", "mammary prosthesis", "surgery breast", "cervical rib", "surgery neck",
                     "humeral fracture", "non axial articular degenerative changes", "minor fissure thickening")
# V04 (the design note): methods compared with CoNNS on the held-out unseen sentences
V04_LARGE = {"width": 256, "depth": 4}        # B: the same head, wider and deeper (treatment_large / control_large)
V04_METHODS = ("treatment", "raw_best", "treatment_large", "fusion")
V04_DECISION = {"delta_pg": 0.02, "min_unseen": 200, "reference": "CoNNS", "ci_level": 1 - 0.05 / len(V04_METHODS)}
# qualitative figure: the first FIG_N of a seeded random order of the primary set, fixed before any outcome is read
FIG_N = 12
FIG_GLOB = "/kaggle/input/**/PadChest_GR_8bit_short896"
FIG_TILE = 320
REQUIRE_GPU = True


# ------------------------------------------------------------------------------------------ pure functions
def box_mask(boxes, size):
    """Normalized boxes -> bool [size, size] union mask (cell centres inside a box)."""
    m = np.zeros((size, size), bool)
    c = (np.arange(size) + 0.5) / size
    for x1, y1, x2, y2 in boxes:
        m |= ((c[None, :] >= x1) & (c[None, :] <= x2)) & ((c[:, None] >= y1) & (c[:, None] <= y2))
    return m


def pointing_game(prob, boxes):
    """1.0 when the argmax cell centre lies inside any box."""
    size = prob.shape[-1]
    y, x = np.unravel_index(int(np.argmax(prob)), prob.shape)
    return float(box_mask(boxes, size)[y, x])


def mask_iou(prob, boxes, thr=0.5):
    pred, gt = prob >= thr, box_mask(boxes, prob.shape[-1])
    union = (pred | gt).sum()
    return float((pred & gt).sum() / union) if union else 0.0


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


def decide_v01(n_unseen, ci_low, ci_high, rule=DECISION):
    if n_unseen < rule["min_unseen"]:
        return "NOT_EVALUABLE"
    if ci_low > rule["delta_pg"]:
        return "ATTENTION_HELPS"
    if ci_high < rule["delta_pg"]:
        return "NO_GAIN"
    return "UNCLEAR"


def decide_v03(n, ci_low, ci_high, complete=True, rule=V03_DECISION):
    """V03 rule (b): treatment - reference on all unseen localizable PadChest-GR sentences."""
    if n < rule["min_unseen"] or not complete:
        return "NOT_EVALUABLE"
    if ci_low > rule["delta_pg"]:
        return "HEAD_BETTER"
    if ci_high < -rule["delta_pg"]:
        return "WORSE"
    if ci_low > -rule["delta_pg"]:
        return "NOT_WORSE"
    return "UNCLEAR"


def label_subgroup(labels):
    """'|'-joined PadChest labels -> "diffuse" / "near_fixed" / "focal" (deviation 001)."""
    labs = {x for x in str(labels if isinstance(labels, str) else "").split("|") if x}
    if labs & set(DIFFUSE_LABELS):
        return "diffuse"
    if labs & set(NEAR_FIXED_LABELS):
        return "near_fixed"
    return "focal"


def pick_cache(summaries):
    """Deviation 001: among attached V01a caches {dir: run_summary}, the COMPLETE one with the most rows, else the one
    with the most rows (G_CACHE then fails)."""
    return max(summaries, key=lambda d: (summaries[d].get("status") == "COMPLETE", summaries[d].get("n_done", 0)))


def centre_map(size):
    """Isotropic Gaussian at the image centre (the centre-prior baseline)."""
    c = (np.arange(size) + 0.5) / size - 0.5
    return np.exp(-(c[None, :] ** 2 + c[:, None] ** 2) / (2 * 0.25 ** 2)).astype(np.float32)


def atlas_loo(boxes, keys, patients, size):
    """Leave-one-patient-out atlas: for row i, the mean over its keys of the mean box mask of other patients' rows with
    that key; rows without any usable key get the other patients' mean over all rows. Rows without boxes get zeros."""
    masks = [box_mask(b, size).astype(np.float64) if b else None for b in boxes]
    tot, cnt, per, pcnt = {}, {}, {}, {}
    for m, ks, p in zip(masks, keys, patients):
        if m is None:
            continue
        for k in list(ks) + ["__all__"]:
            tot[k], cnt[k] = tot.get(k, 0) + m, cnt.get(k, 0) + 1
            per[(k, p)], pcnt[(k, p)] = per.get((k, p), 0) + m, pcnt.get((k, p), 0) + 1
    out = np.zeros((len(boxes), size, size), np.float32)
    for i, (m, ks, p) in enumerate(zip(masks, keys, patients)):
        if m is None:
            continue
        parts = [(tot[k] - per[(k, p)]) / (cnt[k] - pcnt[(k, p)]) for k in ks if cnt.get(k, 0) - pcnt.get((k, p), 0) > 0]
        if not parts and cnt["__all__"] - pcnt[("__all__", p)] > 0:
            parts = [(tot["__all__"] - per[("__all__", p)]) / (cnt["__all__"] - pcnt[("__all__", p)])]
        if parts:
            out[i] = np.mean(parts, axis=0)
    return out


def primary_set(df, rule=DECISION):
    """Section 7: among localizable UNSEEN PadChest-GR rows of `df` (one arm), the VARIABLE-position rows when they
    number >= rule['min_unseen'], else all of them. -> (name, index)."""
    unseen = df.index[(df.dataset == "PadChest-GR") & (~df.seen) & df.localizable]
    variable = unseen[(df.loc[unseen, "position"] == "variable").to_numpy()]
    if len(variable) >= rule["min_unseen"]:
        return "unseen_variable", variable
    return "unseen_all", unseen


def split_train_images(image_ids, share=VAL_SHARE, seed=SEED):
    """Deterministic held-out set of training images (fit readout only)."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(set(image_ids)))
    val = set(rng.choice(ids, int(round(share * len(ids))), replace=False).tolist()) if len(ids) else set()
    return val


def atlas_maps(train_boxes, train_findings, size):
    """Per seen finding, the mean box mask of the training queries; "__global__" = mean over all."""
    acc, cnt = {}, {}
    for boxes, f in zip(train_boxes, train_findings):
        if not boxes:
            continue
        m = box_mask(boxes, size).astype(np.float32)
        for key in (f, "__global__"):
            acc[key] = acc.get(key, 0) + m
            cnt[key] = cnt.get(key, 0) + 1
    return {k: acc[k] / cnt[k] for k in acc}


# ------------------------------------------------------------------------------------------ cache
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


def load_v03(v03_dir, samples, size, offset=0):
    """{model: (maps [N, size, size] float32 (nan where the model has no row), score [N] float32 (nan))} for the models
    V03 completed; each row is matched to the cache by its sample index (+ `offset`, the rows of earlier merged caches)
    and checked by its (dataset, image, query) key."""
    import hashlib
    d = Path(v03_dir)
    summ = json.loads((d / "run_summary.json").read_text())
    out = {}
    for model in V03_MODELS:
        f = d / f"{model}.npz"
        if summ.get("models", {}).get(model, {}).get("status") != "COMPLETE" or not f.exists():
            continue
        with np.load(f) as z:
            idx, maps, score, key = z["sample"] + offset, z["maps"], z["score"], z["key"]
        if maps.shape[1:] != (size, size):
            continue
        r = samples.iloc[idx]
        want = np.array([hashlib.sha256(f"{a}|{b}|{c}".encode("utf-8")).hexdigest()[:16]
                         for a, b, c in zip(r.dataset, r.image_id, r["query"])])
        if not np.array_equal(want, key.astype(str)):
            continue
        m = np.full((len(samples), size, size), np.nan, np.float32)
        s = np.full(len(samples), np.nan, np.float32)
        m[idx], s[idx] = maps.astype(np.float32), score
        out[model] = (m, s)
    return summ, out


def raw_head_hits(attn, boxes):
    """attn [n, C, G, G] (any float), boxes: n lists of normalised boxes -> [n, C] Pointing Game hit of every raw map
    (argmax cell centre inside a box), the same rule as pointing_game."""
    n, C, G, _ = attn.shape
    flat = np.asarray(attn, np.float32).reshape(n, C, G * G).argmax(axis=2)
    cy, cx = (flat // G + 0.5) / G, (flat % G + 0.5) / G
    hits = np.zeros((n, C), np.float32)
    for i, bs in enumerate(boxes):
        for x1, y1, x2, y2 in bs:
            hits[i] = np.maximum(hits[i], (cx[i] >= x1) & (cx[i] <= x2) & (cy[i] >= y1) & (cy[i] <= y2))
    return hits


def zscore_map(m):
    """Standardise a map over its finite cells; non-finite cells (outside a model's field of view) take the minimum."""
    m = np.asarray(m, np.float32)
    ok = np.isfinite(m)
    if not ok.any():
        return np.zeros_like(m)
    v = m[ok]
    out = (m - v.mean()) / (v.std() + 1e-6)
    return np.where(ok, out, out[ok].min())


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


# ------------------------------------------------------------------------------------------ model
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


# ------------------------------------------------------------------------------------------ readouts
def score_rows(samples, idx, maps, pres, arm):
    rows = []
    for j, i in enumerate(idx):
        r = samples.iloc[i]
        boxes = json.loads(r.boxes_norm)
        loc = bool(boxes)
        rows.append({"arm": arm, "sample": int(i), "dataset": r.dataset, "image_id": r.image_id, "patient_id": r.patient_id,
                     "finding": r.finding, "kind": r.kind, "present": int(r.present), "localizable": loc, "seen": bool(r.seen),
                     "position": r.position, "subgroup": label_subgroup(r.labels) if r.dataset == "PadChest-GR" else "",
                     "pg": pointing_game(maps[j], boxes) if loc else np.nan,
                     "iou": mask_iou(maps[j], boxes) if loc else np.nan, "presence_logit": float(pres[j])})
    return rows


def aggregate(df):
    """Per dataset x seen (and unseen x position): mean PG / IoU over localizable rows; presence AUROC and abstention
    rate (N-Acc: presence prob < 0.5) over TEMPLATE rows with present in {0, 1}; box-less sentences (present -1)
    enter neither."""
    out = {}
    groups = [((ds, "seen" if seen else "unseen"), g) for (ds, seen), g in df.groupby(["dataset", "seen"])]
    groups += [((ds, f"unseen_{pos}"), g) for (ds, pos), g in df[~df.seen].groupby(["dataset", "position"])]
    for (ds, name), g in groups:
        loc = g[g.localizable]
        t = g[(g.kind == "template") & g.present.isin([0, 1])]
        absent = t[t.present == 0]
        out[f"{ds}|{name}"] = {
            "n_localizable": int(len(loc)), "pg": float(loc.pg.mean()) if len(loc) else float("nan"),
            "iou": float(loc.iou.mean()) if len(loc) else float("nan"),
            "n_present_template": int((t.present == 1).sum()), "n_absent_template": int(len(absent)),
            "presence_auroc": auroc(t.presence_logit, t.present),
            "n_acc": float((absent.presence_logit < 0).mean()) if len(absent) else float("nan")}
    return out


def figure_cases(prim_idx, n=FIG_N, seed=SEED):
    """Sample indices of the qualitative cases: the first n of a seeded permutation of the primary set (no selection on outcome)."""
    return [int(i) for i in np.random.default_rng(seed).permutation(np.asarray(prim_idx, int))[:n]]


def overlay(gray, m, boxes, tile=FIG_TILE):
    """Grey image, one map on any grid (non-finite cells left uncoloured), boxes in green, the Pointing Game point as a white cross."""
    import cv2
    h, w = gray.shape
    s = tile / max(h, w)
    W, Hh = int(round(w * s)), int(round(h * s))
    base = cv2.cvtColor(cv2.resize(gray, (W, Hh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    if m is not None:
        m = np.asarray(m, np.float32)
        ok = np.isfinite(m)
        if ok.any():
            lo, hi = m[ok].min(), m[ok].max()
            u = np.where(ok, (m - lo) / (hi - lo + 1e-12), 0)
            col = cv2.applyColorMap(cv2.resize((u * 255).astype(np.uint8), (W, Hh), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_JET)
            valid = cv2.resize(ok.astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST).astype(bool)
            base = np.where(valid[..., None], cv2.addWeighted(base, 0.55, col, 0.45, 0), base)
            y, x = np.unravel_index(int(np.argmax(np.where(ok, m, -np.inf))), m.shape)
            cv2.drawMarker(base, (int((x + 0.5) / m.shape[1] * W), int((y + 0.5) / m.shape[0] * Hh)), (255, 255, 255),
                           cv2.MARKER_CROSS, 18, 2)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(base, (int(x1 * W), int(y1 * Hh)), (int(x2 * W), int(y2 * Hh)), (0, 255, 0), 2)
    return base


def write_figure(out, samples, cases, panels, boxes_all, image_dirs):
    """figure/cases.csv and figure/maps.npz always; one PNG per case (panels side by side) when its image is attached."""
    import pandas as pd
    d = Path(out) / "figure"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank, i in enumerate(cases):
        r = samples.iloc[i]
        rows.append({"rank": rank, "sample": i, "dataset": r.dataset, "image_id": r.image_id, "query": r["query"], "labels": r.labels,
                     **{f"pg_{k}": pointing_game(v[rank], boxes_all[i]) for k, v in panels.items()}})
    pd.DataFrame(rows).to_csv(d / "cases.csv", index=False)
    np.savez_compressed(d / "maps.npz", sample=np.array(cases, int), **{k: np.stack(v).astype(np.float32) for k, v in panels.items()})
    n_png = 0
    for rank, i in enumerate(cases):
        path = next((Path(x) / samples.image_id.iloc[i] for x in image_dirs if (Path(x) / samples.image_id.iloc[i]).is_file()), None)
        if path is None:
            continue
        import cv2
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        a = a if a.ndim == 2 else a[..., 0]
        gray = np.rint(a / 257.0).astype(np.uint8) if a.dtype == np.uint16 else a      # PadChest-GR is I;16 (correction A1)
        tiles = []
        for name, m in [("image + box", None)] + [(k, v[rank]) for k, v in panels.items()]:
            tile = overlay(gray, m, boxes_all[i])
            tag = name if m is None else f"{name}: {'hit' if pointing_game(m, boxes_all[i]) else 'miss'}"
            tile = cv2.copyMakeBorder(tile, 26, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(tile, tag, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(tile)
        cv2.imwrite(str(d / f"case_{rank:02d}.png"), cv2.hconcat(tiles))
        n_png += 1
    return {"n_cases": len(cases), "n_png": n_png, "panels": list(panels), "rule": f"first {FIG_N} of permutation(primary, seed {SEED})"}


def run(input_dir=None, cfg=None, probe_cfg=None, device=None, seeds=MAIN_SEEDS, n_boot=N_BOOT, v03_dir=None, v04a_dirs=None,
        v04c_dir=None, image_dirs=None):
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

    cfg, probe_cfg = cfg or TRAIN, probe_cfg or PROBE_TRAIN
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if REQUIRE_GPU and device == "cpu" and not os.environ.get("V01B_ALLOW_CPU"):
        gate("G_GPU", False, "no CUDA device")
        return finish({"status": "GATE_FAIL"})
    if input_dir is None:
        found = {str(Path(f).parent): json.loads(Path(f).read_text()) for f in sorted(glob.glob(INPUT_GLOB, recursive=True))}
        input_dir = pick_cache(found)
        print(f"[v01b] caches {[(k, v.get('status'), v.get('n_done')) for k, v in found.items()]} -> {input_dir}", flush=True)
    summ, samples, attn, attn_last, mass, qemb, vis = load_cache(input_dir)
    v04a = sorted(glob.glob(V04A_GLOB, recursive=True)) if v04a_dirs is None else [str(Path(d) / "run_summary.json") for d in v04a_dirs]
    experiment = "V04" if v04a else "V01"
    if v04a:
        summ, samples, attn, attn_last, mass, qemb, vis = merge_caches(
            [(summ, samples, attn, attn_last, mass, qemb, vis)] + [load_cache(Path(f).parent) for f in v04a])
    print(f"[v01b] experiment {experiment}: {len(samples)} rows", flush=True)
    dims = summ["dims"]
    L, H, G = dims["layers"], dims["heads"], dims["grid"]
    S = UP * G
    if not gate("G_CACHE", summ["status"] == "COMPLETE" and len(samples) == summ["n_done"] and vis is not None,
                f"cache status={summ['status']} samples={len(samples)} shards={summ['shards']} vision={'yes' if vis is not None else 'missing'}") \
            and vis is None:
        return finish({"status": "GATE_FAIL"})
    samples["seen"] = samples.seen.astype(str).str.lower().eq("true")
    samples["localizable"] = samples.boxes_norm.ne("[]")
    train_mask = samples.role.eq("train").to_numpy()
    test_mask = ~train_mask
    fresh = test_mask & (samples["source"].to_numpy() >= 1) if experiment == "V04" else test_mask   # V04: held-out rows only
    prim_name, prim_idx = primary_set(samples[fresh])
    n_unseen_all = int((samples[test_mask].dataset.eq("PadChest-GR") & ~samples[test_mask].seen & samples[test_mask].localizable).sum())
    gate("G_N_UNSEEN", len(prim_idx) >= DECISION["min_unseen"],
         f"primary set={prim_name} n={len(prim_idx)} (all unseen localizable PadChest-GR sentences={n_unseen_all})")
    gate("G_N_TRAIN", train_mask.sum() >= 1000, f"training queries={int(train_mask.sum())}")

    # tensors
    boxes_all = [json.loads(b) for b in samples.boxes_norm]
    masks = np.stack([box_mask(b, S) for b in boxes_all]).astype(np.float16)
    vis_arr = vis.reshape(vis.shape[0], G, G, -1).transpose(0, 3, 1, 2)                     # [M, D, G, G]
    data = {"attn": attn.reshape(len(samples), L * H, G, G), "vis": vis_arr,
            "vis_idx": samples.image_idx.to_numpy().astype(int), "q": qemb, "mask": masks,
            "present": np.clip(samples.present.to_numpy().astype(np.float32), 0, 1), "mass": mass.reshape(len(samples), L * H)}
    val_images = split_train_images(samples.image_id[train_mask])
    is_val = samples.image_id.isin(val_images).to_numpy()
    data["train_idx"] = np.flatnonzero(train_mask & ~is_val & samples.present.isin([0, 1]).to_numpy())
    data["mass_scale"] = float(data["mass"][data["train_idx"]].mean()) or 1.0
    val_idx = np.flatnonzero(train_mask & is_val)
    test_idx = np.flatnonzero(test_mask)
    log, rows, fit, per_seed = [], [], {}, {}
    trained_arms = ARMS + VARIANTS + (("treatment_large", "control_large") if experiment == "V04" else ())
    kept = {}
    for arm in trained_arms:
        use_attn, use_mass = not arm.startswith("control"), arm == "treatment_mass"
        arm_cfg = dict(cfg, **V04_LARGE) if arm.endswith("_large") else cfg
        models = [train_head(data, use_attn, s, device, arm_cfg, log=log, tag=arm, mass=use_mass) for s in seeds]
        maps, pres = predict(models, data, test_idx, device, use_attn, mass=use_mass)
        rows += score_rows(samples, test_idx, maps, pres, arm)
        if arm in ARMS:
            kept[arm] = maps                                    # for the fusion (V04) and the qualitative figure
        for s, mdl in zip(seeds, models):                       # per-seed Pointing Game on the primary set (secondary)
            sm, _ = predict([mdl], data, prim_idx, device, use_attn, mass=use_mass)
            per_seed[(arm, s)] = np.array([pointing_game(sm[j], boxes_all[i]) for j, i in enumerate(prim_idx)])
        vm, vp = predict(models, data, val_idx, device, use_attn, mass=use_mass)
        vdf = pd.DataFrame(score_rows(samples, val_idx, vm, vp, arm))
        vt = vdf[vdf.present.isin([0, 1])]
        fit[arm] = {"val_pg": float(vdf[vdf.localizable].pg.mean()) if vdf.localizable.any() else float("nan"),
                    "val_presence_auroc": auroc(vt.presence_logit, vt.present), "n_val": int(len(vdf))}
        print(f"[v01b] {arm}: fit {fit[arm]} at {(time.time() - started) / 60:.1f} min", flush=True)
    # atlas baseline
    atl = atlas_maps([boxes_all[i] for i in data["train_idx"]], samples.finding.iloc[data["train_idx"]].tolist(), S)
    atlas_maps_test = np.stack([atl.get(samples.finding.iloc[i], atl["__global__"]) for i in test_idx])
    rows += score_rows(samples, test_idx, atlas_maps_test, np.zeros(len(test_idx)), "atlas")
    # deviation 001 baselines: centre prior; leave-one-patient-out atlas by PadChest label / ChestX-Det10 finding
    rows += score_rows(samples, test_idx, np.broadcast_to(centre_map(S), (len(test_idx), S, S)), np.zeros(len(test_idx)), "centre")
    keys = [[x for x in str(samples.labels.iloc[i] if isinstance(samples.labels.iloc[i], str) else "").split("|") if x]
            if samples.dataset.iloc[i] == "PadChest-GR" else [samples.finding.iloc[i]] for i in test_idx]
    loo = np.zeros((len(test_idx), S, S), np.float32)
    for ds in ("PadChest-GR", "ChestX-Det10"):
        sel_ds = np.flatnonzero(samples.dataset.iloc[test_idx].to_numpy() == ds)
        loo[sel_ds] = atlas_loo([boxes_all[test_idx[j]] for j in sel_ds], [keys[j] for j in sel_ds],
                                samples.patient_id.iloc[test_idx[sel_ds]].astype(str).tolist(), S)
    rows += score_rows(samples, test_idx, loo, np.zeros(len(test_idx)), "atlas_loo")
    # V03 zero-shot arms (when attached)
    v03_found = sorted(glob.glob(V03_GLOB, recursive=True)) if v03_dir is None else [str(Path(v03_dir) / "run_summary.json")]
    v03_summ, v03 = load_v03(Path(v03_found[0]).parent, samples, S) if v03_found else ({}, {})
    v04c_found = (sorted(glob.glob(V04C_GLOB, recursive=True)) if v04c_dir is None else [str(Path(v04c_dir) / "run_summary.json")]) \
        if experiment == "V04" else []
    if v04c_found:                              # V04: zero-shot maps of the V04a rows sit after the V01a rows
        _, v04c = load_v03(Path(v04c_found[0]).parent, samples, S, offset=int((samples["source"] == 0).sum()))
        for model, (m2, s2) in v04c.items():
            if model in v03:
                m1, s1 = v03[model]
                have2 = np.isfinite(s2)
                m1[have2], s1[have2] = m2[have2], s2[have2]
            else:
                v03[model] = (m2, s2)
    for model, (m, sc) in v03.items():
        have = test_idx[np.isfinite(sc[test_idx])]
        rows += score_rows(samples, have, np.nan_to_num(m[have], nan=-np.inf), sc[have], model)
    v04_extra = {}
    if experiment == "V04":
        # A: the raw (layer, head) map with the best Pointing Game on the localizable TRAINING rows, read unchanged
        tr_loc = np.array([i for i in data["train_idx"] if boxes_all[i]])
        hits = np.zeros(L * H, np.float64)
        for k in range(0, len(tr_loc), 512):
            b = tr_loc[k:k + 512]
            hits += raw_head_hits(data["attn"][b], [boxes_all[i] for i in b]).sum(axis=0)
        best = int(np.argmax(hits / max(len(tr_loc), 1)))
        v04_extra["raw_best"] = {"layer": best // H, "head": best % H, "train_pg": float(hits[best] / max(len(tr_loc), 1)),
                                 "n_train_localizable": int(len(tr_loc))}
        print(f"[v04] raw_best {v04_extra['raw_best']}", flush=True)
        rows += score_rows(samples, test_idx, data["attn"][test_idx, best].astype(np.float32), np.zeros(len(test_idx)), "raw_best")
        # C: equal-weight late fusion of the treatment map and the CoNNS map, both standardised
        have = np.flatnonzero(np.isfinite(v03["CoNNS"][1][test_idx])) if "CoNNS" in v03 else np.array([], int)
        if len(have) and "treatment" in kept:
            cm, csc = v03["CoNNS"]
            # cells outside CoNNS's field of view (-inf) and missing rows (nan) stay non-finite, so zscore_map gives them the
            # minimum (section 3); np.nan_to_num would turn -inf into -3.4e38, a finite value that breaks the standardisation
            fused = np.stack([zscore_map(kept["treatment"][j]) + zscore_map(cm[test_idx[j]]) for j in have])
            rows += score_rows(samples, test_idx[have], fused, csc[test_idx[have]], "fusion")
        v04_extra["v04c_attached"] = bool(v04c_found)
    # qualitative figure (reported only): the same maps the readouts score, on cases fixed before any outcome
    cases = figure_cases(prim_idx)
    pos = {int(i): j for j, i in enumerate(test_idx)}
    panels = {arm: [kept[arm][pos[i]] for i in cases] for arm in ARMS}
    if "CoNNS" in v03:
        panels["CoNNS"] = [np.where(np.isnan(v03["CoNNS"][0][i]), -np.inf, v03["CoNNS"][0][i]) for i in cases]
    if experiment == "V04":
        panels["raw_best"] = [data["attn"][i, best].astype(np.float32) for i in cases]
        if "CoNNS" in panels:
            panels["fusion"] = [zscore_map(a) + zscore_map(c) for a, c in zip(panels["treatment"], panels["CoNNS"])]
    image_dirs = sorted(glob.glob(FIG_GLOB, recursive=True)) if image_dirs is None else image_dirs
    figure = write_figure(out, samples, cases, panels, boxes_all, image_dirs)
    print(f"[v01b] figure {figure}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_sample.csv", index=False)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    readouts = {arm: aggregate(df[df.arm == arm]) for arm in df.arm.unique()}
    gate("G_FIT", all(np.isfinite(fit[a]["val_presence_auroc"]) for a in trained_arms)
         and all(np.isfinite(r["loss"]) for r in log), f"fit={fit}")

    # decision: paired treatment - control on the primary set (section 7)
    t = df[(df.arm == "treatment")].set_index("sample")
    c = df[(df.arm == "control")].set_index("sample")
    sel = pd.Index(prim_idx)
    delta = (t.loc[sel, "pg"] - c.loc[sel, "pg"]).to_numpy()
    boot = paired_bootstrap(delta, t.loc[sel, "patient_id"].to_numpy(), n_boot=n_boot)
    label = decide_v01(len(sel), boot["ci_low"], boot["ci_high"], rule=DECISION)
    secondary = {}
    unseen_all = t.index[(t.dataset == "PadChest-GR") & (~t.seen) & t.localizable]
    if experiment == "V04":                     # V04: the V01 rows' contrasts and the V03 label stay on V01's test side
        unseen_held = unseen_all[(samples.loc[unseen_all, "source"] >= 1).to_numpy()]
        unseen_all = unseen_all[(samples.loc[unseen_all, "source"] == 0).to_numpy()]
    for key, cond in (("pg_unseen_all", unseen_all),
                      ("pg_unseen_fixed", unseen_all[(t.loc[unseen_all, "position"] == "fixed").to_numpy()]),
                      ("pg_unseen_variable", unseen_all[(t.loc[unseen_all, "position"] == "variable").to_numpy()]),
                      ("iou_primary", sel)):
        col = "iou" if key.startswith("iou") else "pg"
        d2 = (t.loc[cond, col] - c.loc[cond, col]).to_numpy()
        secondary[key] = paired_bootstrap(d2, t.loc[cond, "patient_id"].to_numpy(), n_boot=n_boot)
    secondary["pg_primary_per_seed"] = {str(s): float((per_seed[("treatment", s)] - per_seed[("control", s)]).mean())
                                        for s in seeds} if len(prim_idx) else {}
    # deviation 001 (reported only)
    seed_labels = {}
    for s in seeds:
        bs = paired_bootstrap(per_seed[("treatment", s)] - per_seed[("control", s)], t.loc[sel, "patient_id"].to_numpy(), n_boot=n_boot)
        seed_labels[str(s)] = decide_v01(len(sel), bs["ci_low"], bs["ci_high"], rule=DECISION)
    secondary["primary_label_per_seed"] = seed_labels
    secondary["seed_sensitive"] = bool(len(prim_idx)) and any(v != label for v in seed_labels.values())
    for sg in ("diffuse", "near_fixed", "focal"):
        cond = sel[(t.loc[sel, "subgroup"] == sg).to_numpy()]
        secondary[f"pg_primary_{sg}"] = paired_bootstrap((t.loc[cond, "pg"] - c.loc[cond, "pg"]).to_numpy(),
                                                         t.loc[cond, "patient_id"].to_numpy(), n_boot=n_boot)
    tm = df[df.arm == "treatment_mass"].set_index("sample")
    secondary["pg_primary_treatment_mass_minus_control"] = paired_bootstrap(
        (tm.loc[sel, "pg"] - c.loc[sel, "pg"]).to_numpy(), t.loc[sel, "patient_id"].to_numpy(), n_boot=n_boot)
    for base in ["atlas", "atlas_loo", "centre"] + list(v03):
        bdf = df[df.arm == base].set_index("sample")
        common = sel.intersection(bdf.index)
        secondary[f"pg_primary_treatment_minus_{base}"] = paired_bootstrap(
            (t.loc[common, "pg"] - bdf.loc[common, "pg"]).to_numpy(), t.loc[common, "patient_id"].to_numpy(), n_boot=n_boot)
    # V03 label: treatment - CoNNS on all unseen localizable PadChest-GR sentences
    v03_result = {"attached": bool(v03_found), "models": sorted(v03), "status": v03_summ.get("status")}
    if v03_found:
        ref = V03_DECISION["reference"]
        rdf = df[df.arm == ref].set_index("sample") if ref in v03 else None
        complete = rdf is not None and set(unseen_all) <= set(rdf.index) and bool(rdf.loc[unseen_all, "pg"].notna().all())
        common = unseen_all.intersection(rdf.index) if rdf is not None else pd.Index([])
        b3 = paired_bootstrap((t.loc[common, "pg"] - rdf.loc[common, "pg"]).to_numpy() if rdf is not None else [],
                              t.loc[common, "patient_id"].to_numpy(), n_boot=n_boot)
        v03_result.update({"label": decide_v03(len(unseen_all), b3["ci_low"], b3["ci_high"], complete=complete, rule=V03_DECISION),
                           "rule": V03_DECISION, "n_unseen_all": int(len(unseen_all)), "complete": bool(complete), **b3})
        for model in v03:
            mdf = df[df.arm == model].set_index("sample")
            for name, cond in (("unseen_all", unseen_all), ("primary", sel)):
                cm = cond.intersection(mdf.index)
                v03_result[f"treatment_minus_{model}_{name}"] = paired_bootstrap(
                    (t.loc[cm, "pg"] - mdf.loc[cm, "pg"]).to_numpy(), t.loc[cm, "patient_id"].to_numpy(), n_boot=n_boot)
    for ds in ("PadChest-GR", "ChestX-Det10"):
        g = t[(t.dataset == ds) & (t.kind == "template") & t.present.isin([0, 1])]
        secondary[f"presence_auroc_{ds}"] = {"treatment": auroc(g.presence_logit, g.present),
                                             "control": auroc(c.loc[g.index, "presence_logit"], g.present)}
        sl = t.index[(t.dataset == ds) & t.localizable & t.seen]
        if len(sl):
            d3 = (t.loc[sl, "pg"] - c.loc[sl, "pg"]).to_numpy()
            secondary[f"pg_seen_{ds}"] = paired_bootstrap(d3, t.loc[sl, "patient_id"].to_numpy(), n_boot=n_boot)
    secondary["pg_official_test_unseen"] = {}
    if experiment == "V04":     # V04 secondary: the same contrast on the official test images only (V01's test side)
        off = unseen_all[(samples.loc[unseen_all, "source"] == 0).to_numpy()]
        secondary["pg_official_test_unseen"] = paired_bootstrap((t.loc[off, "pg"] - c.loc[off, "pg"]).to_numpy(),
                                                                t.loc[off, "patient_id"].to_numpy(), n_boot=n_boot)
    if experiment == "V04":
        # V04 method family on the held-out unseen sentences: method - CoNNS, Bonferroni CI over the four methods
        ref = V04_DECISION["reference"]
        rdf = df[df.arm == ref].set_index("sample") if ref in df.arm.values else None
        fam = {}
        for mth in V04_METHODS:
            mdf = df[df.arm == mth].set_index("sample")
            complete = rdf is not None and set(unseen_held) <= set(rdf.index) and set(unseen_held) <= set(mdf.index) \
                and bool(rdf.loc[unseen_held, "pg"].notna().all())
            common = unseen_held.intersection(mdf.index).intersection(rdf.index) if rdf is not None else pd.Index([])
            b4 = paired_bootstrap((mdf.loc[common, "pg"] - rdf.loc[common, "pg"]).to_numpy() if len(common) else [],
                                  t.loc[common, "patient_id"].to_numpy(), n_boot=n_boot, level=V04_DECISION["ci_level"])
            fam[mth] = {"label": decide_v03(len(unseen_held), b4["ci_low"], b4["ci_high"], complete=complete, rule=V04_DECISION),
                        "complete": bool(complete), "pg": float(mdf.loc[common, "pg"].mean()) if len(common) else float("nan"),
                        "pg_reference": float(rdf.loc[common, "pg"].mean()) if len(common) else float("nan"), **b4}
        v04_extra["methods_vs_conns"] = fam
        v04_extra["n_unseen_held"] = int(len(unseen_held))
        for a, b in (("treatment_large", "control_large"), ("raw_best", "control"), ("fusion", "treatment")):
            ad, bd = df[df.arm == a].set_index("sample"), df[df.arm == b].set_index("sample")
            cm2 = sel.intersection(ad.index).intersection(bd.index)
            v04_extra[f"pg_primary_{a}_minus_{b}"] = paired_bootstrap((ad.loc[cm2, "pg"] - bd.loc[cm2, "pg"]).to_numpy(),
                                                                      t.loc[cm2, "patient_id"].to_numpy(), n_boot=n_boot)
    summary = {"status": "COMPLETE", "experiment": experiment, "label": label, "decision_rule": DECISION, "v04": v04_extra,
               "primary": {"set": prim_name, "n_unseen": int(len(sel)), **boot}, "secondary": secondary, "readouts": readouts,
               "v03": v03_result, "cache_dir": str(input_dir),
               "fit": fit, "dims": dims, "n_train": int(len(data["train_idx"])), "n_val": int(len(val_idx)),
               "n_test": int(len(test_idx)), "seeds": list(seeds), "train": cfg, "cache": summ.get("model"),
               "cache_versions": summ.get("versions"), "figure": figure}

    # ---- V02: layer / head probe (reported only)
    probe = {"raw": {}, "layers": [], "mass_mean": mass[test_idx].mean(axis=0).tolist()}
    loc_test = [i for i in test_idx if boxes_all[i]]
    groups = {}
    for i in loc_test:
        a = data["attn"][i].astype(np.float32).reshape(L, H, G, G)
        al = attn_last[i].astype(np.float32).reshape(L, H, G, G)
        key = (samples.dataset.iloc[i], bool(samples.seen.iloc[i]))
        hit = np.array([[pointing_game(a[l, h], boxes_all[i]) for h in range(H)] for l in range(L)])
        hit_last = np.array([[pointing_game(al[l, h], boxes_all[i]) for h in range(H)] for l in range(L)])
        hit_mean = np.array([pointing_game(a[l].mean(axis=0), boxes_all[i]) for l in range(L)])
        groups.setdefault(key, []).append((hit, hit_last, hit_mean))
    for (ds, seen), hits in groups.items():
        probe["raw"][f"{ds}|{'seen' if seen else 'unseen'}"] = {
            "n": len(hits), "pg": np.mean([x[0] for x in hits], axis=0).tolist(),
            "pg_last": np.mean([x[1] for x in hits], axis=0).tolist(), "pg_layer_mean": np.mean([x[2] for x in hits], axis=0).tolist()}
    pd.DataFrame([{"dataset": k.split("|")[0], "seen": k.split("|")[1], "layer": l, "head": h, "pg": v["pg"][l][h],
                   "pg_last": v["pg_last"][l][h], "pg_layer_mean": v["pg_layer_mean"][l], "mass": probe["mass_mean"][l][h]}
                  for k, v in probe["raw"].items() for l in range(L) for h in range(H)]).to_csv(out / "probe_raw.csv", index=False)
    for l in range(L):
        if (time.time() - started) / 60 > TIME_BUDGET_MIN:
            probe["stopped_at_layer"] = l
            break
        mdl = train_head(data, True, seeds[0], device, probe_cfg, layer=(l * H, (l + 1) * H), log=log, tag=f"layer{l}")
        maps, pres = predict([mdl], data, test_idx, device, True, layer=(l * H, (l + 1) * H))
        agg = aggregate(pd.DataFrame(score_rows(samples, test_idx, maps, pres, f"layer{l}")))
        probe["layers"].append({"layer": l, **{k: v for k, v in agg.items()}})
        print(f"[v02] layer {l}: PadChest unseen pg={agg.get('PadChest-GR|unseen', {}).get('pg')}", flush=True)
    pd.DataFrame([{"layer": p["layer"], "key": k, **v} for p in probe["layers"] for k, v in p.items() if k != "layer"]
                 ).to_csv(out / "probe_layers.csv", index=False)
    summary["probe"] = probe
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    return finish(summary)


if __name__ == "__main__" and not os.environ.get("V01B_SKIP_RUN"):
    run()
