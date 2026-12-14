"""V04s — stage the full PadChest-GR images in the layout of the 915-image test dataset (CPU, no model).

The full dataset (`your-kaggle-user/padchest-gr-full-private`) holds the images as one ZIP split into raw byte parts
(`PadChest_GR.zip.001` ... `.037`, ~38 GB) and the two label files. /kaggle/working holds 20 GB, so the parts are read
as one seekable stream (`MultiPart`) and no archive is written to disk. The 915 official test images already exist,
resized, in `your-kaggle-user/padchest-gr-official-test-915-private/PadChest_GR_8bit_short896/`; how they were made is not
recorded. This kernel finds it instead of guessing: for a sample of test images it tries each candidate conversion (copy,
or a resize to the reference size with OpenCV / Pillow filters, Pillow on float32 or on the native I;16 mode, with or without
a 16-to-8-bit step), keeps the one with the
smallest error, and `G_METHOD` requires it to reproduce every test image within one 8-bit level. Only then are the 3,640
train/validation images converted the same way (size rule checked on the test images too) and written to
/kaggle/working/v04s/PadChest_GR_8bit_short896/, next to copies of master_table.csv and grounded_reports_20240819.json,
so V04a reads it like the test dataset. Design: the design note section 9.
"""
from __future__ import annotations

import glob
import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

FULL_GLOB = "/kaggle/input/**/PadChest_GR.zip.001"
TEST_GLOB = "/kaggle/input/**/padchest-gr-official-test-915-private/PadChest_GR_8bit_short896"
OUT = "/kaggle/working/v04s"
IMAGES = "PadChest_GR_8bit_short896"
SAMPLE = 40                      # test images used to rank the candidates; the winner is then checked on all 915
SHORT = 896
# Pillow's native I;16 LANCZOS output has two classes among the releases that can resize I;16 (11.0-13.0, checked 2026-10-22):
# <= 12.2.0 and >= 12.3.0, up to ~1 8-bit level apart. v2 missed the test images by up to 1.1 levels with Kaggle's Pillow, so
# the kernel installs the release of the other class before PIL is imported.
PILLOW_CLASSES = ("12.2.0", "12.3.0")
PILLOW_TARGET = "/tmp/v04s_pillow"


def pillow_other_class(target=PILLOW_TARGET):
    """Install the Pillow release of the class Kaggle's does not belong to and put it first on sys.path -> (installed, used)."""
    import subprocess
    import sys
    from importlib.metadata import version
    assert "PIL" not in sys.modules, "PIL was imported before the Pillow switch"
    have = version("pillow")
    want = PILLOW_CLASSES[0] if tuple(int(x) for x in have.split(".")[:2]) >= (12, 3) else PILLOW_CLASSES[1]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", target, f"pillow=={want}"], check=True)
    sys.path.insert(0, target)
    import PIL
    assert PIL.__version__ == want, (PIL.__version__, want)
    return {"kaggle": have, "used": want}


class MultiPart(io.RawIOBase):
    """Raw byte parts (.001, .002, ...) read as one seekable file."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.starts = np.cumsum([0] + self.sizes[:-1]).tolist()
        self.total = int(sum(self.sizes))
        self.pos = 0
        self.handles = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.total + offset}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.total:
            return 0
        i = int(np.searchsorted(self.starts, self.pos, side="right") - 1)
        f = self.handles.get(i) or self.handles.setdefault(i, open(self.paths[i], "rb"))
        f.seek(self.pos - self.starts[i])
        data = f.read(min(len(b), self.sizes[i] - (self.pos - self.starts[i])))
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def close(self):
        for f in self.handles.values():
            f.close()
        super().close()


def open_zip(parts):
    return zipfile.ZipFile(io.BufferedReader(MultiPart(sorted(parts)), buffer_size=8 * 2**20))


def read_png(data):
    """PNG bytes -> 2-D array in its own bit depth (uint8 or uint16)."""
    import cv2
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("undecodable image")
    return a if a.ndim == 2 else a[..., 0]


def to_depth(a, depth, step):
    """Bit-depth step before comparison: none, /257 rounded, or >> 8."""
    if a.dtype == np.uint8 or depth == "uint16":
        return a
    return np.rint(a / 257.0).astype(np.uint8) if step == "div257" else (a >> 8).astype(np.uint8)


def candidates():
    import cv2
    from PIL import Image

    def pil(filt):
        return lambda a, size: np.asarray(Image.fromarray(a.astype(np.float32)).resize(size, filt)).clip(
            0, np.iinfo(a.dtype).max).round().astype(a.dtype)

    def pil16(filt):                  # Pillow on the image's own mode (I;16): clips to 0..65535 between its two passes
        return lambda a, size: np.asarray(Image.fromarray(a).resize(size, filt)).astype(a.dtype)

    def ocv(flag):
        return lambda a, size: cv2.resize(a, size, interpolation=flag)

    return {"copy": None, "cv2_area": ocv(cv2.INTER_AREA), "cv2_linear": ocv(cv2.INTER_LINEAR),
            "cv2_cubic": ocv(cv2.INTER_CUBIC), "cv2_lanczos": ocv(cv2.INTER_LANCZOS4),
            "pil_lanczos": pil(Image.LANCZOS), "pil_bicubic": pil(Image.BICUBIC), "pil_bilinear": pil(Image.BILINEAR),
            "pil16_lanczos": pil16(Image.LANCZOS), "pil16_bicubic": pil16(Image.BICUBIC), "pil16_bilinear": pil16(Image.BILINEAR)}


def apply(a, method, size, depth, step, methods):
    """Convert one source image: resize to `size` (w, h) with `method`, then the bit-depth step."""
    if method != "copy":
        a = methods[method](a, size)
    return to_depth(a, depth, step)


def error(out, ref):
    """(max, mean) absolute difference in 8-bit levels; inf when the shapes differ."""
    if out.shape != ref.shape:
        return float("inf"), float("inf")
    scale = 257.0 if ref.dtype == np.uint16 else 1.0
    d = np.abs(out.astype(np.float64) - ref.astype(np.float64)) / scale
    return float(d.max()), float(d.mean())


def size_rule(w, h, rule):
    """Target (w, h) with short side SHORT: long side rounded or floored."""
    s = SHORT / min(w, h)
    f = round if rule == "round" else int
    return (SHORT, f(h * s)) if w <= h else (f(w * s), SHORT)


def run(full_parts=None, test_dir=None, out=OUT, sample=SAMPLE, label_dir=None, pillow=None):
    import pandas as pd
    started = time.time()
    out = Path(out)
    (out / IMAGES).mkdir(parents=True, exist_ok=True)
    gates = {}

    def gate(name, ok, detail):
        gates[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        return bool(ok)

    def finish(status, **extra):
        summary = {"status": status, "gates": gates, "runtime_min": (time.time() - started) / 60, "pillow": pillow, **extra}
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary

    if full_parts is None:
        first = sorted(glob.glob(FULL_GLOB, recursive=True))[0]
        full_parts = sorted(glob.glob(first[:-4] + ".[0-9][0-9][0-9]"))
    root = Path(full_parts[0]).parent if label_dir is None else Path(label_dir)
    test_dir = Path(test_dir or sorted(glob.glob(TEST_GLOB, recursive=True))[0])
    master = pd.read_csv(root / "master_table.csv")
    split = master["split"].astype(str).str.lower()
    want = {s: set(master.loc[split.eq(s), "ImageID"].astype(str)) for s in ("train", "validation", "test")}
    z = open_zip(full_parts)
    members = {}
    for info in z.infolist():
        if not info.is_dir() and info.filename.lower().endswith(".png"):
            members.setdefault(Path(info.filename).name, info)
    tops = sorted({i.filename.split("/")[0] for i in z.infolist()})[:10]
    listing = {"parts": len(full_parts), "members": len(z.infolist()), "png": len(members), "top_level": tops,
               "example": next(iter(members.values())).filename if members else None}
    print(f"[v04s] zip {listing}", flush=True)
    found = {s: len(want[s] & set(members)) for s in want}
    if not gate("G_ZIP", all(found[s] == len(want[s]) for s in want), f"images found in the zip {found} of {dict((s, len(v)) for s, v in want.items())}"):
        return finish("GATE_FAIL", listing=listing)

    # rank candidates on a sample of test images, then check the winner on all of them
    methods = candidates()
    test_ids = sorted(want["test"])
    refs = {}
    rng = np.random.default_rng(20261022)
    pick = [test_ids[i] for i in rng.choice(len(test_ids), min(sample, len(test_ids)), replace=False)]
    ref0 = read_png((test_dir / pick[0]).read_bytes())
    depth = str(ref0.dtype)
    src0 = read_png(z.read(members[pick[0]]))
    steps = ["none"] if src0.dtype == ref0.dtype else ["div257", "shift8"]
    scores = {}
    for iid in pick:
        ref = read_png((test_dir / iid).read_bytes())
        src = read_png(z.read(members[iid]))
        refs[iid] = (src.shape, ref.shape)
        for m in methods:
            for st in steps:
                o = apply(src, m, (ref.shape[1], ref.shape[0]), depth, st, methods) if (m != "copy" or src.shape == ref.shape) else None
                e = error(o, ref) if o is not None else (float("inf"), float("inf"))
                scores.setdefault((m, st), []).append(e)
    ranked = sorted(scores, key=lambda k: (np.mean([e[1] for e in scores[k]]), np.max([e[0] for e in scores[k]])))
    table = {f"{m}|{st}": {"mean": float(np.mean([e[1] for e in v])), "max": float(np.max([e[0] for e in v]))}
             for (m, st), v in scores.items()}
    method, step = ranked[0]
    print(f"[v04s] candidates {json.dumps(table)}", flush=True)
    rules = {r: sum(size_rule(s[1], s[0], r) == (rf[1], rf[0]) for s, rf in refs.values()) for r in ("round", "floor")}
    rule = max(rules, key=rules.get)
    worst, bad, rule_bad = 0.0, 0, 0
    for iid in test_ids:
        ref = read_png((test_dir / iid).read_bytes())
        src = read_png(z.read(members[iid]))
        rule_bad += size_rule(src.shape[1], src.shape[0], rule) != (ref.shape[1], ref.shape[0]) and method != "copy"
        mx, _ = error(apply(src, method, (ref.shape[1], ref.shape[0]), depth, step, methods), ref)
        worst = max(worst, mx)
        bad += mx > 1.0
    if not gate("G_METHOD", bad == 0 and rule_bad == 0,
                f"method={method} step={step} size_rule={rule} images over one 8-bit level={bad}/{len(test_ids)} "
                f"size mismatches={rule_bad} worst={worst:.3f}"):
        return finish("GATE_FAIL", listing=listing, candidates=table, size_rules=rules)

    # convert train + validation
    import cv2
    n = 0
    for s in ("train", "validation"):
        for iid in sorted(want[s]):
            src = read_png(z.read(members[iid]))
            size = (src.shape[1], src.shape[0]) if method == "copy" else size_rule(src.shape[1], src.shape[0], rule)
            o = apply(src, method, size, depth, step, methods)
            cv2.imwrite(str(out / IMAGES / iid), o)
            n += 1
            if n % 500 == 0:
                print(f"[v04s] {n} images at {(time.time() - started) / 60:.1f} min", flush=True)
    for f in ("master_table.csv", "grounded_reports_20240819.json"):
        shutil.copy2(root / f, out / f)
    written = len(list((out / IMAGES).glob("*.png")))
    expected = len(want["train"]) + len(want["validation"])
    gate("G_WRITTEN", written == expected, f"{written}/{expected} train/validation images")
    return finish("COMPLETE" if written == expected else "GATE_FAIL", listing=listing, candidates=table,
                  method=method, step=step, size_rule=rule, size_rules=rules, depth=depth, images=written)


if __name__ == "__main__" and not os.environ.get("V04S_SKIP_RUN"):
    run(pillow=pillow_other_class())
