"""Attention gain split by side words (post-hoc, exploratory; no reading rule set beforehand): Delta PG treatment - control on
V01 and V04 primary sentences, by whether the sentence names one side ("left" xor "right"), both sides or bilateral wording, or
no side, and within the spatial subgroups. Paired patient bootstrap, 95%, 2,000 replicates (V06's boot_mean).

Sentence text: V01 from the part2 v5 cache (`query`, indexed by `sample`); V04 rebuilt from grounded_reports_20240819.json in
V04a's order (held-out images sorted by ImageID come first, abnormal non-empty sentences in report order), checked image by image
against V04b's per_sample. Writes aggregates only (no sentence, image or patient identifier).

    python scripts/attention_side_split.py <grounded_reports_20240819.json> <out.json> [<V15b v2 per_sample.csv>]

2026-11-08 (panel review, Devil's Advocate C1): the no-side sentences are further split by whether they name a location other than
the side (LOCATION below, fixed before this split was computed), to ask whether the gain without side words survives without any
location word. Same exploratory status; the earlier keys are unchanged. STRUCTURE (sensitivity check) was written after reading the
word counts of the no-location focal sentences: it also removes sentences that name an anatomical structure, which places a finding
by name (valve, spine, heart, ...).
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_compare import boot_mean  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output/kaggle"
V04_OFFSET = 14470  # part2 v5 rows come first in V04b's merged cache
LEFT, RIGHT = re.compile(r"\bleft\b", re.I), re.compile(r"\bright\b", re.I)
BILATERAL = re.compile(r"\b(bilateral|bilaterally|both)\b", re.I)
STRUCTURE = re.compile(r"\b(valves?|mitral|aortic|aorta|cardiac|heart|cervical|spine|spinal|vertebra[el]?|vertebral|dorsal|lumbar|"
                       r"sternum|sternal|trachea|tracheal|clavicles?|clavicular|diaphragm|hemidiaphragm|mediastinum|mediastinal|"
                       r"shoulder|humerus|humeral|breast|mammary|neck|abdomen|abdominal|stomach|gastric|colon)\b", re.I)
LOCATION = re.compile(r"\b(lobes?|lobar|lingula|lingular|zones?|fields?|upper|lower|middle|mid|apex|apices|apical|bases?|basal|"
                      r"bibasal|bibasilar|basilar|hil(?:um|a|ar)|perihilar|parahilar|costophrenic|cardiophrenic|retrocardiac|"
                      r"paracardiac|paratracheal|paravertebral|paramediastinal|subpleural|peripheral|central|lateral|medial|"
                      r"anterior|posterior|segments?|segmental|axilla|axillary|subclavicular|supraclavicular|infraclavicular)\b", re.I)


def side_class(s):
    left, right = bool(LEFT.search(s)), bool(RIGHT.search(s))
    if BILATERAL.search(s) or (left and right):
        return "both"
    return "one" if left or right else "none"


def report_sentences(path):
    sent = {}
    for e in json.loads(Path(path).read_text(encoding="utf-8")):
        rows = sent.setdefault(str(e.get("ImageID", "")), [])
        for f in e.get("findings") or []:
            if isinstance(f, dict) and f.get("abnormal") is True and str(f.get("sentence_en", "")).strip():
                rows.append(str(f["sentence_en"]).strip())
    return sent


def primary(ps):
    t = ps[ps.arm == "treatment"]
    return t[(t.dataset == "PadChest-GR") & (t.kind == "sentence") & ~t.seen.astype(bool) & (t.position == "variable") & (t.present == 1)]


def split(ps, rows, text):
    w = ps.pivot_table(index="sample", columns="arm", values="pg")
    d = rows.set_index("sample")[["patient_id", "subgroup"]].copy()
    d["diff"] = w.loc[d.index, "treatment"] - w.loc[d.index, "control"]
    d["treatment"], d["control"] = w.loc[d.index, "treatment"], w.loc[d.index, "control"]
    d["side"] = [side_class(text[i]) for i in d.index]
    d["location"] = ["location" if LOCATION.search(text[i]) else "no_location" for i in d.index]
    d["structure"] = [bool(STRUCTURE.search(text[i])) for i in d.index]

    def cell(g):
        m, lo, hi = boot_mean(g.patient_id.values, g["diff"].values)
        return {"n": len(g), "patients": int(g.patient_id.nunique()), "treatment": float(g.treatment.mean()),
                "control": float(g.control.mean()), "delta": m, "ci": [lo, hi]}

    res = {"all": cell(d), "side": {k: cell(g) for k, g in d.groupby("side")}}
    res["subgroup_side"] = {f"{a}/{b}": cell(g) for (a, b), g in d.groupby(["subgroup", "side"]) if len(g) >= 30}
    none = d[d.side == "none"]
    res["no_side_location"] = {k: cell(g) for k, g in none.groupby("location")}
    bare = none[(none.location == "no_location") & ~none.structure]
    res["no_side_no_location_no_structure"] = {"all": cell(bare), **{k: cell(g) for k, g in bare.groupby("subgroup") if len(g) >= 20}}
    res["subgroup_no_side_location"] = {f"{a}/{b}": cell(g) for (a, b), g in none.groupby(["subgroup", "location"]) if len(g) >= 20}
    return res


def main(reports, out, v15b=None):
    sent = report_sentences(reports)
    ps1 = pd.read_csv(OUT / "v01b/v1/cache/per_sample.csv")
    cache = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "v01a_part2/v5/cache/shard_*.csv")))], ignore_index=True)
    p1 = primary(ps1)
    assert (cache.loc[p1["sample"], "image_id"].values == p1.image_id.values).all()
    res = {"V01 (v01b v1)": split(ps1, p1, cache["query"].to_dict())}

    ps2 = pd.read_csv(OUT / "v04b/v1/cache/per_sample.csv")
    held = ps2[(ps2.arm == "treatment") & (ps2["sample"] >= V04_OFFSET)].sort_values("sample")
    seq = [(k, s) for k in sorted(held.image_id.unique()) for s in sent[k]]
    assert len(seq) == len(held) and all(seq[i - V04_OFFSET][0] == k for i, k in zip(held["sample"], held.image_id))
    p2 = primary(ps2[ps2["sample"] >= V04_OFFSET])
    res["V04 (v04b v1)"] = split(ps2, p2, {i: seq[i - V04_OFFSET][1] for i in held["sample"]})
    if v15b:  # 2026-11-10: the same split on V15b v2's treatment / control (a retraining of V04's heads), metadata from V04b v1
        r15 = pd.read_csv(v15b)
        r15 = r15[(r15.set == "held_out") & r15.arm.isin(["treatment", "control"])].set_index(["arm", "sample"]).pg
        ps3 = ps2[ps2["sample"].isin(p2["sample"]) & ps2.arm.isin(["treatment", "control"])].copy()
        ps3["pg"] = r15.loc[list(zip(ps3.arm, ps3["sample"]))].values
        res["V04 (v15b v2)"] = split(ps3, p2, {i: seq[i - V04_OFFSET][1] for i in held["sample"]})
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, v in res.items():
        for key in ("side", "no_side_location", "subgroup_no_side_location", "no_side_no_location_no_structure"):
            print(k, key, {s: (c["n"], round(c["treatment"], 3), round(c["control"], 3), round(c["delta"], 3),
                               [round(x, 3) for x in c["ci"]]) for s, c in v[key].items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
