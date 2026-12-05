"""E12 items: natural COCO photos with two target objects each, for object captioning under steering and knockout.

Rules (icml2027/LIMITATIONS_PLAN.md, E12):
  * v3 (user 2026-11-30, option 1): COCO val2017 first, then COCO val2014 (local copies), same rules, until N_PHOTOS; a photo id is
    used once. Person is never a target (synonyms.NOT_TARGET).
  * COCO val2017 / val2014, minus every photo in the COCO pool that head finding drew from (val2014 ids, 3,810 photos,
    data/e12_coco_caption/discovery_pool_image_ids.json; val2017 photos come from the 2014 sets, so ids are comparable).
  * at least 2 object categories in the photo.
  * a target is one category; its region is the union of all its boxes in the photo (hiding the region must be able to remove
    the mention), no crowd boxes, region >= 5% and <= 50% of the image, category not in NOT_TARGET, and named in >= 2 of the
    5 human captions.  (The first version used single-instance categories only and kept just 119 of 4,519 photos.)
  * two targets per photo: the two regions overlap by < 20% of the smaller one, and their areas are within a factor of 3
    (each is the other's control region).
Writes data/e12_coco_caption/items.json (N_PHOTOS photos, fixed seed order). CPU only."""
import json, os, random
from collections import Counter, defaultdict
from pathlib import Path
from synonyms import SYN, NOT_TARGET, mentions

COCO = Path("/mnt/abka03/raw_data_download/coco_cc0"); OUT = Path("/mnt/abka03/Projects/vis-head/data/e12_coco_caption")
N_PHOTOS, MIN_AREA, MAX_AREA, MAX_OVL, MAX_RATIO, MIN_CAPS, SEED = 400, 0.05, 0.5, 0.2, 3.0, 2, 12
import numpy as np


def mask(boxes, W, H, s=4):
    """Boolean mask of the union of boxes on a grid of s-pixel cells (enough to measure areas and overlaps)."""
    m = np.zeros((H // s + 1, W // s + 1), bool)
    for x, y, w, h in boxes: m[int(y // s):int((y + h) // s) + 1, int(x // s):int((x + w) // s) + 1] = True
    return m


SOURCES = [(COCO / "annotations/instances_val2017.json", COCO / "annotations/captions_val2017.json", COCO / "val2017"),
           (Path("/mnt/abka03/raw_data_download/mscoco2024/annotations/instances_val2014.json"),
            Path("/mnt/abka03/raw_data_download/mscoco2024/annotations/captions_val2014.json"), Path("/mnt/abka03/raw_data_download/mscoco2024/val2014"))]
excl = set(json.loads((OUT / "discovery_pool_image_ids.json").read_text()))
stats = Counter(); items = []; used = set()
for inst_f, cap_f, img_dir in SOURCES:
    if len(items) == N_PHOTOS: break
    inst = json.loads(inst_f.read_text()); caps = json.loads(cap_f.read_text())
    cat = {c["id"]: c["name"] for c in inst["categories"]}; assert set(cat.values()) == set(SYN), set(cat.values()) ^ set(SYN)
    img = {i["id"]: i for i in inst["images"]}; anns = defaultdict(list); cap = defaultdict(list)
    for a in inst["annotations"]: anns[a["image_id"]].append(a)
    for c in caps["annotations"]: cap[c["image_id"]].append(c["caption"].strip())
    ids = sorted(img); random.Random(SEED).shuffle(ids); src = img_dir.name
    for iid in ids:
        stats[f"{src} photos"] += 1
        if iid in used: stats[f"{src} already used"] += 1; continue
        if iid in excl: stats[f"{src} in discovery pool"] += 1; continue
        A = anns[iid]; n_by_cat = Counter(cat[a["category_id"]] for a in A)
        if len(n_by_cat) < 2: stats[f"{src} < 2 categories"] += 1; continue
        W, H = img[iid]["width"], img[iid]["height"]; men = Counter(c for s in cap[iid] for c in mentions(s))
        by = defaultdict(list)
        for a in A: by[cat[a["category_id"]]].append(a)
        reg = {}
        for c, aa in by.items():
            if c in NOT_TARGET or any(a["iscrowd"] for a in aa) or men[c] < MIN_CAPS: continue
            m = mask([a["bbox"] for a in aa], W, H); f = m.mean()
            if MIN_AREA <= f <= MAX_AREA: reg[c] = (m, f)
        pair = None; cs = sorted(reg, key=lambda c: -reg[c][1])
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                (ma, fa), (mb, fb) = reg[cs[i]], reg[cs[j]]
                if (ma & mb).sum() < MAX_OVL * min(ma.sum(), mb.sum()) and 1 / MAX_RATIO <= fa / fb <= MAX_RATIO: pair = (cs[i], cs[j]); break
            if pair: break
        if not pair: stats[f"{src} no target pair"] += 1; continue
        stats[f"{src} kept"] += 1; used.add(iid)
        items.append({"id": len(items), "image_id": iid, "source": src, "file": str(img_dir / img[iid]["file_name"]), "width": W, "height": H,
                      "captions": cap[iid], "categories_present": sorted(n_by_cat),
                      "targets": [{"category": c, "boxes_xywh": [[round(v, 1) for v in a["bbox"]] for a in by[c]], "n_instances": len(by[c]),
                                   "area_frac": round(float(reg[c][1]), 3), "n_human_captions": men[c]} for c in pair],
                      "other_boxes": [{"category": cat[a["category_id"]], "bbox_xywh": [round(v, 1) for v in a["bbox"]]} for a in A if cat[a["category_id"]] not in pair]})
        if len(items) == N_PHOTOS: break
(OUT / os.environ.get("E12_ITEMS", "items.json")).write_text(json.dumps(items))
print(dict(stats)); print("targets by category:", Counter(t["category"] for it in items for t in it["targets"]).most_common(15))
print("instances per target:", Counter(t["n_instances"] for it in items for t in it["targets"]).most_common(6)); print("area frac:", sorted(t["area_frac"] for it in items for t in it["targets"])[::80])
