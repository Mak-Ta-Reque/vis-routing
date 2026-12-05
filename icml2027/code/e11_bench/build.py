"""E11: question-answer grids from 8 benchmarks (ImageNet, VAW, CountBenchQA, CV-Bench, MathVista, MMStar, Spatial457, SpatialRGPT).

Each cell of a 2x2 grid is one real benchmark item: its own image (one tile), its own question and its own answer.
  RSC (steering) options: the four "question  Answer: answer" pairs of the grid (all true, one per cell).
  RKC (knockout) question: the target cell's own question, asked about that cell; options = its answer + 3 wrong answers.
Wrong answers: the item's own wrong choices when the benchmark has them, otherwise answers of the same kind (numbers, colours, ...).
Items whose question has fewer than 4 sensible options (yes/no, left/right, Region [0]/[1], small/large, rubber/metal) are left out,
because a 4-option leak screen cannot be passed by chance-level 2-way questions.

Tiles are 312 px inside a 320 px cell (640 px canvas = 20x20 tokens of 32 px for Qwen3-VL, 10x10 per cell). Every item is the target of at most one
grid; the other three cells are drawn from the same benchmark. Output: data/e11_bench/<bench>/{pool.json, tiles/}.
Usage: python build.py [bench ...]   (default: all)
"""
from __future__ import annotations
import ast, glob, io, json, random, re, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/mnt/abka03/Projects/vis-head"); OUT = ROOT / "data" / "e11_bench"; HUB = Path("/mnt/abka03/huggingface/hub")
CELL, MARGIN = 320, 4; TILE = CELL - 2 * MARGIN
N_TARGET = 400                      # at most this many grids (targets) per benchmark
MAX_Q = 260                         # characters; longer questions are left out (they make the steering prompt very long)


def snap(repo):
    return Path(sorted(glob.glob(str(HUB / f"datasets--{repo}" / "snapshots" / "*")))[0])


# ------------------------------------------------------------------ tiles
def pad_tile(img):
    """Whole image, letter-boxed to a square on white (nothing is cut off, so counts and layouts stay true)."""
    img = img.convert("RGB"); w, h = img.size; s = max(w, h); c = Image.new("RGB", (s, s), (255, 255, 255))
    c.paste(img, ((s - w) // 2, (s - h) // 2)); return c.resize((TILE, TILE), Image.LANCZOS)


def crop_tile(img):
    img = img.convert("RGB"); w, h = img.size; s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((TILE, TILE), Image.LANCZOS)


def box_tile(img, xywh, context=0.15):
    img = img.convert("RGB"); W, H = img.size; x, y, w, h = map(float, xywh)
    side = min(max(w, h) * (1 + 2 * context), min(W, H)); cx, cy = x + w / 2, y + h / 2
    x0 = min(max(cx - side / 2, 0), W - side); y0 = min(max(cy - side / 2, 0), H - side)
    return img.crop((int(x0), int(y0), int(x0 + side), int(y0 + side))).resize((TILE, TILE), Image.LANCZOS)


def draw_regions(img, boxes):
    """SpatialRGPT: draw Region [0] (red) and Region [1] (blue) as labelled boxes (x0, y0, x1, y1)."""
    img = img.convert("RGB"); d = ImageDraw.Draw(img); lw = max(3, img.size[0] // 150)
    try: font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(18, img.size[0] // 25))
    except OSError: font = ImageFont.load_default()
    for k, b in enumerate(boxes):
        col = [(230, 30, 30), (30, 90, 240)][k % 2]; x0, y0, x1, y1 = map(float, b)
        d.rectangle([x0, y0, x1, y1], outline=col, width=lw); d.text((x0 + lw + 2, y0 + lw), f"[{k}]", fill=col, font=font)
    return img


# ------------------------------------------------------------------ helpers
def clean_q(q):
    q = re.sub(r"\s+", " ", str(q)).strip()
    return q if (q and len(q) <= MAX_Q and q.isascii()) else None


def wrong_from(pool, answer, rng, k=3):
    c = sorted({str(x) for x in pool if str(x).strip().lower() != str(answer).strip().lower()})
    return rng.sample(c, k) if len(c) >= k else None


def E(src, question, answer, wrong, tile="pad", **kw):
    return {"src": src, "question": question, "answer": str(answer).strip(), "wrong": [str(w).strip() for w in wrong], "tile": tile, **kw}


# ------------------------------------------------------------------ loaders -> list of entries
def load_imagenet(rng):
    sys.path.insert(0, str(ROOT)); from vis_head.imagenet_grid import list_val_class_dirs, load_class_names
    names = load_class_names(); dirs = [d for d in list_val_class_dirs() if names.get(d.name)]; rng.shuffle(dirs); allnames = sorted({names[d.name] for d in dirs})
    out = []
    for d in dirs[:N_TARGET + 200]:
        imgs = sorted(d.glob("*.JPEG"))
        if not imgs: continue
        a = names[d.name]; w = wrong_from([n for n in allnames if n.split()[-1] != a.split()[-1]], a, rng)
        out.append(E(str(imgs[rng.randrange(len(imgs))]), "What object is shown?", a, w, tile="crop"))
    return out


def load_vaw(rng):
    data = json.load(open(ROOT / "data/vaw/val.json")); rng.shuffle(data); out = []
    for d in data:
        if not d.get("positive_attributes") or len(d.get("negative_attributes", [])) < 3: continue
        x, y, w, h = d["instance_bbox"]
        if min(w, h) < 96: continue
        p = next((ROOT / "data/vg_images" / s / f"{d['image_id']}.jpg" for s in ("VG_100K", "VG_100K_2") if (ROOT / "data/vg_images" / s / f"{d['image_id']}.jpg").exists()), None)
        if p is None: continue
        out.append(E(str(p), f"Which word describes the {d['object_name']}?", d["positive_attributes"][0], rng.sample(d["negative_attributes"], 3), tile="box", box=d["instance_bbox"]))
        if len(out) >= N_TARGET + 200: break
    return out


def load_countbench(rng):
    data = json.load(open(ROOT / "data/vrh_benchmarks/countbenchqa_pilot_v2.json")); out = []
    for d in data:
        q = clean_q(d["question"]); a = str(d["number"])
        if q and Path(d["image_path"]).exists(): out.append(E(d["image_path"], q, a, wrong_from([str(n) for n in range(2, 11)], a, rng)))
    return out


def load_cvbench(rng):
    import pandas as pd
    df = pd.read_parquet(snap("nyu-visionx--CV-Bench") / "test_2d.parquet"); out = []
    for _, d in df.iterrows():
        ch = list(d["choices"]) if not isinstance(d["choices"], str) else ast.literal_eval(d["choices"])
        if len(ch) < 4 or len(set(ch)) != len(ch): continue          # Relation items have 2 choices (left/right): left out
        a = ch["ABCDEF".index(re.search(r"\(([A-F])\)", d["answer"]).group(1))]; q = clean_q(d["question"])
        if q: out.append(E(("bytes", d["image"]["bytes"]), q, a, rng.sample([c for c in ch if c != a], 3)))
    return out


def load_mathvista(rng):
    import pandas as pd
    df = pd.read_parquet(next((snap("AI4Math--MathVista") / "data").glob("testmini*.parquet"))); out = []
    for _, d in df.iterrows():
        ch = list(d["choices"]) if d["choices"] is not None else []
        if d["question_type"] != "multi_choice" or len(set(ch)) < 4 or d["answer"] not in ch: continue
        ch = list(dict.fromkeys(ch))
        q = clean_q(d["question"])
        if q and all(str(c).isascii() for c in ch): out.append(E(("bytes", d["decoded_image"]["bytes"]), q, d["answer"], rng.sample([c for c in ch if c != d["answer"]], 3)))
    return out


def load_mmstar(rng):
    import pandas as pd
    df = pd.read_parquet(snap("Lin-Chen--MMStar") / "mmstar.parquet"); out = []
    for _, d in df.iterrows():
        q = str(d["question"])
        if "Options:" not in q: continue
        stem, opts = q.split("Options:", 1); parts = [x.strip().rstrip(",").rstrip(".").strip() for x in re.split(r"\s*[A-D]:\s*", opts) if x.strip()]
        L = str(d["answer"]).strip().upper()
        if len(parts) != 4 or L not in "ABCD" or len(set(parts)) != 4: continue
        a = parts["ABCD".index(L)]; q = clean_q(stem)
        img = d["image"]["bytes"] if isinstance(d["image"], dict) else d["image"]
        if q: out.append(E(("bytes", img), q, a, [p for p in parts if p != a]))
    return out


S457_COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
S457_BINARY = {"True", "False", "small", "large", "rubber", "metal"}


def load_spatial457(rng):
    p = snap("RyanWW--Spatial457"); qs = json.load(open(p / "questions" / "L3_2D_spatial.json")); qs = qs["questions"] if isinstance(qs, dict) else qs
    shapes = sorted({str(x["answer"]) for x in qs if not str(x["answer"]).isdigit() and str(x["answer"]) not in S457_BINARY and str(x["answer"]) not in S457_COLORS})
    rng.shuffle(qs); out = []
    for d in qs:
        a = str(d["answer"]); img = p / "images" / d["image_filename"]
        if a in S457_BINARY or not img.exists(): continue
        kind = [str(n) for n in range(0, 7)] if a.isdigit() else (S457_COLORS if a in S457_COLORS else shapes)
        q = clean_q(d["question"]); w = wrong_from(kind, a, rng)
        if q and w: out.append(E(str(img), q, a, w))
        if len(out) >= N_TARGET + 200: break
    return out


def load_spatialrgpt(rng):
    """Only the 'direction' questions (12 clock positions) have 4 sensible options; metric answers get a x3 ladder of 4 values with the true value at a random rank."""
    import pandas as pd
    p = snap("a8cheng--SpatialRGPT-Bench"); df = pd.concat([pd.read_parquet(f) for f in sorted((p / "data").glob("*.parquet"))]).drop_duplicates("id"); out = []
    for _, d in df.iterrows():
        lit = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
        cat = lit(d["qa_info"])["category"]; ans = lit(d["conversations"])[1]["value"]; q = clean_q(d["text_q"]); boxes = [list(b) for b in lit(d["bbox"])]
        if not q: continue
        if cat == "direction":
            m = re.search(r"(\d{1,2}) o'clock", ans)
            if not m: continue
            a = f"{int(m.group(1))} o'clock"; w = wrong_from([f"{h} o'clock" for h in range(1, 13) if abs(((h - int(m.group(1))) + 6) % 12 - 6) >= 3], a, rng)
        elif cat.endswith("_data"):
            m = re.search(r"(\d+(?:\.\d+)?)\s*(meters|centimeters|feet|inches|meter|cm|m)\b", ans)
            if not m: continue
            v, u = float(m.group(1)), m.group(2); fmt = lambda x: f"{x:.2f} {u}" if x < 10 else f"{x:.1f} {u}"
            k = rng.randrange(4); ladder = [fmt(v * 3 ** (i - k)) for i in range(4)]       # true value at a random rank of the x3 ladder
            a = ladder[k]; w = [x for i, x in enumerate(ladder) if i != k]
        else:
            continue                                                    # yes/no and Region [0]/[1] questions: 2-way, left out
        img = d["image"]["bytes"] if isinstance(d["image"], dict) else d["image"]
        out.append(E(("bytes", img), q, a, w, tile="regions", boxes=boxes))
    return out


LOADERS = {"imagenet": load_imagenet, "vaw": load_vaw, "countbench": load_countbench, "cvbench": load_cvbench,
           "mathvista": load_mathvista, "mmstar": load_mmstar, "spatial457": load_spatial457, "spatialrgpt": load_spatialrgpt}


def open_src(e):
    s = e["src"]
    return Image.open(io.BytesIO(s[1])) if isinstance(s, tuple) else Image.open(s)


def render(e):
    img = open_src(e)
    if e["tile"] == "crop": return crop_tile(img)
    if e["tile"] == "box": return box_tile(img, e["box"])
    if e["tile"] == "regions": return pad_tile(draw_regions(img, e["boxes"]))
    return pad_tile(img)


def qa_text(e):
    return f"{e['question']} Answer: {e['answer']}"


def build(name, seed=11):
    rng = random.Random(seed + sum(map(ord, name))); ents = LOADERS[name](rng)
    ents = [e for e in ents if e["wrong"] and len(e["wrong"]) == 3 and len({e["answer"].lower(), *[w.lower() for w in e["wrong"]]}) == 4]
    d = OUT / name; (d / "tiles").mkdir(parents=True, exist_ok=True)
    ok = []
    for i, e in enumerate(ents):                                       # render every tile once; drop unreadable images
        f = f"tiles/{i:05d}.png"
        try:
            if not (d / f).exists(): render(e).save(d / f)
        except Exception as ex:
            print(name, "skip", i, ex); continue
        e = dict(e); e["tile_file"] = f; e.pop("src"); ok.append(e)
    order = list(range(len(ok))); rng.shuffle(order); pool = []
    for gi, ti in enumerate(order[:N_TARGET]):
        t = ok[ti]; others = []
        cand = [j for j in order if j != ti]; rng.shuffle(cand)
        for j in cand:                                                  # 3 other cells: different question-answer text, different answer
            o = ok[j]
            if qa_text(o) != qa_text(t) and o["answer"].lower() != t["answer"].lower() and all(qa_text(o) != qa_text(ok[x]) for x in others): others.append(j)
            if len(others) == 3: break
        tc = gi % 4; cells = others[:]; cells.insert(tc, ti)
        pool.append({"id": gi, "dataset": name, "entries": cells, "tiles": [ok[j]["tile_file"] for j in cells], "labels": [qa_text(ok[j]) for j in cells],
                     "target_cell": tc, "question": t["question"], "target": t["answer"], "absent": t["wrong"]})
    (d / "entries.json").write_text(json.dumps(ok, indent=0)); (d / "pool.json").write_text(json.dumps(pool, indent=0))
    print(f"{name}: {len(ents)} usable items, {len(ok)} rendered, {len(pool)} grids", flush=True)


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(LOADERS)): build(n)
