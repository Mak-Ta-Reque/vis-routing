"""E26 items (SPEC.md section 1): 1,000 MMLU questions (18 per subject, fixed shuffle, seed 26), 500 HotpotQA distractor questions
(seed 26), and one unrelated E12 photo per question. Writes data/e26_language/items.json. CPU only."""
import json, random
from pathlib import Path
import pandas as pd

D = Path("/mnt/abka03/Projects/vis-head/data/e26_language"); SEED = 26
rng = random.Random(SEED)
mm = pd.read_parquet(D / "all/test-00000-of-00001.parquet"); pool = []
for s, g in mm.groupby("subject"):
    idx = list(g.index); rng.shuffle(idx); pool += idx[:18]
rng.shuffle(pool); mm_items = []
for i in pool[:1000]:
    r = mm.loc[i]; subj = r.subject.replace("_", " ")
    prompt = (f"The following is a multiple choice question about {subj}.\n\n{r.question.strip()}\n"
              + "\n".join(f"{l}. {str(c).strip()}" for l, c in zip("ABCD", r.choices)) + "\nAnswer with only the letter.")
    mm_items.append({"bench": "mmlu", "qid": int(i), "subject": r.subject, "prompt": prompt, "gold": int(r.answer)})
hq = pd.read_parquet(D / "distractor/validation-00000-of-00001.parquet"); hidx = list(range(len(hq))); random.Random(SEED).shuffle(hidx); hq_items = []
for i in hidx[:500]:
    r = hq.iloc[i]; ctx = r.context
    paras = "\n".join(f"[{k + 1}] {t}: {''.join(s).strip()}" for k, (t, s) in enumerate(zip(ctx["title"], ctx["sentences"])))
    prompt = f"Answer the question using the passages below.\n\n{paras}\n\nQuestion: {r.question.strip()}\nAnswer with a short phrase only."
    hq_items.append({"bench": "hotpotqa", "qid": r.id, "type": r.type, "prompt": prompt, "gold": r.answer})
photos = json.loads(Path("/mnt/abka03/Projects/vis-head/data/e12_coco_caption/items_v4.json").read_text())
items = mm_items + hq_items; pr = random.Random(SEED + 1)
for k, it in enumerate(items): it["id"] = k; it["photo_id"] = pr.randrange(len(photos))
(D / "items.json").write_text(json.dumps(items))
print(len(mm_items), "mmlu,", len(hq_items), "hotpotqa; subjects", len({x["subject"] for x in mm_items}))
print(mm_items[0]["prompt"][:400]); print("---"); print(hq_items[0]["prompt"][-300:], "| gold:", hq_items[0]["gold"])
import statistics; print("hotpot prompt chars median", statistics.median(len(x["prompt"]) for x in hq_items))
