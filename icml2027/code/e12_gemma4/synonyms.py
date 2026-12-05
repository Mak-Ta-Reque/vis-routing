"""v4 (2026-12-01, after test run 3: armchair etc. = chair; potted plant not a target; flower/garden bed is not a bed; v3 in synonyms_v3.py).
v3 (2026-11-30, after test run 2: person no longer a target, more person/dog words, toilet bowl; v2 in synonyms_v2.py).
v2 (2026-11-30, after the E12 test run: person/car/tv words added, bike and glove rules; v1 kept in synonyms_v1.py).
Words that count as a mention of each COCO category in a caption (lower case, matched as whole words; plurals by adding 's'/'es').
Hand-written for E12 in the style of the CHAIR metric's synonym list (Rohrbach et al., 2018); kept short and unambiguous on purpose
(no 'glass', 'board', 'plant' alone, which are too vague)."""
import re

SYN = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "kid", "guy", "lady",
               "player", "skier", "surfer", "skateboarder", "snowboarder", "rider", "baby", "toddler", "adult", "teenager", "pedestrian",
               "figure", "traveler", "traveller", "motorcyclist", "biker", "cyclist", "individual", "someone", "worker", "chef", "cook",
               "spectator", "crowd", "musher", "racer", "friend", "family", "audience", "couple", "mother", "father", "tourist", "fan"],
    "bicycle": ["bicycle", "bike"], "car": ["car", "sedan", "suv", "taxi", "cab", "automobile", "coupe", "convertible", "hatchback", "mustang", "jeep"],
    "motorcycle": ["motorcycle", "motorbike", "motor bike", "scooter", "moped"], "airplane": ["airplane", "plane", "jet", "aircraft", "airliner"],
    "bus": ["bus", "buses"], "train": ["train", "locomotive", "tram"], "truck": ["truck", "lorry", "pickup"], "boat": ["boat", "ship", "kayak", "canoe", "sailboat", "yacht"],
    "traffic light": ["traffic light", "traffic signal", "stoplight", "stop light"], "fire hydrant": ["fire hydrant", "hydrant"],
    "stop sign": ["stop sign"], "parking meter": ["parking meter"], "bench": ["bench"], "bird": ["bird", "pigeon", "seagull", "gull", "duck", "parrot", "goose"],
    "cat": ["cat", "kitten", "kitty"], "dog": ["dog", "puppy", "pup", "husky", "huskies", "terrier", "retriever", "labrador", "poodle", "bulldog", "beagle", "dachshund", "chihuahua", "collie", "shepherd dog"], "horse": ["horse", "pony", "foal"], "sheep": ["sheep", "lamb"],
    "cow": ["cow", "cattle", "bull", "calf", "oxen"], "elephant": ["elephant"], "bear": ["bear"], "zebra": ["zebra"], "giraffe": ["giraffe"],
    "backpack": ["backpack", "back pack"], "umbrella": ["umbrella", "parasol"], "handbag": ["handbag", "purse", "hand bag"], "tie": ["tie", "necktie"],
    "suitcase": ["suitcase", "luggage"], "frisbee": ["frisbee"], "skis": ["skis", "ski"], "snowboard": ["snowboard"], "sports ball": ["ball", "soccer ball", "tennis ball"],
    "kite": ["kite"], "baseball bat": ["baseball bat", "bat"], "baseball glove": ["baseball glove", "glove", "mitt"], "skateboard": ["skateboard"],
    "surfboard": ["surfboard", "surf board"], "tennis racket": ["tennis racket", "racket", "racquet"], "bottle": ["bottle"],
    "wine glass": ["wine glass"], "cup": ["cup", "mug"], "fork": ["fork"], "knife": ["knife", "knives"], "spoon": ["spoon"], "bowl": ["bowl"],
    "banana": ["banana"], "apple": ["apple"], "sandwich": ["sandwich", "burger"], "orange": ["orange"], "broccoli": ["broccoli"],
    "carrot": ["carrot"], "hot dog": ["hot dog", "hotdog"], "pizza": ["pizza"], "donut": ["donut", "doughnut"], "cake": ["cake", "cupcake"],
    "chair": ["chair", "stool", "armchair", "recliner", "highchair", "high chair", "office chair"], "couch": ["couch", "sofa"], "potted plant": ["potted plant", "houseplant", "house plant", "plant pot", "flower pot"],
    "bed": ["bed"], "dining table": ["table", "dining table"], "toilet": ["toilet", "toilet bowl", "toilet seat"], "tv": ["tv", "television", "monitor", "tv screen"], "laptop": ["laptop", "notebook computer"],
    "mouse": ["computer mouse", "mouse"], "remote": ["remote", "remote control", "controller"], "keyboard": ["keyboard"],
    "cell phone": ["cell phone", "phone", "cellphone", "smartphone", "mobile phone"], "microwave": ["microwave"], "oven": ["oven", "stove"],
    "toaster": ["toaster"], "sink": ["sink"], "refrigerator": ["refrigerator", "fridge"], "book": ["book"], "clock": ["clock"], "vase": ["vase"],
    "scissors": ["scissors"], "teddy bear": ["teddy bear", "teddy", "stuffed animal"], "hair drier": ["hair drier", "hair dryer", "hairdryer"],
    "toothbrush": ["toothbrush", "tooth brush"],
}
_PAT = {c: re.compile(r"\b(" + "|".join(re.escape(w) + r"(?:s|es)?" for w in sorted(ws, key=len, reverse=True)) + r")\b") for c, ws in SYN.items()}
# 'teddy bear' must not count as 'bear', 'hot dog' not as 'dog', 'baseball bat' etc.: remove the longer names before matching the short ones
_COMPOUND = ["teddy bear", "hot dog", "hotdog", "baseball bat", "baseball glove", "computer mouse", "stuffed animal", "wine glass", "stop sign",
             "fire hydrant", "traffic light", "parking meter", "tennis racket", "tennis ball", "soccer ball", "cell phone", "remote control"]


def mentions(text: str) -> set:
    """COCO categories mentioned in a caption. Multi-word names are matched first and then removed, so that 'teddy bear' does not
    also count as 'bear', 'hot dog' as 'dog', 'stop sign' as nothing else, etc."""
    t = " " + text.lower() + " "; found = set()
    phrase_cat = {w: c for c, ws in SYN.items() for w in ws if " " in w}
    for w in sorted(set(phrase_cat) | set(_COMPOUND), key=len, reverse=True):
        pat = r"\b" + re.escape(w) + r"(?:s|es)?\b"
        if re.search(pat, t):
            c = phrase_cat.get(w) or next((c for c, ws in SYN.items() if w in ws), None)
            if c: found.add(c)
            t = re.sub(pat, " ", t)
    for c, p in _PAT.items():
        if c not in found and p.search(t): found.add(c)
    if "mouse" in found and not re.search(r"computer|laptop|keyboard|desk", text.lower()): found.discard("mouse")   # animal mouse is not a COCO class
    low = text.lower()
    if "bed" in found and re.search(r"\b(flower|garden|landscaped|river|sea|truck)\s+beds?\b", low) and not re.search(r"\bbed(room)?s?\b(?!\s*of)", re.sub(r"\b(flower|garden|landscaped|river|sea|truck)\s+beds?\b", " ", low)): found.discard("bed")   # v4: flower/garden bed
    if "bicycle" in found and re.search(r"motor|biker", low) and not re.search(r"\bbicycle", low): found.discard("bicycle"); found.add("motorcycle")  # 'bikes' of motorcyclists
    if "baseball glove" in found and not re.search(r"baseball|mitt|catcher", low): found.discard("baseball glove")                    # cleaning / winter gloves
    return found


# categories whose name is also a common colour or game word; never used as targets (still counted as mentions)
NOT_TARGET = {"orange", "sports ball", "person", "potted plant"}   # v3: person words are open-ended (spectators, musher, family...); v4: potted plant is named 'pot', 'planter', 'plant' (ambiguous)
