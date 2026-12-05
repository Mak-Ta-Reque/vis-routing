"""Checks that an STE rewrite of a LaTeX file keeps every number, citation, reference, label, inline math segment and environment.
Usage: python ste_preserve_check.py OLD.tex NEW.tex   (exit 0 = all preserved)"""
import re, sys
from collections import Counter
def strip(t): return re.sub(r'(?<!\\)%.*', '', t)
def feats(t):
    t = strip(t)
    f = {}
    f["numbers"] = Counter(re.findall(r'\d+(?:\.\d+)?', re.sub(r'\\(?:label|ref|eqref|cite[a-z]*|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}', '', t)))
    f["cites"] = Counter(k.strip() for m in re.findall(r'\\cite[a-z]*(?:\[[^\]]*\])*\{([^}]*)\}', t) for k in m.split(','))
    f["refs"] = Counter(re.findall(r'\\(?:ref|eqref)\{([^}]*)\}', t))
    f["labels"] = Counter(re.findall(r'\\label\{([^}]*)\}', t))
    f["math"] = Counter(re.sub(r'\s+', '', m) for m in re.findall(r'\$[^$]+\$', t))
    f["envs"] = Counter(re.findall(r'\\begin\{([^}]*)\}', t)) + Counter(re.findall(r'\\(?:sub)*section\*?', t))
    f["inputs"] = Counter(re.findall(r'\\(?:input|includegraphics)(?:\[[^\]]*\])?\{([^}]*)\}', t))
    return f
a, b = feats(open(sys.argv[1]).read()), feats(open(sys.argv[2]).read()); bad = 0
for k in a:
    miss, extra = a[k] - b[k], b[k] - a[k]
    if miss or extra:
        bad += 1; print(f"[{k}] missing from new: {dict(miss)}  |  new but not in old: {dict(extra)}")
print("PRESERVED" if not bad else f"{bad} categories differ"); sys.exit(1 if bad else 0)
