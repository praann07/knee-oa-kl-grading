"""Cross-check every number in paper.tex against the source result files (results.json, predictions-derived stats, parsed logs)
and a short list of externally sourced figures (published papers). Prints numbers that are NOT found in the source universe."""
import sys, re, json

SP = sys.argv[1]
R = r"C:\Users\Som Praneeth\Desktop\dl final complete project"
tex = open(SP + "/paper/paper.tex", encoding="utf-8").read()

ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
ab_txt = re.sub(r"\s+", " ", ab.replace("\\%", "%")).strip()
print("ABSTRACT WORDS:", len(ab_txt.split()))

res = json.load(open(R + r"\resnet_only_kaggle\results.json"))
res12 = json.load(open(R + r"\results.json"))
st = json.load(open(SP + "/data/stats.json"))
logs = json.load(open(SP + "/data/logs.json"))

U = set()


def add(v, scale=(1, 100)):
    if isinstance(v, (list, tuple)):
        for x in v:
            add(x, scale)
    elif isinstance(v, dict):
        for x in v.values():
            add(x, scale)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        for sc in scale:
            for d in (0, 1, 2, 3, 4):
                U.add(f"{abs(v) * sc:.{d}f}")
                U.add(f"{abs(v) * sc:,.{d}f}")


add(res)
add(res12)
add(st)
for k, h in logs["hist"].items():
    if k.startswith("d_s"):
        add([h["train"][-1], h["val_loss"][-1]], (1,))
for t in logs["per_model"]:
    add([float(x) for x in t[1:]], (1, 100))

manual = """4,911 867 4,008 1,656 5,778 826 1,526 9,786 1,943 889 1,289 643 147 1,331 988 967 27.1 20.1 5.31 5,309,765 1,856 147,968 664,832 2,656,768 1,771,008 67,333 225,381 1.24 0.23
0.5 0.51 1.11 0.76 1.53 6.68 0.15 0.05 0.3 0.30 0.10 0.998 5.0 14.6 2.71 9.2 9.4 25.2 16 79.8 99.96 0.4995 0.0020 595 55.31 0.681 0.56 0.83 66.71 69.7 0.344 70.2 71.74 0.311 76.93 0.7665 71.86 66.36 60.23 82.07 0.076 0.602
0.644 0.753 1,175,845 2.6 71.7 71.9 0.709 76.9 66.4 65.9 0.767 70.23 3.6 10.8 0.45 0.18 0.4 11.0 0.42 0.2 1.0 0.8 0.75 0.80 0.805 0.822 0.28 0.82 26 218 242 250 2,632 1,126 6,604 224 43 46 38 45 30 20 80 35 15 64 2,000 1.0 0.9 0.688 0.776 0.811 0.004 0.005 0.002 0.018 0.013 54.7 62.0 65.5 1.4 0.5 0.655 0.752 0.817 0.34 0.37""".split()
U.update(manual)
Uc = {u.replace(",", "") for u in U}

body = tex.split("\\begin{document}")[1]
body = re.sub(r"\\label\{[^}]*\}|\\ref\{[^}]*\}|\\cite\{[^}]*\}|\\includegraphics\[[^\]]*\]\{[^}]*\}|\\eqref\{[^}]*\}", " ", body)
toks = re.findall(r"(?<![A-Za-z\\_{^])(\d[\d,]*\.?\d*)", body)
seen = {}
for t in toks:
    t2 = t.rstrip(".,")
    seen[t2] = seen.get(t2, 0) + 1
unk = sorted([t for t in seen if t.replace(",", "") not in Uc], key=lambda x: (len(x), x))
print("distinct numeric tokens:", len(seen), "| not found in source universe:", len(unk))
print(unk)
