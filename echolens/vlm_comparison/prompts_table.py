"""Model revisions, coordinate checks and parse outcomes, read from prompts/, sanity/ and raw/."""
import collections, csv, glob, json, os, re

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
MODELS = {"qwen": "Qwen2.5-VL-72B", "medgemma": "MedGemma-4B-it", "grounding_dino": "Grounding DINO"}
rows = []

# a, models and revisions
for key, name in MODELS.items():
    text = open(os.path.join(PROMPTS, key + ".md")).read()
    for field in ("repo", "revision"):
        rows.append(dict(section="model", model=name, key=field, value=re.search(rf"{field}: `([^`]+)`", text).group(1)))

# b, coordinate checks on the synthetic frames
for path in sorted(glob.glob("sanity/*_coord_check.jsonl")):
    checks = [json.loads(l) for l in open(path)]
    for convention in sorted(checks[0]["ious"]):
        v = [r["ious"].get(convention, 0.0) for r in checks]
        rows.append(dict(section="coordinate_check", model=os.path.basename(path).replace("_coord_check.jsonl", ""),
                         key=convention, value=round(sum(v) / len(v), 4), n_iou50=sum(x >= 0.5 for x in v), n=len(v)))
g = json.load(open("logs/gdino_coord_check.json"))
rows.append(dict(section="coordinate_check", model="grounding-dino-base", key="native",
                 value=round(g["mean_iou"], 4), n_iou50=g["n_iou_ge_0.5"], n=g["n"]))

# d, parse outcomes
for path in sorted(glob.glob("raw/*_zeroshot_view_*.jsonl")):
    model, dataset = os.path.basename(path)[:-6].split("_zeroshot_view_")
    for status, n in sorted(collections.Counter(json.loads(l)["parse_status"] for l in open(path)).items()):
        rows.append(dict(section="parse_outcome", model=model, key=f"{dataset}: {status}", value=n))

os.makedirs("metrics", exist_ok=True)
with open("metrics/prompts_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["section", "model", "key", "value", "n_iou50", "n"])
    w.writeheader(); w.writerows(rows)
print("wrote metrics/prompts_table.csv")
