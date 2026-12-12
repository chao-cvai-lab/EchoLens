"""Coordinate check for MedGemma on five synthetic 640 x 640 frames: scores the predicted boxes
under each candidate coordinate convention.
"""
import argparse, json, os, time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from echolens.vlm_comparison.qwen_coord_check import PROMPT, first_json, iou   # same prompt and scoring

SYNTH = os.path.join("sanity", "synthetic")   # written by make_synthetic.py

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="medgemma-4b-it")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device-map", default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(args.model)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device_map,
        attn_implementation="sdpa").eval()
    print(f"loaded in {(time.time()-t0)/60:.1f} min  ({type(model).__name__})", flush=True)
    dev = getattr(model, "device", None) or next(model.parameters()).device

    gt = json.load(open(os.path.join(SYNTH, "synthetic_gt.json")))
    rows = []
    SCALE = {"abs640": 1.0, "absresize896": 640.0/896.0, "norm1000": 640.0/1000.0,
             "bins1024": 640.0/1024.0, "norm1": 640.0}

    for name, box_gt in sorted(gt.items()):
        img = Image.open(os.path.join(SYNTH, name + ".png")).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inputs = proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(dev, dtype=torch.bfloat16)
        n_in = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        raw = proc.decode(gen[0][n_in:], skip_special_tokens=True).strip()

        obj = first_json(raw)
        b = obj.get("box") if isinstance(obj, dict) else None
        ok = isinstance(b, (list, tuple)) and len(b) == 4 and all(
            isinstance(v, (int, float)) for v in b)
        cands = {}
        if ok:
            b = [float(v) for v in b]
            for k, s in SCALE.items():
                cands[k] = [v * s for v in b]
        rows.append({"name": name, "gt": box_gt, "raw": raw, "parsed_box": b if ok else None,
                     "ious": {k: round(iou(v, box_gt), 4) for k, v in cands.items()}})
        print(f"{name}: parsed={b if ok else None}  ious={rows[-1]['ious']}", flush=True)
        print(f"   raw: {raw[:200]}", flush=True)

    out = os.path.join("sanity", f"{args.tag}_coord_check.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print("\nmean IoU by convention (n=%d):" % len(rows))
    got = [r for r in rows if r["parsed_box"]]
    if not got:
        print("  NO PARSEABLE BOX ON ANY FRAME -- gate fails on format, not geometry")
    else:
        for k in SCALE:
            m = sum(r["ious"][k] for r in got) / len(got)
            n_pass = sum(1 for r in got if r["ious"][k] >= 0.5)
            print(f"  {k:<14} mean IoU {m:.4f}   >=0.5 on {n_pass}/{len(rows)}")
        print(f"  ({len(got)}/{len(rows)} frames returned a parseable box)")
    print("wrote", out)


if __name__ == "__main__":
    main()
