"""Coordinate check for Qwen2.5-VL on five synthetic 640 x 640 frames: scores the predicted boxes
under each candidate coordinate convention.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import argparse, json, os, re, time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

SYNTH = os.path.join("sanity", "synthetic")   # written by make_synthetic.py

PROMPT = (
    "You are given a single 640 x 640 image: one bright filled rectangle on a dark background.\n"
    "Locate this object: the bright rectangle.\n"
    "The image is 640 x 640 pixels.\n"
    'Return only JSON, with no other text:\n'
    '{"structure": "rect", "present": true or false, "box": [x_min, y_min, x_max, y_max]}\n'
    "Use pixel coordinates of this image. If the object is not visible, set "
    '"present" to false and "box" to null.'
)


def first_json(text):
    """Extract the first JSON object from model output; tolerate code fences/extra text."""
    text = re.sub(r"```(?:json)?", "", text)
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    start, depth = None, 0
    return None


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = ua + ub - inter
    return inter / den if den > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{PATHS.qwen_coord_check_weights}")
    ap.add_argument("--tag", default="qwen25vl-7b")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device-map", default="auto",
                    help='"auto" shards across visible GPUs (needed for 72B); '
                         '"cuda:0" keeps a small model on one GPU')
    args = ap.parse_args()

    torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(args.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device_map,
        attn_implementation="sdpa",
    ).eval()

    gt = json.load(open(os.path.join(SYNTH, "synthetic_gt.json")))
    out_path = os.path.join("sanity", f"{args.tag}_coord_check.jsonl")
    rows = []

    for name, box_gt in sorted(gt.items()):
        img = Image.open(os.path.join(SYNTH, name + ".png")).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        dev = getattr(model, "device", None) or next(model.parameters()).device
        inputs = proc(text=[chat], images=[img], return_tensors="pt").to(dev)

        t, h, w = inputs["image_grid_thw"][0].tolist()
        rw, rh = w * 14, h * 14  # patch size 14

        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        dt = time.time() - t0
        raw = proc.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0].strip()

        obj = first_json(raw)
        b = obj.get("box") if isinstance(obj, dict) else None
        ok = isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
        cands = {}
        if ok:
            b = [float(v) for v in b]
            cands["abs640"] = b
            cands["absresize"] = [b[0] * 640 / rw, b[1] * 640 / rh, b[2] * 640 / rw, b[3] * 640 / rh]
            cands["norm1000"] = [v * 640 / 1000.0 for v in b]
        row = {
            "image": name, "gt": box_gt, "raw": raw,
            "parsed_box": b if ok else None,
            "parse_ok": bool(ok),
            "resized_wh": [rw, rh], "grid_thw": [t, h, w],
            "ious": {k: round(iou(v, box_gt), 4) for k, v in cands.items()},
            "sec": round(dt, 2),
        }
        rows.append(row)
        print(f"{name}: parse={ok} ious={row['ious']} resized={rw}x{rh}  [{dt:.1f}s]")
        print(f"   raw: {raw[:160]}")

    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print("\n== mean IoU by convention (n=%d) ==" % len(rows))
    for k in ["abs640", "absresize", "norm1000"]:
        vals = [r["ious"].get(k, 0.0) for r in rows]
        n_pass = sum(v > 0.8 for v in vals)
        print(f"  {k:10s} mean={sum(vals)/len(vals):.4f}  n(IoU>0.8)={n_pass}/{len(vals)}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
