"""Run a vision-language model on a query set, one prompt per structure, and write the raw reply and parsed box (640 x 640
pixels) as JSONL.
"""
import argparse, json, os, re, time, collections, random
import numpy as np
import torch
from PIL import Image

# ---------- prompt ----------
TMPL_VIEW = (
    "You are given a single frame from a transthoracic echocardiogram, {VIEW_FULL_NAME} view.\n"
    "Locate this cardiac structure: {STRUCTURE_NAME} ({STRUCTURE_DEFINITION}).\n"
    "The image is 640 x 640 pixels.\n"
    "Return only JSON, with no other text:\n"
    '{{"structure": "{STRUCTURE_CODE}", "present": true or false, "box": [x_min, y_min, x_max, y_max]}}\n'
    "Use pixel coordinates of this image. If the structure is not visible, set "
    '"present" to false and "box" to null.'
)
CONDITION = "zeroshot_view"   # one prompt per structure, view stated, no examples


def build_prompt(q):
    return TMPL_VIEW.format(VIEW_FULL_NAME=q["view_full"], STRUCTURE_NAME=q["structure_name"],
                    STRUCTURE_DEFINITION=q["structure_definition"],
                    STRUCTURE_CODE=q["structure_code"])


def first_json(text):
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
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    start, depth = None, 0
    return None


def parse_box(raw, rw, rh):
    """-> (box_in_640_xyxy | None, status). absresize convention (see qwen_coord_check.py)"""
    obj = first_json(raw)
    if obj is None:
        return None, "unparseable"
    if not isinstance(obj, dict):
        return None, "unparseable"
    if obj.get("present") is False:
        return None, "present_false"
    b = obj.get("box")
    if b is None:
        return None, "box_null"
    if not (isinstance(b, (list, tuple)) and len(b) == 4):
        return None, "box_malformed"
    try:
        b = [float(v) for v in b]
    except (TypeError, ValueError):
        return None, "box_malformed"
    sx, sy = 640.0 / rw, 640.0 / rh
    x0, y0, x1, y1 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(640.0, x1), min(640.0, y1)
    if x1 <= x0 or y1 <= y0:
        return None, "degenerate"       # zero/negative area counts as a miss
    return [x0, y0, x1, y1], "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--dataset", default="internal_test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device-map", default="auto")
    args = ap.parse_args()

    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device_map,
        attn_implementation="sdpa").eval()
    print(f"model loaded in {(time.time()-t0)/60:.1f} min", flush=True)
    dev = getattr(model, "device", None) or next(model.parameters()).device

    qs = [json.loads(l) for l in open(args.queryset)]
    if args.limit:
        qs = qs[:args.limit]
    out_path = args.out or f"raw/{args.tag}_{CONDITION}_{args.dataset}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    imgcache = {}
    status = collections.Counter()
    done = 0
    t_start = time.time()
    with open(out_path, "w") as fout:
        for i in range(0, len(qs), args.batch_size):
            batch = qs[i:i + args.batch_size]
            texts, images = [], []
            for q in batch:
                p = q["image_path"]
                if p not in imgcache:
                    imgcache[p] = Image.open(p).convert("RGB")
                    if len(imgcache) > 64:
                        imgcache.pop(next(iter(imgcache)))
                img = imgcache[p]
                msgs = [{"role": "user", "content": [
                    {"type": "image"}, {"type": "text", "text": build_prompt(q)}]}]
                texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                images.append(img)
            inputs = proc(text=texts, images=images, return_tensors="pt", padding=True).to(dev)
            grid = inputs["image_grid_thw"]
            tb = time.time()
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            dt = (time.time() - tb) / len(batch)
            outs = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for q, raw, g in zip(batch, outs, grid):
                rh, rw = int(g[1]) * 14, int(g[2]) * 14
                box, st = parse_box(raw.strip(), rw, rh)
                status[st] += 1
                fout.write(json.dumps({
                    "image_id": q["image_id"], "file_name": q["file_name"], "view": q["view"],
                    "structure_view_class": q["structure_view_class"],
                    "structure_code": q["structure_code"],
                    "n_gt": q["n_gt"], "present_in_gt": q["present_in_gt"],
                    "gt_boxes_xyxy": q["gt_boxes_xyxy"],
                    "raw": raw.strip(), "pred_box_xyxy_640": box, "parse_status": st,
                    "resized_wh": [rw, rh], "sec": round(dt, 3),
                    "model": args.tag, "condition": CONDITION,
                }) + "\n")
            done += len(batch)
            if (i // args.batch_size) % 10 == 0:
                el = time.time() - t_start
                print(f"  {done}/{len(qs)}  {el/60:.1f} min elapsed, "
                      f"{el/max(done,1):.2f} s/query, eta {(len(qs)-done)*el/max(done,1)/60:.0f} min",
                      flush=True)
    el = time.time() - t_start
    print(f"\ndone {done} queries in {el/60:.1f} min ({el/done:.2f} s/query)")
    print("parse status:", dict(status))
    print("parse-failure rate (not 'ok'):", round(1 - status['ok'] / done, 4))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
