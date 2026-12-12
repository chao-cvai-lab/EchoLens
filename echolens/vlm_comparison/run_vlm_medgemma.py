"""Run MedGemma on a query set with the prompts and box parser of run_vlm.py.

--coord-convention is chosen on synthetic frames with medgemma_coord_check.py.
"""
import argparse, json, os, time, collections, random
import numpy as np
import torch
from PIL import Image

from echolens.vlm_comparison.run_vlm import CONDITION, build_prompt, parse_box   # identical to the Qwen runs

# convention -> the (rw, rh) handed to parse_box, which scales by 640/rw
CONVENTION = {"abs640": (640.0, 640.0), "absresize896": (896.0, 896.0),
              "norm1000": (1000.0, 1000.0), "bins1024": (1024.0, 1024.0),
              "norm1": (1.0, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--dataset", default="internal_val")
    ap.add_argument("--coord-convention", required=True, choices=sorted(CONVENTION))
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device-map", default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    rw, rh = CONVENTION[args.coord_convention]

    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device_map,
        attn_implementation="sdpa").eval()
    print(f"model loaded in {(time.time()-t0)/60:.1f} min ({type(model).__name__}), "
          f"convention={args.coord_convention}", flush=True)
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
            msgs_batch = []
            for q in batch:
                p = q["image_path"]
                if p not in imgcache:
                    imgcache[p] = Image.open(p).convert("RGB")
                    if len(imgcache) > 64:
                        imgcache.pop(next(iter(imgcache)))
                msgs_batch.append([{"role": "user", "content": [
                    {"type": "image", "image": imgcache[p]},
                    {"type": "text", "text": build_prompt(q)}]}])
            inputs = proc.apply_chat_template(
                msgs_batch, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", padding=True
            ).to(dev, dtype=torch.bfloat16)
            n_in = inputs["input_ids"].shape[-1]
            tb = time.time()
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False)
            dt = (time.time() - tb) / len(batch)
            outs = proc.batch_decode(gen[:, n_in:], skip_special_tokens=True)
            for q, raw in zip(batch, outs):
                box, st = parse_box(raw.strip(), rw, rh)
                status[st] += 1
                fout.write(json.dumps({
                    "image_id": q["image_id"], "file_name": q["file_name"], "view": q["view"],
                    "structure_view_class": q["structure_view_class"],
                    "structure_code": q["structure_code"],
                    "n_gt": q["n_gt"], "present_in_gt": q["present_in_gt"],
                    "gt_boxes_xyxy": q["gt_boxes_xyxy"],
                    "raw": raw.strip(), "pred_box_xyxy_640": box, "parse_status": st,
                    "resized_wh": [rw, rh], "coord_convention": args.coord_convention,
                    "sec": round(dt, 3), "model": args.tag, "condition": CONDITION,
                }) + "\n")
            done += len(batch)
            if (i // args.batch_size) % 10 == 0:
                el = time.time() - t_start
                print(f"  {done}/{len(qs)}  {el/60:.1f} min elapsed, "
                      f"{el/max(done,1):.2f} s/query, "
                      f"eta {(len(qs)-done)*el/max(done,1)/60:.0f} min", flush=True)
    el = time.time() - t_start
    print(f"\ndone {done} queries in {el/60:.1f} min ({el/done:.2f} s/query)")
    print("parse status:", dict(status))
    print("non-'ok' rate:", round(1 - status['ok'] / done, 4))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
