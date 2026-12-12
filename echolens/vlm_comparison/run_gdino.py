"""Run Grounding DINO on a B-mode or Doppler query set, one pass per image, prompted with the structure names of the view.

dets_span   each query box is assigned the phrase with the highest score (used for the results)
dets_label  standard post-processing; phrases that match no structure are discarded and counted
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import argparse, json, time, collections
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, GroundingDinoForObjectDetection

MODEL_PATH = f"{PATHS.gdino_weights}"
# B-mode names are the structure names used in the vision-language prompts (evaluation/query_definitions.py).
PHRASE = {
    "LV": "left ventricle", "LA": "left atrium", "RV": "right ventricle",
    "RA": "right atrium", "Mitral Valve": "mitral valve",
    "Tricuspid Valve": "tricuspid valve", "TV": "tricuspid valve",
    "Aortic Valve": "aortic valve", "Pulmonary Valve": "pulmonary valve",
    "IVS": "interventricular septum", "IAS": "interatrial septum",
    "LVOT": "left ventricular outflow tract",
    "RVOT": "right ventricular outflow tract",
    "Aortic Root": "aortic root", "LV Apex": "left ventricular apex",
    "Apex": "left ventricular apex",
    "RV Free Wall": "right ventricular free wall",
    "LV Inferior Wall": "left ventricular inferior wall",
    "LV Anterior Wall": "left ventricular anterior wall",
    "LV Lateral Wall": "left ventricular lateral wall",
    "Inferolateral Wall": "left ventricular inferolateral wall",
    "IVC": "inferior vena cava", "Abdominal Aorta": "abdominal aorta",
    # Doppler: short phrases, because the tokenizer splits the longer names used in the vision-language prompts
    "CW Aortic Outflow": "aortic outflow",
    "CW Aortic Regurgitant Flow": "aortic regurgitation",
    "CW Mitral Regurgitant Flow": "mitral regurgitation",
    "CW Pulmonary Forward Flow": "pulmonary flow",
    "CW Pulmonary Regurgitant Flow": "pulmonary regurgitation",
    "CW Tricuspid Regurgitant Flow": "tricuspid regurgitation",
    "PW Abdominal Aorta Flow": "abdominal aorta flow",
    "PW LVOT": "outflow tract flow",
    "PW MV Inflow": "mitral inflow",
    "TDI MV Lateral": "lateral mitral annulus",
    "TDI MV Medial": "medial mitral annulus",
    "TDI TV Lateral": "lateral tricuspid annulus",
}


def norm(s):
    return " ".join(s.lower().replace(".", " ").split())


def map_phrase(label, phrase2code):
    """Map a returned phrase to its structure class.

    Returns (code, reason). code is None when the phrase cannot be mapped, which
    happens either because nothing matches or because a decoded fragment (e.g.
    'left ventricular') matches several of this view's phrases.
    """
    lab = norm(label)
    if not lab:
        return None, "empty"
    if lab in phrase2code:
        return phrase2code[lab], "exact"
    cands = {c for p, c in phrase2code.items() if lab in p or p in lab}
    if len(cands) == 1:
        return next(iter(cands)), "substring"
    if len(cands) > 1:
        return None, "ambiguous"
    return None, "nomatch"


def phrase_token_spans(tokenizer, input_ids, phrases):
    """Token index ranges for each phrase in the prompt, split on '.' tokens."""
    toks = tokenizer.convert_ids_to_tokens(input_ids)
    spans, cur, idx = [], [], 0
    for i, t in enumerate(toks):
        if t in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if t == ".":
            if cur:
                spans.append(cur)
                cur = []
            continue
        cur.append(i)
    if cur:
        spans.append(cur)
    if len(spans) != len(phrases):
        return None
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box-threshold", type=float, default=0.01)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--topk-per-class", type=int, default=100,
                help="per-class detections kept for COCO AP; COCOeval maxDets=100 discards anything beyond this")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(False)

    rows = [json.loads(l) for l in open(args.queryset)]
    # image -> queried structure codes (every class of the view)
    per_img = collections.OrderedDict()
    for r in rows:
        d = per_img.setdefault(r["image_id"], {"file_name": r["file_name"],
                                               "image_path": r["image_path"],
                                               "view": r["view"], "codes": []})
        if r["structure_code"] not in d["codes"]:
            d["codes"].append(r["structure_code"])
    img_ids = list(per_img)
    if args.limit:
        img_ids = img_ids[:args.limit]
    print(f"{len(img_ids)} images, {len(rows)} queries", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL_PATH)
    model = GroundingDinoForObjectDetection.from_pretrained(MODEL_PATH).eval().cuda()
    print("model loaded", flush=True)

    # group by view so one prompt serves a whole batch
    by_view = collections.defaultdict(list)
    for iid in img_ids:
        by_view[per_img[iid]["view"]].append(iid)

    fout = open(args.out, "w")
    unmappable = collections.Counter()
    empty_label = collections.Counter()
    unmappable_examples = collections.Counter()
    n_done, t0 = 0, time.time()

    for view, ids in by_view.items():
        codes = per_img[ids[0]]["codes"]
        phrases = [PHRASE[c] for c in codes]
        assert len(set(phrases)) == len(phrases), f"duplicate phrase in {view}"
        phrase2code = {norm(p): c for p, c in zip(phrases, codes)}
        text = " . ".join(phrases) + " ."

        for b in range(0, len(ids), args.batch_size):
            chunk = ids[b:b + args.batch_size]
            imgs = [Image.open(per_img[i]["image_path"]).convert("RGB") for i in chunk]
            inputs = proc(images=imgs, text=[text] * len(chunk),
                          return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model(**inputs)

            sizes = [im.size[::-1] for im in imgs]
            res = proc.post_process_grounded_object_detection(
                out, inputs["input_ids"], threshold=args.box_threshold,
                text_threshold=args.text_threshold, target_sizes=sizes)

            spans = phrase_token_spans(proc.tokenizer, inputs["input_ids"][0].tolist(),
                                       phrases)
            probs = out.logits.sigmoid()            # (B, 900, 256)
            boxes_n = out.pred_boxes                # (B, 900, 4) cxcywh normalized

            for k, iid in enumerate(chunk):
                W, H = imgs[k].size
                # --- label path -------------------------------------------
                dets_label = []
                for bx, sc, lab in zip(res[k]["boxes"], res[k]["scores"],
                                       res[k]["text_labels"]):
                    code, why = map_phrase(lab, phrase2code)
                    if code is None:
                        if why == "empty":
                            empty_label[1] += 1
                        else:
                            unmappable[why] += 1
                            unmappable_examples[f"{why}:{norm(lab)}"] += 1
                        continue
                    dets_label.append({
                        "c": code, "s": round(float(sc), 5),
                        "b": [round(float(v), 2) for v in bx]})
                # --- span path ------------------------------------------------
                dets_span = []
                if spans is not None:
                    ps = torch.stack([probs[k][:, s].max(dim=1).values
                                      for s in spans], dim=1)   # (900, n_phrase)
                    bx = boxes_n[k]
                    cx, cy, w, h = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]
                    x0 = ((cx - w / 2) * W).clamp(0, W)
                    y0 = ((cy - h / 2) * H).clamp(0, H)
                    x1 = ((cx + w / 2) * W).clamp(0, W)
                    y1 = ((cy + h / 2) * H).clamp(0, H)
                    ok = (x1 > x0) & (y1 > y0)
                    for ci, code in enumerate(codes):
                        sc = ps[:, ci]
                        cand = (ok & (sc >= args.box_threshold)).nonzero().flatten()
                        if cand.numel() == 0:
                            continue
                        order = sc[cand].argsort(descending=True)
                        for q in cand[order][:args.topk_per_class].tolist():
                            dets_span.append({
                                "c": code, "s": round(float(sc[q]), 5),
                                "b": [round(float(x0[q]), 2), round(float(y0[q]), 2),
                                      round(float(x1[q]), 2), round(float(y1[q]), 2)]})

                fout.write(json.dumps({
                    "image_id": iid, "file_name": per_img[iid]["file_name"],
                    "view": view, "queried_codes": codes, "text_prompt": text,
                    "wh": [W, H], "dets_label": dets_label, "dets_span": dets_span,
                }) + "\n")
                n_done += 1

            if n_done % 40 < args.batch_size:
                el = (time.time() - t0) / 60
                print(f"  {n_done}/{len(img_ids)}  {el:.1f} min, "
                      f"{el * 60 / max(1, n_done):.2f} s/img", flush=True)

    fout.close()
    el = (time.time() - t0) / 60
    print(f"\ndone {n_done} images in {el:.1f} min", flush=True)
    print("unmappable phrases by reason:", dict(unmappable))
    tot_un = sum(unmappable.values())
    print(f"total unmappable discarded detections: {tot_un}")
    print(f"boxes whose decoded label was EMPTY (no token cleared text_threshold, "
          f"so no phrase to map -- reported separately from unmappable): "
          f"{empty_label[1]}")
    print("top unmappable phrase strings:")
    for k, v in unmappable_examples.most_common(15):
        print(f"   {v:6d}  {k}")
    meta = {"model": "grounding-dino-base", "queryset": args.queryset,
            "box_threshold": args.box_threshold, "text_threshold": args.text_threshold,
            "n_images": n_done, "unmappable_by_reason": dict(unmappable),
            "unmappable_total": tot_un,
            "empty_label_boxes": empty_label[1],
            "topk_per_class": args.topk_per_class,
            "unmappable_top": unmappable_examples.most_common(30)}
    json.dump(meta, open(args.out.replace(".jsonl", "_meta.json"), "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
