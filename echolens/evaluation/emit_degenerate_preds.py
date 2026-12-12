#!/usr/bin/env python
"""Emit the no-image control predictors in the VLM jsonl format that
score_top_box.py / bootstrap_top_box.py read, so the controls get the SAME
cluster-bootstrap treatment as the real arms.

  class_prior  -- per-class median GT box, fitted on --fit (image-independent)
  image_center -- fixed 20px box at the frame centre
  full_image   -- the whole 640x640 frame
"""
import argparse, json, collections
import numpy as np

CENTER = [310.0, 310.0, 330.0, 330.0]
FULL = [0.0, 0.0, 640.0, 640.0]


def fit_class_prior(queries):
    acc = collections.defaultdict(list)
    for q in queries:
        for g in q["gt_boxes_xyxy"]:
            acc[q["structure_view_class"]].append(g)
    return {k: np.median(np.array(v), axis=0).tolist() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="queryset the prior is fitted on")
    ap.add_argument("--eval", required=True, help="queryset to emit predictions for")
    ap.add_argument("--predictor", required=True,
                    choices=["class_prior", "image_center", "full_image"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fitq = [json.loads(l) for l in open(args.fit)]
    evq = [json.loads(l) for l in open(args.eval)]
    prior = fit_class_prior(fitq) if args.predictor == "class_prior" else None

    n, miss = 0, 0
    with open(args.out, "w") as f:
        for q in evq:
            if args.predictor == "class_prior":
                box = prior.get(q["structure_view_class"])
                if box is None:
                    miss += 1
                    continue          # unseen class -> no prediction, same as a decline
            else:
                box = CENTER if args.predictor == "image_center" else FULL
            f.write(json.dumps({
                "image_id": q["image_id"], "structure_code": q["structure_code"],
                "parse_status": "ok",
                "pred_box_xyxy_640": [round(v, 2) for v in box]}) + "\n")
            n += 1
    print(f"{args.predictor}: wrote {n} predictions to {args.out}"
          + (f"  ({miss} queries had no fitted class and got no prediction)" if miss else ""))


if __name__ == "__main__":
    main()
