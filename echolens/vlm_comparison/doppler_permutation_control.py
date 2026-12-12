"""Do Qwen's Doppler boxes contain the signal only because they are large?

Share of boxes that contain the centre of a reference box, on their own frame and after permuting the boxes between
frames of the same signal class (200 permutations).
"""
import argparse, collections, json, random, statistics

from echolens.vlm_comparison.score_top_box import load_vlm


def contains(box, ref):
    cx, cy = (ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def containment(units):
    return sum(any(contains(box, g) for g in refs) for _, refs, box in units) / len(units)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()

    preds = load_vlm(args.pred)
    units = []                                  # (class, reference boxes, predicted box)
    for line in open(args.queryset):
        q = json.loads(line)
        k = (q["image_id"], q["structure_code"])
        if q["gt_boxes_xyxy"] and k in preds:
            units.append((q["structure_code"], q["gt_boxes_xyxy"], preds[k][1]))

    by_class = collections.defaultdict(list)
    for c, _, box in units:
        by_class[c].append(box)
    rng = random.Random(0)
    permuted = []
    for _ in range(200):
        pool = {c: list(v) for c, v in by_class.items()}
        for v in pool.values():
            rng.shuffle(v)
        permuted.append(containment([(c, refs, pool[c].pop(0)) for c, refs, _ in units]))
    permuted.sort()
    print(f"{len(units)} signals | own frame {100 * containment(units):.1f}% | permuted "
          f"{100 * statistics.mean(permuted):.1f}% [{100 * permuted[4]:.1f}, {100 * permuted[-5]:.1f}]")


if __name__ == "__main__":
    main()
