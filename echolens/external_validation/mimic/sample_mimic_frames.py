"""Draw the B-mode review set: a pool of 30 clips per view, then 4 per view. Writes manifest.csv.

The view of each clip comes from the view classifier index out/video_index.parquet.
"""
import argparse
import os

import numpy as np
import pandas as pd

from echolens import ontology
from echolens.paths import PATHS

VIEW_FIX = {"PSAX-mid-level": "PSAX-Mid-Level"}


def dcm_exists(r):
    s = str(r.subject_id)
    return (os.path.exists(f"{PATHS.mimic_root}/cache/dicom/files/p{s[:2]}/p{s}/s{r.study_id}/{r.image}.dcm")
            or os.path.exists(f"{PATHS.mimic_root}/cache/dicom_matched/s{r.study_id}/{r.image}.dcm"))


def draw(df, n, seed):
    """n rows per view, without replacement."""
    rng = np.random.default_rng(seed)
    return pd.concat([g.iloc[rng.choice(len(g), size=min(n, len(g)), replace=False)]
                      for _, g in df.groupby("view_ourVC")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool-per-view", type=int, default=30)
    ap.add_argument("--review-per-view", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    idx = pd.read_parquet(f"{PATHS.mimic_root}/out/video_index.parquet")
    idx["view_ourVC"] = idx["view"].replace(VIEW_FIX)
    idx = idx[idx.view_ourVC.isin(ontology.bmode_views())]
    idx = idx[idx.apply(dcm_exists, axis=1)].rename(columns={"view_prob": "view_prob_ourVC"})

    pool = draw(idx.sort_values(["view_ourVC", "image"]), a.pool_per_view, a.seed)
    pool = pool.sort_values(["view_ourVC", "image"]).reset_index(drop=True)
    pool["in_review"] = pool.index.isin(draw(pool, a.review_per_view, a.seed).index).astype(int)
    pool[["image", "study_id", "view_ourVC", "view_prob_ourVC", "in_review"]].to_csv("manifest.csv", index=False)
    review = pool[pool.in_review == 1]
    print(f"pool {len(pool)} frames from {pool.study_id.nunique()} studies; "
          f"review set {len(review)} frames from {review.study_id.nunique()} studies")


if __name__ == "__main__":
    main()
